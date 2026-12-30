//! Live Apple Silicon Metal execution runtime via a cached zero-Xcode Objective-C++ shim
//! (`clang++ -framework Metal -framework Foundation -shared -O3`) with unified-memory
//! zero-copy `MTLResourceStorageModeShared` buffers.

use std::{
    ffi::{CStr, CString, c_char, c_int, c_void},
    path::PathBuf,
};
#[cfg(target_os = "macos")]
use std::{fs, process::Command};

#[cfg(target_os = "macos")]
use anyhow::Context as _;
use anyhow::{bail, ensure};
use laminar_core::dsl::{KernelProgram, TargetArch, emit_metal_bundle};
use serde::{Deserialize, Serialize};

use crate::{cache::KernelCache, dynlib::DynLib};

mod submission;
pub(crate) use submission::MetalAllocation;

#[cfg(target_os = "macos")]
const METAL_SHIM_SOURCE: &str = r##"
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include <cstdint>
#include <cstring>
#include <string>

struct LaminarMetalCtx {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    std::string last_error;
};

struct LaminarMetalLibrary {
    id<MTLLibrary> lib;
};

struct LaminarMetalPipeline {
    id<MTLComputePipelineState> pso;
};

struct LaminarMetalBuffer {
    id<MTLBuffer> buf;
    uint64_t len;
};

extern "C" {

int laminar_metal_default_id(uint64_t* registry_id) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (dev == nil) return 0;
        *registry_id = [dev registryID];
        return 1;
    }
}

void* laminar_metal_create_ctx(const uint64_t* expected, int* error) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (dev == nil) { *error = 1; return nullptr; }
        // Check the actual object used to create the queue, even if the
        // default adapter changed between discovery and this open.
        if (expected && *expected != [dev registryID]) { *error = 2; return nullptr; }
        id<MTLCommandQueue> q = [dev newCommandQueue];
        if (q == nil) { *error = 3; return nullptr; }
        auto* ctx = new LaminarMetalCtx();
        ctx->device = dev;
        ctx->queue = q;
        return ctx;
    }
}

void laminar_metal_destroy_ctx(void* raw) {
    auto* ctx = reinterpret_cast<LaminarMetalCtx*>(raw);
    delete ctx;
}

const char* laminar_metal_device_name(void* raw) {
    static thread_local std::string name_buf;
    @autoreleasepool {
        auto* ctx = reinterpret_cast<LaminarMetalCtx*>(raw);
        if (!ctx) return "";
        name_buf = [[ctx->device name] UTF8String];
        return name_buf.c_str();
    }
}

size_t laminar_metal_max_buffer_length(void* raw) {
    auto* ctx = reinterpret_cast<LaminarMetalCtx*>(raw);
    return ctx ? [ctx->device maxBufferLength] : 0;
}

const char* laminar_metal_last_error(void* raw) {
    auto* ctx = reinterpret_cast<LaminarMetalCtx*>(raw);
    return ctx ? ctx->last_error.c_str() : "null metal ctx";
}

void* laminar_metal_compile_library_version(void* raw, const char* source, int force_msl31, int precise) {
    @autoreleasepool {
        auto* ctx = reinterpret_cast<LaminarMetalCtx*>(raw);
        if (!ctx) return nullptr;
        NSError* err = nil;
        NSString* src = [NSString stringWithUTF8String:source];
        MTLCompileOptions* opts = [MTLCompileOptions new];
        if (precise) {
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
            if (@available(macOS 15.0, *)) {
                opts.mathMode = MTLMathModeSafe;
            } else
#endif
            {
                opts.fastMathEnabled = NO;
            }
        }
        if (force_msl31 != 0) {
            opts.languageVersion = MTLLanguageVersion3_1;
        } else {
#ifdef MTLLanguageVersion4_1
            if (@available(macOS 27.0, *)) {
                opts.languageVersion = MTLLanguageVersion4_1;
            } else
#endif
#ifdef MTLLanguageVersion4_0
            if (@available(macOS 26.0, *)) {
                opts.languageVersion = MTLLanguageVersion4_0;
            }
#endif
        }
        id<MTLLibrary> lib = [ctx->device newLibraryWithSource:src options:opts error:&err];
        if (lib == nil) {
            ctx->last_error = err ? [[err localizedDescription] UTF8String] : "newLibraryWithSource failed";
            return nullptr;
        }
        auto* out = new LaminarMetalLibrary();
        out->lib = lib;
        return out;
    }
}

void* laminar_metal_compile_library(void* raw, const char* source) {
    return laminar_metal_compile_library_version(raw, source, 0, 0);
}

void laminar_metal_destroy_library(void* raw) {
    delete reinterpret_cast<LaminarMetalLibrary*>(raw);
}

struct LaminarMetalFnConst {
    uint32_t index;
    uint32_t kind; // 0 = bool, 1 = u32, 2 = i32, 3 = f32
    uint32_t bits;
};

void* laminar_metal_library_pipeline_opts(
    void* raw_ctx,
    void* raw_lib,
    const char* entry_name,
    uint32_t tg_mult_simd,
    uint32_t max_tg,
    uint32_t immutable_buf_mask,
    const LaminarMetalFnConst* consts,
    uint32_t num_consts
) {
    @autoreleasepool {
        auto* ctx = reinterpret_cast<LaminarMetalCtx*>(raw_ctx);
        auto* lib = reinterpret_cast<LaminarMetalLibrary*>(raw_lib);
        if (!ctx || !lib) return nullptr;
        NSError* err = nil;
        NSString* fn_name = [NSString stringWithUTF8String:entry_name];
        id<MTLFunction> fn = nil;
        if (consts != nullptr && num_consts > 0) {
            MTLFunctionConstantValues* fcv = [MTLFunctionConstantValues new];
            for (uint32_t i = 0; i < num_consts; ++i) {
                const auto& c = consts[i];
                if (c.kind == 0) {
                    bool bv = (c.bits != 0);
                    [fcv setConstantValue:&bv type:MTLDataTypeBool atIndex:c.index];
                } else if (c.kind == 1) {
                    uint32_t uv = c.bits;
                    [fcv setConstantValue:&uv type:MTLDataTypeUInt atIndex:c.index];
                } else if (c.kind == 2) {
                    int32_t iv = static_cast<int32_t>(c.bits);
                    [fcv setConstantValue:&iv type:MTLDataTypeInt atIndex:c.index];
                } else if (c.kind == 3) {
                    float fv = 0.0f;
                    std::memcpy(&fv, &c.bits, sizeof(float));
                    [fcv setConstantValue:&fv type:MTLDataTypeFloat atIndex:c.index];
                }
            }
            fn = [lib->lib newFunctionWithName:fn_name constantValues:fcv error:&err];
        } else {
            fn = [lib->lib newFunctionWithName:fn_name];
        }
        if (fn == nil) {
            ctx->last_error = err
                ? [[err localizedDescription] UTF8String]
                : (std::string("MTLFunction not found: ") + entry_name);
            return nullptr;
        }
        MTLComputePipelineDescriptor* desc = [MTLComputePipelineDescriptor new];
        desc.computeFunction = fn;
        if (tg_mult_simd != 0) {
            desc.threadGroupSizeIsMultipleOfThreadExecutionWidth = YES;
        }
        if (max_tg > 0) {
            desc.maxTotalThreadsPerThreadgroup = static_cast<NSUInteger>(max_tg);
        }
        if (immutable_buf_mask != 0) {
            for (uint32_t i = 0; i < 31; ++i) {
                if ((immutable_buf_mask >> i) & 1u) {
                    desc.buffers[i].mutability = MTLMutabilityImmutable;
                }
            }
        }
        id<MTLComputePipelineState> pso =
            [ctx->device newComputePipelineStateWithDescriptor:desc
                                                       options:MTLPipelineOptionNone
                                                    reflection:nil
                                                         error:&err];
        if (pso == nil) {
            ctx->last_error = err ? [[err localizedDescription] UTF8String] : "newComputePipelineStateWithDescriptor failed";
            return nullptr;
        }
        auto* pipe = new LaminarMetalPipeline();
        pipe->pso = pso;
        return pipe;
    }
}

void* laminar_metal_library_pipeline(void* raw_ctx, void* raw_lib, const char* entry_name) {
    return laminar_metal_library_pipeline_opts(raw_ctx, raw_lib, entry_name, 0, 0, 0, nullptr, 0);
}

void* laminar_metal_compile_msl(void* raw, const char* source, const char* entry_name) {
    void* lib = laminar_metal_compile_library(raw, source);
    if (!lib) return nullptr;
    void* pipe = laminar_metal_library_pipeline(raw, lib, entry_name);
    laminar_metal_destroy_library(lib);
    return pipe;
}

void laminar_metal_destroy_pipeline(void* raw) {
    delete reinterpret_cast<LaminarMetalPipeline*>(raw);
}

void laminar_metal_pipeline_stats(
    void* raw_pipe,
    uint32_t* out_max_tg_threads,
    uint32_t* out_simd_width,
    uint64_t* out_static_tg_mem
) {
    auto* pipe = reinterpret_cast<LaminarMetalPipeline*>(raw_pipe);
    if (!pipe) return;
    if (out_max_tg_threads) {
        *out_max_tg_threads = static_cast<uint32_t>([pipe->pso maxTotalThreadsPerThreadgroup]);
    }
    if (out_simd_width) {
        *out_simd_width = static_cast<uint32_t>([pipe->pso threadExecutionWidth]);
    }
    if (out_static_tg_mem) {
        *out_static_tg_mem = static_cast<uint64_t>([pipe->pso staticThreadgroupMemoryLength]);
    }
}

int laminar_metal_supports_metal4_mpp(void* raw_ctx) {
    @autoreleasepool {
        auto* ctx = reinterpret_cast<LaminarMetalCtx*>(raw_ctx);
        if (!ctx) return 0;
        const char* probe =
            "#include <metal_stdlib>\n"
            "#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400 && defined(__HAVE_TENSOR__)\n"
            "#include <metal_tensor>\n"
            "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
            "kernel void _laminar_mpp_probe(device uint* out [[buffer(0)]]) { out[0] = 1u; }\n"
            "#else\n"
            "#error no_metal4_mpp\n"
            "#endif\n";
        MTLCompileOptions* opts = [MTLCompileOptions new];
#ifdef MTLLanguageVersion4_1
        if (@available(macOS 27.0, *)) {
            opts.languageVersion = MTLLanguageVersion4_1;
        } else
#endif
#ifdef MTLLanguageVersion4_0
        if (@available(macOS 26.0, *)) {
            opts.languageVersion = MTLLanguageVersion4_0;
        }
#endif
        NSError* err = nil;
        id<MTLLibrary> lib = [ctx->device newLibraryWithSource:[NSString stringWithUTF8String:probe]
                                                      options:opts
                                                        error:&err];
        return lib != nil ? 1 : 0;
    }
}

void* laminar_metal_alloc_buffer(void* raw_ctx, uint64_t byte_len) {
    @autoreleasepool {
        auto* ctx = reinterpret_cast<LaminarMetalCtx*>(raw_ctx);
        if (!ctx) return nullptr;
        size_t alloc_len = byte_len > 0 ? static_cast<size_t>(byte_len) : 4;
        id<MTLBuffer> buf = [ctx->device newBufferWithLength:alloc_len
                                                     options:MTLResourceStorageModeShared];
        if (buf == nil || [buf contents] == nullptr) {
            ctx->last_error = "failed to allocate a CPU-accessible Metal buffer";
            return nullptr;
        }
        auto* out = new LaminarMetalBuffer();
        out->buf = buf;
        out->len = byte_len;
        return out;
    }
}

void* laminar_metal_buffer_contents(void* raw_buf) {
    auto* buf = reinterpret_cast<LaminarMetalBuffer*>(raw_buf);
    return buf ? [buf->buf contents] : nullptr;
}

void laminar_metal_destroy_buffer(void* raw_buf) {
    delete reinterpret_cast<LaminarMetalBuffer*>(raw_buf);
}

static int finish_command(LaminarMetalCtx* ctx, id<MTLCommandBuffer> cb, double* out_gpu_secs) {
    [cb waitUntilCompleted];
    if ([cb status] != MTLCommandBufferStatusCompleted) {
        NSError* err = [cb error];
        ctx->last_error = err ? [[err localizedDescription] UTF8String] : "MTLCommandBuffer failed";
        return -3;
    }
    if (out_gpu_secs) {
        double start = [cb GPUStartTime];
        double end = [cb GPUEndTime];
        *out_gpu_secs = (end > start) ? (end - start) : 0.0;
    }
    return 0;
}

int laminar_metal_wait_command(void* raw_ctx, void* command) {
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge_transfer id<MTLCommandBuffer>)command;
        return finish_command(reinterpret_cast<LaminarMetalCtx*>(raw_ctx), cb, nullptr);
    }
}

int laminar_metal_dispatch_device_buffers(
    void* raw_ctx,
    void* raw_pipe,
    uint32_t num_buffers,
    void* const* raw_bufs,
    const void* params_ptr,
    uint64_t params_bytes,
    uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
    uint32_t tg_x, uint32_t tg_y, uint32_t tg_z,
    uint32_t iters,
    double* out_gpu_secs,
    void** out_command
) {
    @autoreleasepool {
        auto* ctx = reinterpret_cast<LaminarMetalCtx*>(raw_ctx);
        auto* pipe = reinterpret_cast<LaminarMetalPipeline*>(raw_pipe);
        if (!ctx || !pipe) return -1;
        if (num_buffers > 32) {
            ctx->last_error = "num_buffers > 32";
            return -2;
        }
        uint32_t n_iters = iters > 0 ? iters : 1;
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!cb || !enc) {
            ctx->last_error = "failed to create a Metal command buffer or compute encoder";
            return -5;
        }
        [enc setComputePipelineState:pipe->pso];
        for (uint32_t i = 0; i < num_buffers; ++i) {
            auto* b = reinterpret_cast<LaminarMetalBuffer*>(raw_bufs[i]);
            if (!b) {
                ctx->last_error = "null Metal buffer handle";
                return -4;
            }
            [enc setBuffer:b->buf offset:0 atIndex:i];
        }
        if (params_ptr != nullptr && params_bytes > 0) {
            [enc setBytes:params_ptr length:static_cast<size_t>(params_bytes) atIndex:num_buffers];
        }
        MTLSize grid = MTLSizeMake(grid_x, grid_y, grid_z);
        MTLSize tg = MTLSizeMake(tg_x, tg_y, tg_z);
        for (uint32_t it = 0; it < n_iters; ++it) {
            [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
        }
        [enc endEncoding];
        [cb commit];
        if (out_command) {
            *out_command = (__bridge_retained void*)cb;
            return 0;
        }
        return finish_command(ctx, cb, out_gpu_secs);
    }
}

int laminar_metal_dispatch_device_buffer_sets(
    void* raw_ctx,
    void* raw_pipe,
    uint32_t num_sets,
    uint32_t bufs_per_set,
    void* const* flat_bufs,
    const void* params_ptr,
    uint64_t params_bytes,
    uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
    uint32_t tg_x, uint32_t tg_y, uint32_t tg_z,
    uint32_t iters,
    double* out_gpu_secs
) {
    @autoreleasepool {
        auto* ctx = reinterpret_cast<LaminarMetalCtx*>(raw_ctx);
        auto* pipe = reinterpret_cast<LaminarMetalPipeline*>(raw_pipe);
        if (!ctx || !pipe) return -1;
        if (num_sets == 0 || bufs_per_set == 0 || bufs_per_set > 32) {
            ctx->last_error = "invalid buffer set dimensions";
            return -2;
        }
        uint32_t n_iters = iters > 0 ? iters : 1;
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pipe->pso];
        if (params_ptr != nullptr && params_bytes > 0) {
            [enc setBytes:params_ptr length:static_cast<size_t>(params_bytes) atIndex:bufs_per_set];
        }
        MTLSize grid = MTLSizeMake(grid_x, grid_y, grid_z);
        MTLSize tg = MTLSizeMake(tg_x, tg_y, tg_z);
        for (uint32_t it = 0; it < n_iters; ++it) {
            uint32_t s = it % num_sets;
            for (uint32_t i = 0; i < bufs_per_set; ++i) {
                auto* b = reinterpret_cast<LaminarMetalBuffer*>(
                    flat_bufs[static_cast<size_t>(s) * bufs_per_set + i]);
                if (!b) {
                    ctx->last_error = "null Metal buffer handle";
                    return -4;
                }
                [enc setBuffer:b->buf offset:0 atIndex:i];
            }
            [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if ([cb status] == MTLCommandBufferStatusError) {
            NSError* err = [cb error];
            ctx->last_error = err ? [[err localizedDescription] UTF8String] : "MTLCommandBuffer failed";
            return -3;
        }
        if (out_gpu_secs) {
            double start = [cb GPUStartTime];
            double end = [cb GPUEndTime];
            *out_gpu_secs = (end > start) ? (end - start) : 0.0;
        }
        return 0;
    }
}

int laminar_metal_dispatch_buffers(
    void* raw_ctx,
    void* raw_pipe,
    uint32_t num_buffers,
    void** host_ptrs,
    const uint64_t* byte_lens,
    const uint8_t* write_back,
    const void* params_ptr,
    uint64_t params_bytes,
    uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
    uint32_t tg_x, uint32_t tg_y, uint32_t tg_z
) {
    @autoreleasepool {
        auto* ctx = reinterpret_cast<LaminarMetalCtx*>(raw_ctx);
        auto* pipe = reinterpret_cast<LaminarMetalPipeline*>(raw_pipe);
        if (!ctx || !pipe) return -1;
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pipe->pso];

        id<MTLBuffer> bufs[32];
        if (num_buffers > 32) {
            ctx->last_error = "num_buffers > 32";
            return -2;
        }
        for (uint32_t i = 0; i < num_buffers; ++i) {
            size_t len = byte_lens[i] > 0 ? static_cast<size_t>(byte_lens[i]) : 4;
            id<MTLBuffer> b = [ctx->device newBufferWithBytes:host_ptrs[i]
                                                       length:len
                                                      options:MTLResourceStorageModeShared];
            bufs[i] = b;
            [enc setBuffer:b offset:0 atIndex:i];
        }
        if (params_ptr != nullptr && params_bytes > 0) {
            [enc setBytes:params_ptr length:static_cast<size_t>(params_bytes) atIndex:num_buffers];
        }
        MTLSize grid = MTLSizeMake(grid_x, grid_y, grid_z);
        MTLSize tg = MTLSizeMake(tg_x, tg_y, tg_z);
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if ([cb status] == MTLCommandBufferStatusError) {
            NSError* err = [cb error];
            ctx->last_error = err ? [[err localizedDescription] UTF8String] : "MTLCommandBuffer failed";
            return -3;
        }
        for (uint32_t i = 0; i < num_buffers; ++i) {
            if (write_back[i] && byte_lens[i] > 0) {
                std::memcpy(host_ptrs[i], [bufs[i] contents], static_cast<size_t>(byte_lens[i]));
            }
        }
        return 0;
    }
}

} // extern "C"
"##;

/// MSL language version requested when compiling a [`MetalLibrary`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MetalLanguageVersion {
    /// Highest supported version on the host OS (Metal 4.0/4.1 on macOS 26+).
    #[default]
    Auto,
    /// Explicitly force MSL 3.1 (`MTLLanguageVersion3_1`, exercising non-Metal-4 fallback paths).
    Msl31,
}

/// Hardware pipeline properties queried from `MTLComputePipelineState`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MetalPipelineStats {
    /// Maximum threads allowed per threadgroup for this compiled pipeline.
    pub max_total_threads_per_threadgroup: u32,
    /// SIMD-group execution width (32 on Apple Silicon).
    pub thread_execution_width: u32,
    /// Static `threadgroup` memory footprint in bytes.
    pub static_threadgroup_memory_length: u64,
}

/// Compile-time Metal `[[function_constant(index)]]` specialization value.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MetalFnConstant {
    /// `constant bool ... [[function_constant(index)]]`
    Bool(u32, bool),
    /// `constant uint ... [[function_constant(index)]]`
    U32(u32, u32),
    /// `constant int ... [[function_constant(index)]]`
    I32(u32, i32),
    /// `constant float ... [[function_constant(index)]]`
    F32(u32, f32),
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RawMetalFnConst {
    index: u32,
    kind: u32,
    bits: u32,
}

impl MetalFnConstant {
    const fn to_raw(self) -> RawMetalFnConst {
        match self {
            Self::Bool(index, v) => RawMetalFnConst {
                index,
                kind: 0,
                bits: v as u32,
            },
            Self::U32(index, v) => RawMetalFnConst {
                index,
                kind: 1,
                bits: v,
            },
            Self::I32(index, v) => RawMetalFnConst {
                index,
                kind: 2,
                bits: v.cast_unsigned(),
            },
            Self::F32(index, v) => RawMetalFnConst {
                index,
                kind: 3,
                bits: v.to_bits(),
            },
        }
    }
}

/// Compiler optimization hints passed to `MTLComputePipelineDescriptor`.
#[derive(Clone, Debug, Default)]
pub struct MetalPipelineOptions<'a> {
    /// Assert every dispatch's threadgroup size is a multiple of `threadExecutionWidth` (32).
    pub tg_size_multiple_of_simd: bool,
    /// Optional exact maximum threads per threadgroup (`0` = compiler default).
    pub max_total_threads_per_tg: u32,
    /// Bitmask of buffer indices `0..31` whose contents are read-only (`MTLBufferMutabilityImmutable`).
    pub immutable_buffer_mask: u32,
    /// Optional `[[function_constant(index)]]` specialization values.
    pub function_constants: &'a [MetalFnConstant],
}

/// Live Apple Silicon Metal execution runtime.
pub struct MetalRuntime {
    pub(crate) adapter_id: Option<u64>,
    _lib: DynLib,
    ctx: *mut c_void,
    destroy_ctx: unsafe extern "C" fn(*mut c_void),
    max_buffer_length: usize,
    device_name_fn: unsafe extern "C" fn(*mut c_void) -> *const c_char,
    last_error_fn: unsafe extern "C" fn(*mut c_void) -> *const c_char,
    compile_library_fn: unsafe extern "C" fn(*mut c_void, *const c_char) -> *mut c_void,
    compile_library_ver_fn:
        unsafe extern "C" fn(*mut c_void, *const c_char, c_int, c_int) -> *mut c_void,
    destroy_library_fn: unsafe extern "C" fn(*mut c_void),
    library_pipeline_fn:
        unsafe extern "C" fn(*mut c_void, *mut c_void, *const c_char) -> *mut c_void,
    library_pipeline_opts_fn: unsafe extern "C" fn(
        *mut c_void,
        *mut c_void,
        *const c_char,
        u32,
        u32,
        u32,
        *const RawMetalFnConst,
        u32,
    ) -> *mut c_void,
    compile_msl_fn: unsafe extern "C" fn(*mut c_void, *const c_char, *const c_char) -> *mut c_void,
    destroy_pipe_fn: unsafe extern "C" fn(*mut c_void),
    pipeline_stats_fn: unsafe extern "C" fn(*mut c_void, *mut u32, *mut u32, *mut u64),
    supports_metal4_mpp_fn: unsafe extern "C" fn(*mut c_void) -> c_int,
    alloc_buffer_fn: unsafe extern "C" fn(*mut c_void, u64) -> *mut c_void,
    buffer_contents_fn: unsafe extern "C" fn(*mut c_void) -> *mut c_void,
    destroy_buffer_fn: unsafe extern "C" fn(*mut c_void),
    dispatch_device_fn: unsafe extern "C" fn(
        *mut c_void,
        *mut c_void,
        u32,
        *const *mut c_void,
        *const c_void,
        u64,
        u32,
        u32,
        u32,
        u32,
        u32,
        u32,
        u32,
        *mut f64,
        *mut *mut c_void,
    ) -> c_int,
    wait_command_fn: unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int,
    dispatch_device_sets_fn: unsafe extern "C" fn(
        *mut c_void,
        *mut c_void,
        u32,
        u32,
        *const *mut c_void,
        *const c_void,
        u64,
        u32,
        u32,
        u32,
        u32,
        u32,
        u32,
        u32,
        *mut f64,
    ) -> c_int,
    dispatch_fn: unsafe extern "C" fn(
        *mut c_void,
        *mut c_void,
        u32,
        *mut *mut c_void,
        *const u64,
        *const u8,
        *const c_void,
        u64,
        u32,
        u32,
        u32,
        u32,
        u32,
        u32,
    ) -> c_int,
}

// SAFETY: Metal device and command queue handles are thread-safe when synchronized through `&self`.
unsafe impl Send for MetalRuntime {}

/// Compiled multi-kernel Metal shader library (`id<MTLLibrary>`).
pub struct MetalLibrary {
    raw: *mut c_void,
    destroy_fn: unsafe extern "C" fn(*mut c_void),
}

impl Drop for MetalLibrary {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // SAFETY: Library was created by `laminar_metal_compile_library`.
            unsafe { (self.destroy_fn)(self.raw) };
        }
    }
}

/// Persistent unified-memory Metal GPU buffer (`MTLResourceStorageModeShared`).
pub struct MetalBuffer {
    raw: *mut c_void,
    contents: *mut u8,
    len: usize,
    destroy_fn: unsafe extern "C" fn(*mut c_void),
}

impl MetalBuffer {
    /// Byte length requested at allocation time.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if the buffer was allocated with zero byte length.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Zero-copy read slice over unified memory.
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        if self.len == 0 {
            &[]
        } else {
            // SAFETY: `contents` is a live `MTLResourceStorageModeShared` allocation of `len` bytes.
            unsafe { std::slice::from_raw_parts(self.contents, self.len) }
        }
    }

    /// Zero-copy mutable slice over unified memory.
    #[must_use]
    pub fn as_bytes_mut(&mut self) -> &mut [u8] {
        if self.len == 0 {
            &mut []
        } else {
            // SAFETY: `contents` is a live `MTLResourceStorageModeShared` allocation of `len` bytes,
            // exclusively borrowed through `&mut self`.
            unsafe { std::slice::from_raw_parts_mut(self.contents, self.len) }
        }
    }
}

impl Drop for MetalBuffer {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // SAFETY: Buffer was created by `laminar_metal_alloc_buffer`.
            unsafe { (self.destroy_fn)(self.raw) };
        }
    }
}

/// Compiled Metal compute pipeline owned by a [`MetalRuntime`].
pub struct MetalPipeline {
    raw: *mut c_void,
    stats: MetalPipelineStats,
    destroy_fn: unsafe extern "C" fn(*mut c_void),
}

impl MetalPipeline {
    /// Hardware occupancy/threadgroup stats queried from `MTLComputePipelineState`.
    #[must_use]
    pub const fn stats(&self) -> MetalPipelineStats {
        self.stats
    }
}

impl Drop for MetalPipeline {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // SAFETY: Pipeline was created by `laminar_metal_compile_msl`.
            unsafe { (self.destroy_fn)(self.raw) };
        }
    }
}

fn ensure_metal_shim(cache: &KernelCache) -> anyhow::Result<PathBuf> {
    #[cfg(not(target_os = "macos"))]
    {
        let _ = cache;
        bail!("Metal runtime is only available on macOS Apple Silicon");
    }
    #[cfg(target_os = "macos")]
    {
        // Threads in this process share the same PID-based temporary paths.
        static BUILD: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let _guard = BUILD
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let dylib = cache.shim_path("laminar_metal_shim", METAL_SHIM_SOURCE, "dylib");
        if dylib.is_file() {
            return Ok(dylib);
        }
        let pid = std::process::id();
        let mm_path = dylib.with_extension(format!("tmp.{pid}.mm"));
        let tmp_dylib = dylib.with_extension(format!("tmp.{pid}.dylib"));
        fs::write(&mm_path, METAL_SHIM_SOURCE)?;
        let out = Command::new("clang++")
            .args([
                "-std=c++20",
                "-O3",
                "-shared",
                "-fobjc-arc",
                "-framework",
                "Metal",
                "-framework",
                "Foundation",
                "-o",
            ])
            .arg(&tmp_dylib)
            .arg(&mm_path)
            .output()
            .context("failed to invoke clang++ to compile Metal runtime shim")?;
        let _ = fs::remove_file(&mm_path);
        if !out.status.success() {
            let _ = fs::remove_file(&tmp_dylib);
            bail!(
                "Metal shim compilation failed: {}",
                String::from_utf8_lossy(&out.stderr)
            );
        }
        fs::rename(&tmp_dylib, &dylib)?;
        Ok(dylib)
    }
}

macro_rules! load_metal_sym {
    ($lib:expr, $name:literal, $ty:ty) => {{
        // SAFETY: Matches the exact `extern "C"` signature in `METAL_SHIM_SOURCE`, and `_lib`
        // is retained inside `MetalRuntime` for the lifetime of these pointers.
        unsafe { $lib.get_symbol::<$ty>($name)? }
    }};
}

impl MetalRuntime {
    /// Returns `true` if running on macOS with a system Metal GPU.
    #[must_use]
    pub fn is_available(cache: &KernelCache) -> bool {
        Self::default_registry_id(cache).is_ok_and(|id| id.is_some())
    }

    /// Probe the system default device without creating a command queue.
    /// A failed shim build or load is distinct from an empty adapter list.
    pub(crate) fn default_registry_id(cache: &KernelCache) -> anyhow::Result<Option<u64>> {
        if !cfg!(target_os = "macos") {
            return Ok(None);
        }
        let lib = DynLib::open_path(&ensure_metal_shim(cache)?)?;
        let probe = load_metal_sym!(
            lib,
            "laminar_metal_default_id",
            unsafe extern "C" fn(*mut u64) -> c_int
        );
        let mut id = 0;
        // SAFETY: The shim writes to a live u64 while the library is loaded.
        let present = unsafe { probe(&raw mut id) };
        Ok((present != 0).then_some(id))
    }

    /// Creates a live Metal runtime on the system default Apple Silicon GPU.
    pub fn new(cache: &KernelCache) -> anyhow::Result<Self> {
        Self::new_matching(cache, None)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Loads all FFI function pointers from the cached Metal Objective-C++ shim."
    )]
    pub(crate) fn new_matching(cache: &KernelCache, expected: Option<u64>) -> anyhow::Result<Self> {
        let dylib = ensure_metal_shim(cache)?;
        let lib = DynLib::open_path(&dylib)?;
        let create_ctx = load_metal_sym!(
            lib,
            "laminar_metal_create_ctx",
            unsafe extern "C" fn(*const u64, *mut c_int) -> *mut c_void
        );
        let destroy_ctx = load_metal_sym!(
            lib,
            "laminar_metal_destroy_ctx",
            unsafe extern "C" fn(*mut c_void)
        );
        let max_buffer_length_fn = load_metal_sym!(
            lib,
            "laminar_metal_max_buffer_length",
            unsafe extern "C" fn(*mut c_void) -> usize
        );
        let device_name_fn = load_metal_sym!(
            lib,
            "laminar_metal_device_name",
            unsafe extern "C" fn(*mut c_void) -> *const c_char
        );
        let last_error_fn = load_metal_sym!(
            lib,
            "laminar_metal_last_error",
            unsafe extern "C" fn(*mut c_void) -> *const c_char
        );
        let compile_library_fn = load_metal_sym!(
            lib,
            "laminar_metal_compile_library",
            unsafe extern "C" fn(*mut c_void, *const c_char) -> *mut c_void
        );
        let compile_library_ver_fn = load_metal_sym!(
            lib,
            "laminar_metal_compile_library_version",
            unsafe extern "C" fn(*mut c_void, *const c_char, c_int, c_int) -> *mut c_void
        );
        let destroy_library_fn = load_metal_sym!(
            lib,
            "laminar_metal_destroy_library",
            unsafe extern "C" fn(*mut c_void)
        );
        let library_pipeline_fn = load_metal_sym!(
            lib,
            "laminar_metal_library_pipeline",
            unsafe extern "C" fn(*mut c_void, *mut c_void, *const c_char) -> *mut c_void
        );
        let library_pipeline_opts_fn = load_metal_sym!(
            lib,
            "laminar_metal_library_pipeline_opts",
            unsafe extern "C" fn(
                *mut c_void,
                *mut c_void,
                *const c_char,
                u32,
                u32,
                u32,
                *const RawMetalFnConst,
                u32,
            ) -> *mut c_void
        );
        let compile_msl_fn = load_metal_sym!(
            lib,
            "laminar_metal_compile_msl",
            unsafe extern "C" fn(*mut c_void, *const c_char, *const c_char) -> *mut c_void
        );
        let destroy_pipe_fn = load_metal_sym!(
            lib,
            "laminar_metal_destroy_pipeline",
            unsafe extern "C" fn(*mut c_void)
        );
        let pipeline_stats_fn = load_metal_sym!(
            lib,
            "laminar_metal_pipeline_stats",
            unsafe extern "C" fn(*mut c_void, *mut u32, *mut u32, *mut u64)
        );
        let supports_metal4_mpp_fn = load_metal_sym!(
            lib,
            "laminar_metal_supports_metal4_mpp",
            unsafe extern "C" fn(*mut c_void) -> c_int
        );
        let alloc_buffer_fn = load_metal_sym!(
            lib,
            "laminar_metal_alloc_buffer",
            unsafe extern "C" fn(*mut c_void, u64) -> *mut c_void
        );
        let buffer_contents_fn = load_metal_sym!(
            lib,
            "laminar_metal_buffer_contents",
            unsafe extern "C" fn(*mut c_void) -> *mut c_void
        );
        let destroy_buffer_fn = load_metal_sym!(
            lib,
            "laminar_metal_destroy_buffer",
            unsafe extern "C" fn(*mut c_void)
        );
        let dispatch_device_fn = load_metal_sym!(
            lib,
            "laminar_metal_dispatch_device_buffers",
            unsafe extern "C" fn(
                *mut c_void,
                *mut c_void,
                u32,
                *const *mut c_void,
                *const c_void,
                u64,
                u32,
                u32,
                u32,
                u32,
                u32,
                u32,
                u32,
                *mut f64,
                *mut *mut c_void,
            ) -> c_int
        );
        let wait_command_fn = load_metal_sym!(
            lib,
            "laminar_metal_wait_command",
            unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int
        );
        let dispatch_device_sets_fn = load_metal_sym!(
            lib,
            "laminar_metal_dispatch_device_buffer_sets",
            unsafe extern "C" fn(
                *mut c_void,
                *mut c_void,
                u32,
                u32,
                *const *mut c_void,
                *const c_void,
                u64,
                u32,
                u32,
                u32,
                u32,
                u32,
                u32,
                u32,
                *mut f64,
            ) -> c_int
        );
        let dispatch_fn = load_metal_sym!(
            lib,
            "laminar_metal_dispatch_buffers",
            unsafe extern "C" fn(
                *mut c_void,
                *mut c_void,
                u32,
                *mut *mut c_void,
                *const u64,
                *const u8,
                *const c_void,
                u64,
                u32,
                u32,
                u32,
                u32,
                u32,
                u32,
            ) -> c_int
        );
        let mut error = 0;
        let id = expected
            .as_ref()
            .map_or(std::ptr::null(), std::ptr::from_ref);
        // SAFETY: Both local arguments live throughout the call. The shim
        // reads the optional identity synchronously and never retains it.
        let ctx = unsafe { create_ctx(id, &raw mut error) };
        if ctx.is_null() {
            match error {
                1 => bail!("MTLCreateSystemDefaultDevice returned null"),
                2 => bail!("Metal adapter changed since discovery"),
                _ => bail!("failed to create a Metal command queue"),
            }
        }
        Ok(Self {
            adapter_id: expected,
            _lib: lib,
            ctx,
            destroy_ctx,
            // SAFETY: The context was just created and owns the selected device.
            max_buffer_length: unsafe { max_buffer_length_fn(ctx) },
            device_name_fn,
            last_error_fn,
            compile_library_fn,
            compile_library_ver_fn,
            destroy_library_fn,
            library_pipeline_fn,
            library_pipeline_opts_fn,
            compile_msl_fn,
            destroy_pipe_fn,
            pipeline_stats_fn,
            supports_metal4_mpp_fn,
            alloc_buffer_fn,
            buffer_contents_fn,
            destroy_buffer_fn,
            dispatch_device_fn,
            wait_command_fn,
            dispatch_device_sets_fn,
            dispatch_fn,
        })
    }

    /// Maximum byte length of a single buffer on the selected device.
    #[must_use]
    pub fn max_buffer_length(&self) -> usize {
        self.max_buffer_length
    }

    /// Returns the Metal GPU device name (e.g. `"Apple M5 Max"`).
    #[must_use]
    pub fn device_name(&self) -> String {
        // SAFETY: `self.ctx` is live and returns a NUL-terminated string.
        unsafe {
            let ptr = (self.device_name_fn)(self.ctx);
            CStr::from_ptr(ptr).to_string_lossy().into_owned()
        }
    }

    fn last_error(&self) -> String {
        // SAFETY: `self.ctx` is live and returns a NUL-terminated string.
        unsafe {
            let ptr = (self.last_error_fn)(self.ctx);
            CStr::from_ptr(ptr).to_string_lossy().into_owned()
        }
    }

    /// Returns `true` if this Apple Silicon GPU + macOS runtime supports Metal 4 `mpp::tensor_ops`
    /// (`__METAL_VERSION__ >= 400 && defined(__HAVE_TENSOR__)`).
    #[must_use]
    pub fn supports_metal4_mpp(&self) -> bool {
        // SAFETY: `self.ctx` is live and probes a self-contained static MSL snippet.
        unsafe { (self.supports_metal4_mpp_fn)(self.ctx) != 0 }
    }

    fn query_pipeline_stats(&self, raw_pipe: *mut c_void) -> MetalPipelineStats {
        let mut max_tg = 0u32;
        let mut simd_w = 0u32;
        let mut static_tg = 0u64;
        // SAFETY: `raw_pipe` is a valid `LaminarMetalPipeline*` and out-pointers are valid.
        unsafe {
            (self.pipeline_stats_fn)(
                raw_pipe,
                &raw mut max_tg,
                &raw mut simd_w,
                &raw mut static_tg,
            );
        }
        MetalPipelineStats {
            max_total_threads_per_threadgroup: max_tg,
            thread_execution_width: simd_w,
            static_threadgroup_memory_length: static_tg,
        }
    }

    /// Instantiates a compute pipeline from a previously compiled [`MetalLibrary`] using
    /// explicit `MTLComputePipelineDescriptor` hints and optional `[[function_constant]]` values.
    pub fn library_pipeline_with_options(
        &self,
        library: &MetalLibrary,
        entry_name: &str,
        options: &MetalPipelineOptions<'_>,
    ) -> anyhow::Result<MetalPipeline> {
        let c_entry = CString::new(entry_name)?;
        let raw_consts: Vec<RawMetalFnConst> = options
            .function_constants
            .iter()
            .copied()
            .map(MetalFnConstant::to_raw)
            .collect();
        let ptr = if raw_consts.is_empty() {
            std::ptr::null()
        } else {
            raw_consts.as_ptr()
        };
        // SAFETY: Valid C string, live Metal context & library, and valid const slice pointer.
        let raw = unsafe {
            (self.library_pipeline_opts_fn)(
                self.ctx,
                library.raw,
                c_entry.as_ptr(),
                u32::from(options.tg_size_multiple_of_simd),
                options.max_total_threads_per_tg,
                options.immutable_buffer_mask,
                ptr,
                u32::try_from(raw_consts.len()).unwrap_or(0),
            )
        };
        if raw.is_null() {
            bail!(
                "Metal specialized pipeline `{entry_name}` creation failed: {}",
                self.last_error()
            );
        }
        let stats = self.query_pipeline_stats(raw);
        Ok(MetalPipeline {
            raw,
            stats,
            destroy_fn: self.destroy_pipe_fn,
        })
    }

    /// Compiles a multi-kernel MSL source string into a reusable [`MetalLibrary`].
    pub fn compile_library(&self, source: &str) -> anyhow::Result<MetalLibrary> {
        let c_src = CString::new(source)?;
        // SAFETY: Valid C string and live Metal context.
        let raw = unsafe { (self.compile_library_fn)(self.ctx, c_src.as_ptr()) };
        if raw.is_null() {
            bail!("Metal MSL library compile failed: {}", self.last_error());
        }
        Ok(MetalLibrary {
            raw,
            destroy_fn: self.destroy_library_fn,
        })
    }

    /// Compiles a multi-kernel MSL source string with an explicit [`MetalLanguageVersion`]
    /// (`Auto` for Metal 4.0/4.1, `Msl31` to force the MSL 3.1 fallback path).
    pub fn compile_library_with_version(
        &self,
        source: &str,
        version: MetalLanguageVersion,
    ) -> anyhow::Result<MetalLibrary> {
        self.compile_library_options(source, version, false)
    }

    /// Preserve the grouping of individual host map operations.
    pub(crate) fn compile_msl_precise(
        &self,
        source: &str,
        entry_name: &str,
    ) -> anyhow::Result<MetalPipeline> {
        let library = self.compile_library_options(source, MetalLanguageVersion::Auto, true)?;
        self.library_pipeline(&library, entry_name)
    }

    fn compile_library_options(
        &self,
        source: &str,
        version: MetalLanguageVersion,
        precise: bool,
    ) -> anyhow::Result<MetalLibrary> {
        let c_src = CString::new(source)?;
        let force_msl31 = c_int::from(matches!(version, MetalLanguageVersion::Msl31));
        // SAFETY: Valid C string and live Metal context.
        let raw = unsafe {
            (self.compile_library_ver_fn)(
                self.ctx,
                c_src.as_ptr(),
                force_msl31,
                c_int::from(precise),
            )
        };
        if raw.is_null() {
            bail!(
                "Metal {version:?} library compile failed: {}",
                self.last_error()
            );
        }
        Ok(MetalLibrary {
            raw,
            destroy_fn: self.destroy_library_fn,
        })
    }

    /// Emits and compiles a bundle of [`KernelProgram`]s into one shared [`MetalLibrary`].
    pub fn compile_bundle(&self, programs: &[KernelProgram]) -> anyhow::Result<MetalLibrary> {
        let msl = emit_metal_bundle(programs)?;
        self.compile_library(&msl)
    }

    /// Emits and compiles a bundle of [`KernelProgram`]s with an explicit [`MetalLanguageVersion`].
    pub fn compile_bundle_with_version(
        &self,
        programs: &[KernelProgram],
        version: MetalLanguageVersion,
    ) -> anyhow::Result<MetalLibrary> {
        let msl = emit_metal_bundle(programs)?;
        self.compile_library_with_version(&msl, version)
    }

    /// Resolves a compute pipeline `entry_name` from an already-compiled [`MetalLibrary`].
    pub fn library_pipeline(
        &self,
        library: &MetalLibrary,
        entry_name: &str,
    ) -> anyhow::Result<MetalPipeline> {
        let c_entry = CString::new(entry_name)?;
        // SAFETY: Valid C string, live Metal context, and live `MetalLibrary`.
        let raw = unsafe { (self.library_pipeline_fn)(self.ctx, library.raw, c_entry.as_ptr()) };
        if raw.is_null() {
            bail!(
                "Metal pipeline resolution failed for {entry_name:?}: {}",
                self.last_error()
            );
        }
        let stats = self.query_pipeline_stats(raw);
        Ok(MetalPipeline {
            raw,
            stats,
            destroy_fn: self.destroy_pipe_fn,
        })
    }

    /// Emits and compiles a [`KernelProgram`] into a live Metal compute pipeline.
    pub fn compile_program(&self, program: &KernelProgram) -> anyhow::Result<MetalPipeline> {
        let emitted = program.emit(TargetArch::Metal)?;
        self.compile_msl(&emitted.source, &emitted.entry_symbol)
    }

    /// Compiles raw MSL `source` and resolves compute kernel `entry_name`.
    pub fn compile_msl(&self, source: &str, entry_name: &str) -> anyhow::Result<MetalPipeline> {
        let c_src = CString::new(source)?;
        let c_entry = CString::new(entry_name)?;
        // SAFETY: Valid C strings and live Metal context.
        let raw = unsafe { (self.compile_msl_fn)(self.ctx, c_src.as_ptr(), c_entry.as_ptr()) };
        if raw.is_null() {
            bail!(
                "Metal MSL compile failed for {entry_name:?}: {}",
                self.last_error()
            );
        }
        let stats = self.query_pipeline_stats(raw);
        Ok(MetalPipeline {
            raw,
            stats,
            destroy_fn: self.destroy_pipe_fn,
        })
    }

    /// Allocates a persistent unified-memory `MTLResourceStorageModeShared` buffer.
    pub fn alloc_buffer(&self, byte_len: usize) -> anyhow::Result<MetalBuffer> {
        // SAFETY: Live Metal context.
        let raw = unsafe { (self.alloc_buffer_fn)(self.ctx, byte_len as u64) };
        if raw.is_null() {
            bail!(
                "Metal buffer allocation ({byte_len} bytes) failed: {}",
                self.last_error()
            );
        }
        // SAFETY: `raw` is a live `LaminarMetalBuffer*`.
        let contents = unsafe { (self.buffer_contents_fn)(raw).cast::<u8>() };
        Ok(MetalBuffer {
            raw,
            contents,
            len: byte_len,
            destroy_fn: self.destroy_buffer_fn,
        })
    }

    /// Dispatches `pipeline` for `iters` back-to-back iterations inside ONE `MTLCommandBuffer`,
    /// cycling across `buffer_sets[iter % buffer_sets.len()]` (all sets must have equal length).
    ///
    /// Eliminates per-command-buffer submit/wait overhead while streaming across independent
    /// weight buffer sets (e.g. `>= 200 MiB` SLC-cold microbenchmarking on Apple Silicon).
    pub fn dispatch_device_buffer_sets(
        &self,
        pipeline: &MetalPipeline,
        buffer_sets: &[&[&MetalBuffer]],
        params_bytes: &[u8],
        grid: [u32; 3],
        threadgroup: [u32; 3],
        iters: u32,
    ) -> anyhow::Result<f64> {
        ensure!(
            !buffer_sets.is_empty(),
            "buffer_sets must contain at least one set"
        );
        let bufs_per_set = buffer_sets[0].len();
        ensure!(
            bufs_per_set > 0 && bufs_per_set <= 32,
            "buffer set length must be in 1..=32 (got {bufs_per_set})"
        );
        let mut flat_bufs = Vec::with_capacity(buffer_sets.len() * bufs_per_set);
        for set in buffer_sets {
            ensure!(
                set.len() == bufs_per_set,
                "all buffer sets must have equal length ({} != {bufs_per_set})",
                set.len()
            );
            for b in *set {
                flat_bufs.push(b.raw);
            }
        }
        let params_ptr = if params_bytes.is_empty() {
            std::ptr::null()
        } else {
            params_bytes.as_ptr().cast::<c_void>()
        };
        let mut gpu_secs = 0.0f64;
        // SAFETY: All `MetalBuffer` handles and `pipeline` are live for the duration of the call.
        let rc = unsafe {
            (self.dispatch_device_sets_fn)(
                self.ctx,
                pipeline.raw,
                u32::try_from(buffer_sets.len())?,
                u32::try_from(bufs_per_set)?,
                flat_bufs.as_ptr(),
                params_ptr,
                params_bytes.len() as u64,
                grid[0],
                grid[1],
                grid[2],
                threadgroup[0],
                threadgroup[1],
                threadgroup[2],
                iters.max(1),
                &raw mut gpu_secs,
            )
        };
        if rc != 0 {
            bail!(
                "Metal multi-set device-buffer dispatch failed (rc={rc}): {}",
                self.last_error()
            );
        }
        Ok(gpu_secs)
    }

    /// Dispatches `pipeline` with host buffers mapped into `MTLResourceStorageModeShared` and
    /// optional inline constant `params_bytes` bound at the next buffer slot.
    ///
    /// # Safety
    /// Each entry in `buffers` must point to at least `len` valid host bytes (mutable when `write_back` is true).
    pub unsafe fn dispatch_raw(
        &self,
        pipeline: &MetalPipeline,
        buffers: &mut [(*mut c_void, u64, bool)],
        params_bytes: &[u8],
        grid: [u32; 3],
        threadgroup: [u32; 3],
    ) -> anyhow::Result<()> {
        let mut ptrs: Vec<*mut c_void> = buffers.iter().map(|b| b.0).collect();
        let lens: Vec<u64> = buffers.iter().map(|b| b.1).collect();
        let wb: Vec<u8> = buffers.iter().map(|b| u8::from(b.2)).collect();
        let params_ptr = if params_bytes.is_empty() {
            std::ptr::null()
        } else {
            params_bytes.as_ptr().cast::<c_void>()
        };
        // SAFETY: Caller guarantees buffer pointer validity matching Metal shader bindings.
        let rc = unsafe {
            (self.dispatch_fn)(
                self.ctx,
                pipeline.raw,
                u32::try_from(buffers.len())?,
                ptrs.as_mut_ptr(),
                lens.as_ptr(),
                wb.as_ptr(),
                params_ptr,
                params_bytes.len() as u64,
                grid[0],
                grid[1],
                grid[2],
                threadgroup[0],
                threadgroup[1],
                threadgroup[2],
            )
        };
        if rc != 0 {
            bail!("Metal dispatch failed (rc={rc}): {}", self.last_error());
        }
        Ok(())
    }
}

impl Drop for MetalRuntime {
    fn drop(&mut self) {
        if !self.ctx.is_null() {
            // SAFETY: Destroys owned Objective-C++ Metal context once.
            unsafe { (self.destroy_ctx)(self.ctx) };
        }
    }
}
