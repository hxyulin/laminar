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
use laminar_core::dsl::{KernelProgram, TargetArch};

use crate::{cache::KernelCache, dynlib::DynLib};

#[cfg(target_os = "macos")]
const METAL_SHIM_SOURCE: &str = r#"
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

struct LaminarMetalPipeline {
    id<MTLComputePipelineState> pso;
};

extern "C" {

int laminar_metal_is_available() {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        return dev != nil ? 1 : 0;
    }
}

void* laminar_metal_create_ctx() {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (dev == nil) return nullptr;
        id<MTLCommandQueue> q = [dev newCommandQueue];
        if (q == nil) return nullptr;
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

const char* laminar_metal_last_error(void* raw) {
    auto* ctx = reinterpret_cast<LaminarMetalCtx*>(raw);
    return ctx ? ctx->last_error.c_str() : "null metal ctx";
}

void* laminar_metal_compile_msl(void* raw, const char* source, const char* entry_name) {
    @autoreleasepool {
        auto* ctx = reinterpret_cast<LaminarMetalCtx*>(raw);
        if (!ctx) return nullptr;
        NSError* err = nil;
        NSString* src = [NSString stringWithUTF8String:source];
        MTLCompileOptions* opts = [MTLCompileOptions new];
#ifdef MTLLanguageVersion4_0
        if (@available(macOS 26.0, *)) {
            opts.languageVersion = MTLLanguageVersion4_0;
        }
#endif
        id<MTLLibrary> lib = [ctx->device newLibraryWithSource:src options:opts error:&err];
        if (lib == nil) {
            ctx->last_error = err ? [[err localizedDescription] UTF8String] : "newLibraryWithSource failed";
            return nullptr;
        }
        NSString* fn_name = [NSString stringWithUTF8String:entry_name];
        id<MTLFunction> fn = [lib newFunctionWithName:fn_name];
        if (fn == nil) {
            ctx->last_error = std::string("MTLFunction not found: ") + entry_name;
            return nullptr;
        }
        id<MTLComputePipelineState> pso = [ctx->device newComputePipelineStateWithFunction:fn error:&err];
        if (pso == nil) {
            ctx->last_error = err ? [[err localizedDescription] UTF8String] : "newComputePipelineState failed";
            return nullptr;
        }
        auto* pipe = new LaminarMetalPipeline();
        pipe->pso = pso;
        return pipe;
    }
}

void laminar_metal_destroy_pipeline(void* raw) {
    delete reinterpret_cast<LaminarMetalPipeline*>(raw);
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
"#;

/// Live Apple Silicon Metal execution runtime.
pub struct MetalRuntime {
    _lib: DynLib,
    ctx: *mut c_void,
    destroy_ctx: unsafe extern "C" fn(*mut c_void),
    device_name_fn: unsafe extern "C" fn(*mut c_void) -> *const c_char,
    last_error_fn: unsafe extern "C" fn(*mut c_void) -> *const c_char,
    compile_msl_fn: unsafe extern "C" fn(*mut c_void, *const c_char, *const c_char) -> *mut c_void,
    destroy_pipe_fn: unsafe extern "C" fn(*mut c_void),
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

/// Compiled Metal compute pipeline owned by a [`MetalRuntime`].
pub struct MetalPipeline {
    raw: *mut c_void,
    destroy_fn: unsafe extern "C" fn(*mut c_void),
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
        let ptr = $lib.symbol($name)?;
        // SAFETY: Matches the exact `extern "C"` signature in `METAL_SHIM_SOURCE`.
        unsafe { std::mem::transmute::<*mut c_void, $ty>(ptr) }
    }};
}

impl MetalRuntime {
    /// Returns `true` if running on macOS with a system Metal GPU.
    #[must_use]
    pub fn is_available(cache: &KernelCache) -> bool {
        #[cfg(not(target_os = "macos"))]
        {
            let _ = cache;
            false
        }
        #[cfg(target_os = "macos")]
        {
            let Ok(path) = ensure_metal_shim(cache) else {
                return false;
            };
            let Ok(lib) = DynLib::open_path(&path) else {
                return false;
            };
            let Ok(sym) = lib.symbol("laminar_metal_is_available") else {
                return false;
            };
            // SAFETY: Matches `int laminar_metal_is_available()`.
            let func: unsafe extern "C" fn() -> c_int = unsafe { std::mem::transmute(sym) };
            // SAFETY: Safe Metal availability query.
            unsafe { func() != 0 }
        }
    }

    /// Creates a live Metal runtime on the system default Apple Silicon GPU.
    pub fn new(cache: &KernelCache) -> anyhow::Result<Self> {
        let dylib = ensure_metal_shim(cache)?;
        let lib = DynLib::open_path(&dylib)?;
        let create_ctx = load_metal_sym!(
            lib,
            "laminar_metal_create_ctx",
            unsafe extern "C" fn() -> *mut c_void
        );
        let destroy_ctx = load_metal_sym!(
            lib,
            "laminar_metal_destroy_ctx",
            unsafe extern "C" fn(*mut c_void)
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
        // SAFETY: Creates the Objective-C++ Metal context.
        let ctx = unsafe { create_ctx() };
        ensure!(!ctx.is_null(), "MTLCreateSystemDefaultDevice returned null");
        Ok(Self {
            _lib: lib,
            ctx,
            destroy_ctx,
            device_name_fn,
            last_error_fn,
            compile_msl_fn,
            destroy_pipe_fn,
            dispatch_fn,
        })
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
        Ok(MetalPipeline {
            raw,
            destroy_fn: self.destroy_pipe_fn,
        })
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
