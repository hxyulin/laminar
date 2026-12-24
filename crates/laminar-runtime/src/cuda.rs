//! Live NVIDIA CUDA Driver API runtime (`libcuda.so.1` via `dlopen`) with persistent
//! `.cubin` caching (`KernelCache`), static device arena allocation, and CUDA Graph capture/replay.

use std::{
    collections::HashMap,
    ffi::{CString, c_char, c_int, c_uint, c_void},
    fs,
    path::{Path, PathBuf},
    process::Command,
};

use anyhow::{Context as _, bail, ensure};
use laminar_core::dsl::{KernelProgram, TargetArch};

use crate::{cache::KernelCache, dynlib::DynLib};

/// Raw CUDA device virtual pointer (`CUdeviceptr`).
pub type CuDevicePtr = u64;
/// Opaque CUDA module handle (`CUmodule`).
pub type CuModule = *mut c_void;
/// Opaque CUDA kernel function handle (`CUfunction`).
pub type CuFunction = *mut c_void;
/// Opaque CUDA stream handle (`CUstream`).
pub type CuStream = *mut c_void;
/// Opaque CUDA graph handle (`CUgraph`).
pub type CuGraph = *mut c_void;
/// Opaque instantiated CUDA graph handle (`CUgraphExec`).
pub type CuGraphExec = *mut c_void;
/// Opaque CUDA event handle (`CUevent`).
pub type CuEvent = *mut c_void;

/// Resource usage reported by `nvcc -Xptxas=-v` when compiling a CUDA kernel.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct PtxasStats {
    /// 32-bit registers allocated per thread (`Used N registers`).
    pub registers: u32,
    /// Static shared memory bytes per CTA (`N bytes smem`).
    pub smem_bytes: usize,
    /// Local stack frame bytes per thread (`N bytes stack frame`).
    pub stack_frame_bytes: u32,
    /// Local spill store bytes (`N bytes spill stores`).
    pub spill_stores_bytes: u32,
    /// Local spill load bytes (`N bytes spill loads`).
    pub spill_loads_bytes: u32,
}

impl PtxasStats {
    /// Returns `true` if `ptxas` reported any stack frame or register spill bytes.
    #[must_use]
    pub const fn has_spills(self) -> bool {
        self.stack_frame_bytes > 0 || self.spill_stores_bytes > 0 || self.spill_loads_bytes > 0
    }
}

/// Parses `ptxas info` register, shared-memory, stack-frame, and spill metrics from `nvcc` stderr.
#[must_use]
pub fn parse_ptxas_stats(stderr: &str) -> PtxasStats {
    let mut stats = PtxasStats::default();
    let parse_before = |line: &str, needle: &str| -> Option<u64> {
        let idx = line.find(needle)?;
        let prefix = line[..idx].trim_end();
        prefix.split_whitespace().last()?.parse::<u64>().ok()
    };
    for line in stderr.lines() {
        if let Some(v) = parse_before(line, "registers") {
            stats.registers = stats.registers.max(v as u32);
        }
        if let Some(v) = parse_before(line, "bytes smem") {
            stats.smem_bytes = stats.smem_bytes.max(v as usize);
        }
        if let Some(v) = parse_before(line, "bytes stack frame") {
            stats.stack_frame_bytes = stats.stack_frame_bytes.max(v as u32);
        }
        if let Some(v) = parse_before(line, "bytes spill stores") {
            stats.spill_stores_bytes = stats.spill_stores_bytes.max(v as u32);
        }
        if let Some(v) = parse_before(line, "bytes spill loads") {
            stats.spill_loads_bytes = stats.spill_loads_bytes.max(v as u32);
        }
    }
    stats
}

/// CUDA Driver API `CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION` (CUDA 12/13 ABI).
const CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION: u32 = 6;

#[repr(C)]
#[derive(Clone, Copy)]
struct CuLaunchAttribute {
    id: u32,
    pad: u32,
    value: [u8; 64],
}

#[repr(C)]
struct CuLaunchConfig {
    grid_dim_x: u32,
    grid_dim_y: u32,
    grid_dim_z: u32,
    block_dim_x: u32,
    block_dim_y: u32,
    block_dim_z: u32,
    shared_mem_bytes: u32,
    h_stream: CuStream,
    attrs: *mut CuLaunchAttribute,
    num_attrs: u32,
}

type CuLaunchKernelExFn = unsafe extern "C" fn(
    *const CuLaunchConfig,
    CuFunction,
    *mut *mut c_void,
    *mut *mut c_void,
) -> c_int;

struct CudaDriverApi {
    _lib: DynLib,
    cu_init: unsafe extern "C" fn(c_uint) -> c_int,
    cu_device_get_count: unsafe extern "C" fn(*mut c_int) -> c_int,
    cu_device_get: unsafe extern "C" fn(*mut c_int, c_int) -> c_int,
    cu_device_primary_ctx_retain: unsafe extern "C" fn(*mut *mut c_void, c_int) -> c_int,
    cu_ctx_set_current: unsafe extern "C" fn(*mut c_void) -> c_int,
    cu_mem_alloc: unsafe extern "C" fn(*mut CuDevicePtr, usize) -> c_int,
    cu_mem_free: unsafe extern "C" fn(CuDevicePtr) -> c_int,
    cu_memset_d8: unsafe extern "C" fn(CuDevicePtr, u8, usize) -> c_int,
    cu_memcpy_htod: unsafe extern "C" fn(CuDevicePtr, *const c_void, usize) -> c_int,
    cu_memcpy_dtoh: unsafe extern "C" fn(*mut c_void, CuDevicePtr, usize) -> c_int,
    cu_module_load_data: unsafe extern "C" fn(*mut CuModule, *const c_void) -> c_int,
    cu_module_load_data_ex: unsafe extern "C" fn(
        *mut CuModule,
        *const c_void,
        c_uint,
        *mut c_int,
        *mut *mut c_void,
    ) -> c_int,
    cu_module_unload: unsafe extern "C" fn(CuModule) -> c_int,
    cu_module_get_function: unsafe extern "C" fn(*mut CuFunction, CuModule, *const c_char) -> c_int,
    cu_func_set_attribute: unsafe extern "C" fn(CuFunction, c_int, c_int) -> c_int,
    cu_launch_kernel: unsafe extern "C" fn(
        CuFunction,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        CuStream,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> c_int,
    cu_launch_kernel_ex: Option<CuLaunchKernelExFn>,
    cu_stream_create: unsafe extern "C" fn(*mut CuStream, c_uint) -> c_int,
    cu_stream_destroy: unsafe extern "C" fn(CuStream) -> c_int,
    cu_stream_synchronize: unsafe extern "C" fn(CuStream) -> c_int,
    cu_event_create: unsafe extern "C" fn(*mut CuEvent, c_uint) -> c_int,
    cu_event_destroy: unsafe extern "C" fn(CuEvent) -> c_int,
    cu_event_record: unsafe extern "C" fn(CuEvent, CuStream) -> c_int,
    cu_event_synchronize: unsafe extern "C" fn(CuEvent) -> c_int,
    cu_event_elapsed_time: unsafe extern "C" fn(*mut f32, CuEvent, CuEvent) -> c_int,
    cu_stream_begin_capture: unsafe extern "C" fn(CuStream, c_int) -> c_int,
    cu_stream_end_capture: unsafe extern "C" fn(CuStream, *mut CuGraph) -> c_int,
    cu_graph_instantiate: unsafe extern "C" fn(*mut CuGraphExec, CuGraph, u64) -> c_int,
    cu_graph_launch: unsafe extern "C" fn(CuGraphExec, CuStream) -> c_int,
    cu_graph_exec_destroy: unsafe extern "C" fn(CuGraphExec) -> c_int,
    cu_graph_destroy: unsafe extern "C" fn(CuGraph) -> c_int,
}

macro_rules! load_sym {
    ($lib:expr, $name:literal) => {{
        // SAFETY: Symbol signature matches the official NVIDIA CUDA Driver / NVRTC C header,
        // and `_lib` is retained in the owning API struct for the lifetime of these pointers.
        unsafe { $lib.get_symbol($name)? }
    }};
}

impl CudaDriverApi {
    fn load() -> anyhow::Result<Self> {
        let lib = DynLib::open("libcuda.so.1")
            .or_else(|_| DynLib::open("libcuda.so"))
            .context("NVIDIA CUDA driver (libcuda.so.1) not available on this host")?;
        Ok(Self {
            cu_init: load_sym!(lib, "cuInit"),
            cu_device_get_count: load_sym!(lib, "cuDeviceGetCount"),
            cu_device_get: load_sym!(lib, "cuDeviceGet"),
            cu_device_primary_ctx_retain: load_sym!(lib, "cuDevicePrimaryCtxRetain"),
            cu_ctx_set_current: load_sym!(lib, "cuCtxSetCurrent"),
            cu_mem_alloc: load_sym!(lib, "cuMemAlloc_v2"),
            cu_mem_free: load_sym!(lib, "cuMemFree_v2"),
            cu_memset_d8: load_sym!(lib, "cuMemsetD8_v2"),
            cu_memcpy_htod: load_sym!(lib, "cuMemcpyHtoD_v2"),
            cu_memcpy_dtoh: load_sym!(lib, "cuMemcpyDtoH_v2"),
            cu_module_load_data: load_sym!(lib, "cuModuleLoadData"),
            cu_module_load_data_ex: load_sym!(lib, "cuModuleLoadDataEx"),
            cu_module_unload: load_sym!(lib, "cuModuleUnload"),
            cu_module_get_function: load_sym!(lib, "cuModuleGetFunction"),
            cu_func_set_attribute: load_sym!(lib, "cuFuncSetAttribute"),
            cu_launch_kernel: load_sym!(lib, "cuLaunchKernel"),
            // SAFETY: `cuLaunchKernelEx` is optional on pre-12 drivers; signature matches CUDA 12/13 ABI.
            cu_launch_kernel_ex: unsafe { lib.get_symbol("cuLaunchKernelEx").ok() },
            cu_stream_create: load_sym!(lib, "cuStreamCreate"),
            cu_stream_destroy: load_sym!(lib, "cuStreamDestroy_v2"),
            cu_stream_synchronize: load_sym!(lib, "cuStreamSynchronize"),
            cu_event_create: load_sym!(lib, "cuEventCreate"),
            cu_event_destroy: load_sym!(lib, "cuEventDestroy_v2"),
            cu_event_record: load_sym!(lib, "cuEventRecord"),
            cu_event_synchronize: load_sym!(lib, "cuEventSynchronize"),
            cu_event_elapsed_time: load_sym!(lib, "cuEventElapsedTime"),
            cu_stream_begin_capture: load_sym!(lib, "cuStreamBeginCapture_v2"),
            cu_stream_end_capture: load_sym!(lib, "cuStreamEndCapture"),
            cu_graph_instantiate: load_sym!(lib, "cuGraphInstantiateWithFlags"),
            cu_graph_launch: load_sym!(lib, "cuGraphLaunch"),
            cu_graph_exec_destroy: load_sym!(lib, "cuGraphExecDestroy"),
            cu_graph_destroy: load_sym!(lib, "cuGraphDestroy"),
            _lib: lib,
        })
    }
}

fn check_cu(rc: c_int, op: &str) -> anyhow::Result<()> {
    ensure!(rc == 0, "CUDA driver call {op} failed with CUresult={rc}");
    Ok(())
}

/// Compiler backend that produced a cached PTX artifact.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PtxCompilerKind {
    /// In-process NVIDIA Runtime Compilation (`libnvrtc.so`).
    Nvrtc,
    /// Out-of-process `nvcc --ptx` fallback.
    Nvcc,
    /// Loaded directly from the persistent content-addressed disk cache.
    CacheHit,
}

/// Complete JIT compilation outputs for one CUDA kernel candidate (PTX + CUBIN + PTXAS stats).
#[derive(Clone, Debug)]
pub struct CompiledCudaArtifacts {
    /// Path to cached `.ptx` text artifact.
    pub ptx_path: PathBuf,
    /// Compiled PTX assembly text.
    pub ptx_source: String,
    /// Compiler backend that produced `ptx_source`.
    pub ptx_compiler: PtxCompilerKind,
    /// Path to cached `.cubin` ELF binary.
    pub cubin_path: PathBuf,
    /// Exact `ptxas` register / shared-memory / stack / spill stats.
    pub ptxas: PtxasStats,
}

struct NvrtcApi {
    _lib: DynLib,
    create_program: unsafe extern "C" fn(
        *mut *mut c_void,
        *const c_char,
        *const c_char,
        c_int,
        *const *const c_char,
        *const *const c_char,
    ) -> c_int,
    destroy_program: unsafe extern "C" fn(*mut *mut c_void) -> c_int,
    compile_program: unsafe extern "C" fn(*mut c_void, c_int, *const *const c_char) -> c_int,
    get_ptx_size: unsafe extern "C" fn(*mut c_void, *mut usize) -> c_int,
    get_ptx: unsafe extern "C" fn(*mut c_void, *mut c_char) -> c_int,
    get_log_size: unsafe extern "C" fn(*mut c_void, *mut usize) -> c_int,
    get_log: unsafe extern "C" fn(*mut c_void, *mut c_char) -> c_int,
}

impl NvrtcApi {
    fn load() -> anyhow::Result<Self> {
        let mut candidates: Vec<String> = Vec::new();
        if let Ok(explicit) = std::env::var("LAMINAR_NVRTC") {
            candidates.push(explicit);
        }
        let mut push_nvrtc_from_root = |root: &Path| {
            for libdir in [
                "lib64",
                "lib",
                "targets/sbsa-linux/lib",
                "targets/x86_64-linux/lib",
            ] {
                for soname in ["libnvrtc.so", "libnvrtc.so.13", "libnvrtc.so.12"] {
                    let p = root.join(libdir).join(soname);
                    if p.is_file() {
                        let s = p.to_string_lossy().into_owned();
                        if !candidates.contains(&s) {
                            candidates.push(s);
                        }
                    }
                }
            }
        };
        if let Some(nvcc) = find_nvcc()
            && let Some(root) = nvcc.parent().and_then(Path::parent)
        {
            push_nvrtc_from_root(root);
        }
        for env_key in ["CUDA_HOME", "CUDA_PATH", "CONDA_PREFIX"] {
            if let Ok(root) = std::env::var(env_key) {
                push_nvrtc_from_root(Path::new(&root));
            }
        }
        push_nvrtc_from_root(Path::new("/usr/local/cuda"));
        for soname in ["libnvrtc.so", "libnvrtc.so.13", "libnvrtc.so.12"] {
            candidates.push(soname.to_owned());
        }
        let mut last_err = None;
        for cand in candidates {
            match DynLib::open(&cand) {
                Ok(lib) => {
                    return Ok(Self {
                        create_program: load_sym!(lib, "nvrtcCreateProgram"),
                        destroy_program: load_sym!(lib, "nvrtcDestroyProgram"),
                        compile_program: load_sym!(lib, "nvrtcCompileProgram"),
                        get_ptx_size: load_sym!(lib, "nvrtcGetPTXSize"),
                        get_ptx: load_sym!(lib, "nvrtcGetPTX"),
                        get_log_size: load_sym!(lib, "nvrtcGetProgramLogSize"),
                        get_log: load_sym!(lib, "nvrtcGetProgramLog"),
                        _lib: lib,
                    });
                }
                Err(e) => last_err = Some(e),
            }
        }
        Err(last_err.unwrap_or_else(|| anyhow::anyhow!("libnvrtc.so not available")))
    }
}

/// Returns a cached process-wide identifier of the host CUDA compiler toolchain (`nvcc --version`
/// or `ptxas --version`) used to key persistent audit caches.
#[must_use]
pub fn cuda_compiler_version_tag() -> &'static str {
    static TAG: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    TAG.get_or_init(|| {
        for (tool, label) in [(find_nvcc(), "nvcc"), (find_ptxas(), "ptxas")] {
            if let Some(bin) = tool
                && let Ok(out) = Command::new(&bin).arg("--version").output()
                && out.status.success()
            {
                let text = String::from_utf8_lossy(&out.stdout);
                let line = text
                    .lines()
                    .find(|l| l.contains("release") || l.contains("Build") || l.contains('V'))
                    .or_else(|| text.lines().last())
                    .unwrap_or("")
                    .trim();
                if !line.is_empty() {
                    return format!("{label}:{line}");
                }
            }
        }
        "cuda-unknown".to_owned()
    })
}

fn next_cuda_tmp_seq() -> u64 {
    static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

/// Locates `nvcc` (`$LAMINAR_NVCC`, `PATH`, `/usr/local/cuda/bin/nvcc`, or cached toolkits).
#[must_use]
pub fn find_nvcc() -> Option<PathBuf> {
    find_cuda_tool("LAMINAR_NVCC", "nvcc")
}

/// Locates `ptxas` (`$LAMINAR_PTXAS`, sibling of `nvcc`, `PATH`, or `/usr/local/cuda/bin/ptxas`).
#[must_use]
pub fn find_ptxas() -> Option<PathBuf> {
    find_cuda_tool("LAMINAR_PTXAS", "ptxas")
}

/// Locates `cuobjdump` (`$LAMINAR_CUOBJDUMP`, sibling of `nvcc`, `PATH`, or `/usr/local/cuda/bin/cuobjdump`).
#[must_use]
pub fn find_cuobjdump() -> Option<PathBuf> {
    find_cuda_tool("LAMINAR_CUOBJDUMP", "cuobjdump")
}

fn find_cuda_tool(env_key: &str, tool_name: &str) -> Option<PathBuf> {
    if let Ok(p) = std::env::var(env_key) {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return Some(pb);
        }
    }
    if let Ok(path_var) = std::env::var("PATH") {
        for dir in std::env::split_paths(&path_var) {
            let cand = dir.join(tool_name);
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    if tool_name != "nvcc"
        && let Some(nvcc) = find_nvcc()
        && let Some(bin_dir) = nvcc.parent()
    {
        let sibling = bin_dir.join(tool_name);
        if sibling.is_file() {
            return Some(sibling);
        }
    }
    for fixed_dir in ["/usr/local/cuda/bin", "/usr/bin"] {
        let pb = Path::new(fixed_dir).join(tool_name);
        if pb.is_file() {
            return Some(pb);
        }
    }
    None
}

/// Discovers CUDA header include directories for NVRTC / `nvcc` compilation.
#[must_use]
pub fn find_cuda_include_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    let mut push_if_dir = |p: PathBuf| {
        if p.is_dir() && !dirs.contains(&p) {
            dirs.push(p);
        }
    };
    let mut push_root_includes = |root: &Path| {
        for sub in [
            "include",
            "include/cccl",
            "targets/sbsa-linux/include",
            "targets/sbsa-linux/include/cccl",
            "targets/x86_64-linux/include",
            "targets/x86_64-linux/include/cccl",
        ] {
            push_if_dir(root.join(sub));
        }
    };
    if let Some(nvcc) = find_nvcc()
        && let Some(root) = nvcc.parent().and_then(Path::parent)
    {
        push_root_includes(root);
    }
    for env_key in ["CUDA_HOME", "CUDA_PATH", "CONDA_PREFIX"] {
        if let Ok(root) = std::env::var(env_key) {
            push_root_includes(Path::new(&root));
        }
    }
    push_root_includes(Path::new("/usr/local/cuda"));
    dirs
}

/// Maps a `sm_XX[a]` arch flag to NVRTC's virtual `compute_XX[a]` flag.
fn nvrtc_compute_arch(arch: TargetArch) -> Option<String> {
    let sm = arch.cuda_arch_flag()?;
    Some(sm.replacen("sm_", "compute_", 1))
}

/// Compiles CUDA C++ `source` directly to PTX in-process via `libnvrtc.so`.
pub fn compile_ptx_nvrtc(
    source: &str,
    arch: TargetArch,
    extra_includes: &[PathBuf],
) -> anyhow::Result<String> {
    compile_ptx_nvrtc_with_flags(source, arch, extra_includes, &[])
}

/// Compiles CUDA C++ `source` directly to PTX in-process via `libnvrtc.so`, forwarding
/// additional compiler flags (such as `-D...` macro definitions).
pub fn compile_ptx_nvrtc_with_flags(
    source: &str,
    arch: TargetArch,
    extra_includes: &[PathBuf],
    extra_flags: &[String],
) -> anyhow::Result<String> {
    let Some(compute_arch) = nvrtc_compute_arch(arch) else {
        bail!("compile_ptx_nvrtc requires a CUDA arch, got {arch:?}");
    };
    let api = NvrtcApi::load()?;
    let c_src = CString::new(source).context("CUDA source contains interior NUL byte")?;
    let c_name = CString::new("laminar_kernel.cu").expect("static string");

    let has_std = extra_flags
        .iter()
        .any(|f| f.starts_with("--std=") || f.starts_with("-std="));
    let mut opts = vec![format!("--gpu-architecture={compute_arch}")];
    if !has_std {
        opts.push("--std=c++20".to_owned());
    }
    for inc in find_cuda_include_dirs() {
        opts.push(format!("-I{}", inc.display()));
    }
    for inc in extra_includes {
        opts.push(format!("-I{}", inc.display()));
    }
    for flag in extra_flags {
        opts.push(flag.clone());
    }
    let c_opts: Vec<CString> = opts
        .iter()
        .map(|s| CString::new(s.as_str()).context("NVRTC option contains interior NUL"))
        .collect::<anyhow::Result<_>>()?;
    let opt_ptrs: Vec<*const c_char> = c_opts.iter().map(|s| s.as_ptr()).collect();

    let mut prog: *mut c_void = std::ptr::null_mut();
    // SAFETY: All pointers are NUL-terminated and live for the duration of the NVRTC calls.
    unsafe {
        let rc = (api.create_program)(
            &raw mut prog,
            c_src.as_ptr(),
            c_name.as_ptr(),
            0,
            std::ptr::null(),
            std::ptr::null(),
        );
        ensure!(rc == 0, "nvrtcCreateProgram failed with status {rc}");
        let num_opts = c_int::try_from(opt_ptrs.len()).unwrap_or(c_int::MAX);
        let compile_rc = (api.compile_program)(prog, num_opts, opt_ptrs.as_ptr());
        if compile_rc != 0 {
            let mut log_len: usize = 0;
            let _ = (api.get_log_size)(prog, &raw mut log_len);
            let mut log_buf = vec![0u8; log_len.max(1)];
            if log_len > 0 {
                let _ = (api.get_log)(prog, log_buf.as_mut_ptr().cast::<c_char>());
            }
            let _ = (api.destroy_program)(&raw mut prog);
            let log_str = String::from_utf8_lossy(&log_buf)
                .trim_end_matches('\0')
                .to_owned();
            bail!("NVRTC compilation failed (code {compile_rc}): {log_str}");
        }
        let mut ptx_len: usize = 0;
        let sz_rc = (api.get_ptx_size)(prog, &raw mut ptx_len);
        if sz_rc != 0 {
            let _ = (api.destroy_program)(&raw mut prog);
            bail!("nvrtcGetPTXSize failed with status {sz_rc}");
        }
        let mut ptx_buf = vec![0u8; ptx_len.max(1)];
        let get_rc = (api.get_ptx)(prog, ptx_buf.as_mut_ptr().cast::<c_char>());
        let _ = (api.destroy_program)(&raw mut prog);
        ensure!(get_rc == 0, "nvrtcGetPTX failed with status {get_rc}");
        let ptx = String::from_utf8_lossy(&ptx_buf)
            .trim_end_matches('\0')
            .to_owned();
        Ok(ptx)
    }
}

/// Compiles CUDA C++ `source` into cached PTX, preferring in-process NVRTC with automatic
/// fallback to `nvcc --ptx -O3`.
pub fn compile_ptx_cached(
    cache: &KernelCache,
    source: &str,
    arch: TargetArch,
    extra_includes: &[PathBuf],
) -> anyhow::Result<(PathBuf, String, PtxCompilerKind)> {
    compile_ptx_cached_with_flags(cache, source, arch, extra_includes, &[])
}

fn cache_key_with_flags(source: &str, extra_flags: &[String]) -> String {
    if extra_flags.is_empty() {
        return source.to_owned();
    }
    let mut key = String::with_capacity(source.len() + 64);
    for flag in extra_flags {
        key.push_str(flag);
        key.push('\0');
    }
    key.push('\n');
    key.push_str(source);
    key
}

/// Compiles CUDA C++ `source` into cached PTX with optional extra compiler flags (`-D...`),
/// preferring in-process NVRTC with automatic fallback to `nvcc --ptx -O3 -std=c++20`.
pub fn compile_ptx_cached_with_flags(
    cache: &KernelCache,
    source: &str,
    arch: TargetArch,
    extra_includes: &[PathBuf],
    extra_flags: &[String],
) -> anyhow::Result<(PathBuf, String, PtxCompilerKind)> {
    let Some(arch_flag) = arch.cuda_arch_flag() else {
        bail!("compile_ptx_cached requires a CUDA arch, got {arch:?}");
    };
    let key_material = cache_key_with_flags(source, extra_flags);
    let ptx_path = cache.artifact_path(&format!("{arch_flag}_ptx"), &key_material, "ptx");
    if ptx_path.is_file()
        && let Ok(cached) = fs::read_to_string(&ptx_path)
    {
        return Ok((ptx_path, cached, PtxCompilerKind::CacheHit));
    }

    // 1. Try fast in-process NVRTC first.
    if let Ok(ptx) = compile_ptx_nvrtc_with_flags(source, arch, extra_includes, extra_flags) {
        cache.put_bytes(&ptx_path, ptx.as_bytes())?;
        return Ok((ptx_path, ptx, PtxCompilerKind::Nvrtc));
    }

    // 2. Fall back to `nvcc --ptx` (supports full C++20 / host headers / custom includes).
    let nvcc = find_nvcc().context(
        "neither libnvrtc.so nor nvcc found; set LAMINAR_NVCC or LAMINAR_NVRTC, or add nvcc to PATH",
    )?;
    let pid = std::process::id();
    let seq = next_cuda_tmp_seq();
    let cu_tmp = ptx_path.with_extension(format!("tmp.{pid}.{seq}.cu"));
    let out_tmp = ptx_path.with_extension(format!("tmp.{pid}.{seq}.ptx"));
    fs::write(&cu_tmp, source)?;
    let mut cmd = Command::new(&nvcc);
    let has_std = extra_flags
        .iter()
        .any(|f| f.starts_with("--std=") || f.starts_with("-std="));
    cmd.args(["--ptx", "-O3", &format!("-arch={arch_flag}")]);
    if !has_std {
        cmd.arg("-std=c++20");
    }
    for inc in extra_includes {
        cmd.arg("-I").arg(inc);
    }
    for flag in extra_flags {
        cmd.arg(flag);
    }
    let output = cmd
        .arg("-o")
        .arg(&out_tmp)
        .arg(&cu_tmp)
        .output()
        .with_context(|| format!("failed to invoke nvcc --ptx at {}", nvcc.display()))?;
    let _ = fs::remove_file(&cu_tmp);
    if !output.status.success() {
        let _ = fs::remove_file(&out_tmp);
        let stderr = String::from_utf8_lossy(&output.stderr);
        bail!("nvcc --ptx failed ({}): {stderr}", output.status);
    }
    let ptx = fs::read_to_string(&out_tmp)?;
    fs::rename(&out_tmp, &ptx_path)?;
    Ok((ptx_path, ptx, PtxCompilerKind::Nvcc))
}

/// Runs `nvcc -E` on `source_path` to expand `#include`s and preprocessor macros for accurate
/// signature extraction and header-aware audit caching.
pub fn preprocess_cuda_source(
    source_path: &Path,
    arch: TargetArch,
    extra_includes: &[PathBuf],
    extra_flags: &[String],
) -> anyhow::Result<String> {
    let Some(arch_flag) = arch.cuda_arch_flag() else {
        bail!("preprocess_cuda_source requires a CUDA arch, got {arch:?}");
    };
    let nvcc = find_nvcc().context("nvcc not found; set LAMINAR_NVCC or add nvcc to PATH")?;
    let mut cmd = Command::new(&nvcc);
    let has_std = extra_flags
        .iter()
        .any(|f| f.starts_with("--std=") || f.starts_with("-std="));
    cmd.args(["-E", &format!("-arch={arch_flag}")]);
    if !has_std {
        cmd.arg("-std=c++20");
    }
    for inc in extra_includes {
        cmd.arg("-I").arg(inc);
    }
    for flag in extra_flags {
        cmd.arg(flag);
    }
    let output = cmd
        .arg(source_path)
        .output()
        .with_context(|| format!("failed to invoke nvcc -E at {}", nvcc.display()))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        bail!(
            "nvcc -E failed on {} ({}): {stderr}",
            source_path.display(),
            output.status
        );
    }
    Ok(String::from_utf8_lossy(&output.stdout).into_owned())
}

/// Assembles PTX text into a cached `.cubin` via `ptxas -v`, returning exact `PtxasStats`.
pub fn compile_ptx_to_cubin_with_stats(
    cache: &KernelCache,
    ptx_source: &str,
    arch: TargetArch,
    max_registers: Option<u32>,
) -> anyhow::Result<(PathBuf, PtxasStats)> {
    let Some(arch_flag) = arch.cuda_arch_flag() else {
        bail!("compile_ptx_to_cubin_with_stats requires a CUDA arch, got {arch:?}");
    };
    let key_tag = match max_registers {
        Some(r) => format!("{arch_flag}_ptxas_r{r}"),
        None => format!("{arch_flag}_ptxas"),
    };
    let cubin_path = cache.artifact_path(&key_tag, ptx_source, "cubin");
    let stats_path = cubin_path.with_extension("ptxas.json");
    if cubin_path.is_file()
        && stats_path.is_file()
        && let Ok(raw) = fs::read_to_string(&stats_path)
        && let Ok(stats) = serde_json::from_str::<PtxasStats>(&raw)
    {
        return Ok((cubin_path, stats));
    }
    let ptxas =
        find_ptxas().context("ptxas not found; set LAMINAR_PTXAS or add CUDA bin to PATH")?;
    let pid = std::process::id();
    let seq = next_cuda_tmp_seq();
    let ptx_tmp = cubin_path.with_extension(format!("tmp.{pid}.{seq}.ptx"));
    let out_tmp = cubin_path.with_extension(format!("tmp.{pid}.{seq}.cubin"));
    fs::write(&ptx_tmp, ptx_source)?;
    let mut cmd = Command::new(&ptxas);
    cmd.args(["-v", "-O3", &format!("-arch={arch_flag}")]);
    if let Some(r) = max_registers {
        cmd.arg(format!("--maxrregcount={r}"));
    }
    let output = cmd
        .arg("-o")
        .arg(&out_tmp)
        .arg(&ptx_tmp)
        .output()
        .with_context(|| format!("failed to invoke ptxas at {}", ptxas.display()))?;
    let _ = fs::remove_file(&ptx_tmp);
    let stderr = String::from_utf8_lossy(&output.stderr);
    if !output.status.success() {
        let _ = fs::remove_file(&out_tmp);
        bail!("ptxas failed ({}): {stderr}", output.status);
    }
    let stats = parse_ptxas_stats(&stderr);
    fs::rename(&out_tmp, &cubin_path)?;
    if let Ok(json) = serde_json::to_string(&stats) {
        let _ = fs::write(&stats_path, json);
    }
    Ok((cubin_path, stats))
}

/// Runs the full two-stage JIT pipeline (`CUDA C++ -> PTX -> CUBIN + PtxasStats`), using
/// in-process NVRTC + `ptxas` whenever possible and falling back cleanly to `nvcc --cubin`.
pub fn compile_cuda_jit_pipeline(
    cache: &KernelCache,
    source: &str,
    arch: TargetArch,
    max_registers: Option<u32>,
    extra_includes: &[PathBuf],
) -> anyhow::Result<CompiledCudaArtifacts> {
    compile_cuda_jit_pipeline_with_flags(cache, source, arch, max_registers, extra_includes, &[])
}

/// Runs the full two-stage JIT pipeline (`CUDA C++ -> PTX -> CUBIN + PtxasStats`) with optional
/// extra compiler flags (e.g. `-DSIPHON_CLUSTER16=1`), using in-process NVRTC + `ptxas` whenever
/// possible and falling back cleanly to `nvcc --cubin -std=c++20`.
pub fn compile_cuda_jit_pipeline_with_flags(
    cache: &KernelCache,
    source: &str,
    arch: TargetArch,
    max_registers: Option<u32>,
    extra_includes: &[PathBuf],
    extra_flags: &[String],
) -> anyhow::Result<CompiledCudaArtifacts> {
    let (ptx_path, ptx_source, ptx_compiler) =
        compile_ptx_cached_with_flags(cache, source, arch, extra_includes, extra_flags)?;
    let (cubin_path, ptxas) =
        match compile_ptx_to_cubin_with_stats(cache, &ptx_source, arch, max_registers) {
            Ok(pair) => pair,
            Err(_) => compile_cubin_with_stats_and_flags(
                cache,
                source,
                arch,
                max_registers,
                extra_includes,
                extra_flags,
            )?,
        };
    Ok(CompiledCudaArtifacts {
        ptx_path,
        ptx_source,
        ptx_compiler,
        cubin_path,
        ptxas,
    })
}

/// Compiles CUDA C++ `source` into a `.cubin` for `arch`, returning both the `.cubin` path and
/// parsed `ptxas` register / SMEM / spill statistics.
pub fn compile_cubin_with_stats(
    cache: &KernelCache,
    source: &str,
    arch: TargetArch,
    max_registers: Option<u32>,
) -> anyhow::Result<(PathBuf, PtxasStats)> {
    compile_cubin_with_stats_and_flags(cache, source, arch, max_registers, &[], &[])
}

/// Compiles CUDA C++ `source` into a `.cubin` for `arch` with extra include paths and flags,
/// returning both the `.cubin` path and parsed `ptxas` register / SMEM / spill statistics.
pub fn compile_cubin_with_stats_and_flags(
    cache: &KernelCache,
    source: &str,
    arch: TargetArch,
    max_registers: Option<u32>,
    extra_includes: &[PathBuf],
    extra_flags: &[String],
) -> anyhow::Result<(PathBuf, PtxasStats)> {
    let Some(arch_flag) = arch.cuda_arch_flag() else {
        bail!("compile_cubin_with_stats requires a CUDA arch, got {arch:?}");
    };
    let key_tag = match max_registers {
        Some(r) => format!("{arch_flag}_r{r}"),
        None => arch_flag.to_owned(),
    };
    let key_material = cache_key_with_flags(source, extra_flags);
    let cubin_path = cache.artifact_path(&key_tag, &key_material, "cubin");
    let stats_path = cubin_path.with_extension("ptxas.json");
    if cubin_path.is_file()
        && stats_path.is_file()
        && let Ok(raw) = fs::read_to_string(&stats_path)
        && let Ok(stats) = serde_json::from_str::<PtxasStats>(&raw)
    {
        return Ok((cubin_path, stats));
    }
    let nvcc = find_nvcc().context("nvcc not found; set LAMINAR_NVCC or add nvcc to PATH")?;
    let pid = std::process::id();
    let seq = next_cuda_tmp_seq();
    let cu_tmp = cubin_path.with_extension(format!("tmp.{pid}.{seq}.cu"));
    let out_tmp = cubin_path.with_extension(format!("tmp.{pid}.{seq}.cubin"));
    fs::write(&cu_tmp, source)?;
    let mut cmd = Command::new(&nvcc);
    let has_std = extra_flags
        .iter()
        .any(|f| f.starts_with("--std=") || f.starts_with("-std="));
    cmd.args([
        "--cubin",
        "-O3",
        &format!("-arch={arch_flag}"),
        "-Xptxas=-v",
    ]);
    if !has_std {
        cmd.arg("-std=c++20");
    }
    for inc in extra_includes {
        cmd.arg("-I").arg(inc);
    }
    for flag in extra_flags {
        cmd.arg(flag);
    }
    if let Some(r) = max_registers {
        cmd.arg(format!("--maxrregcount={r}"));
    }
    let output = cmd
        .arg("-o")
        .arg(&out_tmp)
        .arg(&cu_tmp)
        .output()
        .with_context(|| format!("failed to invoke nvcc at {}", nvcc.display()))?;
    let _ = fs::remove_file(&cu_tmp);
    let stderr = String::from_utf8_lossy(&output.stderr);
    if !output.status.success() {
        let _ = fs::remove_file(&out_tmp);
        bail!("nvcc failed ({}): {stderr}", output.status);
    }
    let stats = parse_ptxas_stats(&stderr);
    fs::rename(&out_tmp, &cubin_path)?;
    if let Ok(json) = serde_json::to_string(&stats) {
        let _ = fs::write(&stats_path, json);
    }
    Ok((cubin_path, stats))
}

/// Compiles CUDA C++ `source` into a `.cubin` for `arch` (`sm_89` or `sm_120a`), using `cache`.
pub fn compile_cubin_cached(
    cache: &KernelCache,
    source: &str,
    arch: TargetArch,
) -> anyhow::Result<PathBuf> {
    compile_cubin_with_stats(cache, source, arch, None).map(|(p, _)| p)
}

/// Loaded CUDA module with cached kernel function handles.
pub struct LoadedCudaModule {
    module: CuModule,
    functions: HashMap<String, CuFunction>,
}

/// Captured & instantiated CUDA Graph ready for low-overhead replay.
pub struct CapturedCudaGraph {
    graph: CuGraph,
    exec: CuGraphExec,
}

/// Live NVIDIA CUDA execution runtime backed by `libcuda.so.1` + [`KernelCache`].
pub struct CudaRuntime {
    api: CudaDriverApi,
    cache: KernelCache,
    device: c_int,
    stream: CuStream,
    modules: HashMap<String, LoadedCudaModule>,
}

// SAFETY: CUDA primary contexts and streams are thread-safe when synchronized through `&mut self`.
unsafe impl Send for CudaRuntime {}

impl CudaRuntime {
    /// Returns `true` if `libcuda.so.1` loads and reports at least one CUDA GPU.
    #[must_use]
    pub fn is_available() -> bool {
        let Ok(api) = CudaDriverApi::load() else {
            return false;
        };
        // SAFETY: `cuInit(0)` and `cuDeviceGetCount` are safe CUDA driver probes.
        unsafe {
            if (api.cu_init)(0) != 0 {
                return false;
            }
            let mut count = 0;
            (api.cu_device_get_count)(&raw mut count) == 0 && count > 0
        }
    }

    /// Initializes a CUDA runtime bound to GPU ordinal `device_id`.
    pub fn new(device_id: i32, cache: KernelCache) -> anyhow::Result<Self> {
        let api = CudaDriverApi::load()?;
        // SAFETY: Standard CUDA driver initialization sequence.
        unsafe {
            check_cu((api.cu_init)(0), "cuInit")?;
            let mut dev: c_int = 0;
            check_cu((api.cu_device_get)(&raw mut dev, device_id), "cuDeviceGet")?;
            let mut ctx: *mut c_void = std::ptr::null_mut();
            check_cu(
                (api.cu_device_primary_ctx_retain)(&raw mut ctx, dev),
                "cuDevicePrimaryCtxRetain",
            )?;
            check_cu((api.cu_ctx_set_current)(ctx), "cuCtxSetCurrent")?;
            let mut stream: CuStream = std::ptr::null_mut();
            check_cu((api.cu_stream_create)(&raw mut stream, 0), "cuStreamCreate")?;
            Ok(Self {
                api,
                cache,
                device: dev,
                stream,
                modules: HashMap::new(),
            })
        }
    }

    /// Returns the active CUDA device ordinal.
    #[must_use]
    pub const fn device_id(&self) -> i32 {
        self.device
    }

    /// Returns the runtime's primary CUDA stream handle.
    #[must_use]
    pub const fn stream(&self) -> CuStream {
        self.stream
    }

    /// Allocates `bytes` of device VRAM.
    pub fn alloc(&self, bytes: usize) -> anyhow::Result<CuDevicePtr> {
        let mut ptr: CuDevicePtr = 0;
        // SAFETY: `ptr` is a valid out-parameter.
        unsafe {
            check_cu(
                (self.api.cu_mem_alloc)(&raw mut ptr, bytes.max(1)),
                "cuMemAlloc",
            )?;
        }
        Ok(ptr)
    }

    /// Frees a device allocation created by [`Self::alloc`].
    ///
    /// # Safety
    /// `ptr` must be a valid live allocation not currently in use on the GPU.
    pub unsafe fn free(&self, ptr: CuDevicePtr) -> anyhow::Result<()> {
        if ptr == 0 {
            return Ok(());
        }
        // SAFETY: Caller guarantees `ptr` is valid and idle.
        unsafe { check_cu((self.api.cu_mem_free)(ptr), "cuMemFree") }
    }

    /// Copies host `bytes` to device pointer `dst`.
    pub fn copy_htod(&self, dst: CuDevicePtr, bytes: &[u8]) -> anyhow::Result<()> {
        // SAFETY: `bytes` is readable for `bytes.len()` bytes.
        unsafe {
            check_cu(
                (self.api.cu_memcpy_htod)(dst, bytes.as_ptr().cast::<c_void>(), bytes.len()),
                "cuMemcpyHtoD",
            )
        }
    }

    /// Copies `dst.len()` bytes from device pointer `src` into host slice `dst`.
    pub fn copy_dtoh(&self, dst: &mut [u8], src: CuDevicePtr) -> anyhow::Result<()> {
        // SAFETY: `dst` is writable for `dst.len()` bytes.
        unsafe {
            check_cu(
                (self.api.cu_memcpy_dtoh)(dst.as_mut_ptr().cast::<c_void>(), src, dst.len()),
                "cuMemcpyDtoH",
            )
        }
    }

    /// Zero-initializes `bytes` at device pointer `dst`.
    pub fn memset_zero(&self, dst: CuDevicePtr, bytes: usize) -> anyhow::Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        // SAFETY: `dst` is a live allocation of at least `bytes` bytes.
        unsafe { check_cu((self.api.cu_memset_d8)(dst, 0, bytes), "cuMemsetD8") }
    }

    /// Configures `CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES` whenever dynamic shared memory
    /// may push total (static + dynamic) shared memory past the 48 KiB default opt-in threshold.
    ///
    /// # Safety
    /// `func` must be a valid live `CUfunction` belonging to the active CUDA context.
    pub unsafe fn set_max_dynamic_smem(
        &self,
        func: CuFunction,
        smem_bytes: u32,
    ) -> anyhow::Result<()> {
        if smem_bytes == 0 {
            return Ok(());
        }
        // CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8
        // SAFETY: Caller guarantees `func` is a live `CUfunction`.
        unsafe {
            check_cu(
                (self.api.cu_func_set_attribute)(func, 8, smem_bytes.cast_signed()),
                "cuFuncSetAttribute(MAX_DYNAMIC_SHARED_SIZE_BYTES)",
            )
        }
    }

    /// Enables non-portable CTA cluster sizes (`> 8`, e.g. Blackwell `cluster16`) on `func`.
    ///
    /// # Safety
    /// `func` must be a valid live `CUfunction` belonging to the active CUDA context.
    pub unsafe fn set_non_portable_cluster_allowed(&self, func: CuFunction) -> anyhow::Result<()> {
        // CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED = 14
        // SAFETY: Caller guarantees `func` is a live `CUfunction`.
        unsafe {
            check_cu(
                (self.api.cu_func_set_attribute)(func, 14, 1),
                "cuFuncSetAttribute(NON_PORTABLE_CLUSTER_SIZE_ALLOWED)",
            )
        }
    }

    /// Benchmarks `func` with CUDA events (`warmup` unmeasured launches + `iters` timed launches)
    /// and returns mean latency per launch in microseconds.
    ///
    /// # Safety
    /// `kernel_params` must match the exact ABI expected by `func`.
    #[expect(
        clippy::too_many_arguments,
        reason = "Mirrors cuLaunchKernel launch geometry plus explicit warmup and iteration counts."
    )]
    pub unsafe fn time_kernel_us(
        &self,
        func: CuFunction,
        grid: [u32; 3],
        block: [u32; 3],
        smem_bytes: u32,
        kernel_params: &mut [*mut c_void],
        warmup: usize,
        iters: usize,
    ) -> anyhow::Result<f64> {
        let iters = iters.max(1);
        // SAFETY: Caller guarantees `func` is valid.
        unsafe {
            self.set_max_dynamic_smem(func, smem_bytes)?;
        }
        for _ in 0..warmup {
            // SAFETY: Forwarded from caller's ABI guarantee.
            unsafe {
                self.launch_raw(func, grid, block, smem_bytes, self.stream, kernel_params)?;
            }
        }
        self.sync()?;

        let mut ev_start: CuEvent = std::ptr::null_mut();
        let mut ev_end: CuEvent = std::ptr::null_mut();
        // SAFETY: Creating and timing CUDA events on `self.stream`.
        unsafe {
            check_cu(
                (self.api.cu_event_create)(&raw mut ev_start, 0),
                "cuEventCreate(start)",
            )?;
            if let Err(e) = check_cu(
                (self.api.cu_event_create)(&raw mut ev_end, 0),
                "cuEventCreate(end)",
            ) {
                let _ = (self.api.cu_event_destroy)(ev_start);
                return Err(e);
            }
            let run_res = (|| -> anyhow::Result<f64> {
                check_cu(
                    (self.api.cu_event_record)(ev_start, self.stream),
                    "cuEventRecord(start)",
                )?;
                for _ in 0..iters {
                    self.launch_raw(func, grid, block, smem_bytes, self.stream, kernel_params)?;
                }
                check_cu(
                    (self.api.cu_event_record)(ev_end, self.stream),
                    "cuEventRecord(end)",
                )?;
                check_cu(
                    (self.api.cu_event_synchronize)(ev_end),
                    "cuEventSynchronize(end)",
                )?;
                let mut elapsed_ms: f32 = 0.0;
                check_cu(
                    (self.api.cu_event_elapsed_time)(&raw mut elapsed_ms, ev_start, ev_end),
                    "cuEventElapsedTime",
                )?;
                Ok((f64::from(elapsed_ms) * 1000.0) / (iters as f64))
            })();
            let _ = (self.api.cu_event_destroy)(ev_start);
            let _ = (self.api.cu_event_destroy)(ev_end);
            run_res
        }
    }

    /// Benchmarks `func` across multiple independent rounds and returns the **median** per-launch
    /// latency in microseconds (robust against OS/driver spikes). When `l2_flush_ptr` and
    /// `l2_flush_bytes > 0` are provided, flushes L2 before each timed round (and before each
    /// launch when `per_iter_flush` is true) so memory-bound kernels measure HBM/GDDR bandwidth.
    ///
    /// # Safety
    /// `func`, `kernel_params`, and `l2_flush_ptr` (if non-zero) must be valid live GPU handles.
    #[expect(
        clippy::too_many_arguments,
        reason = "Mirrors time_kernel_us with explicit multi-round median and optional L2 flush buffer."
    )]
    pub unsafe fn time_kernel_median_us(
        &self,
        func: CuFunction,
        grid: [u32; 3],
        block: [u32; 3],
        smem_bytes: u32,
        kernel_params: &mut [*mut c_void],
        warmup: usize,
        iters: usize,
        rounds: usize,
        l2_flush_ptr: CuDevicePtr,
        l2_flush_bytes: usize,
    ) -> anyhow::Result<f64> {
        let rounds = rounds.clamp(1, 9);
        let per_round = (iters / rounds).max(1);
        // SAFETY: Caller guarantees `func` is valid.
        unsafe {
            self.set_max_dynamic_smem(func, smem_bytes)?;
        }
        for _ in 0..warmup {
            // SAFETY: Forwarded from caller's ABI guarantee.
            unsafe {
                self.launch_raw(func, grid, block, smem_bytes, self.stream, kernel_params)?;
            }
        }
        self.sync()?;

        let mut samples = Vec::with_capacity(rounds);
        for _ in 0..rounds {
            if l2_flush_ptr != 0 && l2_flush_bytes > 0 {
                self.memset_zero(l2_flush_ptr, l2_flush_bytes)?;
            }
            // SAFETY: Forwarded from caller's ABI guarantee.
            let sample = unsafe {
                self.time_kernel_us(func, grid, block, smem_bytes, kernel_params, 0, per_round)?
            };
            samples.push(sample);
        }
        samples.sort_by(f64::total_cmp);
        Ok(samples[samples.len() / 2])
    }

    /// Synchronizes the runtime's CUDA stream.
    pub fn sync(&self) -> anyhow::Result<()> {
        // SAFETY: `self.stream` is a live CUDA stream.
        unsafe {
            check_cu(
                (self.api.cu_stream_synchronize)(self.stream),
                "cuStreamSynchronize",
            )
        }
    }

    /// Emits, compiles (with disk caching), and loads a [`KernelProgram`] into the CUDA context.
    pub fn load_program(
        &mut self,
        program: &KernelProgram,
        arch: TargetArch,
    ) -> anyhow::Result<(String, CuFunction)> {
        let emitted = program.emit(arch)?;
        let cubin_path = compile_cubin_cached(&self.cache, &emitted.source, arch)?;
        let func = self.load_cubin_symbol(&cubin_path, &emitted.entry_symbol)?;
        Ok((emitted.entry_symbol, func))
    }

    /// JIT-loads PTX assembly directly via `cuModuleLoadDataEx` (driver PTX -> SASS JIT),
    /// returning both the resolved `CUfunction` and parsed `PtxasStats` from the driver info log.
    pub fn load_ptx_symbol(
        &mut self,
        cache_key: &str,
        ptx_source: &str,
        symbol: &str,
        max_registers: Option<u32>,
    ) -> anyhow::Result<(CuFunction, PtxasStats)> {
        let key = format!("ptx:{cache_key}:{max_registers:?}");
        let mut jit_stats = PtxasStats::default();
        if !self.modules.contains_key(&key) {
            let c_ptx = CString::new(ptx_source).context("PTX source contains interior NUL")?;
            let mut info_buf = vec![0u8; 64 * 1024];
            let mut err_buf = vec![0u8; 16 * 1024];
            let mut info_size = info_buf.len();
            let mut err_size = err_buf.len();

            // CUDA driver CUjit_option enum constants:
            // 0 = CU_JIT_MAX_REGISTERS
            // 3 = CU_JIT_INFO_LOG_BUFFER
            // 4 = CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES
            // 5 = CU_JIT_ERROR_LOG_BUFFER
            // 6 = CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES
            // 12 = CU_JIT_LOG_VERBOSE
            let mut opts: Vec<c_int> = vec![3, 4, 5, 6, 12];
            let mut vals: Vec<*mut c_void> = vec![
                info_buf.as_mut_ptr().cast::<c_void>(),
                info_size as *mut c_void,
                err_buf.as_mut_ptr().cast::<c_void>(),
                err_size as *mut c_void,
                std::ptr::without_provenance_mut(1),
            ];
            if let Some(r) = max_registers {
                opts.push(0);
                vals.push((r as usize) as *mut c_void);
            }
            let mut module: CuModule = std::ptr::null_mut();
            // SAFETY: PTX buffer and JIT log buffers are valid for the duration of the driver call.
            let rc = unsafe {
                (self.api.cu_module_load_data_ex)(
                    &raw mut module,
                    c_ptx.as_ptr().cast::<c_void>(),
                    opts.len() as c_uint,
                    opts.as_mut_ptr(),
                    vals.as_mut_ptr(),
                )
            };
            info_size = (vals[1] as usize).min(info_buf.len());
            err_size = (vals[3] as usize).min(err_buf.len());
            if rc != 0 {
                let err_str = String::from_utf8_lossy(&err_buf[..err_size]);
                bail!("cuModuleLoadDataEx(PTX) failed (CUresult={rc}): {err_str}");
            }
            let info_str = String::from_utf8_lossy(&info_buf[..info_size]);
            jit_stats = parse_ptxas_stats(&info_str);
            self.modules.insert(
                key.clone(),
                LoadedCudaModule {
                    module,
                    functions: HashMap::new(),
                },
            );
        }
        let loaded = self.modules.get_mut(&key).expect("module just inserted");
        if let Some(&func) = loaded.functions.get(symbol) {
            return Ok((func, jit_stats));
        }
        let cname = CString::new(symbol)?;
        let mut func: CuFunction = std::ptr::null_mut();
        // SAFETY: `loaded.module` is a live `CUmodule` and `cname` is NUL-terminated.
        unsafe {
            check_cu(
                (self.api.cu_module_get_function)(&raw mut func, loaded.module, cname.as_ptr()),
                "cuModuleGetFunction",
            )?;
        }
        loaded.functions.insert(symbol.to_owned(), func);
        Ok((func, jit_stats))
    }

    /// Loads a `.cubin` file from disk (cached in-memory) and resolves `symbol`.
    pub fn load_cubin_symbol(
        &mut self,
        cubin_path: &Path,
        symbol: &str,
    ) -> anyhow::Result<CuFunction> {
        let key = cubin_path.to_string_lossy().into_owned();
        if !self.modules.contains_key(&key) {
            let bytes = fs::read(cubin_path)
                .with_context(|| format!("failed to read cubin {}", cubin_path.display()))?;
            let mut module: CuModule = std::ptr::null_mut();
            // SAFETY: `bytes` holds a valid ELF cubin image.
            unsafe {
                check_cu(
                    (self.api.cu_module_load_data)(&raw mut module, bytes.as_ptr().cast()),
                    "cuModuleLoadData",
                )?;
            }
            self.modules.insert(
                key.clone(),
                LoadedCudaModule {
                    module,
                    functions: HashMap::new(),
                },
            );
        }
        let loaded = self.modules.get_mut(&key).expect("module just inserted");
        if let Some(&func) = loaded.functions.get(symbol) {
            return Ok(func);
        }
        let cname = CString::new(symbol)?;
        let mut func: CuFunction = std::ptr::null_mut();
        // SAFETY: `loaded.module` is a live `CUmodule` and `cname` is NUL-terminated.
        unsafe {
            check_cu(
                (self.api.cu_module_get_function)(&raw mut func, loaded.module, cname.as_ptr()),
                "cuModuleGetFunction",
            )?;
        }
        loaded.functions.insert(symbol.to_owned(), func);
        Ok(func)
    }

    /// Launches a loaded `CUfunction` on `stream` (or the runtime's primary stream if null).
    ///
    /// # Safety
    /// `kernel_params` must match the exact ABI expected by `func`.
    pub unsafe fn launch_raw(
        &self,
        func: CuFunction,
        grid: [u32; 3],
        block: [u32; 3],
        smem_bytes: u32,
        stream: CuStream,
        kernel_params: &mut [*mut c_void],
    ) -> anyhow::Result<()> {
        let s = if stream.is_null() {
            self.stream
        } else {
            stream
        };
        // SAFETY: Caller guarantees valid kernel params matching `func`.
        unsafe {
            check_cu(
                (self.api.cu_launch_kernel)(
                    func,
                    grid[0],
                    grid[1],
                    grid[2],
                    block[0],
                    block[1],
                    block[2],
                    smem_bytes,
                    s,
                    kernel_params.as_mut_ptr(),
                    std::ptr::null_mut(),
                ),
                "cuLaunchKernel",
            )
        }
    }

    /// Launches a loaded `CUfunction` with `CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION`
    /// enabled (`cuLaunchKernelEx`) so Hopper/Blackwell (`sm_90a+`) hardware overlaps PDL
    /// producer/consumer execution on `stream`. Falls back to [`Self::launch_raw`] when
    /// `cuLaunchKernelEx` is unavailable on older drivers.
    ///
    /// # Safety
    /// `kernel_params` must match the exact ABI expected by `func`.
    pub unsafe fn launch_raw_pdl(
        &self,
        func: CuFunction,
        grid: [u32; 3],
        block: [u32; 3],
        smem_bytes: u32,
        stream: CuStream,
        kernel_params: &mut [*mut c_void],
    ) -> anyhow::Result<()> {
        let Some(launch_ex) = self.api.cu_launch_kernel_ex else {
            // SAFETY: Forwarded from caller's ABI guarantee.
            return unsafe {
                self.launch_raw(func, grid, block, smem_bytes, stream, kernel_params)
            };
        };
        let s = if stream.is_null() {
            self.stream
        } else {
            stream
        };
        let mut attr = CuLaunchAttribute {
            id: CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION,
            pad: 0,
            value: [0u8; 64],
        };
        // `programmaticStreamSerializationAllowed = 1` (i32 LE at offset 0 of union).
        attr.value[0] = 1;
        let cfg = CuLaunchConfig {
            grid_dim_x: grid[0],
            grid_dim_y: grid[1],
            grid_dim_z: grid[2],
            block_dim_x: block[0],
            block_dim_y: block[1],
            block_dim_z: block[2],
            shared_mem_bytes: smem_bytes,
            h_stream: s,
            attrs: &raw mut attr,
            num_attrs: 1,
        };
        // SAFETY: `cfg` and `attr` stay live for the duration of `cuLaunchKernelEx` and caller
        // guarantees `kernel_params` matches `func`.
        unsafe {
            check_cu(
                launch_ex(
                    &raw const cfg,
                    func,
                    kernel_params.as_mut_ptr(),
                    std::ptr::null_mut(),
                ),
                "cuLaunchKernelEx(PDL)",
            )
        }
    }

    /// Captures all launches recorded by `record_fn` into an instantiated CUDA Graph for
    /// near-zero-overhead replay.
    pub fn capture_graph<F>(&self, record_fn: F) -> anyhow::Result<CapturedCudaGraph>
    where
        F: FnOnce(&Self) -> anyhow::Result<()>,
    {
        // CU_STREAM_CAPTURE_MODE_THREAD_LOCAL = 1
        // SAFETY: `self.stream` is a live non-blocking stream.
        unsafe {
            check_cu(
                (self.api.cu_stream_begin_capture)(self.stream, 1),
                "cuStreamBeginCapture",
            )?;
        }
        let record_res = record_fn(self);
        let mut graph: CuGraph = std::ptr::null_mut();
        // SAFETY: Always end stream capture even if `record_fn` erred.
        let end_rc = unsafe { (self.api.cu_stream_end_capture)(self.stream, &raw mut graph) };
        record_res?;
        check_cu(end_rc, "cuStreamEndCapture")?;
        let mut exec: CuGraphExec = std::ptr::null_mut();
        // SAFETY: `graph` was produced by `cuStreamEndCapture`.
        unsafe {
            check_cu(
                (self.api.cu_graph_instantiate)(&raw mut exec, graph, 0),
                "cuGraphInstantiateWithFlags",
            )?;
        }
        Ok(CapturedCudaGraph { graph, exec })
    }

    /// Replays a [`CapturedCudaGraph`] on the runtime stream.
    pub fn replay_graph(&self, captured: &CapturedCudaGraph) -> anyhow::Result<()> {
        // SAFETY: `captured.exec` is a valid instantiated CUDA Graph.
        unsafe {
            check_cu(
                (self.api.cu_graph_launch)(captured.exec, self.stream),
                "cuGraphLaunch",
            )
        }
    }

    /// Destroys a [`CapturedCudaGraph`].
    #[expect(
        clippy::needless_pass_by_value,
        reason = "Consumes CapturedCudaGraph by value to prevent double-free or use-after-destroy"
    )]
    pub fn destroy_graph(&self, captured: CapturedCudaGraph) {
        // SAFETY: Destroying owned graph handles once.
        unsafe {
            let _ = (self.api.cu_graph_exec_destroy)(captured.exec);
            let _ = (self.api.cu_graph_destroy)(captured.graph);
        }
    }
}

impl Drop for CudaRuntime {
    fn drop(&mut self) {
        for (_, m) in self.modules.drain() {
            // SAFETY: Unloading owned `CUmodule` handles.
            unsafe {
                let _ = (self.api.cu_module_unload)(m.module);
            }
        }
        if !self.stream.is_null() {
            // SAFETY: Destroying owned CUDA stream.
            unsafe {
                let _ = (self.api.cu_stream_destroy)(self.stream);
            }
        }
    }
}
