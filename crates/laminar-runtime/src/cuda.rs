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

struct CudaDriverApi {
    _lib: DynLib,
    cu_init: unsafe extern "C" fn(c_uint) -> c_int,
    cu_device_get_count: unsafe extern "C" fn(*mut c_int) -> c_int,
    cu_device_get: unsafe extern "C" fn(*mut c_int, c_int) -> c_int,
    cu_device_primary_ctx_retain: unsafe extern "C" fn(*mut *mut c_void, c_int) -> c_int,
    cu_ctx_set_current: unsafe extern "C" fn(*mut c_void) -> c_int,
    cu_mem_alloc: unsafe extern "C" fn(*mut CuDevicePtr, usize) -> c_int,
    cu_mem_free: unsafe extern "C" fn(CuDevicePtr) -> c_int,
    cu_memcpy_htod: unsafe extern "C" fn(CuDevicePtr, *const c_void, usize) -> c_int,
    cu_memcpy_dtoh: unsafe extern "C" fn(*mut c_void, CuDevicePtr, usize) -> c_int,
    cu_module_load_data: unsafe extern "C" fn(*mut CuModule, *const c_void) -> c_int,
    cu_module_unload: unsafe extern "C" fn(CuModule) -> c_int,
    cu_module_get_function: unsafe extern "C" fn(*mut CuFunction, CuModule, *const c_char) -> c_int,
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
    cu_stream_create: unsafe extern "C" fn(*mut CuStream, c_uint) -> c_int,
    cu_stream_destroy: unsafe extern "C" fn(CuStream) -> c_int,
    cu_stream_synchronize: unsafe extern "C" fn(CuStream) -> c_int,
    cu_stream_begin_capture: unsafe extern "C" fn(CuStream, c_int) -> c_int,
    cu_stream_end_capture: unsafe extern "C" fn(CuStream, *mut CuGraph) -> c_int,
    cu_graph_instantiate: unsafe extern "C" fn(*mut CuGraphExec, CuGraph, u64) -> c_int,
    cu_graph_launch: unsafe extern "C" fn(CuGraphExec, CuStream) -> c_int,
    cu_graph_exec_destroy: unsafe extern "C" fn(CuGraphExec) -> c_int,
    cu_graph_destroy: unsafe extern "C" fn(CuGraph) -> c_int,
}

macro_rules! load_sym {
    ($lib:expr, $name:literal) => {{
        let ptr = $lib.symbol($name)?;
        #[expect(
            clippy::missing_transmute_annotations,
            reason = "Target function pointer types are explicit on CudaDriverApi fields"
        )]
        // SAFETY: Symbol signature matches the official NVIDIA CUDA Driver API C header.
        unsafe {
            std::mem::transmute(ptr)
        }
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
            cu_memcpy_htod: load_sym!(lib, "cuMemcpyHtoD_v2"),
            cu_memcpy_dtoh: load_sym!(lib, "cuMemcpyDtoH_v2"),
            cu_module_load_data: load_sym!(lib, "cuModuleLoadData"),
            cu_module_unload: load_sym!(lib, "cuModuleUnload"),
            cu_module_get_function: load_sym!(lib, "cuModuleGetFunction"),
            cu_launch_kernel: load_sym!(lib, "cuLaunchKernel"),
            cu_stream_create: load_sym!(lib, "cuStreamCreate"),
            cu_stream_destroy: load_sym!(lib, "cuStreamDestroy_v2"),
            cu_stream_synchronize: load_sym!(lib, "cuStreamSynchronize"),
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

/// Locates `nvcc` (`$LAMINAR_NVCC`, `PATH`, `/usr/local/cuda/bin/nvcc`, or cached toolkits).
#[must_use]
pub fn find_nvcc() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("LAMINAR_NVCC") {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return Some(pb);
        }
    }
    if let Ok(path_var) = std::env::var("PATH") {
        for dir in std::env::split_paths(&path_var) {
            let cand = dir.join("nvcc");
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    for fixed in ["/usr/local/cuda/bin/nvcc", "/usr/bin/nvcc"] {
        let pb = PathBuf::from(fixed);
        if pb.is_file() {
            return Some(pb);
        }
    }
    None
}

/// Compiles CUDA C++ `source` into a `.cubin` for `arch` (`sm_89` or `sm_120a`), using `cache`.
pub fn compile_cubin_cached(
    cache: &KernelCache,
    source: &str,
    arch: TargetArch,
) -> anyhow::Result<PathBuf> {
    let arch_flag = match arch {
        TargetArch::CudaSm89 => "sm_89",
        TargetArch::CudaSm120a => "sm_120a",
        other => bail!("compile_cubin_cached requires a CUDA arch, got {other:?}"),
    };
    let cubin_path = cache.artifact_path(arch_flag, source, "cubin");
    if cubin_path.is_file() {
        return Ok(cubin_path);
    }
    let nvcc = find_nvcc().context("nvcc not found; set LAMINAR_NVCC or add nvcc to PATH")?;
    let pid = std::process::id();
    let cu_tmp = cubin_path.with_extension(format!("tmp.{pid}.cu"));
    let out_tmp = cubin_path.with_extension(format!("tmp.{pid}.cubin"));
    fs::write(&cu_tmp, source)?;
    let output = Command::new(&nvcc)
        .args(["--cubin", "-O3", &format!("-arch={arch_flag}"), "-o"])
        .arg(&out_tmp)
        .arg(&cu_tmp)
        .output()
        .with_context(|| format!("failed to invoke nvcc at {}", nvcc.display()))?;
    let _ = fs::remove_file(&cu_tmp);
    if !output.status.success() {
        let _ = fs::remove_file(&out_tmp);
        bail!(
            "nvcc failed ({}): {}",
            output.status,
            String::from_utf8_lossy(&output.stderr)
        );
    }
    fs::rename(&out_tmp, &cubin_path)?;
    Ok(cubin_path)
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
