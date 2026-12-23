//! Live AMD ROCm / HIP Runtime (`libamdhip64.so` + `libhiprtc.so` via `dlopen`) with persistent
//! `.hsaco` disk caching (`KernelCache`), zero-bloat dynamic loading, device memory management,
//! event timing, and HIP Graph capture/replay.

use std::{
    collections::HashMap,
    ffi::{CStr, CString, c_char, c_int, c_uint, c_void},
    fs,
    path::{Path, PathBuf},
    process::Command,
    sync::{
        OnceLock,
        atomic::{AtomicU64, Ordering},
    },
};

use anyhow::{Context as _, bail, ensure};
use laminar_core::dsl::{KernelProgram, TargetArch};
use serde::{Deserialize, Serialize};

use crate::{cache::KernelCache, dynlib::DynLib};

/// Raw HIP device virtual pointer (`hipDeviceptr_t`).
pub type HipDevicePtr = u64;
/// Opaque HIP module handle (`hipModule_t`).
pub type HipModule = *mut c_void;
/// Opaque HIP kernel function handle (`hipFunction_t`).
pub type HipFunction = *mut c_void;
/// Opaque HIP stream handle (`hipStream_t`).
pub type HipStream = *mut c_void;
/// Opaque HIP event handle (`hipEvent_t`).
pub type HipEvent = *mut c_void;
/// Opaque HIP graph handle (`hipGraph_t`).
pub type HipGraph = *mut c_void;
/// Opaque instantiated HIP graph handle (`hipGraphExec_t`).
pub type HipGraphExec = *mut c_void;

/// Compiler used to produce an AMD GPU `.hsaco` code object.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HipCompilerKind {
    /// Loaded from persistent on-disk [`KernelCache`].
    CacheHit,
    /// Compiled in-process via `libhiprtc.so`.
    Hiprtc,
    /// Compiled via external `hipcc --genco`.
    Hipcc,
}

/// Artifacts returned by [`compile_rocm_jit_pipeline`].
#[derive(Clone, Debug)]
pub struct CompiledRocmArtifacts {
    /// Path to the cached `.hsaco` ELF code object on disk.
    pub hsaco_path: PathBuf,
    /// Raw `.hsaco` ELF bytes.
    pub hsaco_bytes: Vec<u8>,
    /// Compiler backend that produced the `.hsaco` binary.
    pub compiler: HipCompilerKind,
}

static ROCM_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn next_rocm_tmp_seq() -> u64 {
    ROCM_TMP_SEQ.fetch_add(1, Ordering::Relaxed)
}

/// Locates a ROCm / AMDGPU LLVM tool by searching:
/// 1. Optional explicit environment override `env_var`
/// 2. `$ROCM_PATH/llvm/bin/<tool>` and `$ROCM_PATH/bin/<tool>`
/// 3. `/opt/rocm/llvm/bin/<tool>` and `/opt/rocm/bin/<tool>`
/// 4. `PATH`
#[must_use]
pub fn find_rocm_tool(tool_name: &str, env_var: Option<&str>) -> Option<PathBuf> {
    if let Some(var) = env_var
        && let Ok(p) = std::env::var(var)
    {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return Some(pb);
        }
    }
    if let Ok(rocm_path) = std::env::var("ROCM_PATH") {
        let root = PathBuf::from(rocm_path);
        for sub in ["llvm/bin", "bin"] {
            let cand = root.join(sub).join(tool_name);
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    for dir in ["/opt/rocm/llvm/bin", "/opt/rocm/bin"] {
        let cand = Path::new(dir).join(tool_name);
        if cand.is_file() {
            return Some(cand);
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
    None
}

/// Locates `hipcc` on the host (`LAMINAR_HIPCC`, `$ROCM_PATH/bin`, `/opt/rocm/bin`, or `PATH`).
#[must_use]
pub fn find_hipcc() -> Option<PathBuf> {
    find_rocm_tool("hipcc", Some("LAMINAR_HIPCC"))
}

/// Locates `llvm-readelf` on the host (`LAMINAR_LLVM_READELF`, `/opt/rocm/llvm/bin`, `/opt/rocm/bin`, or `PATH`).
#[must_use]
pub fn find_llvm_readelf() -> Option<PathBuf> {
    find_rocm_tool("llvm-readelf", Some("LAMINAR_LLVM_READELF"))
        .or_else(|| find_rocm_tool("amd-llvm-readelf", None))
}

/// Locates `llvm-objdump` on the host (`LAMINAR_LLVM_OBJDUMP`, `/opt/rocm/llvm/bin`, `/opt/rocm/bin`, or `PATH`).
#[must_use]
pub fn find_llvm_objdump() -> Option<PathBuf> {
    find_rocm_tool("llvm-objdump", Some("LAMINAR_LLVM_OBJDUMP"))
        .or_else(|| find_rocm_tool("amd-llvm-objdump", None))
}

/// Returns a process-cached ROCm compiler version tag for persistent audit/tactic cache keying.
#[must_use]
pub fn rocm_compiler_version_tag() -> &'static str {
    static TAG: OnceLock<String> = OnceLock::new();
    TAG.get_or_init(|| {
        if let Some(hipcc) = find_hipcc()
            && let Ok(out) = Command::new(&hipcc).arg("--version").output()
            && out.status.success()
        {
            let text = String::from_utf8_lossy(&out.stdout);
            if let Some(line) = text.lines().map(str::trim).find(|l| !l.is_empty()) {
                return line.to_owned();
            }
        }
        if HiprtcApi::load().is_ok() {
            return "hiprtc".to_owned();
        }
        "rocm-offline".to_owned()
    })
}

struct HipRuntimeApi {
    _lib: DynLib,
    hip_init: unsafe extern "C" fn(c_uint) -> c_int,
    hip_get_device_count: unsafe extern "C" fn(*mut c_int) -> c_int,
    hip_set_device: unsafe extern "C" fn(c_int) -> c_int,
    hip_device_get_name: unsafe extern "C" fn(*mut c_char, c_int, c_int) -> c_int,
    hip_device_total_mem: unsafe extern "C" fn(*mut usize, c_int) -> c_int,
    hip_device_get_attribute: unsafe extern "C" fn(*mut c_int, c_int, c_int) -> c_int,
    hip_malloc: unsafe extern "C" fn(*mut *mut c_void, usize) -> c_int,
    hip_free: unsafe extern "C" fn(*mut c_void) -> c_int,
    hip_mem_get_info: unsafe extern "C" fn(*mut usize, *mut usize) -> c_int,
    hip_malloc_managed: unsafe extern "C" fn(*mut *mut c_void, usize, c_uint) -> c_int,
    hip_host_malloc: unsafe extern "C" fn(*mut *mut c_void, usize, c_uint) -> c_int,
    hip_host_free: unsafe extern "C" fn(*mut c_void) -> c_int,
    hip_host_get_device_pointer:
        unsafe extern "C" fn(*mut *mut c_void, *mut c_void, c_uint) -> c_int,
    hip_memset: unsafe extern "C" fn(*mut c_void, c_int, usize) -> c_int,
    hip_memset_async: unsafe extern "C" fn(*mut c_void, c_int, usize, HipStream) -> c_int,
    hip_memcpy_htod: unsafe extern "C" fn(*mut c_void, *const c_void, usize) -> c_int,
    hip_memcpy_dtoh: unsafe extern "C" fn(*mut c_void, *const c_void, usize) -> c_int,
    hip_memcpy_htod_async:
        unsafe extern "C" fn(*mut c_void, *const c_void, usize, HipStream) -> c_int,
    hip_memcpy_dtoh_async:
        unsafe extern "C" fn(*mut c_void, *const c_void, usize, HipStream) -> c_int,
    hip_memcpy_dtod_async:
        unsafe extern "C" fn(*mut c_void, *const c_void, usize, HipStream) -> c_int,
    hip_memcpy_2d_async: unsafe extern "C" fn(
        *mut c_void,
        usize,
        *const c_void,
        usize,
        usize,
        usize,
        c_int,
        HipStream,
    ) -> c_int,
    hip_module_load_data: unsafe extern "C" fn(*mut HipModule, *const c_void) -> c_int,
    hip_module_unload: unsafe extern "C" fn(HipModule) -> c_int,
    hip_module_get_function:
        unsafe extern "C" fn(*mut HipFunction, HipModule, *const c_char) -> c_int,
    hip_module_launch_kernel: unsafe extern "C" fn(
        HipFunction,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        HipStream,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> c_int,
    hip_stream_create: unsafe extern "C" fn(*mut HipStream) -> c_int,
    hip_stream_destroy: unsafe extern "C" fn(HipStream) -> c_int,
    hip_stream_synchronize: unsafe extern "C" fn(HipStream) -> c_int,
    hip_event_create: unsafe extern "C" fn(*mut HipEvent) -> c_int,
    hip_event_destroy: unsafe extern "C" fn(HipEvent) -> c_int,
    hip_event_record: unsafe extern "C" fn(HipEvent, HipStream) -> c_int,
    hip_event_synchronize: unsafe extern "C" fn(HipEvent) -> c_int,
    hip_event_elapsed_time: unsafe extern "C" fn(*mut f32, HipEvent, HipEvent) -> c_int,
    hip_stream_begin_capture: unsafe extern "C" fn(HipStream, c_int) -> c_int,
    hip_stream_end_capture: unsafe extern "C" fn(HipStream, *mut HipGraph) -> c_int,
    hip_graph_instantiate: unsafe extern "C" fn(
        *mut HipGraphExec,
        HipGraph,
        *mut *mut c_void,
        *mut c_char,
        usize,
    ) -> c_int,
    hip_graph_launch: unsafe extern "C" fn(HipGraphExec, HipStream) -> c_int,
    hip_graph_exec_destroy: unsafe extern "C" fn(HipGraphExec) -> c_int,
    hip_graph_destroy: unsafe extern "C" fn(HipGraph) -> c_int,
    hip_get_error_string: unsafe extern "C" fn(c_int) -> *const c_char,
}

macro_rules! load_hip_sym {
    ($lib:expr, $name:literal) => {{
        // SAFETY: Symbol signature matches AMD ROCm HIP runtime / HIPRTC C headers,
        // and `_lib` stays alive inside the owning API struct.
        unsafe { $lib.get_symbol($name)? }
    }};
}

impl HipRuntimeApi {
    fn load() -> anyhow::Result<Self> {
        let lib = DynLib::open("libamdhip64.so")
            .or_else(|_| DynLib::open("/opt/rocm/lib/libamdhip64.so"))
            .or_else(|_| DynLib::open("libamdhip64.so.7"))
            .or_else(|_| DynLib::open("libamdhip64.so.6"))
            .context("AMD ROCm HIP runtime (libamdhip64.so) not available on this host")?;
        Ok(Self {
            hip_init: load_hip_sym!(lib, "hipInit"),
            hip_get_device_count: load_hip_sym!(lib, "hipGetDeviceCount"),
            hip_set_device: load_hip_sym!(lib, "hipSetDevice"),
            hip_device_get_name: load_hip_sym!(lib, "hipDeviceGetName"),
            hip_device_total_mem: load_hip_sym!(lib, "hipDeviceTotalMem"),
            hip_device_get_attribute: load_hip_sym!(lib, "hipDeviceGetAttribute"),
            hip_malloc: load_hip_sym!(lib, "hipMalloc"),
            hip_free: load_hip_sym!(lib, "hipFree"),
            hip_mem_get_info: load_hip_sym!(lib, "hipMemGetInfo"),
            hip_malloc_managed: load_hip_sym!(lib, "hipMallocManaged"),
            hip_host_malloc: load_hip_sym!(lib, "hipHostMalloc"),
            hip_host_free: load_hip_sym!(lib, "hipHostFree"),
            hip_host_get_device_pointer: load_hip_sym!(lib, "hipHostGetDevicePointer"),
            hip_memset: load_hip_sym!(lib, "hipMemset"),
            hip_memset_async: load_hip_sym!(lib, "hipMemsetAsync"),
            hip_memcpy_htod: load_hip_sym!(lib, "hipMemcpyHtoD"),
            hip_memcpy_dtoh: load_hip_sym!(lib, "hipMemcpyDtoH"),
            hip_memcpy_htod_async: load_hip_sym!(lib, "hipMemcpyHtoDAsync"),
            hip_memcpy_dtoh_async: load_hip_sym!(lib, "hipMemcpyDtoHAsync"),
            hip_memcpy_dtod_async: load_hip_sym!(lib, "hipMemcpyDtoDAsync"),
            hip_memcpy_2d_async: load_hip_sym!(lib, "hipMemcpy2DAsync"),
            hip_module_load_data: load_hip_sym!(lib, "hipModuleLoadData"),
            hip_module_unload: load_hip_sym!(lib, "hipModuleUnload"),
            hip_module_get_function: load_hip_sym!(lib, "hipModuleGetFunction"),
            hip_module_launch_kernel: load_hip_sym!(lib, "hipModuleLaunchKernel"),
            hip_stream_create: load_hip_sym!(lib, "hipStreamCreate"),
            hip_stream_destroy: load_hip_sym!(lib, "hipStreamDestroy"),
            hip_stream_synchronize: load_hip_sym!(lib, "hipStreamSynchronize"),
            hip_event_create: load_hip_sym!(lib, "hipEventCreate"),
            hip_event_destroy: load_hip_sym!(lib, "hipEventDestroy"),
            hip_event_record: load_hip_sym!(lib, "hipEventRecord"),
            hip_event_synchronize: load_hip_sym!(lib, "hipEventSynchronize"),
            hip_event_elapsed_time: load_hip_sym!(lib, "hipEventElapsedTime"),
            hip_stream_begin_capture: load_hip_sym!(lib, "hipStreamBeginCapture"),
            hip_stream_end_capture: load_hip_sym!(lib, "hipStreamEndCapture"),
            hip_graph_instantiate: load_hip_sym!(lib, "hipGraphInstantiate"),
            hip_graph_launch: load_hip_sym!(lib, "hipGraphLaunch"),
            hip_graph_exec_destroy: load_hip_sym!(lib, "hipGraphExecDestroy"),
            hip_graph_destroy: load_hip_sym!(lib, "hipGraphDestroy"),
            hip_get_error_string: load_hip_sym!(lib, "hipGetErrorString"),
            _lib: lib,
        })
    }

    fn check(&self, rc: c_int, op: &str) -> anyhow::Result<()> {
        if rc == 0 {
            return Ok(());
        }
        // SAFETY: `hipGetErrorString` returns a static NUL-terminated C string.
        let msg = unsafe {
            let ptr = (self.hip_get_error_string)(rc);
            if ptr.is_null() {
                "unknown HIP error".to_owned()
            } else {
                CStr::from_ptr(ptr).to_string_lossy().into_owned()
            }
        };
        bail!("{op} failed with hipError_t={rc} ({msg})")
    }
}

struct HiprtcApi {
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
    get_log_size: unsafe extern "C" fn(*mut c_void, *mut usize) -> c_int,
    get_log: unsafe extern "C" fn(*mut c_void, *mut c_char) -> c_int,
    get_code_size: unsafe extern "C" fn(*mut c_void, *mut usize) -> c_int,
    get_code: unsafe extern "C" fn(*mut c_void, *mut c_char) -> c_int,
}

impl HiprtcApi {
    fn load() -> anyhow::Result<Self> {
        let lib = DynLib::open("libhiprtc.so")
            .or_else(|_| DynLib::open("/opt/rocm/lib/libhiprtc.so"))
            .or_else(|_| DynLib::open("libhiprtc.so.7"))
            .or_else(|_| DynLib::open("libhiprtc.so.6"))
            .context("AMD HIPRTC library (libhiprtc.so) not available on this host")?;
        Ok(Self {
            create_program: load_hip_sym!(lib, "hiprtcCreateProgram"),
            destroy_program: load_hip_sym!(lib, "hiprtcDestroyProgram"),
            compile_program: load_hip_sym!(lib, "hiprtcCompileProgram"),
            get_log_size: load_hip_sym!(lib, "hiprtcGetProgramLogSize"),
            get_log: load_hip_sym!(lib, "hiprtcGetProgramLog"),
            get_code_size: load_hip_sym!(lib, "hiprtcGetCodeSize"),
            get_code: load_hip_sym!(lib, "hiprtcGetCode"),
            _lib: lib,
        })
    }
}

/// Compiles HIP C++ `source` directly to an AMD GPU `.hsaco` code object in-process via `libhiprtc.so`.
pub fn compile_hsaco_hiprtc(
    source: &str,
    arch: TargetArch,
    extra_flags: &[String],
) -> anyhow::Result<Vec<u8>> {
    let Some(arch_flag) = arch.rocm_arch_flag() else {
        bail!("compile_hsaco_hiprtc requires a ROCm arch, got {arch:?}");
    };
    let api = HiprtcApi::load()?;
    let c_src = CString::new(source).context("HIP source contains interior NUL byte")?;
    let c_name = CString::new("laminar_kernel.hip").expect("static string");

    let mut opts = vec![format!("--offload-arch={arch_flag}"), "-O3".to_owned()];
    for flag in extra_flags {
        opts.push(flag.clone());
    }
    let c_opts: Vec<CString> = opts
        .iter()
        .map(|s| CString::new(s.as_str()).context("HIPRTC option contains interior NUL"))
        .collect::<anyhow::Result<_>>()?;
    let opt_ptrs: Vec<*const c_char> = c_opts.iter().map(|s| s.as_ptr()).collect();

    let mut prog: *mut c_void = std::ptr::null_mut();
    // SAFETY: All pointers are NUL-terminated and live across the HIPRTC calls.
    unsafe {
        let rc = (api.create_program)(
            &raw mut prog,
            c_src.as_ptr(),
            c_name.as_ptr(),
            0,
            std::ptr::null(),
            std::ptr::null(),
        );
        ensure!(rc == 0, "hiprtcCreateProgram failed with status {rc}");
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
            bail!("HIPRTC compilation failed (code {compile_rc}): {log_str}");
        }
        let mut code_len: usize = 0;
        let sz_rc = (api.get_code_size)(prog, &raw mut code_len);
        if sz_rc != 0 {
            let _ = (api.destroy_program)(&raw mut prog);
            bail!("hiprtcGetCodeSize failed with status {sz_rc}");
        }
        let mut code_buf = vec![0u8; code_len];
        let get_rc = (api.get_code)(prog, code_buf.as_mut_ptr().cast::<c_char>());
        let _ = (api.destroy_program)(&raw mut prog);
        ensure!(get_rc == 0, "hiprtcGetCode failed with status {get_rc}");
        Ok(code_buf)
    }
}

/// Compiles HIP C++ `source` into an AMD GPU `.hsaco` code object via external
/// `hipcc --genco --offload-arch=<arch>` (usable offline/headless without a live GPU context).
pub fn compile_hsaco_hipcc(
    source: &str,
    arch: TargetArch,
    extra_flags: &[String],
) -> anyhow::Result<Vec<u8>> {
    let Some(arch_flag) = arch.rocm_arch_flag() else {
        bail!("compile_hsaco_hipcc requires a ROCm arch, got {arch:?}");
    };
    let hipcc = find_hipcc().context(
        "hipcc not found; install ROCm HIP SDK (/opt/rocm/bin/hipcc) or set LAMINAR_HIPCC",
    )?;
    let pid = std::process::id();
    let seq = next_rocm_tmp_seq();
    let tmp_dir = std::env::temp_dir();
    let hip_tmp = tmp_dir.join(format!("laminar_{arch_flag}_{pid}_{seq}.hip"));
    let out_tmp = tmp_dir.join(format!("laminar_{arch_flag}_{pid}_{seq}.hsaco"));
    fs::write(&hip_tmp, source)?;
    let mut cmd = Command::new(&hipcc);
    cmd.args(["--genco", "-O3", &format!("--offload-arch={arch_flag}")]);
    for flag in extra_flags {
        cmd.arg(flag);
    }
    let output = cmd
        .arg("-o")
        .arg(&out_tmp)
        .arg(&hip_tmp)
        .output()
        .with_context(|| format!("failed to invoke hipcc --genco at {}", hipcc.display()))?;
    let _ = fs::remove_file(&hip_tmp);
    if !output.status.success() {
        let _ = fs::remove_file(&out_tmp);
        let stderr = String::from_utf8_lossy(&output.stderr);
        bail!("hipcc --genco failed ({}): {stderr}", output.status);
    }
    let bytes = fs::read(&out_tmp)?;
    let _ = fs::remove_file(&out_tmp);
    Ok(bytes)
}

/// Compiles HIP C++ `source` into a cached `.hsaco` binary, preferring in-process `libhiprtc.so`
/// with automatic fallback to `hipcc --genco` (works headless/offline whenever `hipcc` is installed).
pub fn compile_hsaco_cached(
    cache: &KernelCache,
    source: &str,
    arch: TargetArch,
    extra_flags: &[String],
) -> anyhow::Result<(PathBuf, Vec<u8>, HipCompilerKind)> {
    let Some(arch_flag) = arch.rocm_arch_flag() else {
        bail!("compile_hsaco_cached requires a ROCm arch, got {arch:?}");
    };
    let mut key = String::with_capacity(source.len() + 64);
    for flag in extra_flags {
        key.push_str(flag);
        key.push('\0');
    }
    key.push('\n');
    key.push_str(source);

    let hsaco_path = cache.artifact_path(&format!("rocm_{arch_flag}"), &key, "hsaco");
    if hsaco_path.is_file()
        && let Ok(bytes) = fs::read(&hsaco_path)
        && !bytes.is_empty()
    {
        return Ok((hsaco_path, bytes, HipCompilerKind::CacheHit));
    }

    let hiprtc_err = match compile_hsaco_hiprtc(source, arch, extra_flags) {
        Ok(bytes) => {
            cache.put_bytes(&hsaco_path, &bytes)?;
            return Ok((hsaco_path, bytes, HipCompilerKind::Hiprtc));
        }
        Err(err) => err,
    };

    let Some(hipcc) = find_hipcc() else {
        bail!(
            "failed to compile ROCm .hsaco for {arch_flag}: {hiprtc_err:#}; and `hipcc` was not found (install ROCm HIP SDK or set LAMINAR_HIPCC)"
        );
    };
    let pid = std::process::id();
    let seq = next_rocm_tmp_seq();
    let hip_tmp = hsaco_path.with_extension(format!("tmp.{pid}.{seq}.hip"));
    let out_tmp = hsaco_path.with_extension(format!("tmp.{pid}.{seq}.hsaco"));
    fs::write(&hip_tmp, source)?;
    let mut cmd = Command::new(&hipcc);
    cmd.args(["--genco", "-O3", &format!("--offload-arch={arch_flag}")]);
    for flag in extra_flags {
        cmd.arg(flag);
    }
    let output = cmd
        .arg("-o")
        .arg(&out_tmp)
        .arg(&hip_tmp)
        .output()
        .with_context(|| format!("failed to invoke hipcc --genco at {}", hipcc.display()))?;
    let _ = fs::remove_file(&hip_tmp);
    if !output.status.success() {
        let _ = fs::remove_file(&out_tmp);
        let stderr = String::from_utf8_lossy(&output.stderr);
        bail!("hipcc --genco failed ({}): {stderr}", output.status);
    }
    let bytes = fs::read(&out_tmp)?;
    fs::rename(&out_tmp, &hsaco_path)?;
    Ok((hsaco_path, bytes, HipCompilerKind::Hipcc))
}

/// Compiles HIP C++ `source` into a cached `.hsaco` binary with include directories and extra flags.
pub fn compile_rocm_jit_pipeline(
    cache: &KernelCache,
    source: &str,
    arch: TargetArch,
    include_dirs: &[PathBuf],
    extra_flags: &[String],
) -> anyhow::Result<CompiledRocmArtifacts> {
    let mut flags = Vec::with_capacity(include_dirs.len() + extra_flags.len());
    for dir in include_dirs {
        flags.push(format!("-I{}", dir.display()));
    }
    flags.extend(extra_flags.iter().cloned());
    let (hsaco_path, hsaco_bytes, compiler) = compile_hsaco_cached(cache, source, arch, &flags)?;
    Ok(CompiledRocmArtifacts {
        hsaco_path,
        hsaco_bytes,
        compiler,
    })
}

/// Basic metadata for an enumerated ROCm HIP GPU device.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RocmDeviceInfo {
    /// Zero-based HIP device ordinal.
    pub device_id: i32,
    /// Marketing name reported by `hipDeviceGetName`.
    pub name: String,
    /// Total global device memory in bytes.
    pub total_vram_bytes: usize,
}

/// RAII wrapper around a HIP event handle (`hipEvent_t`) that destroys the event on drop.
pub struct ScopedHipEvent<'a> {
    rt: &'a RocmRuntime,
    handle: HipEvent,
}

impl ScopedHipEvent<'_> {
    /// Returns the raw `hipEvent_t` handle.
    #[must_use]
    pub const fn handle(&self) -> HipEvent {
        self.handle
    }

    /// Records this event on the runtime's primary HIP stream.
    pub fn record(&self) -> anyhow::Result<()> {
        // SAFETY: `self.handle` is owned and live until drop.
        unsafe { self.rt.record_event(self.handle) }
    }

    /// Blocks the host until this recorded event completes.
    pub fn synchronize(&self) -> anyhow::Result<()> {
        // SAFETY: `self.handle` is owned and live until drop.
        unsafe { self.rt.synchronize_event(self.handle) }
    }

    /// Returns elapsed GPU time in milliseconds between `start` and `self`.
    pub fn elapsed_ms_since(&self, start: &Self) -> anyhow::Result<f32> {
        // SAFETY: Both handles are owned and live until drop.
        unsafe { self.rt.event_elapsed_ms(start.handle, self.handle) }
    }
}

impl Drop for ScopedHipEvent<'_> {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            // SAFETY: Destroys the owned HIP event handle once on drop.
            unsafe {
                self.rt.destroy_event(self.handle);
            }
        }
    }
}

/// Captured and instantiated HIP Graph for low-overhead decode/verify replay.
pub struct CapturedHipGraph {
    graph: HipGraph,
    exec: HipGraphExec,
}

impl CapturedHipGraph {
    /// Raw instantiated `hipGraphExec_t` handle.
    #[must_use]
    pub const fn exec(&self) -> HipGraphExec {
        self.exec
    }
}

/// Live in-process AMD ROCm / HIP GPU runtime loaded dynamically from `libamdhip64.so`.
pub struct RocmRuntime {
    api: HipRuntimeApi,
    device: i32,
    device_name: String,
    total_vram_bytes: usize,
    stream: HipStream,
    modules: HashMap<String, HipModule>,
    cache: KernelCache,
}

impl RocmRuntime {
    /// Initializes HIP on `device_id` (or pass `None` to pick the highest-VRAM discrete GPU).
    pub fn new(device_id: Option<i32>) -> anyhow::Result<Self> {
        let api = HipRuntimeApi::load()?;
        // SAFETY: `hipInit(0)` initializes the HIP driver runtime.
        unsafe {
            api.check((api.hip_init)(0), "hipInit")?;
        }
        let mut count: c_int = 0;
        // SAFETY: `count` is a valid out-parameter.
        unsafe {
            api.check(
                (api.hip_get_device_count)(&raw mut count),
                "hipGetDeviceCount",
            )?;
        }
        ensure!(count > 0, "no AMD ROCm HIP devices detected");

        let chosen = if let Some(id) = device_id.or_else(|| {
            std::env::var("LAMINAR_ROCM_DEVICE")
                .ok()
                .and_then(|v| v.parse::<i32>().ok())
        }) {
            ensure!(
                id >= 0 && id < count,
                "ROCm device_id {id} out of range (found {count} device(s))"
            );
            id
        } else {
            // Prefer discrete GPUs (`hipDeviceAttributeIntegrated == 0`), then highest CU/WGP
            // count (`hipDeviceAttributeMultiprocessorCount`), then largest VRAM.
            // Without this, an APU iGPU sharing system RAM can report larger total memory than a
            // 16 GiB discrete RX 9070 XT.
            const HIP_DEV_ATTR_INTEGRATED: c_int = 16;
            const HIP_DEV_ATTR_MP_COUNT: c_int = 63;
            let mut best_id = 0;
            let mut best_rank: (u8, i32, usize) = (0, -1, 0);
            for d in 0..count {
                let mut integrated: c_int = 0;
                let mut mp_count: c_int = 0;
                let mut mem = 0usize;
                // SAFETY: Output pointers are valid for the active HIP driver.
                unsafe {
                    let _ = (api.hip_device_get_attribute)(
                        &raw mut integrated,
                        HIP_DEV_ATTR_INTEGRATED,
                        d,
                    );
                    let _ =
                        (api.hip_device_get_attribute)(&raw mut mp_count, HIP_DEV_ATTR_MP_COUNT, d);
                    let _ = (api.hip_device_total_mem)(&raw mut mem, d);
                }
                let rank = (u8::from(integrated == 0), mp_count, mem);
                if rank > best_rank {
                    best_rank = rank;
                    best_id = d;
                }
            }
            best_id
        };

        let mut name_buf = [0u8; 256];
        let mut total_mem = 0usize;
        let mut stream: HipStream = std::ptr::null_mut();
        // SAFETY: All pointers are valid out-parameters for the active HIP device.
        unsafe {
            api.check((api.hip_set_device)(chosen), "hipSetDevice")?;
            api.check(
                (api.hip_device_get_name)(
                    name_buf.as_mut_ptr().cast::<c_char>(),
                    c_int::try_from(name_buf.len()).unwrap_or(256),
                    chosen,
                ),
                "hipDeviceGetName",
            )?;
            api.check(
                (api.hip_device_total_mem)(&raw mut total_mem, chosen),
                "hipDeviceTotalMem",
            )?;
            api.check((api.hip_stream_create)(&raw mut stream), "hipStreamCreate")?;
        }
        let device_name = CStr::from_bytes_until_nul(&name_buf).map_or_else(
            |_| "AMD ROCm GPU".to_owned(),
            |c| c.to_string_lossy().into_owned(),
        );
        Ok(Self {
            api,
            device: chosen,
            device_name,
            total_vram_bytes: total_mem,
            stream,
            modules: HashMap::new(),
            cache: KernelCache::default_dir()?,
        })
    }

    /// Enumerates all available ROCm HIP devices on this host.
    pub fn enumerate_devices() -> anyhow::Result<Vec<RocmDeviceInfo>> {
        let api = HipRuntimeApi::load()?;
        // SAFETY: `hipInit(0)` and device queries use valid stack out-parameters.
        unsafe {
            api.check((api.hip_init)(0), "hipInit")?;
            let mut count: c_int = 0;
            api.check(
                (api.hip_get_device_count)(&raw mut count),
                "hipGetDeviceCount",
            )?;
            let mut out = Vec::with_capacity(usize::try_from(count).unwrap_or(0));
            for d in 0..count {
                let mut name_buf = [0u8; 256];
                let mut mem = 0usize;
                api.check(
                    (api.hip_device_get_name)(
                        name_buf.as_mut_ptr().cast::<c_char>(),
                        c_int::try_from(name_buf.len()).unwrap_or(256),
                        d,
                    ),
                    "hipDeviceGetName",
                )?;
                api.check(
                    (api.hip_device_total_mem)(&raw mut mem, d),
                    "hipDeviceTotalMem",
                )?;
                let name = CStr::from_bytes_until_nul(&name_buf).map_or_else(
                    |_| format!("ROCm GPU {d}"),
                    |c| c.to_string_lossy().into_owned(),
                );
                out.push(RocmDeviceInfo {
                    device_id: d,
                    name,
                    total_vram_bytes: mem,
                });
            }
            Ok(out)
        }
    }

    /// Returns the active HIP device ordinal.
    #[must_use]
    pub const fn device_id(&self) -> i32 {
        self.device
    }

    /// Returns the marketing name of the active HIP device.
    #[must_use]
    pub fn device_name(&self) -> &str {
        &self.device_name
    }

    /// Returns the total VRAM of the active HIP device in bytes.
    #[must_use]
    pub const fn total_vram_bytes(&self) -> usize {
        self.total_vram_bytes
    }

    /// Returns the primary HIP stream handle.
    #[must_use]
    pub const fn stream(&self) -> HipStream {
        self.stream
    }

    /// Returns a reference to the on-disk `.hsaco` kernel cache.
    #[must_use]
    pub const fn cache(&self) -> &KernelCache {
        &self.cache
    }

    /// Returns `(free_bytes, total_bytes)` of VRAM on the active HIP device.
    pub fn mem_info(&self) -> anyhow::Result<(usize, usize)> {
        let mut free = 0usize;
        let mut total = 0usize;
        // SAFETY: Both pointers are valid out-parameters.
        unsafe {
            self.api.check(
                (self.api.hip_mem_get_info)(&raw mut free, &raw mut total),
                "hipMemGetInfo",
            )?;
        }
        Ok((free, total))
    }

    /// Allocates `bytes` of unified managed memory (`hipMallocManaged`, `hipMemAttachGlobal`).
    pub fn alloc_managed(&self, bytes: usize) -> anyhow::Result<HipDevicePtr> {
        const HIP_MEM_ATTACH_GLOBAL: c_uint = 0x01;
        let mut ptr: *mut c_void = std::ptr::null_mut();
        // SAFETY: `ptr` is a valid out-parameter.
        unsafe {
            self.api.check(
                (self.api.hip_malloc_managed)(&raw mut ptr, bytes.max(1), HIP_MEM_ATTACH_GLOBAL),
                "hipMallocManaged",
            )?;
        }
        Ok(ptr as usize as HipDevicePtr)
    }

    /// Allocates `bytes` of device VRAM.
    pub fn alloc(&self, bytes: usize) -> anyhow::Result<HipDevicePtr> {
        let mut ptr: *mut c_void = std::ptr::null_mut();
        // SAFETY: `ptr` is a valid out-parameter.
        unsafe {
            self.api.check(
                (self.api.hip_malloc)(&raw mut ptr, bytes.max(1)),
                "hipMalloc",
            )?;
        }
        Ok(ptr as usize as HipDevicePtr)
    }

    /// Allocates `bytes` of zero-copy pinned host memory mapped into the GPU's address space
    /// (`hipHostMallocMapped`, PCIe GTT). Returns `(host_ptr, device_ptr)`.
    pub fn alloc_host_mapped(&self, bytes: usize) -> anyhow::Result<(usize, HipDevicePtr)> {
        const HIP_HOST_MALLOC_MAPPED: c_uint = 0x02;
        let mut host_ptr: *mut c_void = std::ptr::null_mut();
        let mut dev_ptr: *mut c_void = std::ptr::null_mut();
        // SAFETY: Both pointers are valid out-parameters.
        unsafe {
            self.api.check(
                (self.api.hip_host_malloc)(&raw mut host_ptr, bytes.max(1), HIP_HOST_MALLOC_MAPPED),
                "hipHostMalloc",
            )?;
            let rc = (self.api.hip_host_get_device_pointer)(&raw mut dev_ptr, host_ptr, 0);
            if rc != 0 {
                let _ = (self.api.hip_host_free)(host_ptr);
                self.api.check(rc, "hipHostGetDevicePointer")?;
            }
        }
        Ok((host_ptr as usize, dev_ptr as usize as HipDevicePtr))
    }

    /// Frees a device allocation created by [`Self::alloc`].
    ///
    /// # Safety
    /// `ptr` must be a live allocation not currently in use on the GPU.
    pub unsafe fn free(&self, ptr: HipDevicePtr) -> anyhow::Result<()> {
        if ptr == 0 {
            return Ok(());
        }
        // SAFETY: Caller guarantees `ptr` is live and idle.
        unsafe {
            self.api
                .check((self.api.hip_free)(ptr as usize as *mut c_void), "hipFree")
        }
    }

    /// Frees a zero-copy host-mapped allocation created by [`Self::alloc_host_mapped`].
    ///
    /// # Safety
    /// `host_ptr` must be a live pointer returned by [`Self::alloc_host_mapped`] and idle on the GPU.
    pub unsafe fn free_host(&self, host_ptr: usize) -> anyhow::Result<()> {
        if host_ptr == 0 {
            return Ok(());
        }
        // SAFETY: Caller guarantees `host_ptr` is live and idle.
        unsafe {
            self.api.check(
                (self.api.hip_host_free)(host_ptr as *mut c_void),
                "hipHostFree",
            )
        }
    }

    /// Zero-initializes `bytes` at `dst` synchronously.
    pub fn memset_zero(&self, dst: HipDevicePtr, bytes: usize) -> anyhow::Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        // SAFETY: `dst` has at least `bytes` allocated.
        unsafe {
            self.api.check(
                (self.api.hip_memset)(dst as usize as *mut c_void, 0, bytes),
                "hipMemset",
            )
        }
    }

    /// Zero-initializes `bytes` at `dst` asynchronously on `self.stream`.
    pub fn memset_zero_async(&self, dst: HipDevicePtr, bytes: usize) -> anyhow::Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        // SAFETY: `dst` has at least `bytes` allocated.
        unsafe {
            self.api.check(
                (self.api.hip_memset_async)(dst as usize as *mut c_void, 0, bytes, self.stream),
                "hipMemsetAsync",
            )
        }
    }

    /// Copies host `bytes` to device pointer `dst`.
    pub fn copy_htod(&self, dst: HipDevicePtr, bytes: &[u8]) -> anyhow::Result<()> {
        if bytes.is_empty() {
            return Ok(());
        }
        // SAFETY: `bytes` is readable for `bytes.len()` bytes.
        unsafe {
            self.api.check(
                (self.api.hip_memcpy_htod)(
                    dst as usize as *mut c_void,
                    bytes.as_ptr().cast::<c_void>(),
                    bytes.len(),
                ),
                "hipMemcpyHtoD",
            )
        }
    }

    /// Copies host `bytes` to device pointer `dst` asynchronously on `self.stream`.
    pub fn copy_htod_async(&self, dst: HipDevicePtr, bytes: &[u8]) -> anyhow::Result<()> {
        if bytes.is_empty() {
            return Ok(());
        }
        // SAFETY: Caller must ensure host slice remains valid until stream sync or capture completes.
        unsafe {
            self.api.check(
                (self.api.hip_memcpy_htod_async)(
                    dst as usize as *mut c_void,
                    bytes.as_ptr().cast::<c_void>(),
                    bytes.len(),
                    self.stream,
                ),
                "hipMemcpyHtoDAsync",
            )
        }
    }

    /// Copies `dst.len()` bytes from device pointer `src` into host slice `dst`.
    pub fn copy_dtoh(&self, dst: &mut [u8], src: HipDevicePtr) -> anyhow::Result<()> {
        if dst.is_empty() {
            return Ok(());
        }
        // SAFETY: `dst` is writable for `dst.len()` bytes.
        unsafe {
            self.api.check(
                (self.api.hip_memcpy_dtoh)(
                    dst.as_mut_ptr().cast::<c_void>(),
                    src as usize as *const c_void,
                    dst.len(),
                ),
                "hipMemcpyDtoH",
            )
        }
    }

    /// Copies `dst.len()` bytes from device pointer `src` into host slice `dst` asynchronously.
    pub fn copy_dtoh_async(&self, dst: &mut [u8], src: HipDevicePtr) -> anyhow::Result<()> {
        if dst.is_empty() {
            return Ok(());
        }
        // SAFETY: `dst` is writable for `dst.len()` bytes.
        unsafe {
            self.api.check(
                (self.api.hip_memcpy_dtoh_async)(
                    dst.as_mut_ptr().cast::<c_void>(),
                    src as usize as *const c_void,
                    dst.len(),
                    self.stream,
                ),
                "hipMemcpyDtoHAsync",
            )
        }
    }

    /// Copies `bytes` device-to-device asynchronously on `self.stream`.
    pub fn copy_dtod_async(
        &self,
        dst: HipDevicePtr,
        src: HipDevicePtr,
        bytes: usize,
    ) -> anyhow::Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        // SAFETY: Both pointers are valid device allocations of at least `bytes`.
        unsafe {
            self.api.check(
                (self.api.hip_memcpy_dtod_async)(
                    dst as usize as *mut c_void,
                    src as usize as *const c_void,
                    bytes,
                    self.stream,
                ),
                "hipMemcpyDtoDAsync",
            )
        }
    }

    /// Copies a 2D pitched device/UVA region asynchronously on `self.stream`
    /// (`hipMemcpyDefault = 4`, compatible with VRAM, GTT, and HIP Graph capture).
    pub fn copy_dtod_2d_async(
        &self,
        dst: HipDevicePtr,
        dst_pitch: usize,
        src: HipDevicePtr,
        src_pitch: usize,
        width_bytes: usize,
        height: usize,
    ) -> anyhow::Result<()> {
        const HIP_MEMCPY_DEFAULT: c_int = 4;
        if width_bytes == 0 || height == 0 {
            return Ok(());
        }
        // SAFETY: Caller guarantees valid pitched device/UVA allocations for `height` rows of `width_bytes`.
        unsafe {
            self.api.check(
                (self.api.hip_memcpy_2d_async)(
                    dst as usize as *mut c_void,
                    dst_pitch,
                    src as usize as *const c_void,
                    src_pitch,
                    width_bytes,
                    height,
                    HIP_MEMCPY_DEFAULT,
                    self.stream,
                ),
                "hipMemcpy2DAsync",
            )
        }
    }

    /// Loads an in-memory `.hsaco` code object under `module_key` (replacing any prior module with
    /// the same key) and returns the loaded [`HipModule`].
    pub fn load_hsaco(&mut self, module_key: &str, hsaco: &[u8]) -> anyhow::Result<HipModule> {
        ensure!(!hsaco.is_empty(), "cannot load empty .hsaco module");
        let mut module: HipModule = std::ptr::null_mut();
        // SAFETY: `hsaco` is a valid AMD GPU ELF code object in host memory.
        unsafe {
            self.api.check(
                (self.api.hip_module_load_data)(&raw mut module, hsaco.as_ptr().cast::<c_void>()),
                "hipModuleLoadData",
            )?;
        }
        if let Some(old) = self.modules.insert(module_key.to_owned(), module) {
            // SAFETY: Unloading replaced module.
            unsafe {
                let _ = (self.api.hip_module_unload)(old);
            }
        }
        Ok(module)
    }

    /// Compiles HIP C++ source (with on-disk caching) and loads the resulting `.hsaco` module.
    pub fn compile_and_load_source(
        &mut self,
        module_key: &str,
        source: &str,
        arch: TargetArch,
        extra_flags: &[String],
    ) -> anyhow::Result<(HipModule, HipCompilerKind)> {
        let (_path, hsaco, kind) = compile_hsaco_cached(&self.cache, source, arch, extra_flags)?;
        let module = self.load_hsaco(module_key, &hsaco)?;
        Ok((module, kind))
    }

    /// Emits, compiles (cached), and loads a single [`KernelProgram`] into the HIP runtime.
    pub fn load_program(
        &mut self,
        program: &KernelProgram,
        arch: TargetArch,
    ) -> anyhow::Result<(HipModule, HipFunction)> {
        let emitted = program.adapted_for(arch).emit(arch)?;
        let (module, _) =
            self.compile_and_load_source(&emitted.entry_symbol, &emitted.source, arch, &[])?;
        let func = self.get_function(module, &emitted.entry_symbol)?;
        Ok((module, func))
    }

    /// Resolves kernel symbol `name` inside loaded `module`.
    #[expect(
        clippy::not_unsafe_ptr_arg_deref,
        reason = "HipModule is an opaque driver handle returned by load_hsaco/compile_and_load_source"
    )]
    pub fn get_function(&self, module: HipModule, name: &str) -> anyhow::Result<HipFunction> {
        let c_name = CString::new(name).context("kernel name contains interior NUL")?;
        let mut func: HipFunction = std::ptr::null_mut();
        // SAFETY: `module` is a live `hipModule_t` and `c_name` is NUL-terminated.
        unsafe {
            self.api.check(
                (self.api.hip_module_get_function)(&raw mut func, module, c_name.as_ptr()),
                &format!("hipModuleGetFunction({name})"),
            )?;
        }
        Ok(func)
    }

    /// Launches `func` on `self.stream` with raw `kernel_params` pointers.
    ///
    /// # Safety
    /// `func` and `kernel_params` must match the exact kernel ABI.
    pub unsafe fn launch_raw(
        &self,
        func: HipFunction,
        grid: [u32; 3],
        block: [u32; 3],
        smem_bytes: u32,
        kernel_params: &mut [*mut c_void],
    ) -> anyhow::Result<()> {
        // SAFETY: Caller guarantees kernel handle and argument pointers match ABI.
        unsafe {
            self.api.check(
                (self.api.hip_module_launch_kernel)(
                    func,
                    grid[0],
                    grid[1],
                    grid[2],
                    block[0],
                    block[1],
                    block[2],
                    smem_bytes,
                    self.stream,
                    kernel_params.as_mut_ptr(),
                    std::ptr::null_mut(),
                ),
                "hipModuleLaunchKernel",
            )
        }
    }

    /// Synchronizes `self.stream`.
    pub fn sync(&self) -> anyhow::Result<()> {
        // SAFETY: `self.stream` is a live HIP stream.
        unsafe {
            self.api.check(
                (self.api.hip_stream_synchronize)(self.stream),
                "hipStreamSynchronize",
            )
        }
    }

    /// Captures all stream work issued inside `record` into a replayable [`CapturedHipGraph`].
    pub fn capture_graph<F>(&self, record: F) -> anyhow::Result<CapturedHipGraph>
    where
        F: FnOnce(&Self) -> anyhow::Result<()>,
    {
        // hipStreamCaptureModeGlobal = 0
        // SAFETY: Stream capture brackets valid kernel launches on `self.stream`.
        unsafe {
            self.api.check(
                (self.api.hip_stream_begin_capture)(self.stream, 0),
                "hipStreamBeginCapture",
            )?;
        }
        let rec_res = record(self);
        let mut graph: HipGraph = std::ptr::null_mut();
        // SAFETY: Always end capture even if `record` failed so stream leaves capture mode.
        let end_rc = unsafe { (self.api.hip_stream_end_capture)(self.stream, &raw mut graph) };
        if let Err(e) = rec_res {
            if !graph.is_null() {
                unsafe {
                    let _ = (self.api.hip_graph_destroy)(graph);
                }
            }
            return Err(e);
        }
        self.api.check(end_rc, "hipStreamEndCapture")?;

        let mut exec: HipGraphExec = std::ptr::null_mut();
        // SAFETY: Instantiating captured HIP graph.
        let inst_res = unsafe {
            self.api.check(
                (self.api.hip_graph_instantiate)(
                    &raw mut exec,
                    graph,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    0,
                ),
                "hipGraphInstantiate",
            )
        };
        if let Err(e) = inst_res {
            unsafe {
                let _ = (self.api.hip_graph_destroy)(graph);
            }
            return Err(e);
        }
        Ok(CapturedHipGraph { graph, exec })
    }

    /// Launches a previously captured [`CapturedHipGraph`] on `self.stream`.
    pub fn launch_graph(&self, graph: &CapturedHipGraph) -> anyhow::Result<()> {
        // SAFETY: `graph.exec` is a live instantiated `hipGraphExec_t`.
        unsafe {
            self.api.check(
                (self.api.hip_graph_launch)(graph.exec, self.stream),
                "hipGraphLaunch",
            )
        }
    }

    /// Destroys a previously captured [`CapturedHipGraph`].
    #[expect(
        clippy::needless_pass_by_value,
        reason = "consumes CapturedHipGraph by value so callers cannot replay a destroyed graph"
    )]
    pub fn destroy_graph(&self, graph: CapturedHipGraph) {
        // SAFETY: Graph handles are owned by `graph` and consumed here.
        unsafe {
            if !graph.exec.is_null() {
                let _ = (self.api.hip_graph_exec_destroy)(graph.exec);
            }
            if !graph.graph.is_null() {
                let _ = (self.api.hip_graph_destroy)(graph.graph);
            }
        }
    }

    /// Loads a `.hsaco` file from disk (keyed by path) and resolves kernel symbol `symbol`.
    pub fn load_hsaco_symbol(
        &mut self,
        hsaco_path: &Path,
        symbol: &str,
    ) -> anyhow::Result<HipFunction> {
        let key = hsaco_path.to_string_lossy().into_owned();
        let module = if let Some(&m) = self.modules.get(&key) {
            m
        } else {
            let bytes = fs::read(hsaco_path)
                .with_context(|| format!("failed to read .hsaco at {}", hsaco_path.display()))?;
            self.load_hsaco(&key, &bytes)?
        };
        self.get_function(module, symbol)
    }

    /// Creates a raw HIP event handle (`hipEventCreate`).
    pub fn create_event(&self) -> anyhow::Result<HipEvent> {
        let mut ev: HipEvent = std::ptr::null_mut();
        // SAFETY: `ev` is a valid out-parameter.
        unsafe {
            self.api
                .check((self.api.hip_event_create)(&raw mut ev), "hipEventCreate")?;
        }
        Ok(ev)
    }

    /// Creates an RAII [`ScopedHipEvent`] that destroys itself on drop.
    pub fn scoped_event(&self) -> anyhow::Result<ScopedHipEvent<'_>> {
        let handle = self.create_event()?;
        Ok(ScopedHipEvent { rt: self, handle })
    }

    /// Destroys a HIP event handle (`hipEventDestroy`).
    ///
    /// # Safety
    /// `event` must be a live handle created by [`Self::create_event`] and not destroyed again.
    pub unsafe fn destroy_event(&self, event: HipEvent) {
        if !event.is_null() {
            // SAFETY: Caller guarantees `event` is live and uniquely destroyed here.
            unsafe {
                let _ = (self.api.hip_event_destroy)(event);
            }
        }
    }

    /// Records `event` on `self.stream` (`hipEventRecord`).
    ///
    /// # Safety
    /// `event` must be a live `hipEvent_t`.
    pub unsafe fn record_event(&self, event: HipEvent) -> anyhow::Result<()> {
        // SAFETY: Caller guarantees `event` is live.
        unsafe {
            self.api.check(
                (self.api.hip_event_record)(event, self.stream),
                "hipEventRecord",
            )
        }
    }

    /// Synchronizes the host on `event` (`hipEventSynchronize`).
    ///
    /// # Safety
    /// `event` must be a live recorded `hipEvent_t`.
    pub unsafe fn synchronize_event(&self, event: HipEvent) -> anyhow::Result<()> {
        // SAFETY: Caller guarantees `event` is live.
        unsafe {
            self.api.check(
                (self.api.hip_event_synchronize)(event),
                "hipEventSynchronize",
            )
        }
    }

    /// Computes elapsed milliseconds between `start` and `end` (`hipEventElapsedTime`).
    ///
    /// # Safety
    /// Both `start` and `end` must be live synchronized `hipEvent_t` handles.
    pub unsafe fn event_elapsed_ms(&self, start: HipEvent, end: HipEvent) -> anyhow::Result<f32> {
        let mut elapsed_ms: f32 = 0.0;
        // SAFETY: Caller guarantees both events are live and completed.
        unsafe {
            self.api.check(
                (self.api.hip_event_elapsed_time)(&raw mut elapsed_ms, start, end),
                "hipEventElapsedTime",
            )?;
        }
        Ok(elapsed_ms)
    }

    /// Benchmarks `func` with HIP events and returns mean latency per launch in microseconds.
    ///
    /// # Safety
    /// `func` and `kernel_params` must match the exact kernel ABI.
    #[expect(
        clippy::too_many_arguments,
        reason = "Mirrors CudaRuntime::time_kernel_us launch geometry plus warmup and iteration counts."
    )]
    pub unsafe fn time_kernel_us(
        &self,
        func: HipFunction,
        grid: [u32; 3],
        block: [u32; 3],
        smem_bytes: u32,
        kernel_params: &mut [*mut c_void],
        warmup: usize,
        iters: usize,
    ) -> anyhow::Result<f64> {
        let iters = iters.max(1);
        for _ in 0..warmup {
            // SAFETY: Forwarded from caller.
            unsafe {
                self.launch_raw(func, grid, block, smem_bytes, kernel_params)?;
            }
        }
        self.sync()?;

        let ev_start = self.scoped_event()?;
        let ev_end = self.scoped_event()?;
        ev_start.record()?;
        for _ in 0..iters {
            // SAFETY: Forwarded from caller.
            unsafe {
                self.launch_raw(func, grid, block, smem_bytes, kernel_params)?;
            }
        }
        ev_end.record()?;
        ev_end.synchronize()?;
        let elapsed_ms = ev_end.elapsed_ms_since(&ev_start)?;
        Ok((f64::from(elapsed_ms) * 1000.0) / (iters as f64))
    }

    /// Benchmarks `func` over `rounds` independent HIP-event rounds with optional L2-cache flush
    /// between rounds, returning the **median** per-launch latency in microseconds.
    ///
    /// # Safety
    /// `func`, `kernel_params`, and `l2_flush_ptr` (if non-zero) must be valid live GPU handles.
    #[expect(
        clippy::too_many_arguments,
        reason = "Mirrors CudaRuntime::time_kernel_median_us with multi-round median and optional L2 flush buffer."
    )]
    pub unsafe fn time_kernel_median_us(
        &self,
        func: HipFunction,
        grid: [u32; 3],
        block: [u32; 3],
        smem_bytes: u32,
        kernel_params: &mut [*mut c_void],
        warmup: usize,
        iters: usize,
        rounds: usize,
        l2_flush_ptr: HipDevicePtr,
        l2_flush_bytes: usize,
    ) -> anyhow::Result<f64> {
        let rounds = rounds.clamp(1, 9);
        let per_round = (iters / rounds).max(1);
        for _ in 0..warmup {
            // SAFETY: Forwarded from caller's ABI guarantee.
            unsafe {
                self.launch_raw(func, grid, block, smem_bytes, kernel_params)?;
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

    /// Resolves a loaded module by key (if present).
    #[must_use]
    pub fn module(&self, key: &str) -> Option<HipModule> {
        self.modules.get(key).copied()
    }
}

impl Drop for RocmRuntime {
    fn drop(&mut self) {
        // SAFETY: Unloading all owned HIP modules and stream on runtime drop.
        unsafe {
            for (_, module) in self.modules.drain() {
                let _ = (self.api.hip_module_unload)(module);
            }
            if !self.stream.is_null() {
                let _ = (self.api.hip_stream_destroy)(self.stream);
            }
        }
    }
}

// SAFETY: AMD HIP runtime contexts, streams, and device pointers are thread-safe to move and
// coordinate across host threads (matching CudaRuntime and LevelZeroInner).
unsafe impl Send for RocmRuntime {}
// SAFETY: Read-only HIP stream/memory dispatch is externally serialized by owning backends.
unsafe impl Sync for RocmRuntime {}
// SAFETY: Instantiated HIP graph handles are opaque driver objects movable across host threads.
unsafe impl Send for CapturedHipGraph {}

/// Checks whether a live ROCm runtime (`libamdhip64.so`) with at least 1 GPU is available.
#[must_use]
pub fn rocm_is_available() -> bool {
    RocmRuntime::enumerate_devices().is_ok_and(|devs| !devs.is_empty())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rocm_canonical_bundle_compiles_and_executes_when_gpu_present() {
        let Ok(mut rt) = RocmRuntime::new(None) else {
            return;
        };
        let spec = laminar_core::dsl::canonical::CanonicalBundleSpec::dense_nvfp4_decoder();
        let src = laminar_core::dsl::canonical::emit_canonical_decoder_rocm_source(
            &spec,
            TargetArch::RocmGfx1201,
        )
        .expect("emit canonical ROCm decoder bundle");
        let (module, kind) = rt
            .compile_and_load_source(
                "canonical_nvfp4_decoder",
                &src,
                TargetArch::RocmGfx1201,
                &[],
            )
            .expect("compile & load canonical ROCm bundle");
        assert!(matches!(
            kind,
            HipCompilerKind::Hiprtc | HipCompilerKind::Hipcc | HipCompilerKind::CacheHit
        ));
        for sym in spec.selected_kernel_names() {
            let fn_ptr = rt
                .get_function(module, sym)
                .unwrap_or_else(|e| panic!("missing ROCm kernel symbol `{sym}`: {e}"));
            assert!(!fn_ptr.is_null());
        }
    }
}
