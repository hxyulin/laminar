//! C-ABI (`extern "C"`) entry points exported by `liblaminar_runtime.{dylib,so}` for
//! zero-build-chain in-process Python (`ctypes`) and C/C++ integration.

use std::ffi::{CStr, CString, c_char, c_int};

#[cfg(feature = "graph")]
use laminar_core::graph::{
    CompileModelOptions, GraphBackend as _, GraphInputs, ModelGraph, ReferenceCpuBackend,
    TensorData, TensorId, TrainConfig, build_training_graph, compile_model_graph, plan_memory,
};
use laminar_core::{
    TargetSpec,
    dsl::{KernelProgram, TargetArch},
};
#[cfg(feature = "graph")]
use serde::Deserialize;
use serde::Serialize;

use crate::{cache::KernelCache, comm::NcclLoader, cuda::CudaRuntime, metal::MetalRuntime};

fn to_c_string(s: String) -> *mut c_char {
    CString::new(s)
        .unwrap_or_else(|_| CString::new("{\"error\":\"interior nul\"}").expect("valid fallback"))
        .into_raw()
}

fn ok_json<T: Serialize>(val: &T) -> *mut c_char {
    match serde_json::to_string(val) {
        Ok(s) => to_c_string(s),
        Err(e) => err_json(&e.to_string()),
    }
}

fn err_json(msg: &str) -> *mut c_char {
    to_c_string(serde_json::json!({ "error": msg }).to_string())
}

/// Frees a heap-allocated C string returned by any `laminar_rt_*` function.
///
/// # Safety
/// `ptr` must have been returned by a `laminar_rt_*` function and not previously freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn laminar_rt_free_string(ptr: *mut c_char) {
    if !ptr.is_null() {
        // SAFETY: `ptr` was allocated via `CString::into_raw`.
        unsafe {
            let _ = CString::from_raw(ptr);
        }
    }
}

/// Returns a JSON object describing runtime version and detected accelerator availability.
#[unsafe(no_mangle)]
pub extern "C" fn laminar_rt_capabilities() -> *mut c_char {
    let cache_ok = KernelCache::default_dir().ok();
    let cuda = CudaRuntime::is_available();
    let metal = cache_ok.as_ref().is_some_and(MetalRuntime::is_available);
    let nccl_ver = NcclLoader::try_load().ok().and_then(|n| n.version().ok());
    let local = TargetSpec::detect_local();
    ok_json(&serde_json::json!({
        "version": env!("CARGO_PKG_VERSION"),
        "cuda_available": cuda,
        "metal_available": metal,
        "nccl_version": nccl_ver,
        "local_arch": format!("{:?}", local.arch),
        "cache_dir": cache_ok.map(|c| c.root().display().to_string()),
    }))
}

/// Compiles a `KernelProgram` JSON string for `arch_name` (`cuda-sm89`, `cuda-sm120`, `metal`, `vulkan`, `cpu`)
/// and returns emitted source + entry symbol JSON.
///
/// # Safety
/// `program_json` and `arch_name` must be valid NUL-terminated UTF-8 C strings.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn laminar_rt_emit_kernel_json(
    program_json: *const c_char,
    arch_name: *const c_char,
) -> *mut c_char {
    if program_json.is_null() || arch_name.is_null() {
        return err_json("null argument");
    }
    // SAFETY: Caller guarantees valid NUL-terminated C strings.
    let (Ok(p_str), Ok(a_str)) = (
        unsafe { CStr::from_ptr(program_json) }.to_str(),
        unsafe { CStr::from_ptr(arch_name) }.to_str(),
    ) else {
        return err_json("invalid utf-8");
    };
    let program: KernelProgram = match serde_json::from_str(p_str) {
        Ok(p) => p,
        Err(e) => return err_json(&format!("invalid KernelProgram JSON: {e}")),
    };
    let arch = match a_str {
        "cuda-sm75" | "sm_75" => TargetArch::CudaSm75,
        "cuda-sm80" | "sm_80" => TargetArch::CudaSm80,
        "cuda-sm86" | "sm_86" => TargetArch::CudaSm86,
        "cuda-sm89" | "sm_89" => TargetArch::CudaSm89,
        "cuda-sm90" | "cuda-sm90a" | "sm_90" | "sm_90a" => TargetArch::CudaSm90a,
        "cuda-sm100" | "cuda-sm100a" | "sm_100" | "sm_100a" | "b200" | "gb200" | "b300" => {
            TargetArch::CudaSm100a
        }
        "cuda-sm120" | "cuda-sm120a" | "sm_120a" | "cuda" => TargetArch::CudaSm120a,
        "cuda-sm121" | "cuda-sm121a" | "sm_121a" | "sm_121" => TargetArch::CudaSm121a,
        "rocm" | "rocm-gfx1201" | "gfx1201" | "hip" => TargetArch::RocmGfx1201,
        "metal" => TargetArch::Metal,
        "vulkan" => TargetArch::VulkanCoopMat,
        "level-zero" | "level_zero" | "l0" => TargetArch::LevelZero,
        "webgpu" | "wgpu" | "wgsl" => TargetArch::WebGpu,
        "webgl" | "webgl2" | "gles3" => TargetArch::WebGl2,
        "cpu" | "neon" => TargetArch::CpuNeon,
        "avx512" => TargetArch::CpuAvx512,
        "avx2" => TargetArch::CpuAvx2,
        other => return err_json(&format!("unknown arch {other:?}")),
    };
    match program.emit(arch) {
        Ok(emitted) => ok_json(&serde_json::json!({
            "entry_symbol": emitted.entry_symbol,
            "file_ext": emitted.file_ext,
            "source": emitted.source,
            "grid_dims": emitted.launch_grid,
            "compile_flags": emitted.compile_flags,
        })),
        Err(e) => err_json(&e.to_string()),
    }
}

#[cfg(feature = "graph")]
#[derive(Deserialize)]
struct EvalRequest {
    graph: ModelGraph,
    batch: usize,
    seq_len: usize,
    #[serde(default)]
    inputs_f32: std::collections::HashMap<u32, Vec<f32>>,
    #[serde(default)]
    inputs_u32: std::collections::HashMap<u32, Vec<u32>>,
    #[serde(default)]
    weights: std::collections::HashMap<String, Vec<f32>>,
    #[serde(default)]
    optimizer_states: std::collections::HashMap<String, Vec<f32>>,
}

/// Evaluates a `ModelGraph` in-process on `ReferenceCpuBackend` (no subprocess overhead!).
///
/// # Safety
/// `req_json` must be a valid NUL-terminated UTF-8 C string.
#[cfg(feature = "graph")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn laminar_rt_eval_graph_json(req_json: *const c_char) -> *mut c_char {
    if req_json.is_null() {
        return err_json("null req_json");
    }
    // SAFETY: Caller guarantees valid NUL-terminated string.
    let Ok(s) = unsafe { CStr::from_ptr(req_json) }.to_str() else {
        return err_json("invalid utf-8");
    };
    let req: EvalRequest = match serde_json::from_str(s) {
        Ok(r) => r,
        Err(e) => return err_json(&format!("invalid EvalRequest JSON: {e}")),
    };
    let plan = match plan_memory(&req.graph, req.batch, req.seq_len, 0) {
        Ok(p) => p,
        Err(e) => return err_json(&e.to_string()),
    };
    let mut tensors = std::collections::HashMap::new();
    for (id, data) in req.inputs_f32 {
        tensors.insert(TensorId(id), TensorData::F32(data));
    }
    for (id, data) in req.inputs_u32 {
        tensors.insert(TensorId(id), TensorData::U32(data));
    }
    let inputs = GraphInputs {
        batch: req.batch,
        seq_len: req.seq_len,
        tensors,
        weights: req.weights,
        optimizer_states: req.optimizer_states,
    };
    let mut backend = ReferenceCpuBackend::new();
    match backend.execute(&req.graph, &plan, &inputs) {
        Ok(outputs) => {
            let mut f32_map = std::collections::BTreeMap::new();
            let mut u32_map = std::collections::BTreeMap::new();
            for (tid, data) in outputs.tensors {
                match data {
                    TensorData::F32(v) => {
                        f32_map.insert(tid.0, v);
                    }
                    TensorData::U32(v) => {
                        u32_map.insert(tid.0, v);
                    }
                    TensorData::I32(v) => {
                        u32_map.insert(tid.0, v.into_iter().map(i32::cast_unsigned).collect());
                    }
                }
            }
            ok_json(&serde_json::json!({
                "outputs_f32": f32_map,
                "outputs_u32": u32_map,
            }))
        }
        Err(e) => err_json(&e.to_string()),
    }
}

#[cfg(feature = "graph")]
#[derive(Deserialize)]
struct CompileGraphReq {
    graph: ModelGraph,
    #[serde(default)]
    batch: Option<usize>,
    #[serde(default)]
    seq_len: Option<usize>,
    #[serde(default)]
    target: Option<String>,
    #[serde(default)]
    train: Option<TrainConfig>,
    #[serde(default)]
    loss_tensor: Option<u32>,
}

/// Compiles a `ModelGraph` (inference or training) in-process, returning the compiled plan JSON.
///
/// # Safety
/// `req_json` must be a valid NUL-terminated UTF-8 C string.
#[cfg(feature = "graph")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn laminar_rt_compile_graph_json(req_json: *const c_char) -> *mut c_char {
    if req_json.is_null() {
        return err_json("null req_json");
    }
    // SAFETY: Caller guarantees valid NUL-terminated string.
    let Ok(s) = unsafe { CStr::from_ptr(req_json) }.to_str() else {
        return err_json("invalid utf-8");
    };
    let req: CompileGraphReq = match serde_json::from_str(s) {
        Ok(r) => r,
        Err(e) => return err_json(&format!("invalid CompileGraphReq JSON: {e}")),
    };
    let target = match req.target.as_deref() {
        None | Some("local" | "auto") => TargetSpec::detect_local(),
        Some(preset) => match TargetSpec::from_preset(preset) {
            Some(t) => t,
            None => return err_json(&format!("unknown target preset {preset:?}")),
        },
    };
    let opts = CompileModelOptions {
        batch: req.batch.unwrap_or(1),
        seq_len: req.seq_len.unwrap_or(128),
        ..CompileModelOptions::default()
    };
    if let (Some(train_cfg), Some(loss_id)) = (req.train, req.loss_tensor) {
        match build_training_graph(&req.graph, TensorId(loss_id), &train_cfg, Some(&target)) {
            Ok(training) => match compile_model_graph(&training.graph, &target, opts) {
                Ok(compiled) => ok_json(&serde_json::json!({
                    "training": training,
                    "compiled": compiled,
                })),
                Err(e) => err_json(&e.to_string()),
            },
            Err(e) => err_json(&e.to_string()),
        }
    } else {
        match compile_model_graph(&req.graph, &target, opts) {
            Ok(compiled) => ok_json(&compiled),
            Err(e) => err_json(&e.to_string()),
        }
    }
}

/// Compiles CUDA C++ source to a cached `.cubin` file and returns `{"cubin_path": "..."}`.
///
/// # Safety
/// `source` and `arch_name` must be valid NUL-terminated UTF-8 C strings.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn laminar_rt_cuda_compile_cubin(
    source: *const c_char,
    arch_name: *const c_char,
) -> *mut c_char {
    if source.is_null() || arch_name.is_null() {
        return err_json("null argument");
    }
    // SAFETY: Caller guarantees valid NUL-terminated strings.
    let (Ok(src), Ok(arch_s)) = (
        unsafe { CStr::from_ptr(source) }.to_str(),
        unsafe { CStr::from_ptr(arch_name) }.to_str(),
    ) else {
        return err_json("invalid utf-8");
    };
    let arch = match arch_s {
        "sm_75" | "cuda-sm75" => TargetArch::CudaSm75,
        "sm_80" | "cuda-sm80" => TargetArch::CudaSm80,
        "sm_86" | "cuda-sm86" => TargetArch::CudaSm86,
        "sm_89" | "cuda-sm89" => TargetArch::CudaSm89,
        "sm_90" | "sm_90a" | "cuda-sm90" | "cuda-sm90a" => TargetArch::CudaSm90a,
        "sm_100" | "sm_100a" | "cuda-sm100" | "cuda-sm100a" => TargetArch::CudaSm100a,
        "sm_120a" | "cuda-sm120" | "cuda-sm120a" => TargetArch::CudaSm120a,
        "sm_121a" | "sm_121" | "cuda-sm121" | "cuda-sm121a" => TargetArch::CudaSm121a,
        other => return err_json(&format!("unsupported CUDA arch {other:?}")),
    };
    let cache = match KernelCache::default_dir() {
        Ok(c) => c,
        Err(e) => return err_json(&e.to_string()),
    };
    match crate::cuda::compile_cubin_cached(&cache, src, arch) {
        Ok(path) => ok_json(&serde_json::json!({ "cubin_path": path.display().to_string() })),
        Err(e) => err_json(&e.to_string()),
    }
}

/// Returns `1` if CUDA is available, `0` otherwise.
#[unsafe(no_mangle)]
pub extern "C" fn laminar_rt_cuda_available() -> c_int {
    c_int::from(CudaRuntime::is_available())
}

/// Returns `1` if Metal is available, `0` otherwise.
#[unsafe(no_mangle)]
pub extern "C" fn laminar_rt_metal_available() -> c_int {
    let ok = KernelCache::default_dir().is_ok_and(|c| MetalRuntime::is_available(&c));
    c_int::from(ok)
}
