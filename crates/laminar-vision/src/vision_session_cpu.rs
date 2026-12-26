//! High-level, 100% safe-API multi-threaded CPU SIMD vision sessions (`ProposalFpnCpuSession`
//! and `KeypointRefinerCpuSession`) powered by Laminar's C++20 `AVX2 + FMA + AVX-VNNI` / `NEON`
//! kernel compiler and disk cache (`~/.cache/laminar`).
//!
//! Supported models:
//! - **`ProposalFpnCpuSession`**: loads P3/P4 FPN `.onnx` models (`3×3 s=2` or `6×6 s=4` stem),
//!   fuses `u8` BGR bilinear letterbox resize + stem Conv, and runs either FP32 (`AVX2+FMA` /
//!   `NEON`) or INT8 (`AVX-VNNI` `_mm256_dpbusd_epi32` with per-channel symmetric `i8` weights,
//!   keeping stem and final 5-ch head convs in FP32) inside a single `#pragma omp parallel` region.
//! - **`KeypointRefinerCpuSession`**: loads 2-frame `PatchKeypointNet` `.onnx` models (v2
//!   `GapGmpMlp` and v3 `MaskedPool`), fusing `WarpAffineCropCpu` + FP32 SIMD backbone + 2D DSNT
//!   soft-argmax + semantic MLP in a single OpenMP parallel region with exact active-batch sizing.

use std::{
    collections::HashMap,
    fmt,
    path::Path,
    sync::{Arc, OnceLock},
};

use anyhow::{Context as _, anyhow, ensure};
use laminar_runtime::{CompiledCpuKernel, CpuSimdRuntime, KernelCache};

use crate::{
    CpuVisionOpKind, KeypointHeadKind, KeypointRefinerL0Config, KeypointRefinerOutput,
    LaminarCpuOp, ProposalFpnOutput, ProposalFpnPrecision, VisionDType, VisionKernelSpec,
    emit_cpu_vision_library, pack_weights_oihw_to_cpu_f32_oc8,
    pack_weights_oihw_to_cpu_vnni_oc16_ic4,
    vision_onnx_l0::parse_onnx_file,
    vision_session_l0::{
        FpnOp, FpnParsedGraph, ParsedOp, TensorShape, calibrate_fpn_tensor_max_nchw,
        extract_calibration_nchw_from_bgr, load_fpn_quant_scales_json, parse_keypoint_refiner_dag,
        parse_proposal_fpn_dag, quantize_weights_per_channel_i8,
        synthetic_calibration_nchw_144x192,
    },
};

type RunGraphFn = unsafe extern "C" fn(*const LaminarCpuOp, i32, i32);
type MemcpyParFn = unsafe extern "C" fn(*mut u8, *const u8, usize, i32);
type TopologyFn = unsafe extern "C" fn(*mut i32, *mut i32) -> i32;
type IsaFlagsFn = unsafe extern "C" fn() -> i32;

struct SharedCpuVisionLib {
    _kernel: CompiledCpuKernel,
    run_graph: RunGraphFn,
    memcpy_par: MemcpyParFn,
    isa_flags: i32,
    pcores: usize,
    ecores: usize,
}

// SAFETY: Compiled shared library holds immutable code pointers safe to invoke across threads.
unsafe impl Send for SharedCpuVisionLib {}
// SAFETY: Compiled shared library holds immutable code pointers safe to invoke across threads.
unsafe impl Sync for SharedCpuVisionLib {}

static SHARED_CPU_VISION_LIB: OnceLock<Arc<SharedCpuVisionLib>> = OnceLock::new();
static SHARED_CPU_VISION_INIT_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn load_cpu_vision_lib() -> anyhow::Result<Arc<SharedCpuVisionLib>> {
    if let Some(lib) = SHARED_CPU_VISION_LIB.get() {
        return Ok(Arc::clone(lib));
    }
    let _guard = SHARED_CPU_VISION_INIT_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(lib) = SHARED_CPU_VISION_LIB.get() {
        return Ok(Arc::clone(lib));
    }
    let cache = KernelCache::default_dir()?;
    let rt = CpuSimdRuntime::detect_local(cache);
    let arch = if cfg!(target_arch = "aarch64") {
        laminar_core::dsl::TargetArch::CpuNeon
    } else {
        laminar_core::dsl::TargetArch::CpuAvx2
    };
    let emitted = emit_cpu_vision_library(arch);
    let compiled = rt
        .compile_emitted(&emitted)
        .context("compile Laminar C++20 CPU SIMD vision library")?;
    let run_sym = compiled.symbol_ptr()?;
    let copy_sym = compiled.lookup("laminar_cpu_vision_memcpy")?;
    let topo_sym = compiled.lookup("laminar_cpu_vision_topology")?;
    let isa_sym = compiled.lookup("laminar_cpu_vision_isa_flags")?;
    // SAFETY: Symbols were emitted by `emit_cpu_vision_library` with matching `extern "C"` ABIs.
    let run_graph: RunGraphFn = unsafe { std::mem::transmute(run_sym) };
    // SAFETY: `laminar_cpu_vision_memcpy` has matching `extern "C"` ABI.
    let memcpy_par: MemcpyParFn = unsafe { std::mem::transmute(copy_sym) };
    // SAFETY: `laminar_cpu_vision_topology` has matching `extern "C"` ABI.
    let topo_fn: TopologyFn = unsafe { std::mem::transmute(topo_sym) };
    // SAFETY: `laminar_cpu_vision_isa_flags` returns `i32` taking no arguments.
    let isa_fn: IsaFlagsFn = unsafe { std::mem::transmute(isa_sym) };
    // SAFETY: Pure read-only ISA feature bitmask & topology queries.
    let isa_flags = unsafe { isa_fn() };
    let mut p_i32 = 1i32;
    let mut e_i32 = 0i32;
    // SAFETY: Valid mutable stack pointers passed to `laminar_cpu_vision_topology`.
    let _ = unsafe { topo_fn(&raw mut p_i32, &raw mut e_i32) };
    let shared = Arc::new(SharedCpuVisionLib {
        _kernel: compiled,
        run_graph,
        memcpy_par,
        isa_flags,
        pcores: usize::try_from(p_i32.max(1)).unwrap_or(1),
        ecores: usize::try_from(e_i32.max(0)).unwrap_or(0),
    });
    let _ = SHARED_CPU_VISION_LIB.set(Arc::clone(&shared));
    Ok(shared)
}

/// Decodes the host CPU SIMD feature bitmask reported by the compiled C++20 vision library.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "represents independent CPU ISA feature flags (AVX2, FMA, AVX-VNNI, NEON, OpenMP)"
)]
pub struct CpuVisionIsaInfo {
    pub avx2: bool,
    pub fma: bool,
    pub avx_vnni: bool,
    pub neon: bool,
    pub openmp: bool,
}

impl CpuVisionIsaInfo {
    fn from_flags(f: i32) -> Self {
        Self {
            avx2: (f & 1) != 0,
            fma: (f & 2) != 0,
            avx_vnni: (f & 4) != 0,
            neon: (f & 8) != 0,
            openmp: (f & 16) != 0,
        }
    }
}

fn resolve_cpu_threads(requested: usize, lib: &SharedCpuVisionLib) -> usize {
    let phys = (lib.pcores + lib.ecores).max(1);
    if requested > 0 {
        return requested.min(phys);
    }
    phys
}

fn pad_bias(b: &[f32], align: usize) -> Vec<f32> {
    let n = b.len().div_ceil(align) * align;
    let mut out = vec![0.0_f32; n];
    out[..b.len()].copy_from_slice(b);
    out
}

// ============================================================================
// ProposalFpnCpuSession
// ============================================================================

/// Configuration for [`ProposalFpnCpuSession`].
#[derive(Clone, Copy, Debug)]
pub struct ProposalFpnCpuConfig {
    /// Source camera frame width (e.g. `1440`).
    pub frame_width: usize,
    /// Source camera frame height (e.g. `1080`).
    pub frame_height: usize,
    /// Constant letterbox pad value in `[0, 255]` (default `114`).
    pub pad_value: u8,
    /// Precision: `ProposalFpnPrecision::Fp32` (AVX2+FMA / NEON) or `Int8Dp4a` (AVX-VNNI INT8).
    pub precision: ProposalFpnPrecision,
    /// OpenMP thread count (`0` = automatic runtime default).
    pub num_threads: usize,
}

impl ProposalFpnCpuConfig {
    /// Production default for a given camera frame size: AVX-VNNI INT8, pad `114`, auto threads.
    #[must_use]
    pub const fn for_frame(frame_width: usize, frame_height: usize) -> Self {
        Self {
            frame_width,
            frame_height,
            pad_value: 114,
            precision: ProposalFpnPrecision::Int8Dp4a,
            num_threads: 0,
        }
    }
}

/// Static metadata for a compiled [`ProposalFpnCpuSession`].
#[derive(Clone, Debug)]
pub struct ProposalFpnCpuStats {
    pub frame_width: usize,
    pub frame_height: usize,
    pub model_width: usize,
    pub model_height: usize,
    pub letterbox_scale: f32,
    pub p3_shape: [usize; 3],
    pub p4_shape: [usize; 3],
    pub p5_shape: Option<[usize; 3]>,
    pub precision: ProposalFpnPrecision,
    pub conv_layers: usize,
    pub arena_bytes: usize,
    pub weight_bytes: usize,
    pub isa: CpuVisionIsaInfo,
    pub num_threads: usize,
}

struct CpuInt8ConvScaleMeta {
    op_idx: usize,
    in_name: String,
    out_name: String,
    res_name: Option<String>,
    w_scale: Vec<f32>,
    scale_vec_idx: usize,
}

struct CpuInt8UpsampleScaleMeta {
    op_idx: usize,
    low_name: String,
    lat_name: String,
    out_name: String,
}

struct CpuInt8ScaleState {
    stem_op_idx: usize,
    stem_out_name: String,
    convs: Vec<CpuInt8ConvScaleMeta>,
    upsamples: Vec<CpuInt8UpsampleScaleMeta>,
    heads: Vec<(usize, String)>, // (op_idx, input_tensor_name)
}

/// Multi-threaded Laminar CPU SIMD session for P3/P4 FPN proposal detection (`AVX2 + FMA` FP32,
/// `AVX-VNNI` INT8, or Apple Silicon `NEON`).
pub struct ProposalFpnCpuSession {
    lib: Arc<SharedCpuVisionLib>,
    stats: ProposalFpnCpuStats,
    parsed: FpnParsedGraph,
    is_int8: bool,

    // Backing buffers kept alive for raw pointers in `ops_bgr` / `ops_nchw`.
    _weights_f32: Vec<Vec<f32>>,
    _weights_i8: Vec<Vec<i8>>,
    _biases: Vec<Vec<f32>>,
    scale_vecs: Vec<Vec<f32>>,
    int8_meta: Option<CpuInt8ScaleState>,

    arena: Vec<u8>,
    p3_out: Vec<f32>,
    p4_out: Vec<f32>,
    p5_out: Option<Vec<f32>>,
    ops_bgr: Vec<LaminarCpuOp>,
    ops_nchw: Vec<LaminarCpuOp>,
}

// SAFETY: `ProposalFpnCpuSession` owns all backing Vecs referenced by its internal op descriptors
// and only executes when exclusively borrowed (`&mut self`).
unsafe impl Send for ProposalFpnCpuSession {}

impl fmt::Debug for ProposalFpnCpuSession {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ProposalFpnCpuSession")
            .field("stats", &self.stats)
            .finish_non_exhaustive()
    }
}

impl ProposalFpnCpuSession {
    /// Loads a P3/P4 FPN `.onnx` model into a multi-threaded CPU SIMD session.
    #[expect(
        clippy::too_many_lines,
        clippy::items_after_statements,
        reason = "packs FP32 or AVX-VNNI INT8 weights, builds liveness arena, and populates pre-bound CPU op descriptors"
    )]
    pub fn from_onnx_file(
        onnx_path: impl AsRef<Path>,
        config: ProposalFpnCpuConfig,
    ) -> anyhow::Result<Self> {
        ensure!(
            config.frame_width > 0 && config.frame_height > 0,
            "frame dimensions must be non-zero"
        );
        let lib = load_cpu_vision_lib()?;
        let isa = CpuVisionIsaInfo::from_flags(lib.isa_flags);
        let onnx = parse_onnx_file(onnx_path.as_ref())?;
        let parsed = parse_proposal_fpn_dag(&onnx)?;

        let is_int8 = config.precision == ProposalFpnPrecision::Int8Dp4a;
        let scale_f64 = (parsed.model_w as f64 / config.frame_width as f64)
            .min(parsed.model_h as f64 / config.frame_height as f64);
        let letterbox_scale = scale_f64 as f32;

        let tensor_bytes = |sh: &TensorShape| -> usize {
            if is_int8 {
                sh.h * sh.w * (sh.ch.div_ceil(8) * 8)
            } else {
                sh.h * sh.w * (sh.ch.div_ceil(8) * 8) * 4
            }
        };

        let mut produced_at: HashMap<String, usize> = HashMap::new();
        let mut last_use: HashMap<String, usize> = HashMap::new();
        for (step, op) in parsed.ops.iter().enumerate() {
            match op {
                FpnOp::StemConv { output, .. } => {
                    produced_at.insert(output.clone(), step);
                }
                FpnOp::Conv {
                    input,
                    residual,
                    output,
                    ..
                } => {
                    last_use.insert(input.clone(), step);
                    if let Some(r) = residual {
                        last_use.insert(r.clone(), step);
                    }
                    produced_at.insert(output.clone(), step);
                }
                FpnOp::UpsampleAdd {
                    low, lat, output, ..
                } => {
                    last_use.insert(low.clone(), step);
                    last_use.insert(lat.clone(), step);
                    produced_at.insert(output.clone(), step);
                }
                FpnOp::Head1x1 { input, .. } => {
                    last_use.insert(input.clone(), step);
                }
            }
        }

        let mut intervals: Vec<(String, usize, usize, usize)> = produced_at
            .into_iter()
            .map(|(name, start)| {
                let end = last_use.get(&name).copied().unwrap_or(start);
                let sz = tensor_bytes(&parsed.shapes[&name]).div_ceil(64) * 64;
                (name, start, end, sz)
            })
            .collect();
        intervals.sort_by_key(|(_, start, _, _)| *start);

        let mut active: Vec<(usize, usize, usize)> = Vec::new();
        let mut tensor_offsets: HashMap<String, usize> = HashMap::new();
        let mut arena_bytes = 64usize;
        for (name, start, end, sz) in intervals {
            active.retain(|&(e, _, _)| e >= start);
            active.sort_by_key(|&(_, off, _)| off);
            let mut cand = 0usize;
            for &(_, off, len) in &active {
                if cand + sz <= off {
                    break;
                }
                cand = (off + len).div_ceil(64) * 64;
            }
            arena_bytes = arena_bytes.max(cand + sz);
            active.push((end, cand, sz));
            tensor_offsets.insert(name, cand);
        }

        let mut arena = vec![0u8; arena_bytes];
        let p3_len = parsed.p3_shape[0] * parsed.p3_shape[1] * parsed.p3_shape[2];
        let p4_len = parsed.p4_shape[0] * parsed.p4_shape[1] * parsed.p4_shape[2];
        let mut p3_out = vec![0.0_f32; p3_len];
        let mut p4_out = vec![0.0_f32; p4_len];
        let mut p5_out = parsed
            .p5_shape
            .map(|sh| vec![0.0_f32; sh[0] * sh[1] * sh[2]]);

        let init_max = if is_int8 {
            let synth = synthetic_calibration_nchw_144x192();
            calibrate_fpn_tensor_max_nchw(&parsed, &synth, 144, 192)
        } else {
            HashMap::new()
        };
        let get_act_max =
            |name: &str| -> f32 { (init_max.get(name).copied().unwrap_or(8.0) * 1.10).max(1e-3) };

        let mut weights_f32: Vec<Vec<f32>> = Vec::new();
        let mut weights_i8: Vec<Vec<i8>> = Vec::new();
        let mut biases: Vec<Vec<f32>> = Vec::new();
        let mut scale_vecs: Vec<Vec<f32>> = Vec::new();
        let mut weight_bytes = 0usize;
        let mut conv_layers = 0usize;

        // First pass: allocate all weight/bias/scale Vecs so their heap addresses stay stable.
        enum BackingIdx {
            Stem {
                w_f32: usize,
                b_idx: usize,
                w_i8: Option<usize>,
                sc_idx: Option<usize>,
            },
            ConvFp32 {
                w_f32: usize,
                b_idx: usize,
            },
            ConvInt8 {
                w_i8: usize,
                b_idx: usize,
                sc_idx: usize,
                w_scale: Vec<f32>,
            },
            Upsample,
            Head {
                w_f32: usize,
                b_idx: usize,
            },
        }
        let mut backings: Vec<BackingIdx> = Vec::with_capacity(parsed.ops.len());

        for op in &parsed.ops {
            match op {
                FpnOp::StemConv {
                    out_ch,
                    kernel_size,
                    weights,
                    bias,
                    ..
                } => {
                    let wp = pack_weights_oihw_to_cpu_f32_oc8(weights, *out_ch, 3, *kernel_size)?;
                    let bp = pad_bias(bias, 16);
                    weight_bytes += (wp.len() + bp.len()) * 4;
                    let w_f32 = weights_f32.len();
                    weights_f32.push(wp);
                    let b_idx = biases.len();
                    biases.push(bp);
                    let (w_i8, sc_idx) = if is_int8 {
                        let (w_q, w_scale) = quantize_weights_per_channel_i8(weights, *out_ch);
                        let wv =
                            pack_weights_oihw_to_cpu_vnni_oc16_ic4(&w_q, *out_ch, 3, *kernel_size)?;
                        let mut sc = vec![0.0_f32; out_ch.div_ceil(16) * 16];
                        for (c, &ws) in w_scale.iter().enumerate() {
                            // Input RGB0 pixels are exact u8 [0..255], representing x_f32 * 255.0.
                            sc[c] = ws / 255.0_f32;
                        }
                        weight_bytes += wv.len();
                        let wi = weights_i8.len();
                        weights_i8.push(wv);
                        let si = scale_vecs.len();
                        scale_vecs.push(sc);
                        (Some(wi), Some(si))
                    } else {
                        (None, None)
                    };
                    conv_layers += 1;
                    backings.push(BackingIdx::Stem {
                        w_f32,
                        b_idx,
                        w_i8,
                        sc_idx,
                    });
                }
                FpnOp::Conv {
                    in_ch,
                    out_ch,
                    kernel_size,
                    input,
                    weights,
                    bias,
                    ..
                } => {
                    conv_layers += 1;
                    if is_int8 {
                        let (w_q, w_scale) = quantize_weights_per_channel_i8(weights, *out_ch);
                        let wp = pack_weights_oihw_to_cpu_vnni_oc16_ic4(
                            &w_q,
                            *out_ch,
                            *in_ch,
                            *kernel_size,
                        )?;
                        let bp = pad_bias(bias, 16);
                        let in_sc = get_act_max(input) / 255.0_f32;
                        let mut sc = vec![0.0_f32; out_ch.div_ceil(16) * 16];
                        for (c, &ws) in w_scale.iter().enumerate() {
                            sc[c] = in_sc * ws;
                        }
                        weight_bytes += wp.len() + bp.len() * 4;
                        let w_i8 = weights_i8.len();
                        weights_i8.push(wp);
                        let b_idx = biases.len();
                        biases.push(bp);
                        let sc_idx = scale_vecs.len();
                        scale_vecs.push(sc);
                        backings.push(BackingIdx::ConvInt8 {
                            w_i8,
                            b_idx,
                            sc_idx,
                            w_scale,
                        });
                    } else {
                        let wp = pack_weights_oihw_to_cpu_f32_oc8(
                            weights,
                            *out_ch,
                            *in_ch,
                            *kernel_size,
                        )?;
                        let bp = pad_bias(bias, 8);
                        weight_bytes += (wp.len() + bp.len()) * 4;
                        let w_f32 = weights_f32.len();
                        weights_f32.push(wp);
                        let b_idx = biases.len();
                        biases.push(bp);
                        backings.push(BackingIdx::ConvFp32 { w_f32, b_idx });
                    }
                }
                FpnOp::UpsampleAdd { .. } => {
                    backings.push(BackingIdx::Upsample);
                }
                FpnOp::Head1x1 { weights, bias, .. } => {
                    weight_bytes += (weights.len() + bias.len()) * 4;
                    let w_f32 = weights_f32.len();
                    weights_f32.push(weights.clone());
                    let b_idx = biases.len();
                    biases.push(bias.clone());
                    conv_layers += 1;
                    backings.push(BackingIdx::Head { w_f32, b_idx });
                }
            }
        }

        // Second pass: build LaminarCpuOp tables bound to the stable heap pointers.
        let arena_base = arena.as_mut_ptr();
        let mut ops_bgr: Vec<LaminarCpuOp> = Vec::with_capacity(parsed.ops.len());
        let mut ops_nchw: Vec<LaminarCpuOp> = Vec::with_capacity(parsed.ops.len());

        let mut stem_op_idx = 0usize;
        let mut stem_out_name = String::new();
        let mut int8_convs: Vec<CpuInt8ConvScaleMeta> = Vec::new();
        let mut int8_upsamples: Vec<CpuInt8UpsampleScaleMeta> = Vec::new();
        let mut int8_heads: Vec<(usize, String)> = Vec::new();

        for (step, (op, backing)) in parsed.ops.iter().zip(backings).enumerate() {
            match (op, backing) {
                (
                    FpnOp::StemConv {
                        out_ch,
                        in_h,
                        in_w,
                        kernel_size,
                        stride,
                        pad,
                        relu,
                        output,
                        ..
                    },
                    BackingIdx::Stem {
                        w_f32,
                        b_idx,
                        w_i8,
                        sc_idx,
                    },
                ) => {
                    let out_sh = &parsed.shapes[output];
                    let out_off = tensor_offsets[output];
                    let inv_out = if is_int8 {
                        stem_op_idx = step;
                        stem_out_name.clone_from(output);
                        255.0_f32 / get_act_max(output)
                    } else {
                        1.0
                    };
                    // SAFETY: `out_off` is within `arena`.
                    let out_ptr = unsafe { arena_base.add(out_off) };
                    let (bgr_kind, bgr_w_ptr, bgr_sc_ptr) =
                        if let (Some(wi), Some(si)) = (w_i8, sc_idx) {
                            (
                                CpuVisionOpKind::BgrLetterboxStemVnniU8 as i32,
                                weights_i8[wi].as_ptr().cast::<u8>(),
                                scale_vecs[si].as_ptr(),
                            )
                        } else {
                            (
                                CpuVisionOpKind::BgrLetterboxStemFp32 as i32,
                                weights_f32[w_f32].as_ptr().cast::<u8>(),
                                std::ptr::null(),
                            )
                        };
                    let bgr_op = LaminarCpuOp {
                        kind: bgr_kind,
                        batch: 1,
                        in_ch: 3,
                        out_ch: i32::try_from(*out_ch)?,
                        in_h: i32::try_from(*in_h)?,
                        in_w: i32::try_from(*in_w)?,
                        out_h: i32::try_from(out_sh.h)?,
                        out_w: i32::try_from(out_sh.w)?,
                        kernel_size: i32::try_from(*kernel_size)?,
                        stride: i32::try_from(*stride)?,
                        pad: i32::try_from(*pad)?,
                        relu: i32::from(*relu),
                        extra0: i32::try_from(config.frame_height)?,
                        extra1: i32::try_from(config.frame_width)?,
                        extra2: i32::from(config.pad_value),
                        scale0: inv_out,
                        w_ptr: bgr_w_ptr,
                        b_ptr: biases[b_idx].as_ptr(),
                        scale_ptr: bgr_sc_ptr,
                        out_ptr,
                        ..LaminarCpuOp::default()
                    };
                    let mut nchw_op = bgr_op;
                    nchw_op.kind = if is_int8 {
                        CpuVisionOpKind::NchwStemU8 as i32
                    } else {
                        CpuVisionOpKind::NchwStemFp32 as i32
                    };
                    nchw_op.w_ptr = weights_f32[w_f32].as_ptr().cast::<u8>();
                    nchw_op.scale_ptr = std::ptr::null();
                    ops_bgr.push(bgr_op);
                    ops_nchw.push(nchw_op);
                }
                (
                    FpnOp::Conv {
                        in_ch,
                        out_ch,
                        in_h,
                        in_w,
                        kernel_size,
                        stride,
                        pad,
                        relu,
                        input,
                        residual,
                        output,
                        ..
                    },
                    BackingIdx::ConvFp32 { w_f32, b_idx },
                ) => {
                    let out_sh = &parsed.shapes[output];
                    let in_off = tensor_offsets[input];
                    let out_off = tensor_offsets[output];
                    // SAFETY: offsets are inside `arena`.
                    let in_ptr = unsafe { arena_base.add(in_off) }.cast_const();
                    // SAFETY: offsets are inside `arena`.
                    let out_ptr = unsafe { arena_base.add(out_off) };
                    let res_ptr = residual.as_ref().map_or(std::ptr::null(), |r| {
                        // SAFETY: offset is inside `arena`.
                        unsafe { arena_base.add(tensor_offsets[r]) }.cast_const()
                    });
                    let desc = LaminarCpuOp {
                        kind: CpuVisionOpKind::Conv2dFp32 as i32,
                        batch: 1,
                        in_ch: i32::try_from(*in_ch)?,
                        out_ch: i32::try_from(*out_ch)?,
                        in_h: i32::try_from(*in_h)?,
                        in_w: i32::try_from(*in_w)?,
                        out_h: i32::try_from(out_sh.h)?,
                        out_w: i32::try_from(out_sh.w)?,
                        kernel_size: i32::try_from(*kernel_size)?,
                        stride: i32::try_from(*stride)?,
                        pad: i32::try_from(*pad)?,
                        relu: i32::from(*relu),
                        has_residual: i32::from(residual.is_some()),
                        in_ptr,
                        res_ptr,
                        w_ptr: weights_f32[w_f32].as_ptr().cast::<u8>(),
                        b_ptr: biases[b_idx].as_ptr(),
                        out_ptr,
                        ..LaminarCpuOp::default()
                    };
                    ops_bgr.push(desc);
                    ops_nchw.push(desc);
                }
                (
                    FpnOp::Conv {
                        in_ch,
                        out_ch,
                        in_h,
                        in_w,
                        kernel_size,
                        stride,
                        pad,
                        relu,
                        input,
                        residual,
                        output,
                        ..
                    },
                    BackingIdx::ConvInt8 {
                        w_i8,
                        b_idx,
                        sc_idx,
                        w_scale,
                    },
                ) => {
                    let out_sh = &parsed.shapes[output];
                    let in_off = tensor_offsets[input];
                    let out_off = tensor_offsets[output];
                    // SAFETY: offsets are inside `arena`.
                    let in_ptr = unsafe { arena_base.add(in_off) }.cast_const();
                    // SAFETY: offsets are inside `arena`.
                    let out_ptr = unsafe { arena_base.add(out_off) };
                    let (res_ptr, res_sc) = if let Some(r) = residual {
                        (
                            // SAFETY: offset is inside `arena`.
                            unsafe { arena_base.add(tensor_offsets[r]) }.cast_const(),
                            get_act_max(r) / 255.0_f32,
                        )
                    } else {
                        (std::ptr::null(), 1.0)
                    };
                    let inv_out = 255.0_f32 / get_act_max(output);
                    int8_convs.push(CpuInt8ConvScaleMeta {
                        op_idx: step,
                        in_name: input.clone(),
                        out_name: output.clone(),
                        res_name: residual.clone(),
                        w_scale,
                        scale_vec_idx: sc_idx,
                    });
                    let desc = LaminarCpuOp {
                        kind: CpuVisionOpKind::Conv2dVnniU8 as i32,
                        batch: 1,
                        in_ch: i32::try_from(*in_ch)?,
                        out_ch: i32::try_from(*out_ch)?,
                        in_h: i32::try_from(*in_h)?,
                        in_w: i32::try_from(*in_w)?,
                        out_h: i32::try_from(out_sh.h)?,
                        out_w: i32::try_from(out_sh.w)?,
                        kernel_size: i32::try_from(*kernel_size)?,
                        stride: i32::try_from(*stride)?,
                        pad: i32::try_from(*pad)?,
                        relu: i32::from(*relu),
                        has_residual: i32::from(residual.is_some()),
                        scale0: inv_out,
                        scale1: res_sc,
                        in_ptr,
                        res_ptr,
                        w_ptr: weights_i8[w_i8].as_ptr().cast::<u8>(),
                        b_ptr: biases[b_idx].as_ptr(),
                        scale_ptr: scale_vecs[sc_idx].as_ptr(),
                        out_ptr,
                        ..LaminarCpuOp::default()
                    };
                    ops_bgr.push(desc);
                    ops_nchw.push(desc);
                }
                (
                    FpnOp::UpsampleAdd {
                        channels,
                        in_h,
                        in_w,
                        low,
                        lat,
                        output,
                    },
                    BackingIdx::Upsample,
                ) => {
                    let out_sh = &parsed.shapes[output];
                    // SAFETY: offsets are inside `arena`.
                    let in_ptr = unsafe { arena_base.add(tensor_offsets[low]) }.cast_const();
                    // SAFETY: offsets are inside `arena`.
                    let res_ptr = unsafe { arena_base.add(tensor_offsets[lat]) }.cast_const();
                    // SAFETY: offsets are inside `arena`.
                    let out_ptr = unsafe { arena_base.add(tensor_offsets[output]) };
                    let (s0, s1, s2) = if is_int8 {
                        int8_upsamples.push(CpuInt8UpsampleScaleMeta {
                            op_idx: step,
                            low_name: low.clone(),
                            lat_name: lat.clone(),
                            out_name: output.clone(),
                        });
                        (
                            get_act_max(low) / 255.0_f32,
                            get_act_max(lat) / 255.0_f32,
                            255.0_f32 / get_act_max(output),
                        )
                    } else {
                        (1.0, 1.0, 1.0)
                    };
                    let desc = LaminarCpuOp {
                        kind: if is_int8 {
                            CpuVisionOpKind::BilinearUpsampleAddU8 as i32
                        } else {
                            CpuVisionOpKind::BilinearUpsampleAddFp32 as i32
                        },
                        batch: 1,
                        in_ch: i32::try_from(*channels)?,
                        out_ch: i32::try_from(*channels)?,
                        in_h: i32::try_from(*in_h)?,
                        in_w: i32::try_from(*in_w)?,
                        out_h: i32::try_from(out_sh.h)?,
                        out_w: i32::try_from(out_sh.w)?,
                        scale0: s0,
                        scale1: s1,
                        scale2: s2,
                        in_ptr,
                        res_ptr,
                        out_ptr,
                        ..LaminarCpuOp::default()
                    };
                    ops_bgr.push(desc);
                    ops_nchw.push(desc);
                }
                (
                    FpnOp::Head1x1 {
                        in_ch,
                        out_ch,
                        height,
                        width,
                        input,
                        output_index,
                        ..
                    },
                    BackingIdx::Head { w_f32, b_idx },
                ) => {
                    // SAFETY: offset is inside `arena`.
                    let in_ptr = unsafe { arena_base.add(tensor_offsets[input]) }.cast_const();
                    let out_ptr = match *output_index {
                        0 => p3_out.as_mut_ptr().cast::<u8>(),
                        1 => p4_out.as_mut_ptr().cast::<u8>(),
                        2 => p5_out
                            .as_mut()
                            .ok_or_else(|| anyhow!("missing p5 output buffer"))?
                            .as_mut_ptr()
                            .cast::<u8>(),
                        other => anyhow::bail!("unexpected FPN output_index {other}"),
                    };
                    let act_s = if is_int8 {
                        int8_heads.push((step, input.clone()));
                        get_act_max(input) / 255.0_f32
                    } else {
                        1.0
                    };
                    let desc = LaminarCpuOp {
                        kind: if is_int8 {
                            CpuVisionOpKind::HeadConv1x1U8 as i32
                        } else {
                            CpuVisionOpKind::HeadConv1x1Fp32 as i32
                        },
                        batch: 1,
                        in_ch: i32::try_from(*in_ch)?,
                        out_ch: i32::try_from(*out_ch)?,
                        in_h: i32::try_from(*height)?,
                        in_w: i32::try_from(*width)?,
                        out_h: i32::try_from(*height)?,
                        out_w: i32::try_from(*width)?,
                        scale0: act_s,
                        in_ptr,
                        w_ptr: weights_f32[w_f32].as_ptr().cast::<u8>(),
                        b_ptr: biases[b_idx].as_ptr(),
                        out_ptr,
                        ..LaminarCpuOp::default()
                    };
                    ops_bgr.push(desc);
                    ops_nchw.push(desc);
                }
                _ => unreachable!("mismatched FpnOp and backing index"),
            }
        }

        let int8_meta = if is_int8 {
            Some(CpuInt8ScaleState {
                stem_op_idx,
                stem_out_name,
                convs: int8_convs,
                upsamples: int8_upsamples,
                heads: int8_heads,
            })
        } else {
            None
        };

        let stats = ProposalFpnCpuStats {
            frame_width: config.frame_width,
            frame_height: config.frame_height,
            model_width: parsed.model_w,
            model_height: parsed.model_h,
            letterbox_scale,
            p3_shape: parsed.p3_shape,
            p4_shape: parsed.p4_shape,
            p5_shape: parsed.p5_shape,
            precision: config.precision,
            conv_layers,
            arena_bytes,
            weight_bytes,
            isa,
            num_threads: resolve_cpu_threads(config.num_threads, &lib),
        };

        Ok(Self {
            lib,
            stats,
            parsed,
            is_int8,
            _weights_f32: weights_f32,
            _weights_i8: weights_i8,
            _biases: biases,
            scale_vecs,
            int8_meta,
            arena,
            p3_out,
            p4_out,
            p5_out,
            ops_bgr,
            ops_nchw,
        })
    }

    /// Returns static compilation & ISA metadata for this CPU session.
    #[must_use]
    pub const fn stats(&self) -> &ProposalFpnCpuStats {
        &self.stats
    }

    /// Calibrates per-tensor INT8 activation scales in-place on a real `u8` BGR camera frame.
    pub fn calibrate_bgr(&mut self, bgr: &[u8]) -> anyhow::Result<()> {
        self.calibrate_bgr_frames(&[bgr])
    }

    /// Calibrates per-tensor INT8 activation scales in-place across multiple representative `u8`
    /// BGR camera frames by averaging each frame's per-tensor peak activation (matching NNCF's
    /// mean-min-max calibration to resist single-frame outlier inflation).
    pub fn calibrate_bgr_frames(&mut self, frames: &[&[u8]]) -> anyhow::Result<()> {
        ensure!(
            !frames.is_empty(),
            "calibrate_bgr_frames requires at least one frame"
        );
        let expected = self.stats.frame_width * self.stats.frame_height * 3;
        for (i, bgr) in frames.iter().enumerate() {
            ensure!(
                bgr.len() == expected,
                "calibrate_bgr_frames[{i}] byte len {} != {expected}",
                bgr.len()
            );
        }
        if !self.is_int8 {
            return Ok(());
        }
        let mut sum_max: HashMap<String, f32> = HashMap::new();
        for bgr in frames {
            let (cal_rgb, ch, cw) = extract_calibration_nchw_from_bgr(
                bgr,
                self.stats.frame_height,
                self.stats.frame_width,
                self.stats.model_height,
                self.stats.model_width,
                114,
            );
            let max_map = calibrate_fpn_tensor_max_nchw(&self.parsed, &cal_rgb, ch, cw);
            for (k, v) in max_map {
                sum_max.entry(k).and_modify(|m| *m += v).or_insert(v);
            }
        }
        let inv_n = 1.0_f32 / (frames.len() as f32);
        for v in sum_max.values_mut() {
            *v *= inv_n;
        }
        self.apply_int8_scales(&sum_max, 1.05);
        Ok(())
    }

    /// Loads exported QAT activation scales (`quant_scales.json`) into the CPU INT8 VNNI scale
    /// buffers in-place (instant startup, zero single-frame calibration stall, exact QAT scales).
    /// Returns the number of matched conv layers (`0` for FP32 sessions).
    pub fn load_quant_scales_json(&mut self, path: impl AsRef<Path>) -> anyhow::Result<usize> {
        if !self.is_int8 {
            return Ok(0);
        }
        let (max_map, matched) = load_fpn_quant_scales_json(&self.parsed, path.as_ref())?;
        self.apply_int8_scales(&max_map, 1.0);
        Ok(matched)
    }

    /// Calibrates per-tensor INT8 activation scales in-place on an NCHW FP32 input tensor.
    pub fn calibrate_nchw_f32(&mut self, nchw: &[f32]) -> anyhow::Result<()> {
        let expected = 3 * self.stats.model_height * self.stats.model_width;
        ensure!(
            nchw.len() == expected,
            "calibrate_nchw_f32 len {} != {expected}",
            nchw.len()
        );
        if !self.is_int8 {
            return Ok(());
        }
        let max_map = calibrate_fpn_tensor_max_nchw(
            &self.parsed,
            nchw,
            self.stats.model_height,
            self.stats.model_width,
        );
        self.apply_int8_scales(&max_map, 1.05);
        Ok(())
    }

    fn apply_int8_scales(&mut self, max_map: &HashMap<String, f32>, headroom: f32) {
        let Some(ref meta) = self.int8_meta else {
            return;
        };
        let get_max = |name: &str| -> f32 {
            (max_map.get(name).copied().unwrap_or(8.0) * headroom).max(1e-3)
        };

        let stem_inv = 255.0_f32 / get_max(&meta.stem_out_name);
        self.ops_bgr[meta.stem_op_idx].scale0 = stem_inv;
        self.ops_nchw[meta.stem_op_idx].scale0 = stem_inv;

        for c in &meta.convs {
            let in_sc = get_max(&c.in_name) / 255.0_f32;
            let dst = &mut self.scale_vecs[c.scale_vec_idx];
            for (ch, &ws) in c.w_scale.iter().enumerate() {
                dst[ch] = in_sc * ws;
            }
            let inv_out = 255.0_f32 / get_max(&c.out_name);
            let res_sc = c.res_name.as_ref().map_or(1.0, |r| get_max(r) / 255.0_f32);
            self.ops_bgr[c.op_idx].scale0 = inv_out;
            self.ops_bgr[c.op_idx].scale1 = res_sc;
            self.ops_nchw[c.op_idx].scale0 = inv_out;
            self.ops_nchw[c.op_idx].scale1 = res_sc;
        }

        for u in &meta.upsamples {
            let s0 = get_max(&u.low_name) / 255.0_f32;
            let s1 = get_max(&u.lat_name) / 255.0_f32;
            let s2 = 255.0_f32 / get_max(&u.out_name);
            for ops in [&mut self.ops_bgr, &mut self.ops_nchw] {
                ops[u.op_idx].scale0 = s0;
                ops[u.op_idx].scale1 = s1;
                ops[u.op_idx].scale2 = s2;
            }
        }

        for &(op_idx, ref in_name) in &meta.heads {
            let s0 = get_max(in_name) / 255.0_f32;
            self.ops_bgr[op_idx].scale0 = s0;
            self.ops_nchw[op_idx].scale0 = s0;
        }
    }

    /// Executes fused `u8` BGR letterbox resize + stem + FPN + P3/P4 heads in a single OpenMP
    /// parallel region (zero OpenCV resize, zero OpenVINO!).
    pub fn infer_bgr(&mut self, bgr: &[u8]) -> anyhow::Result<ProposalFpnOutput<'_>> {
        let expected = self.stats.frame_width * self.stats.frame_height * 3;
        ensure!(
            bgr.len() == expected,
            "BGR frame byte len {} != {expected}",
            bgr.len()
        );
        self.ops_bgr[0].in_ptr = bgr.as_ptr();
        let n_ops = i32::try_from(self.ops_bgr.len())?;
        let n_threads = i32::try_from(self.stats.num_threads)?;
        // SAFETY: All op pointers point into `bgr`, `self.arena`, `self.p3_out`, `self.p4_out`,
        // and owned weight/bias/scale Vecs valid for the duration of the synchronous call.
        unsafe {
            (self.lib.run_graph)(self.ops_bgr.as_ptr(), n_ops, n_threads);
        }
        let _ = &self.arena;
        Ok(ProposalFpnOutput {
            p3: &self.p3_out,
            p3_shape: self.stats.p3_shape,
            p4: &self.p4_out,
            p4_shape: self.stats.p4_shape,
            p5: self.p5_out.as_deref(),
            p5_shape: self.stats.p5_shape,
            letterbox_scale: self.stats.letterbox_scale,
            nv12: None,
            gpu_ns: None,
        })
    }

    /// Executes the FPN directly on an NCHW FP32 `[1, 3, model_h, model_w]` input tensor.
    pub fn infer_nchw_f32(&mut self, nchw: &[f32]) -> anyhow::Result<ProposalFpnOutput<'_>> {
        let expected = 3 * self.stats.model_height * self.stats.model_width;
        ensure!(
            nchw.len() == expected,
            "NCHW input len {} != {expected}",
            nchw.len()
        );
        self.ops_nchw[0].in_ptr = nchw.as_ptr().cast::<u8>();
        let n_ops = i32::try_from(self.ops_nchw.len())?;
        let n_threads = i32::try_from(self.stats.num_threads)?;
        // SAFETY: All op pointers reference live owned buffers for this synchronous call.
        unsafe {
            (self.lib.run_graph)(self.ops_nchw.as_ptr(), n_ops, n_threads);
        }
        Ok(ProposalFpnOutput {
            p3: &self.p3_out,
            p3_shape: self.stats.p3_shape,
            p4: &self.p4_out,
            p4_shape: self.stats.p4_shape,
            p5: self.p5_out.as_deref(),
            p5_shape: self.stats.p5_shape,
            letterbox_scale: self.stats.letterbox_scale,
            nv12: None,
            gpu_ns: None,
        })
    }
}

// ============================================================================
// KeypointRefinerCpuSession
// ============================================================================

/// Configuration for [`KeypointRefinerCpuSession`].
#[derive(Clone, Copy, Debug)]
pub struct KeypointRefinerCpuConfig {
    /// Source camera frame width (e.g. `1440`).
    pub frame_width: usize,
    /// Source camera frame height (e.g. `1080`).
    pub frame_height: usize,
    /// Maximum batch capacity `K` (`None` uses the ONNX model's batch dimension).
    pub max_batch: Option<usize>,
    /// OpenMP thread count (`0` = automatic runtime default).
    pub num_threads: usize,
}

impl KeypointRefinerCpuConfig {
    #[must_use]
    pub const fn for_frame(frame_width: usize, frame_height: usize) -> Self {
        Self {
            frame_width,
            frame_height,
            max_batch: None,
            num_threads: 0,
        }
    }
}

/// Static metadata for a compiled [`KeypointRefinerCpuSession`].
#[derive(Clone, Debug)]
pub struct KeypointRefinerCpuStats {
    pub max_batch: usize,
    pub patch_size: usize,
    pub frame_width: usize,
    pub frame_height: usize,
    pub num_keypoints: usize,
    pub sem_dim: usize,
    pub sem_head: KeypointHeadKind,
    pub conv_layers: usize,
    pub arena_bytes: usize,
    pub weight_bytes: usize,
    pub isa: CpuVisionIsaInfo,
    pub num_threads: usize,
}

/// Multi-threaded Laminar CPU SIMD session for 2-frame `PatchKeypointNet` (v2 `GapGmpMlp` and
/// v3 `MaskedPool`), fusing `WarpAffineCropCpu` + FP32 SIMD CNN + 2D DSNT + semantic MLP in a
/// single OpenMP parallel region with exact active-batch execution (`active_k <= max_batch`).
pub struct KeypointRefinerCpuSession {
    lib: Arc<SharedCpuVisionLib>,
    stats: KeypointRefinerCpuStats,

    _weights: Vec<Vec<f32>>,
    _biases: Vec<Vec<f32>>,
    arena: Vec<u8>,
    crops_buf: Vec<f32>,
    h_inv_flat: Vec<f32>,
    prev_bgr: Vec<u8>,
    has_prev: bool,

    corners_out: Vec<f32>,
    var_out: Vec<f32>,
    sem_out: Vec<f32>,

    ops_with_warp: Vec<LaminarCpuOp>,
    ops_crops_only: Vec<LaminarCpuOp>,
}

// SAFETY: `KeypointRefinerCpuSession` owns all backing Vecs referenced by its internal op tables
// and only executes under `&mut self`.
unsafe impl Send for KeypointRefinerCpuSession {}

impl fmt::Debug for KeypointRefinerCpuSession {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("KeypointRefinerCpuSession")
            .field("stats", &self.stats)
            .finish_non_exhaustive()
    }
}

impl KeypointRefinerCpuSession {
    /// Loads a trained `PatchKeypointNet` `.onnx` model (v2 or v3 `MaskedPool`) onto the Laminar
    /// CPU SIMD backend.
    #[expect(
        clippy::too_many_lines,
        clippy::items_after_statements,
        reason = "parses PatchKeypointNet ONNX DAG, allocates liveness arena, and populates fused CPU op descriptors"
    )]
    pub fn from_onnx_file(
        onnx_path: impl AsRef<Path>,
        config: KeypointRefinerCpuConfig,
    ) -> anyhow::Result<Self> {
        let lib = load_cpu_vision_lib()?;
        let isa = CpuVisionIsaInfo::from_flags(lib.isa_flags);
        let onnx = parse_onnx_file(onnx_path.as_ref())?;
        ensure!(
            onnx.input_shape.len() == 4
                && onnx.input_shape[1] == 6
                && onnx.input_shape[2] == onnx.input_shape[3]
                && onnx.input_shape[2] > 0,
            "PatchKeypointNet ONNX expects [K, 6, P, P] input, got {:?}",
            onnx.input_shape
        );
        let max_batch = config.max_batch.unwrap_or(onnx.input_shape[0].max(1));
        ensure!(max_batch > 0, "max_batch must be > 0");
        let patch_size = onnx.input_shape[2];

        let parse_cfg = KeypointRefinerL0Config {
            frame_width: config.frame_width.max(1),
            frame_height: config.frame_height.max(1),
            max_batch: Some(max_batch),
            dtype: VisionDType::F32,
            accumulate_f32: true,
            enable_nv12: false,
            enable_timestamps: false,
        };
        let (parsed_ops, shapes, sem_head) =
            parse_keypoint_refiner_dag(&onnx, patch_size, parse_cfg)?;
        let num_keypoints = parsed_ops
            .iter()
            .find_map(|op| match op {
                ParsedOp::Dsnt {
                    spec: VisionKernelSpec::Dsnt2dSoftArgmax { num_keypoints, .. },
                    ..
                } => Some(*num_keypoints),
                _ => None,
            })
            .ok_or_else(|| anyhow!("PatchKeypointNet DAG missing DSNT op"))?;
        let sem_dim = match sem_head {
            KeypointHeadKind::GapGmpMlp { out_dim, .. }
            | KeypointHeadKind::MaskedPoolMlp { out_dim, .. } => out_dim,
        };

        // Liveness analysis for NHWC-padded f32 (`C_pad % 8 == 0`) static arena.
        let nhwc_bytes =
            |sh: &TensorShape| -> usize { max_batch * sh.h * sh.w * (sh.ch.div_ceil(8) * 8) * 4 };
        let mut produced_at: HashMap<String, usize> = HashMap::new();
        let mut last_use: HashMap<String, usize> = HashMap::new();
        for (step, op) in parsed_ops.iter().enumerate() {
            match op {
                ParsedOp::Conv {
                    input,
                    residual,
                    output,
                    ..
                } => {
                    if input != &onnx.input_name {
                        last_use.insert(input.clone(), step);
                    }
                    if let Some(r) = residual {
                        last_use.insert(r.clone(), step);
                    }
                    produced_at.insert(output.clone(), step);
                }
                ParsedOp::UpsampleAdd {
                    low, lat, output, ..
                } => {
                    last_use.insert(low.clone(), step);
                    last_use.insert(lat.clone(), step);
                    produced_at.insert(output.clone(), step);
                }
                ParsedOp::Dsnt { logits, .. } => {
                    last_use.insert(logits.clone(), step);
                }
                ParsedOp::CoordAttn { input, output, .. } => {
                    last_use.insert(input.clone(), step);
                    produced_at.insert(output.clone(), step);
                }
                ParsedOp::GapGmpMlp { input, .. } => {
                    last_use.insert(input.clone(), step);
                }
                ParsedOp::MaskedPoolMlp {
                    s16_input,
                    f8_input,
                    f4_input,
                    ..
                } => {
                    if f4_input.is_some() {
                        anyhow::bail!(
                            "multi-scale MaskedPoolMlp is not yet supported on KeypointRefinerCpuSession; use KeypointRefinerL0Session"
                        );
                    }
                    last_use.insert(s16_input.clone(), step);
                    last_use.insert(f8_input.clone(), step);
                }
            }
        }

        let mut intervals: Vec<(String, usize, usize, usize)> = produced_at
            .into_iter()
            .map(|(name, start)| {
                let end = last_use.get(&name).copied().unwrap_or(start);
                let sz = nhwc_bytes(&shapes[&name]).div_ceil(64) * 64;
                (name, start, end, sz)
            })
            .collect();
        intervals.sort_by_key(|(_, start, _, _)| *start);

        let mut active: Vec<(usize, usize, usize)> = Vec::new();
        let mut tensor_offsets: HashMap<String, usize> = HashMap::new();
        let mut arena_bytes = 64usize;
        // When `max_batch > 1`, `run_batch_graph` executes each batch item end-to-end on its own
        // core with zero inter-layer barriers, so distinct tensors must occupy disjoint arena
        // ranges (otherwise a faster batch item writing tensor B at `[off + bi * S_B]` would
        // overwrite a slower batch item still reading tensor A at `[off + bj * S_A]`).
        let allow_arena_reuse = max_batch <= 1;
        for (name, start, end, sz) in intervals {
            if allow_arena_reuse {
                active.retain(|&(e, _, _)| e >= start);
            }
            active.sort_by_key(|&(_, off, _)| off);
            let mut cand = 0usize;
            for &(_, off, len) in &active {
                if cand + sz <= off {
                    break;
                }
                cand = (off + len).div_ceil(64) * 64;
            }
            arena_bytes = arena_bytes.max(cand + sz);
            active.push((end, cand, sz));
            tensor_offsets.insert(name, cand);
        }

        let mut arena = vec![0u8; arena_bytes];
        let mut crops_buf = vec![0.0_f32; max_batch * patch_size * patch_size * 8];
        let h_inv_flat = vec![0.0_f32; max_batch * 18];
        let kp_floats = num_keypoints * 2;
        let mut corners_out = vec![0.0_f32; max_batch * kp_floats];
        let mut var_out = vec![0.0_f32; max_batch * kp_floats];
        let mut sem_out = vec![0.0_f32; max_batch * sem_dim];

        // Pack all weights & biases first so Vec addresses are stable.
        let mut weights: Vec<Vec<f32>> = Vec::new();
        let mut biases: Vec<Vec<f32>> = Vec::new();
        let mut weight_bytes = 0usize;
        let mut conv_layers = 0usize;

        enum RoiBacking {
            Conv(usize, usize),
            Upsample,
            CoordAttn(usize),
            Dsnt,
            Mlp(usize, usize, usize, usize),
        }
        let mut backings: Vec<RoiBacking> = Vec::with_capacity(parsed_ops.len());
        for op in &parsed_ops {
            match op {
                ParsedOp::Conv {
                    spec,
                    w_name,
                    b_name,
                    ..
                } => {
                    let VisionKernelSpec::Conv2d3x3Fused {
                        in_ch,
                        out_ch,
                        kernel_size,
                        ..
                    } = *spec
                    else {
                        unreachable!()
                    };
                    let w_t = onnx
                        .initializers
                        .get(w_name)
                        .ok_or_else(|| anyhow!("missing conv weight {w_name}"))?;
                    let b_t = onnx
                        .initializers
                        .get(b_name)
                        .ok_or_else(|| anyhow!("missing conv bias {b_name}"))?;
                    let wp =
                        pack_weights_oihw_to_cpu_f32_oc8(&w_t.floats, out_ch, in_ch, kernel_size)?;
                    let bp = pad_bias(&b_t.floats, 8);
                    weight_bytes += (wp.len() + bp.len()) * 4;
                    let wi = weights.len();
                    weights.push(wp);
                    let bi = biases.len();
                    biases.push(bp);
                    conv_layers += 1;
                    backings.push(RoiBacking::Conv(wi, bi));
                }
                ParsedOp::UpsampleAdd { .. } => backings.push(RoiBacking::Upsample),
                ParsedOp::Dsnt { .. } => backings.push(RoiBacking::Dsnt),
                ParsedOp::CoordAttn {
                    ws_name,
                    bs_name,
                    wh_name,
                    bh_name,
                    ww_name,
                    bw_name,
                    ..
                } => {
                    let mut packed = Vec::new();
                    for name in [ws_name, bs_name, wh_name, bh_name, ww_name, bw_name] {
                        let t = onnx
                            .initializers
                            .get(name)
                            .ok_or_else(|| anyhow!("missing CoordAttn initializer {name}"))?;
                        packed.extend_from_slice(&t.floats);
                    }
                    weight_bytes += packed.len() * 4;
                    let wi = weights.len();
                    weights.push(packed);
                    backings.push(RoiBacking::CoordAttn(wi));
                }
                ParsedOp::GapGmpMlp {
                    w1_name,
                    b1_name,
                    w2_name,
                    b2_name,
                    ..
                }
                | ParsedOp::MaskedPoolMlp {
                    w1_name,
                    b1_name,
                    w2_name,
                    b2_name,
                    ..
                } => {
                    let w1 = onnx
                        .initializers
                        .get(w1_name)
                        .ok_or_else(|| anyhow!("missing MLP w1 {w1_name}"))?
                        .floats
                        .clone();
                    let b1 = onnx
                        .initializers
                        .get(b1_name)
                        .ok_or_else(|| anyhow!("missing MLP b1 {b1_name}"))?
                        .floats
                        .clone();
                    let w2 = onnx
                        .initializers
                        .get(w2_name)
                        .ok_or_else(|| anyhow!("missing MLP w2 {w2_name}"))?
                        .floats
                        .clone();
                    let b2 = onnx
                        .initializers
                        .get(b2_name)
                        .ok_or_else(|| anyhow!("missing MLP b2 {b2_name}"))?
                        .floats
                        .clone();
                    weight_bytes += (w1.len() + b1.len() + w2.len() + b2.len()) * 4;
                    let w1i = weights.len();
                    weights.push(w1);
                    let w2i = weights.len();
                    weights.push(w2);
                    let b1i = biases.len();
                    biases.push(b1);
                    let b2i = biases.len();
                    biases.push(b2);
                    backings.push(RoiBacking::Mlp(w1i, b1i, w2i, b2i));
                }
            }
        }

        let arena_base = arena.as_mut_ptr();
        let crops_ptr = crops_buf.as_mut_ptr().cast::<u8>();
        let ptr_for = |name: &str| -> *const u8 {
            if name == onnx.input_name {
                crops_ptr.cast_const()
            } else {
                // SAFETY: offset is inside `arena`.
                unsafe { arena_base.add(tensor_offsets[name]) }.cast_const()
            }
        };

        let mut ops_crops_only: Vec<LaminarCpuOp> = Vec::with_capacity(parsed_ops.len());
        for (op, backing) in parsed_ops.iter().zip(backings) {
            match (op, backing) {
                (
                    ParsedOp::Conv {
                        spec,
                        input,
                        residual,
                        output,
                        ..
                    },
                    RoiBacking::Conv(wi, bi),
                ) => {
                    let VisionKernelSpec::Conv2d3x3Fused {
                        in_ch,
                        out_ch,
                        in_h,
                        in_w,
                        kernel_size,
                        stride,
                        pad,
                        relu,
                        ..
                    } = *spec
                    else {
                        unreachable!()
                    };
                    let out_sh = &shapes[output];
                    let res_ptr = residual.as_ref().map_or(std::ptr::null(), |r| ptr_for(r));
                    // SAFETY: offset is inside `arena`.
                    let out_ptr = unsafe { arena_base.add(tensor_offsets[output]) };
                    ops_crops_only.push(LaminarCpuOp {
                        kind: CpuVisionOpKind::Conv2dFp32 as i32,
                        batch: i32::try_from(max_batch)?,
                        in_ch: i32::try_from(in_ch)?,
                        out_ch: i32::try_from(out_ch)?,
                        in_h: i32::try_from(in_h)?,
                        in_w: i32::try_from(in_w)?,
                        out_h: i32::try_from(out_sh.h)?,
                        out_w: i32::try_from(out_sh.w)?,
                        kernel_size: i32::try_from(kernel_size)?,
                        stride: i32::try_from(stride)?,
                        pad: i32::try_from(pad)?,
                        relu: i32::from(relu),
                        has_residual: i32::from(residual.is_some()),
                        in_ptr: ptr_for(input),
                        res_ptr,
                        w_ptr: weights[wi].as_ptr().cast::<u8>(),
                        b_ptr: biases[bi].as_ptr(),
                        out_ptr,
                        ..LaminarCpuOp::default()
                    });
                }
                (
                    ParsedOp::UpsampleAdd {
                        spec,
                        low,
                        lat,
                        output,
                    },
                    RoiBacking::Upsample,
                ) => {
                    let VisionKernelSpec::BilinearUpsampleAdd {
                        channels,
                        in_h,
                        in_w,
                        ..
                    } = *spec
                    else {
                        unreachable!()
                    };
                    let out_sh = &shapes[output];
                    // SAFETY: offset is inside `arena`.
                    let out_ptr = unsafe { arena_base.add(tensor_offsets[output]) };
                    ops_crops_only.push(LaminarCpuOp {
                        kind: CpuVisionOpKind::BilinearUpsampleAddFp32 as i32,
                        batch: i32::try_from(max_batch)?,
                        in_ch: i32::try_from(channels)?,
                        out_ch: i32::try_from(channels)?,
                        in_h: i32::try_from(in_h)?,
                        in_w: i32::try_from(in_w)?,
                        out_h: i32::try_from(out_sh.h)?,
                        out_w: i32::try_from(out_sh.w)?,
                        in_ptr: ptr_for(low),
                        res_ptr: ptr_for(lat),
                        out_ptr,
                        ..LaminarCpuOp::default()
                    });
                }
                (
                    ParsedOp::CoordAttn {
                        input,
                        output,
                        shape,
                        mid,
                        ..
                    },
                    RoiBacking::CoordAttn(wi),
                ) => {
                    // SAFETY: offset is inside `arena`.
                    let out_ptr = unsafe { arena_base.add(tensor_offsets[output]) };
                    ops_crops_only.push(LaminarCpuOp {
                        kind: CpuVisionOpKind::CoordAttnFp32 as i32,
                        batch: i32::try_from(max_batch)?,
                        in_ch: i32::try_from(shape.ch)?,
                        out_ch: i32::try_from(shape.ch)?,
                        in_h: i32::try_from(shape.h)?,
                        in_w: i32::try_from(shape.w)?,
                        out_h: i32::try_from(shape.h)?,
                        out_w: i32::try_from(shape.w)?,
                        extra0: i32::try_from(*mid)?,
                        in_ptr: ptr_for(input),
                        w_ptr: weights[wi].as_ptr().cast::<u8>(),
                        out_ptr,
                        ..LaminarCpuOp::default()
                    });
                }
                (ParsedOp::Dsnt { spec, logits }, RoiBacking::Dsnt) => {
                    let VisionKernelSpec::Dsnt2dSoftArgmax {
                        num_keypoints,
                        height,
                        width,
                        ..
                    } = *spec
                    else {
                        unreachable!()
                    };
                    ops_crops_only.push(LaminarCpuOp {
                        kind: CpuVisionOpKind::Dsnt2dSoftArgmax as i32,
                        batch: i32::try_from(max_batch)?,
                        in_ch: i32::try_from(num_keypoints)?,
                        in_h: i32::try_from(height)?,
                        in_w: i32::try_from(width)?,
                        in_ptr: ptr_for(logits),
                        out_ptr: corners_out.as_mut_ptr().cast::<u8>(),
                        out1_ptr: var_out.as_mut_ptr().cast::<u8>(),
                        ..LaminarCpuOp::default()
                    });
                }
                (ParsedOp::GapGmpMlp { spec, input, .. }, RoiBacking::Mlp(w1i, b1i, w2i, b2i)) => {
                    let VisionKernelSpec::GapGmpMlp {
                        in_ch,
                        height,
                        width,
                        hidden,
                        out_dim,
                        ..
                    } = *spec
                    else {
                        unreachable!()
                    };
                    ops_crops_only.push(LaminarCpuOp {
                        kind: CpuVisionOpKind::GapGmpMlp as i32,
                        batch: i32::try_from(max_batch)?,
                        in_ch: i32::try_from(in_ch)?,
                        in_h: i32::try_from(height)?,
                        in_w: i32::try_from(width)?,
                        extra0: i32::try_from(hidden)?,
                        extra1: i32::try_from(out_dim)?,
                        in_ptr: ptr_for(input),
                        w_ptr: weights[w1i].as_ptr().cast::<u8>(),
                        b_ptr: biases[b1i].as_ptr(),
                        aux0_ptr: weights[w2i].as_ptr().cast::<u8>(),
                        aux1_ptr: biases[b2i].as_ptr().cast::<u8>(),
                        out_ptr: sem_out.as_mut_ptr().cast::<u8>(),
                        ..LaminarCpuOp::default()
                    });
                }
                (
                    ParsedOp::MaskedPoolMlp {
                        s16_input,
                        f8_input,
                        s16_shape,
                        f8_shape,
                        num_keypoints: mp_num_kp,
                        mask_keypoints: mp_mask_kp,
                        hidden,
                        out_dim,
                        ..
                    },
                    RoiBacking::Mlp(w1i, b1i, w2i, b2i),
                ) => {
                    ops_crops_only.push(LaminarCpuOp {
                        kind: CpuVisionOpKind::MaskedPoolMlp as i32,
                        batch: i32::try_from(max_batch)?,
                        in_ch: i32::try_from(s16_shape.ch)?,
                        out_ch: i32::try_from(f8_shape.ch)?,
                        in_h: i32::try_from(s16_shape.h)?,
                        in_w: i32::try_from(s16_shape.w)?,
                        out_h: i32::try_from(*mp_num_kp)?,
                        out_w: i32::try_from(*mp_mask_kp)?,
                        extra0: i32::try_from(*hidden)?,
                        extra1: i32::try_from(*out_dim)?,
                        extra2: i32::try_from(f8_shape.h)?,
                        extra3: i32::try_from(f8_shape.w)?,
                        in_ptr: ptr_for(s16_input),
                        res_ptr: ptr_for(f8_input),
                        scale_ptr: corners_out.as_ptr(),
                        w_ptr: weights[w1i].as_ptr().cast::<u8>(),
                        b_ptr: biases[b1i].as_ptr(),
                        aux0_ptr: weights[w2i].as_ptr().cast::<u8>(),
                        aux1_ptr: biases[b2i].as_ptr().cast::<u8>(),
                        out_ptr: sem_out.as_mut_ptr().cast::<u8>(),
                        ..LaminarCpuOp::default()
                    });
                }
                _ => unreachable!("mismatched KeypointRefiner ParsedOp and backing"),
            }
        }

        let warp_op = LaminarCpuOp {
            kind: CpuVisionOpKind::WarpAffineCropFp32 as i32,
            batch: i32::try_from(max_batch)?,
            out_h: i32::try_from(patch_size)?,
            out_w: i32::try_from(patch_size)?,
            extra0: i32::try_from(config.frame_height)?,
            extra1: i32::try_from(config.frame_width)?,
            w_ptr: h_inv_flat.as_ptr().cast::<u8>(),
            out_ptr: crops_ptr,
            ..LaminarCpuOp::default()
        };
        let mut ops_with_warp = Vec::with_capacity(ops_crops_only.len() + 1);
        ops_with_warp.push(warp_op);
        ops_with_warp.extend_from_slice(&ops_crops_only);

        let frame_bytes = config.frame_width * config.frame_height * 3;
        let stats = KeypointRefinerCpuStats {
            max_batch,
            patch_size,
            frame_width: config.frame_width,
            frame_height: config.frame_height,
            num_keypoints,
            sem_dim,
            sem_head,
            conv_layers,
            arena_bytes,
            weight_bytes,
            isa,
            num_threads: resolve_cpu_threads(config.num_threads, &lib),
        };

        Ok(Self {
            lib,
            stats,
            _weights: weights,
            _biases: biases,
            arena,
            crops_buf,
            h_inv_flat,
            prev_bgr: vec![0u8; frame_bytes],
            has_prev: false,
            corners_out,
            var_out,
            sem_out,
            ops_with_warp,
            ops_crops_only,
        })
    }

    /// Returns static compilation & ISA metadata for this CPU session.
    #[must_use]
    pub const fn stats(&self) -> &KeypointRefinerCpuStats {
        &self.stats
    }

    /// Clears temporal `I_{t-1}` state (e.g. after camera reconnect or seek).
    pub const fn reset_temporal(&mut self) {
        self.has_prev = false;
    }

    /// Records the current frame as `I_{t-1}` without running Stage 2 inference (used when
    /// Stage 1 produced zero proposals).
    pub fn record_frame_only(&mut self, bgr: &[u8]) -> anyhow::Result<()> {
        let expected = self.stats.frame_width * self.stats.frame_height * 3;
        ensure!(
            bgr.len() == expected,
            "record_frame_only byte len {} != {expected}",
            bgr.len()
        );
        self.prev_bgr.copy_from_slice(bgr);
        self.has_prev = true;
        Ok(())
    }

    /// Runs fused `WarpAffineCropCpu` + `PatchKeypointNet` on the live `u8` BGR frame for the
    /// exact `active_k = homographies_3x3.len()` proposals (`<= max_batch`).
    pub fn infer_next_frame(
        &mut self,
        bgr: &[u8],
        homographies_3x3: &[[f32; 9]],
    ) -> anyhow::Result<KeypointRefinerOutput<'_>> {
        let expected = self.stats.frame_width * self.stats.frame_height * 3;
        ensure!(
            bgr.len() == expected,
            "BGR frame byte len {} != {expected}",
            bgr.len()
        );
        let active_k = homographies_3x3.len();
        ensure!(
            active_k > 0 && active_k <= self.stats.max_batch,
            "active_k {active_k} out of range 1..={}",
            self.stats.max_batch
        );

        for (k, h) in homographies_3x3.iter().enumerate() {
            let base = k * 18;
            self.h_inv_flat[base..base + 9].copy_from_slice(h);
            self.h_inv_flat[base + 9..base + 18].copy_from_slice(h);
        }

        let k_i32 = i32::try_from(active_k)?;
        let prev_ptr = if self.has_prev {
            self.prev_bgr.as_ptr()
        } else {
            bgr.as_ptr()
        };
        self.ops_with_warp[0].in_ptr = bgr.as_ptr();
        self.ops_with_warp[0].res_ptr = prev_ptr;
        self.ops_with_warp[0].w_ptr = self.h_inv_flat.as_ptr().cast::<u8>();
        for op in &mut self.ops_with_warp {
            op.batch = k_i32;
        }

        let n_ops = i32::try_from(self.ops_with_warp.len())?;
        let n_threads = i32::try_from(self.stats.num_threads)?;
        // SAFETY: All op pointers point into live owned buffers for the synchronous call.
        unsafe {
            (self.lib.run_graph)(self.ops_with_warp.as_ptr(), n_ops, n_threads);
            (self.lib.memcpy_par)(
                self.prev_bgr.as_mut_ptr(),
                bgr.as_ptr(),
                bgr.len(),
                n_threads,
            );
        }

        self.has_prev = true;
        let _ = &self.arena;
        Ok(self.pack_outputs(active_k))
    }

    /// Runs `PatchKeypointNet` directly on pre-warped NCHW FP32 `[active_k, 6, P, P]` crops
    /// (for exact tensor-to-tensor numerical parity verification against OpenVINO CPU FP32).
    pub fn infer_crops_nchw_f32(
        &mut self,
        crops_nchw: &[f32],
    ) -> anyhow::Result<KeypointRefinerOutput<'_>> {
        let p = self.stats.patch_size;
        let per_crop = 6 * p * p;
        ensure!(
            crops_nchw.len().is_multiple_of(per_crop) && !crops_nchw.is_empty(),
            "crops_nchw len {} not a positive multiple of 6*{p}*{p}",
            crops_nchw.len()
        );
        let active_k = crops_nchw.len() / per_crop;
        ensure!(
            active_k <= self.stats.max_batch,
            "active_k {active_k} > max_batch {}",
            self.stats.max_batch
        );

        let plane = p * p;
        for k in 0..active_k {
            let src = &crops_nchw[k * per_crop..(k + 1) * per_crop];
            let dst = &mut self.crops_buf[k * plane * 8..(k + 1) * plane * 8];
            for px in 0..plane {
                let o = px * 8;
                dst[o] = src[px];
                dst[o + 1] = src[plane + px];
                dst[o + 2] = src[2 * plane + px];
                dst[o + 3] = src[3 * plane + px];
                dst[o + 4] = src[4 * plane + px];
                dst[o + 5] = src[5 * plane + px];
                dst[o + 6] = 0.0;
                dst[o + 7] = 0.0;
            }
        }

        let k_i32 = i32::try_from(active_k)?;
        for op in &mut self.ops_crops_only {
            op.batch = k_i32;
        }
        let n_ops = i32::try_from(self.ops_crops_only.len())?;
        let n_threads = i32::try_from(self.stats.num_threads)?;
        // SAFETY: All op pointers point into live owned buffers for the synchronous call.
        unsafe {
            (self.lib.run_graph)(self.ops_crops_only.as_ptr(), n_ops, n_threads);
        }
        Ok(self.pack_outputs(active_k))
    }

    fn pack_outputs(&self, active_k: usize) -> KeypointRefinerOutput<'_> {
        let num_kp = self.stats.num_keypoints;
        let kp_floats = num_kp * 2;
        let sem_dim = self.stats.sem_dim;
        let mut corners = Vec::with_capacity(active_k);
        let mut var = Vec::with_capacity(active_k);
        let mut keypoints = Vec::with_capacity(active_k);
        let mut keypoint_var = Vec::with_capacity(active_k);
        let mut sem = Vec::with_capacity(active_k);
        for k in 0..active_k {
            let c = &self.corners_out[k * kp_floats..(k + 1) * kp_floats];
            corners.push([[c[0], c[1]], [c[2], c[3]], [c[4], c[5]], [c[6], c[7]]]);
            let v = &self.var_out[k * kp_floats..(k + 1) * kp_floats];
            var.push([[v[0], v[1]], [v[2], v[3]], [v[4], v[5]], [v[6], v[7]]]);
            let mut kps = Vec::with_capacity(num_kp);
            let mut kvs = Vec::with_capacity(num_kp);
            for j in 0..num_kp {
                kps.push([c[j * 2], c[j * 2 + 1]]);
                kvs.push([v[j * 2], v[j * 2 + 1]]);
            }
            keypoints.push(kps);
            keypoint_var.push(kvs);
            sem.push(self.sem_out[k * sem_dim..(k + 1) * sem_dim].to_vec());
        }
        KeypointRefinerOutput {
            corners,
            var,
            keypoints,
            keypoint_var,
            sem,
            nv12: None,
            gpu_ns: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        L0Activation, L0ResidualMode, reference_bgr_letterbox_stem_f64, reference_conv2d_l0_f64,
    };

    #[test]
    #[expect(
        clippy::too_many_lines,
        clippy::similar_names,
        clippy::cast_possible_wrap,
        clippy::cast_sign_loss,
        reason = "end-to-end host SIMD parity test across stem, FP32 conv, and VNNI INT8 conv"
    )]
    fn cpu_vision_library_compiles_and_matches_fp64_reference_on_host() {
        let lib = load_cpu_vision_lib().expect("compile and load CPU SIMD vision library");
        let isa = CpuVisionIsaInfo::from_flags(lib.isa_flags);
        assert!(
            isa.avx2 || isa.neon,
            "expected AVX2 or NEON on host CPU, got {isa:?}"
        );

        // 1. Verify BgrLetterboxStemFp32 (k=6 s=4) against FP64 reference.
        let (src_h, src_w, dst_h, dst_w) = (48usize, 64usize, 32usize, 48usize);
        let (out_ch, ks, stride, pad) = (16usize, 6usize, 4usize, 1usize);
        let out_h = (dst_h + 2 * pad - ks) / stride + 1;
        let out_w = (dst_w + 2 * pad - ks) / stride + 1;
        let bgr: Vec<u8> = (0..src_h * src_w * 3)
            .map(|i| ((i.wrapping_mul(37) + 19) & 0xff) as u8)
            .collect();
        let w_oihw: Vec<f32> = (0..out_ch * 3 * ks * ks)
            .map(|i| ((i % 19) as f32 - 9.0) * 0.03)
            .collect();
        let bias: Vec<f32> = (0..out_ch).map(|c| (c as f32) * 0.02 - 0.1).collect();
        let ref_out = reference_bgr_letterbox_stem_f64(
            &bgr,
            &w_oihw,
            &bias,
            src_h,
            src_w,
            dst_h,
            dst_w,
            out_ch,
            ks,
            stride,
            pad,
            114,
            L0Activation::ReLU,
        )
        .expect("ref stem");

        let wp = pack_weights_oihw_to_cpu_f32_oc8(&w_oihw, out_ch, 3, ks).expect("pack");
        let bp = pad_bias(&bias, 8);
        let mut out_nhwc = vec![0.0_f32; out_h * out_w * out_ch];
        let op = LaminarCpuOp {
            kind: CpuVisionOpKind::BgrLetterboxStemFp32 as i32,
            batch: 1,
            in_ch: 3,
            out_ch: out_ch as i32,
            in_h: dst_h as i32,
            in_w: dst_w as i32,
            out_h: out_h as i32,
            out_w: out_w as i32,
            kernel_size: ks as i32,
            stride: stride as i32,
            pad: pad as i32,
            relu: 1,
            extra0: src_h as i32,
            extra1: src_w as i32,
            extra2: 114,
            in_ptr: bgr.as_ptr(),
            w_ptr: wp.as_ptr().cast::<u8>(),
            b_ptr: bp.as_ptr(),
            out_ptr: out_nhwc.as_mut_ptr().cast::<u8>(),
            ..LaminarCpuOp::default()
        };
        // SAFETY: Valid pointers for test op.
        unsafe {
            (lib.run_graph)(&raw const op, 1, 1);
        }
        let mut max_err = 0.0_f32;
        for c in 0..out_ch {
            for y in 0..out_h {
                for x in 0..out_w {
                    let got = out_nhwc[(y * out_w + x) * out_ch + c];
                    let exp = ref_out[(c * out_h + y) * out_w + x];
                    max_err = max_err.max((got - exp).abs());
                }
            }
        }
        assert!(max_err < 1e-4, "BgrLetterboxStemFp32 max_err={max_err}");

        // 2. Verify Conv2dFp32 (24 -> 48, 3x3 s=1 + PreAct residual + ReLU) vs FP64 reference.
        let (ic, oc, h, w) = (24usize, 48usize, 12usize, 16usize);
        let x_nchw: Vec<f32> = (0..ic * h * w).map(|i| ((i % 23) as f32) * 0.04).collect();
        let res_nchw: Vec<f32> = (0..oc * h * w)
            .map(|i| ((i % 17) as f32 - 5.0) * 0.02)
            .collect();
        let wc: Vec<f32> = (0..oc * ic * 9)
            .map(|i| ((i % 13) as f32 - 6.0) * 0.02)
            .collect();
        let bc: Vec<f32> = (0..oc).map(|i| (i as f32) * 0.01 - 0.1).collect();
        let ref_conv = reference_conv2d_l0_f64(
            &x_nchw,
            &wc,
            &bc,
            Some(&res_nchw),
            ic,
            oc,
            h,
            w,
            3,
            1,
            1,
            L0Activation::ReLU,
            L0ResidualMode::PreAct,
        )
        .expect("ref conv");

        let mut x_nhwc = vec![0.0_f32; h * w * ic];
        let mut r_nhwc = vec![0.0_f32; h * w * oc];
        for c in 0..ic {
            for y in 0..h {
                for x in 0..w {
                    x_nhwc[(y * w + x) * ic + c] = x_nchw[(c * h + y) * w + x];
                }
            }
        }
        for c in 0..oc {
            for y in 0..h {
                for x in 0..w {
                    r_nhwc[(y * w + x) * oc + c] = res_nchw[(c * h + y) * w + x];
                }
            }
        }
        let wcp = pack_weights_oihw_to_cpu_f32_oc8(&wc, oc, ic, 3).expect("pack");
        let bcp = pad_bias(&bc, 8);
        let mut out_c = vec![0.0_f32; h * w * oc];
        let op2 = LaminarCpuOp {
            kind: CpuVisionOpKind::Conv2dFp32 as i32,
            batch: 1,
            in_ch: ic as i32,
            out_ch: oc as i32,
            in_h: h as i32,
            in_w: w as i32,
            out_h: h as i32,
            out_w: w as i32,
            kernel_size: 3,
            stride: 1,
            pad: 1,
            relu: 1,
            has_residual: 1,
            in_ptr: x_nhwc.as_ptr().cast::<u8>(),
            res_ptr: r_nhwc.as_ptr().cast::<u8>(),
            w_ptr: wcp.as_ptr().cast::<u8>(),
            b_ptr: bcp.as_ptr(),
            out_ptr: out_c.as_mut_ptr().cast::<u8>(),
            ..LaminarCpuOp::default()
        };
        // SAFETY: Valid pointers for test op.
        unsafe {
            (lib.run_graph)(&raw const op2, 1, 1);
        }
        let mut max_c = 0.0_f32;
        for c in 0..oc {
            for y in 0..h {
                for x in 0..w {
                    let got = out_c[(y * w + x) * oc + c];
                    let exp = ref_conv[(c * h + y) * w + x];
                    max_c = max_c.max((got - exp).abs());
                }
            }
        }
        assert!(max_c < 1e-4, "Conv2dFp32 max_err={max_c}");

        // 3. Verify Conv2dVnniU8 quantized accuracy against exact integer+dequant reference.
        let x_max = x_nchw.iter().fold(1e-3_f32, |m, &v| m.max(v));
        let in_sc = x_max / 255.0;
        let inv_in = 1.0 / in_sc;
        let ic_pad = ic.div_ceil(8) * 8;
        let mut x_u8 = vec![0u8; h * w * ic_pad];
        for y in 0..h {
            for x in 0..w {
                for c in 0..ic {
                    x_u8[(y * w + x) * ic_pad + c] = (x_nchw[(c * h + y) * w + x] * inv_in)
                        .round()
                        .clamp(0.0, 255.0)
                        as u8;
                }
            }
        }
        let (w_i8, w_sc) = quantize_weights_per_channel_i8(&wc, oc);
        let w_vp = pack_weights_oihw_to_cpu_vnni_oc16_ic4(&w_i8, oc, ic, 3).expect("pack vnni");
        let sc_out: Vec<f32> = w_sc.iter().map(|&ws| ws * in_sc).collect();
        let ref_nores = reference_conv2d_l0_f64(
            &x_nchw,
            &wc,
            &bc,
            None,
            ic,
            oc,
            h,
            w,
            3,
            1,
            1,
            L0Activation::ReLU,
            L0ResidualMode::None,
        )
        .expect("ref nores");
        let out_max = ref_nores.iter().fold(1e-3_f32, |m, &v| m.max(v));
        let inv_out = 255.0 / out_max;
        let mut out_u8 = vec![0u8; h * w * oc];
        let op3 = LaminarCpuOp {
            kind: CpuVisionOpKind::Conv2dVnniU8 as i32,
            batch: 1,
            in_ch: ic as i32,
            out_ch: oc as i32,
            in_h: h as i32,
            in_w: w as i32,
            out_h: h as i32,
            out_w: w as i32,
            kernel_size: 3,
            stride: 1,
            pad: 1,
            relu: 1,
            has_residual: 0,
            scale0: inv_out,
            in_ptr: x_u8.as_ptr(),
            w_ptr: w_vp.as_ptr().cast::<u8>(),
            b_ptr: bcp.as_ptr(),
            scale_ptr: sc_out.as_ptr(),
            out_ptr: out_u8.as_mut_ptr(),
            ..LaminarCpuOp::default()
        };
        // SAFETY: Valid pointers for test op.
        unsafe {
            (lib.run_graph)(&raw const op3, 1, 1);
        }
        let mut max_q = 0.0_f32;
        for c in 0..oc {
            for y in 0..h {
                for x in 0..w {
                    let got = f32::from(out_u8[(y * w + x) * oc + c]) / inv_out;
                    let exp = ref_nores[(c * h + y) * w + x];
                    max_q = max_q.max((got - exp).abs());
                }
            }
        }
        assert!(
            max_q < 0.03 * out_max + 0.01,
            "Conv2dVnniU8 dequant max_err={max_q} (out_max={out_max})"
        );

        // 4. Verify BgrLetterboxStemVnniU8 (k=6 s=4, multi-threaded) against FP64 reference.
        let stem_max = ref_out.iter().fold(1e-3_f32, |m, &v| m.max(v));
        let inv_stem_out = 255.0 / stem_max;
        let (ws_i8, ws_sc) = quantize_weights_per_channel_i8(&w_oihw, out_ch);
        let ws_vp =
            pack_weights_oihw_to_cpu_vnni_oc16_ic4(&ws_i8, out_ch, 3, ks).expect("pack stem vnni");
        let ws_sc_eff: Vec<f32> = ws_sc.iter().map(|&s| s / 255.0).collect();
        let mut stem_u8 = vec![0u8; out_h * out_w * out_ch];
        let op4 = LaminarCpuOp {
            kind: CpuVisionOpKind::BgrLetterboxStemVnniU8 as i32,
            batch: 1,
            in_ch: 3,
            out_ch: out_ch as i32,
            in_h: dst_h as i32,
            in_w: dst_w as i32,
            out_h: out_h as i32,
            out_w: out_w as i32,
            kernel_size: ks as i32,
            stride: stride as i32,
            pad: pad as i32,
            relu: 1,
            scale0: inv_stem_out,
            extra0: src_h as i32,
            extra1: src_w as i32,
            extra2: 114,
            in_ptr: bgr.as_ptr(),
            w_ptr: ws_vp.as_ptr().cast::<u8>(),
            b_ptr: bp.as_ptr(),
            scale_ptr: ws_sc_eff.as_ptr(),
            out_ptr: stem_u8.as_mut_ptr(),
            ..LaminarCpuOp::default()
        };
        // SAFETY: Valid pointers for multi-threaded test op.
        unsafe {
            (lib.run_graph)(&raw const op4, 1, 4);
        }
        let mut max_sv = 0.0_f32;
        for c in 0..out_ch {
            for y in 0..out_h {
                for x in 0..out_w {
                    let got = f32::from(stem_u8[(y * out_w + x) * out_ch + c]) / inv_stem_out;
                    let exp = ref_out[(c * out_h + y) * out_w + x];
                    max_sv = max_sv.max((got - exp).abs());
                }
            }
        }
        assert!(
            max_sv < 0.04 * stem_max + 0.02,
            "BgrLetterboxStemVnniU8 dequant max_err={max_sv} (stem_max={stem_max})"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        clippy::cast_possible_wrap,
        clippy::cast_sign_loss,
        clippy::type_complexity,
        reason = "verifies all 6 Conv2dVnniU8 variants (incl. 24-ch 8x12 tail + residual) and batched DSNT parity"
    )]
    fn cpu_vision_vnni_u8_all_variants_and_dsnt_match_reference() {
        let lib = load_cpu_vision_lib().expect("compile and load CPU SIMD vision library");

        // Test all 6 (ks, stride, pad) x has_res combinations including out_ch=24 (8x12 tail).
        let cases: &[(usize, usize, usize, usize, usize, usize, usize, bool)] = &[
            (1, 1, 0, 20, 28, 32, 24, false),
            (1, 1, 0, 20, 28, 24, 24, true),
            (3, 1, 1, 20, 30, 24, 24, false),
            (3, 1, 1, 20, 30, 24, 24, true),
            (3, 2, 1, 32, 44, 32, 48, false),
            (3, 2, 1, 32, 44, 32, 24, true),
        ];

        for &(ks, stride, pad, in_h, in_w, ic, oc, has_res) in cases {
            let out_h = (in_h + 2 * pad - ks) / stride + 1;
            let out_w = (in_w + 2 * pad - ks) / stride + 1;
            let x_u8: Vec<u8> = (0..in_h * in_w * ic)
                .map(|i| ((i.wrapping_mul(31) + 7) % 180) as u8)
                .collect();
            let res_u8: Vec<u8> = (0..out_h * out_w * oc)
                .map(|i| ((i.wrapping_mul(17) + 11) % 160) as u8)
                .collect();
            let w_i8: Vec<i8> = (0..oc * ic * ks * ks)
                .map(|i| (((i.wrapping_mul(29) + 5) % 63) as i32 - 31) as i8)
                .collect();
            let w_vp = pack_weights_oihw_to_cpu_vnni_oc16_ic4(&w_i8, oc, ic, ks).expect("pack");
            let sc: Vec<f32> = (0..oc).map(|c| 0.00035 + (c as f32) * 0.00001).collect();
            let b: Vec<f32> = (0..oc).map(|c| (c as f32 - 12.0) * 0.15).collect();
            let inv_out = 9.0_f32;
            let res_s = 0.008_f32;

            let mut out_u8 = vec![0u8; out_h * out_w * oc];
            let op = LaminarCpuOp {
                kind: CpuVisionOpKind::Conv2dVnniU8 as i32,
                batch: 1,
                in_ch: ic as i32,
                out_ch: oc as i32,
                in_h: in_h as i32,
                in_w: in_w as i32,
                out_h: out_h as i32,
                out_w: out_w as i32,
                kernel_size: ks as i32,
                stride: stride as i32,
                pad: pad as i32,
                relu: 1,
                has_residual: i32::from(has_res),
                scale0: inv_out,
                scale1: res_s,
                in_ptr: x_u8.as_ptr(),
                res_ptr: if has_res {
                    res_u8.as_ptr()
                } else {
                    std::ptr::null()
                },
                w_ptr: w_vp.as_ptr().cast::<u8>(),
                b_ptr: b.as_ptr(),
                scale_ptr: sc.as_ptr(),
                out_ptr: out_u8.as_mut_ptr(),
                ..LaminarCpuOp::default()
            };
            // SAFETY: Valid buffers matching op dimensions.
            unsafe {
                (lib.run_graph)(&raw const op, 1, 0);
            }

            let mut max_diff = 0i32;
            for oh in 0..out_h {
                for ow in 0..out_w {
                    for c in 0..oc {
                        let mut acc = 0i32;
                        for ky in 0..ks {
                            let iy = (oh * stride + ky) as isize - pad as isize;
                            if iy < 0 || iy >= in_h as isize {
                                continue;
                            }
                            for kx in 0..ks {
                                let ix = (ow * stride + kx) as isize - pad as isize;
                                if ix < 0 || ix >= in_w as isize {
                                    continue;
                                }
                                let xb = ((iy as usize) * in_w + (ix as usize)) * ic;
                                let k = ky * ks + kx;
                                for ci in 0..ic {
                                    acc += i32::from(x_u8[xb + ci])
                                        * i32::from(w_i8[(c * ic + ci) * (ks * ks) + k]);
                                }
                            }
                        }
                        let idx = (oh * out_w + ow) * oc + c;
                        let mut f = f64::from(acc) * f64::from(sc[c]) + f64::from(b[c]);
                        if has_res {
                            f += f64::from(res_u8[idx]) * f64::from(res_s);
                        }
                        let q = (f * f64::from(inv_out)).clamp(0.0, 255.0).round() as i32;
                        let diff = (i32::from(out_u8[idx]) - q).abs();
                        max_diff = max_diff.max(diff);
                    }
                }
            }
            assert!(
                max_diff <= 1,
                "Conv2dVnniU8 ks={ks} s={stride} res={has_res} ic={ic} oc={oc}: max_diff={max_diff}"
            );
        }

        // Verify Dsnt2dSoftArgmax in both batch-parallel (T=0, batch=12 -> batch_idx >= 0) and T=1.
        let (batch, num_kp, h, w) = (12usize, 4usize, 16usize, 16usize);
        let c_pad = num_kp.div_ceil(8) * 8;
        let hw = h * w;
        let logits: Vec<f32> = (0..batch * hw * c_pad)
            .map(|i| ((i.wrapping_mul(19) + 3) % 47) as f32 * 0.12 - 2.5)
            .collect();
        for &threads in &[1i32, 0i32] {
            let mut corners = vec![0.0_f32; batch * num_kp * 2];
            let mut vars = vec![0.0_f32; batch * num_kp * 2];
            let op = LaminarCpuOp {
                kind: CpuVisionOpKind::Dsnt2dSoftArgmax as i32,
                batch: batch as i32,
                in_ch: num_kp as i32,
                in_h: h as i32,
                in_w: w as i32,
                in_ptr: logits.as_ptr().cast::<u8>(),
                out_ptr: corners.as_mut_ptr().cast::<u8>(),
                out1_ptr: vars.as_mut_ptr().cast::<u8>(),
                ..LaminarCpuOp::default()
            };
            // SAFETY: Valid buffers for DSNT op.
            unsafe {
                (lib.run_graph)(&raw const op, 1, threads);
            }
            let mut max_err = 0.0_f64;
            for b in 0..batch {
                for kp in 0..num_kp {
                    let base = b * hw * c_pad;
                    let mut gmax = f64::NEG_INFINITY;
                    for p in 0..hw {
                        gmax = gmax.max(f64::from(logits[base + p * c_pad + kp]));
                    }
                    let mut sw = 0.0_f64;
                    let mut sx = 0.0_f64;
                    let mut sy = 0.0_f64;
                    let mut ew = vec![0.0_f64; hw];
                    for y in 0..h {
                        let cy = (y as f64 + 0.5) / h as f64;
                        for x in 0..w {
                            let p = y * w + x;
                            let e = (f64::from(logits[base + p * c_pad + kp]) - gmax).exp();
                            ew[p] = e;
                            sw += e;
                            sx += e * ((x as f64 + 0.5) / w as f64);
                            sy += e * cy;
                        }
                    }
                    let ex = sx / sw.max(1e-30);
                    let ey = sy / sw.max(1e-30);
                    let mut vx = 0.0_f64;
                    let mut vy = 0.0_f64;
                    for y in 0..h {
                        let dy = (y as f64 + 0.5) / h as f64 - ey;
                        for x in 0..w {
                            let dx = (x as f64 + 0.5) / w as f64 - ex;
                            let pr = ew[y * w + x] / sw.max(1e-30);
                            vx += pr * dx * dx;
                            vy += pr * dy * dy;
                        }
                    }
                    let idx = (b * num_kp + kp) * 2;
                    max_err = max_err
                        .max((f64::from(corners[idx]) - ex).abs())
                        .max((f64::from(corners[idx + 1]) - ey).abs())
                        .max((f64::from(vars[idx]) - vx).abs())
                        .max((f64::from(vars[idx + 1]) - vy).abs());
                }
            }
            assert!(
                max_err < 1e-5,
                "Dsnt2dSoftArgmax threads={threads} max_err={max_err}"
            );
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        clippy::cast_possible_wrap,
        reason = "verifies bit-exact parity of multi-op vertical oy-strip fusion vs unfused single-thread graph"
    )]
    fn cpu_vision_vertical_strip_fusion_matches_unfused_exact() {
        let lib = load_cpu_vision_lib().expect("load cpu vision lib");
        // Compact ProposalFPN-shaped 12-op INT8 graph exercising:
        //   - FUSED_STEM_CONV3X3_S2 (op 0 -> op 1)
        //   - FUSED_CONV_TO_1X1 (op 6 -> op 7)
        //   - FUSED_FPN_4OP_CHAIN (op 8 -> op 9 -> op 10 -> op 11)
        let bgr: Vec<u8> = (0usize..(96 * 128 * 3))
            .map(|i| ((i.wrapping_mul(37) + 19) % 251) as u8)
            .collect();
        let make_weights = |n: usize, seed: usize| -> Vec<i8> {
            (0..n)
                .map(|i| (((i.wrapping_mul(17) + seed * 13) % 15) as i8) - 7)
                .collect()
        };

        let mut weights: Vec<Vec<i8>> = Vec::new();
        let mut scales: Vec<Vec<f32>> = Vec::new();
        let mut biases: Vec<Vec<f32>> = Vec::new();

        weights.push(
            pack_weights_oihw_to_cpu_vnni_oc16_ic4(&make_weights(16 * 3 * 9, 1), 16, 3, 3)
                .expect("pack stem"),
        );
        scales.push((0..16).map(|c| 0.0004 + (c as f32) * 1e-5).collect());
        biases.push((0..16).map(|c| -0.05 + (c as f32) * 0.01).collect());

        #[expect(clippy::type_complexity, reason = "compact test fixture table")]
        let conv_specs: &[(
            usize,
            Option<usize>,
            usize,
            usize,
            usize,
            usize,
            usize,
            usize,
            usize,
            usize,
            usize,
            usize,
        )] = &[
            (0, None, 1, 32, 48, 16, 24, 16, 32, 3, 2, 1),
            (1, None, 2, 16, 24, 16, 24, 32, 32, 3, 1, 1),
            (2, Some(1), 3, 16, 24, 16, 24, 32, 32, 3, 1, 1),
            (3, None, 4, 16, 24, 8, 12, 32, 48, 3, 2, 1),
            (4, None, 5, 8, 12, 8, 12, 48, 48, 3, 1, 1),
            (5, Some(4), 6, 8, 12, 8, 12, 48, 48, 3, 1, 1),
            (6, None, 7, 8, 12, 8, 12, 48, 32, 1, 1, 0),
            (3, None, 8, 16, 24, 16, 24, 32, 32, 1, 1, 0),
        ];
        for (idx, &(_, _, _, _, _, _, _, ic, oc, ks, _, _)) in conv_specs.iter().enumerate() {
            weights.push(
                pack_weights_oihw_to_cpu_vnni_oc16_ic4(
                    &make_weights(oc * ic * ks * ks, idx + 2),
                    oc,
                    ic,
                    ks,
                )
                .expect("pack conv"),
            );
            scales.push((0..oc).map(|c| 0.0003 + (c as f32) * 5e-6).collect());
            biases.push((0..oc).map(|c| 0.02 - (c as f32) * 0.002).collect());
        }
        weights.push(
            pack_weights_oihw_to_cpu_vnni_oc16_ic4(&make_weights(32 * 32 * 9, 20), 32, 32, 3)
                .expect("pack smooth"),
        );
        scales.push((0..32).map(|c| 0.00035 + (c as f32) * 4e-6).collect());
        biases.push((0..32).map(|c| 0.01 + (c as f32) * 0.001).collect());

        let w_head: Vec<f32> = (0usize..(5 * 32))
            .map(|i| (((i.wrapping_mul(11) + 5) % 19) as f32 - 9.0) * 0.01)
            .collect();
        let b_head: Vec<f32> = vec![0.1, -0.2, 0.05, 0.3, -0.15];

        let run_with_threads = |threads: i32| -> Vec<f32> {
            let mut bufs: Vec<Vec<u8>> = vec![
                vec![0u8; 32 * 48 * 16],
                vec![0u8; 16 * 24 * 32],
                vec![0u8; 16 * 24 * 32],
                vec![0u8; 16 * 24 * 32],
                vec![0u8; 8 * 12 * 48],
                vec![0u8; 8 * 12 * 48],
                vec![0u8; 8 * 12 * 48],
                vec![0u8; 8 * 12 * 32],
                vec![0u8; 16 * 24 * 32],
                vec![0u8; 16 * 24 * 32],
                vec![0u8; 16 * 24 * 32],
            ];
            let mut head_out = vec![0.0f32; 5 * 16 * 24];
            let mut ops: Vec<LaminarCpuOp> = Vec::with_capacity(12);
            ops.push(LaminarCpuOp {
                kind: CpuVisionOpKind::BgrLetterboxStemVnniU8 as i32,
                batch: 1,
                in_ch: 3,
                out_ch: 16,
                in_h: 64,
                in_w: 96,
                out_h: 32,
                out_w: 48,
                kernel_size: 3,
                stride: 2,
                pad: 1,
                relu: 1,
                extra0: 96,
                extra1: 128,
                extra2: 114,
                scale0: 8.0,
                in_ptr: bgr.as_ptr(),
                w_ptr: weights[0].as_ptr().cast::<u8>(),
                b_ptr: biases[0].as_ptr(),
                scale_ptr: scales[0].as_ptr(),
                out_ptr: bufs[0].as_mut_ptr(),
                ..LaminarCpuOp::default()
            });
            for (idx, &(ib, rb, ob, ih, iw, oh, ow, ic, oc, ks, st, pad)) in
                conv_specs.iter().enumerate()
            {
                ops.push(LaminarCpuOp {
                    kind: CpuVisionOpKind::Conv2dVnniU8 as i32,
                    batch: 1,
                    in_ch: ic as i32,
                    out_ch: oc as i32,
                    in_h: ih as i32,
                    in_w: iw as i32,
                    out_h: oh as i32,
                    out_w: ow as i32,
                    kernel_size: ks as i32,
                    stride: st as i32,
                    pad: pad as i32,
                    relu: 1,
                    has_residual: i32::from(rb.is_some()),
                    scale0: 8.0,
                    scale1: 0.01,
                    in_ptr: bufs[ib].as_ptr(),
                    res_ptr: rb.map_or(std::ptr::null(), |r| bufs[r].as_ptr()),
                    w_ptr: weights[idx + 1].as_ptr().cast::<u8>(),
                    b_ptr: biases[idx + 1].as_ptr(),
                    scale_ptr: scales[idx + 1].as_ptr(),
                    out_ptr: bufs[ob].as_mut_ptr(),
                    ..LaminarCpuOp::default()
                });
            }
            ops.push(LaminarCpuOp {
                kind: CpuVisionOpKind::BilinearUpsampleAddU8 as i32,
                batch: 1,
                in_ch: 32,
                out_ch: 32,
                in_h: 8,
                in_w: 12,
                out_h: 16,
                out_w: 24,
                scale0: 0.01,
                scale1: 0.01,
                scale2: 100.0,
                in_ptr: bufs[7].as_ptr(),
                res_ptr: bufs[8].as_ptr(),
                out_ptr: bufs[9].as_mut_ptr(),
                ..LaminarCpuOp::default()
            });
            let sm_idx = conv_specs.len() + 1;
            ops.push(LaminarCpuOp {
                kind: CpuVisionOpKind::Conv2dVnniU8 as i32,
                batch: 1,
                in_ch: 32,
                out_ch: 32,
                in_h: 16,
                in_w: 24,
                out_h: 16,
                out_w: 24,
                kernel_size: 3,
                stride: 1,
                pad: 1,
                relu: 1,
                scale0: 8.0,
                in_ptr: bufs[9].as_ptr(),
                w_ptr: weights[sm_idx].as_ptr().cast::<u8>(),
                b_ptr: biases[sm_idx].as_ptr(),
                scale_ptr: scales[sm_idx].as_ptr(),
                out_ptr: bufs[10].as_mut_ptr(),
                ..LaminarCpuOp::default()
            });
            ops.push(LaminarCpuOp {
                kind: CpuVisionOpKind::HeadConv1x1U8 as i32,
                batch: 1,
                in_ch: 32,
                out_ch: 5,
                in_h: 16,
                in_w: 24,
                out_h: 16,
                out_w: 24,
                scale0: 0.01,
                in_ptr: bufs[10].as_ptr(),
                w_ptr: w_head.as_ptr().cast::<u8>(),
                b_ptr: b_head.as_ptr(),
                out_ptr: head_out.as_mut_ptr().cast::<u8>(),
                ..LaminarCpuOp::default()
            });
            // SAFETY: Valid op slice and buffers alive for call duration.
            unsafe {
                (lib.run_graph)(ops.as_ptr(), ops.len() as i32, threads);
            }
            head_out
        };

        let ref_unfused = run_with_threads(1);
        let fused_mt = run_with_threads(0);
        let max_diff = ref_unfused
            .iter()
            .zip(fused_mt.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff <= 1e-6,
            "vertical oy-strip fused 12-op graph diverged from unfused 1T ref: max_diff={max_diff}"
        );
    }

    #[test]
    #[ignore = "live latency microbenchmark run manually under keel-lock -x"]
    #[expect(
        clippy::too_many_lines,
        clippy::cast_possible_wrap,
        reason = "benchmarks single-op Conv2dVnniU8 layers and synthetic 17-op ProposalFPN-960 INT8 graph"
    )]
    fn bench_cpu_vision_vnni_latency() {
        let lib = load_cpu_vision_lib().expect("load cpu vision lib");
        println!(
            "CPU Vision ISA: {:?} | topology: {}P + {}E = {} physical cores",
            CpuVisionIsaInfo::from_flags(lib.isa_flags),
            lib.pcores,
            lib.ecores,
            lib.pcores + lib.ecores
        );

        let bench_op = |label: &str, op: &LaminarCpuOp, macs: f64, iters: usize| {
            for _ in 0..20 {
                // SAFETY: Valid op pointers.
                unsafe {
                    (lib.run_graph)(op, 1, 0);
                }
            }
            let mut times = Vec::with_capacity(iters);
            for _ in 0..iters {
                let t0 = std::time::Instant::now();
                // SAFETY: Valid op pointers.
                unsafe {
                    (lib.run_graph)(op, 1, 0);
                }
                times.push(t0.elapsed().as_secs_f64() * 1e3);
            }
            times.sort_by(f64::total_cmp);
            let p50 = times[times.len() / 2];
            let min = times[0];
            let gops = (2.0 * macs) / (p50 * 1e-3) / 1e9;
            println!("  {label:<38} p50={p50:.4} ms  min={min:.4} ms  ({gops:.1} GOPS)");
        };

        // 1. 3x3 s=2 p=1 240x320 32->48
        {
            let (ih, iw, oh, ow, ic, oc) = (240usize, 320, 120, 160, 32, 48);
            let x = vec![17u8; ih * iw * ic];
            let w_raw = vec![3i8; oc * ic * 9];
            let w = pack_weights_oihw_to_cpu_vnni_oc16_ic4(&w_raw, oc, ic, 3).unwrap();
            let sc = vec![0.0005f32; oc];
            let b = vec![0.1f32; oc];
            let mut out = vec![0u8; oh * ow * oc];
            let op = LaminarCpuOp {
                kind: CpuVisionOpKind::Conv2dVnniU8 as i32,
                batch: 1,
                in_ch: ic as i32,
                out_ch: oc as i32,
                in_h: ih as i32,
                in_w: iw as i32,
                out_h: oh as i32,
                out_w: ow as i32,
                kernel_size: 3,
                stride: 2,
                pad: 1,
                relu: 1,
                scale0: 8.0,
                in_ptr: x.as_ptr(),
                w_ptr: w.as_ptr().cast::<u8>(),
                b_ptr: b.as_ptr(),
                scale_ptr: sc.as_ptr(),
                out_ptr: out.as_mut_ptr(),
                ..LaminarCpuOp::default()
            };
            bench_op(
                "Conv2dVnniU8 3x3 s=2 240x320 32->48",
                &op,
                (oh * ow * ic * oc * 9) as f64,
                200,
            );
        }

        // 2. 3x3 s=1 p=1 + res 120x160 24->24 (8x12 exact tail!)
        {
            let (ih, iw, oh, ow, ic, oc) = (120usize, 160, 120, 160, 24, 24);
            let x = vec![17u8; ih * iw * ic];
            let r = vec![11u8; oh * ow * oc];
            let w_raw = vec![3i8; oc * ic * 9];
            let w = pack_weights_oihw_to_cpu_vnni_oc16_ic4(&w_raw, oc, ic, 3).unwrap();
            let sc = vec![0.0005f32; oc];
            let b = vec![0.1f32; oc];
            let mut out = vec![0u8; oh * ow * oc];
            let op = LaminarCpuOp {
                kind: CpuVisionOpKind::Conv2dVnniU8 as i32,
                batch: 1,
                in_ch: ic as i32,
                out_ch: oc as i32,
                in_h: ih as i32,
                in_w: iw as i32,
                out_h: oh as i32,
                out_w: ow as i32,
                kernel_size: 3,
                stride: 1,
                pad: 1,
                relu: 1,
                has_residual: 1,
                scale0: 8.0,
                scale1: 0.01,
                in_ptr: x.as_ptr(),
                res_ptr: r.as_ptr(),
                w_ptr: w.as_ptr().cast::<u8>(),
                b_ptr: b.as_ptr(),
                scale_ptr: sc.as_ptr(),
                out_ptr: out.as_mut_ptr(),
                ..LaminarCpuOp::default()
            };
            bench_op(
                "Conv2dVnniU8 3x3 s=1+res 120x160 24->24",
                &op,
                (oh * ow * ic * oc * 9) as f64,
                200,
            );
        }

        // 3. 1x1 s=1 p=0 60x80 48->24 (8x12 exact tail!)
        {
            let (ih, iw, ic, oc) = (60usize, 80, 48, 24);
            let x = vec![17u8; ih * iw * ic];
            let w_raw = vec![3i8; oc * ic];
            let w = pack_weights_oihw_to_cpu_vnni_oc16_ic4(&w_raw, oc, ic, 1).unwrap();
            let sc = vec![0.0005f32; oc];
            let b = vec![0.1f32; oc];
            let mut out = vec![0u8; ih * iw * oc];
            let op = LaminarCpuOp {
                kind: CpuVisionOpKind::Conv2dVnniU8 as i32,
                batch: 1,
                in_ch: ic as i32,
                out_ch: oc as i32,
                in_h: ih as i32,
                in_w: iw as i32,
                out_h: ih as i32,
                out_w: iw as i32,
                kernel_size: 1,
                stride: 1,
                pad: 0,
                relu: 1,
                scale0: 8.0,
                in_ptr: x.as_ptr(),
                w_ptr: w.as_ptr().cast::<u8>(),
                b_ptr: b.as_ptr(),
                scale_ptr: sc.as_ptr(),
                out_ptr: out.as_mut_ptr(),
                ..LaminarCpuOp::default()
            };
            bench_op(
                "Conv2dVnniU8 1x1 s=1 60x80 48->24",
                &op,
                (ih * iw * ic * oc) as f64,
                400,
            );
        }

        // 4. Full ProposalFPN-960-shaped 16-op INT8 multi-op graph (incl. 1440x1080 BGR stem!)
        {
            let bgr = vec![120u8; 1080 * 1440 * 3];
            let mut bufs: Vec<Vec<u8>> = vec![
                vec![0u8; 240 * 320 * 16], // 0: stem s4 (720x960 -> 240x320 or 960x720 k6s4 -> 180x240)
                vec![0u8; 120 * 160 * 32], // 1: s8
                vec![0u8; 120 * 160 * 32], // 2: s8 res1
                vec![0u8; 120 * 160 * 32], // 3: s8 res2
                vec![0u8; 60 * 80 * 48],   // 4: s16 down
                vec![0u8; 60 * 80 * 48],   // 5: s16 res1
                vec![0u8; 60 * 80 * 48],   // 6: s16 res2
                vec![0u8; 60 * 80 * 32],   // 7: fpn p4 lat
                vec![0u8; 120 * 160 * 32], // 8: fpn p3 lat
                vec![0u8; 120 * 160 * 32], // 9: fpn up+add
                vec![0u8; 120 * 160 * 32], // 10: fpn smooth
            ];
            let mut head_out = vec![0.0f32; 5 * 120 * 160];
            let mut weights: Vec<Vec<i8>> = Vec::new();
            let mut scales: Vec<Vec<f32>> = Vec::new();
            let mut biases: Vec<Vec<f32>> = Vec::new();
            let mut ops: Vec<LaminarCpuOp> = Vec::new();

            // Stem 1440x1080 -> 720x960 k3 s2 -> 360x480? Use 720x960 -> 240x320 k3s2 on 480x640
            // Actually ProposalFPN 960 uses 720x960 (or 544x960 -> 180x320): use exact 480x640 k3s2 -> 240x320x16
            let w_stem =
                pack_weights_oihw_to_cpu_vnni_oc16_ic4(&vec![2i8; 16 * 3 * 9], 16, 3, 3).unwrap();
            weights.push(w_stem);
            scales.push(vec![0.001f32; 16]);
            biases.push(vec![0.0f32; 16]);
            ops.push(LaminarCpuOp {
                kind: CpuVisionOpKind::BgrLetterboxStemVnniU8 as i32,
                batch: 1,
                in_ch: 3,
                out_ch: 16,
                in_h: 480,
                in_w: 640,
                out_h: 240,
                out_w: 320,
                kernel_size: 3,
                stride: 2,
                pad: 1,
                relu: 1,
                extra0: 1080,
                extra1: 1440,
                extra2: 114,
                scale0: 8.0,
                in_ptr: bgr.as_ptr(),
                w_ptr: weights.last().unwrap().as_ptr().cast::<u8>(),
                b_ptr: biases.last().unwrap().as_ptr(),
                scale_ptr: scales.last().unwrap().as_ptr(),
                out_ptr: bufs[0].as_mut_ptr(),
                ..LaminarCpuOp::default()
            });

            #[expect(clippy::type_complexity, reason = "compact test fixture table")]
            let conv_specs: &[(
                usize,
                Option<usize>,
                usize,
                usize,
                usize,
                usize,
                usize,
                usize,
                usize,
                usize,
                usize,
                usize,
            )] = &[
                // (in_b, res_b, out_b, ih, iw, oh, ow, ic, oc, ks, st, pad)
                (0, None, 1, 240, 320, 120, 160, 16, 32, 3, 2, 1),
                (1, None, 2, 120, 160, 120, 160, 32, 32, 3, 1, 1),
                (2, Some(1), 3, 120, 160, 120, 160, 32, 32, 3, 1, 1),
                (3, None, 4, 120, 160, 60, 80, 32, 48, 3, 2, 1),
                (4, None, 5, 60, 80, 60, 80, 48, 48, 3, 1, 1),
                (5, Some(4), 6, 60, 80, 60, 80, 48, 48, 3, 1, 1),
                (6, None, 7, 60, 80, 60, 80, 48, 32, 1, 1, 0),
                (3, None, 8, 120, 160, 120, 160, 32, 32, 1, 1, 0),
            ];
            for &(ib, rb, ob, ih, iw, oh, ow, ic, oc, ks, st, pad) in conv_specs {
                weights.push(
                    pack_weights_oihw_to_cpu_vnni_oc16_ic4(
                        &vec![2i8; oc * ic * ks * ks],
                        oc,
                        ic,
                        ks,
                    )
                    .unwrap(),
                );
                scales.push(vec![0.0005f32; oc]);
                biases.push(vec![0.0f32; oc]);
                ops.push(LaminarCpuOp {
                    kind: CpuVisionOpKind::Conv2dVnniU8 as i32,
                    batch: 1,
                    in_ch: ic as i32,
                    out_ch: oc as i32,
                    in_h: ih as i32,
                    in_w: iw as i32,
                    out_h: oh as i32,
                    out_w: ow as i32,
                    kernel_size: ks as i32,
                    stride: st as i32,
                    pad: pad as i32,
                    relu: 1,
                    has_residual: i32::from(rb.is_some()),
                    scale0: 8.0,
                    scale1: 0.01,
                    in_ptr: bufs[ib].as_ptr(),
                    res_ptr: rb.map_or(std::ptr::null(), |r| bufs[r].as_ptr()),
                    w_ptr: weights.last().unwrap().as_ptr().cast::<u8>(),
                    b_ptr: biases.last().unwrap().as_ptr(),
                    scale_ptr: scales.last().unwrap().as_ptr(),
                    out_ptr: bufs[ob].as_mut_ptr(),
                    ..LaminarCpuOp::default()
                });
            }

            // UpsampleAddU8 60x80 -> 120x160
            ops.push(LaminarCpuOp {
                kind: CpuVisionOpKind::BilinearUpsampleAddU8 as i32,
                batch: 1,
                in_ch: 32,
                out_ch: 32,
                in_h: 60,
                in_w: 80,
                out_h: 120,
                out_w: 160,
                scale0: 0.01,
                scale1: 0.01,
                scale2: 100.0,
                in_ptr: bufs[7].as_ptr(),
                res_ptr: bufs[8].as_ptr(),
                out_ptr: bufs[9].as_mut_ptr(),
                ..LaminarCpuOp::default()
            });

            // Smooth 3x3 s=1 120x160 32->32
            weights.push(
                pack_weights_oihw_to_cpu_vnni_oc16_ic4(&vec![2i8; 32 * 32 * 9], 32, 32, 3).unwrap(),
            );
            scales.push(vec![0.0005f32; 32]);
            biases.push(vec![0.0f32; 32]);
            ops.push(LaminarCpuOp {
                kind: CpuVisionOpKind::Conv2dVnniU8 as i32,
                batch: 1,
                in_ch: 32,
                out_ch: 32,
                in_h: 120,
                in_w: 160,
                out_h: 120,
                out_w: 160,
                kernel_size: 3,
                stride: 1,
                pad: 1,
                relu: 1,
                scale0: 8.0,
                in_ptr: bufs[9].as_ptr(),
                w_ptr: weights.last().unwrap().as_ptr().cast::<u8>(),
                b_ptr: biases.last().unwrap().as_ptr(),
                scale_ptr: scales.last().unwrap().as_ptr(),
                out_ptr: bufs[10].as_mut_ptr(),
                ..LaminarCpuOp::default()
            });

            // Head 1x1 U8 32->5
            let w_head = vec![0.01f32; 5 * 32];
            let b_head = [0.0f32; 5];
            ops.push(LaminarCpuOp {
                kind: CpuVisionOpKind::HeadConv1x1U8 as i32,
                batch: 1,
                in_ch: 32,
                out_ch: 5,
                in_h: 120,
                in_w: 160,
                out_h: 120,
                out_w: 160,
                scale0: 0.01,
                in_ptr: bufs[10].as_ptr(),
                w_ptr: w_head.as_ptr().cast::<u8>(),
                b_ptr: b_head.as_ptr(),
                out_ptr: head_out.as_mut_ptr().cast::<u8>(),
                ..LaminarCpuOp::default()
            });

            for _ in 0..20 {
                // SAFETY: Valid op slice.
                unsafe {
                    (lib.run_graph)(ops.as_ptr(), ops.len() as i32, 0);
                }
            }
            let mut times = Vec::with_capacity(200);
            for _ in 0..200 {
                let t0 = std::time::Instant::now();
                // SAFETY: Valid op slice.
                unsafe {
                    (lib.run_graph)(ops.as_ptr(), ops.len() as i32, 0);
                }
                times.push(t0.elapsed().as_secs_f64() * 1e3);
            }
            times.sort_by(f64::total_cmp);
            println!(
                "  {:<38} p50={:.4} ms  p95={:.4} ms  min={:.4} ms",
                "ProposalFPN-shaped 12-op INT8 graph",
                times[times.len() / 2],
                times[times.len() * 95 / 100],
                times[0]
            );
            std::hint::black_box(&head_out);
        }
    }

    #[test]
    fn hybrid_pool_alternating_wake_counts_stress() {
        let lib = load_cpu_vision_lib().expect("compile cpu vision lib");
        let n_bytes: usize = 512 * 1024;
        let src: Vec<u8> = (0..n_bytes)
            .map(|i| (i.wrapping_mul(31) & 0xFF) as u8)
            .collect();
        let mut dst = vec![0u8; n_bytes];
        let mut mid = vec![0u8; 120 * 160 * 16];
        let inp = vec![7u8; 120 * 160 * 16];
        let w = vec![1i8; 16 * 16];
        let b = [0.0f32; 16];
        let sc = [0.01f32; 16];
        let op = LaminarCpuOp {
            kind: CpuVisionOpKind::Conv2dVnniU8 as i32,
            batch: 1,
            in_ch: 16,
            out_ch: 16,
            in_h: 120,
            in_w: 160,
            out_h: 120,
            out_w: 160,
            kernel_size: 1,
            stride: 1,
            pad: 0,
            relu: 1,
            scale0: 1.0,
            in_ptr: inp.as_ptr(),
            w_ptr: w.as_ptr().cast::<u8>(),
            b_ptr: b.as_ptr(),
            scale_ptr: sc.as_ptr(),
            out_ptr: mid.as_mut_ptr(),
            ..LaminarCpuOp::default()
        };
        for iter in 0..200u8 {
            dst.fill(iter);
            // SAFETY: Valid op descriptor and buffers for the synchronous call.
            unsafe {
                (lib.run_graph)(&raw const op, 1, 0);
                (lib.memcpy_par)(dst.as_mut_ptr(), src.as_ptr(), n_bytes, 0);
            }
            assert_eq!(dst[0], src[0]);
            assert_eq!(dst[n_bytes - 1], src[n_bytes - 1]);
        }
    }

    #[test]
    #[expect(
        clippy::similar_names,
        clippy::cast_possible_wrap,
        reason = "test fixture dimension names and small positive i32 ABI casts"
    )]
    fn masked_pool_mlp_large_hidden_batch_no_deadlock() {
        // Exercises `run_batch_graph` + `run_graph` with production MLP dimensions
        // (`hidden * feat_dim = 64 * 384 = 24576 >= 16384`) where nested `.lam` sub-kernels
        // must execute serially without re-acquiring `KernelHybridPool::exec_mu`.
        let lib = load_cpu_vision_lib().expect("compile cpu vision lib");
        let (s16_ch, s16_h, s16_w) = (128usize, 4usize, 4usize);
        let (f8_ch, f8_h, f8_w) = (64usize, 8usize, 8usize);
        let (hidden, out_dim) = (64usize, 25usize);
        let feat_dim = s16_ch * 2 + f8_ch * 2;
        let max_b = 4usize;

        let s16 = vec![0.25f32; max_b * s16_h * s16_w * s16_ch];
        let f8 = vec![0.5f32; max_b * f8_h * f8_w * f8_ch];
        let corners = vec![0.3f32; max_b * 8];
        let w1 = vec![0.01f32; hidden * feat_dim];
        let b1 = vec![0.0f32; hidden];
        let w2 = vec![0.02f32; out_dim * hidden];
        let b2 = vec![0.0f32; out_dim];
        let mut out = vec![0.0f32; max_b * out_dim];

        for batch in [4i32, 1i32, 4i32] {
            out.fill(0.0);
            let op = LaminarCpuOp {
                kind: CpuVisionOpKind::MaskedPoolMlp as i32,
                batch,
                in_ch: s16_ch as i32,
                out_ch: f8_ch as i32,
                in_h: s16_h as i32,
                in_w: s16_w as i32,
                extra0: hidden as i32,
                extra1: out_dim as i32,
                extra2: f8_h as i32,
                extra3: f8_w as i32,
                in_ptr: s16.as_ptr().cast::<u8>(),
                res_ptr: f8.as_ptr().cast::<u8>(),
                scale_ptr: corners.as_ptr(),
                w_ptr: w1.as_ptr().cast::<u8>(),
                b_ptr: b1.as_ptr(),
                aux0_ptr: w2.as_ptr().cast::<u8>(),
                aux1_ptr: b2.as_ptr().cast::<u8>(),
                out_ptr: out.as_mut_ptr().cast::<u8>(),
                ..LaminarCpuOp::default()
            };
            // SAFETY: Valid buffers and op descriptor for the synchronous call.
            unsafe {
                (lib.run_graph)(&raw const op, 1, 0);
            }
            assert!(
                out[0].is_finite() && out[0] > 0.0,
                "unexpected out[0]={}",
                out[0]
            );
        }
    }

    #[test]
    fn onnx_conv_module_name_normalization_matches_qat_keys() {
        use crate::vision_session_l0::normalize_onnx_conv_module_name;
        assert_eq!(
            normalize_onnx_conv_module_name("/stem/stem.0/stem.0.0/Conv"),
            "stem.0.0"
        );
        assert_eq!(
            normalize_onnx_conv_module_name("/stem/stem.2/fused/Conv"),
            "stem.2.fused"
        );
        assert_eq!(
            normalize_onnx_conv_module_name("/stem/stem.4/body/body.0/body.0.0/Conv"),
            "stem.4.body.0.0"
        );
        assert_eq!(
            normalize_onnx_conv_module_name("/p4_down/p4_down.1/body/body.2/Conv"),
            "p4_down.1.body.2"
        );
        assert_eq!(
            normalize_onnx_conv_module_name("/head_p3/conv/conv.0/Conv"),
            "head_p3.conv.0"
        );
        assert_eq!(
            normalize_onnx_conv_module_name("/p3_fuse/fused/Conv"),
            "p3_fuse.fused"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        clippy::similar_names,
        clippy::cast_possible_wrap,
        reason = "end-to-end FP64 parity test for CoordAttnFp32 and 6-keypoint DSNT + 5-keypoint MaskedPoolMlp"
    )]
    fn cpu_coord_attn_and_6kp_dsnt_masked_pool_match_fp64_reference() {
        let lib = load_cpu_vision_lib().expect("compile cpu vision lib");

        // 1. Verify CoordAttnFp32 (batch=6, C=48, H=16, W=16, mid=16) against FP64 reference.
        let (batch, ch, h, w, mid) = (6usize, 48usize, 16usize, 16usize, 16usize);
        let c_pad = ch.div_ceil(8) * 8;
        let hw = h * w;
        let inp: Vec<f32> = (0..batch * hw * c_pad)
            .map(|i| ((i % 37) as f32 - 18.0) * 0.04)
            .collect();
        let ws: Vec<f32> = (0..mid * ch)
            .map(|i| ((i % 23) as f32 - 11.0) * 0.03)
            .collect();
        let bs: Vec<f32> = (0..mid).map(|i| (i as f32 - 7.0) * 0.02).collect();
        let wh: Vec<f32> = (0..ch * mid)
            .map(|i| ((i % 19) as f32 - 9.0) * 0.03)
            .collect();
        let bh: Vec<f32> = (0..ch).map(|i| (i as f32 - 20.0) * 0.01).collect();
        let ww: Vec<f32> = (0..ch * mid)
            .map(|i| ((i % 29) as f32 - 14.0) * 0.025)
            .collect();
        let bw: Vec<f32> = (0..ch).map(|i| (i as f32 - 15.0) * 0.01).collect();
        let mut packed = Vec::new();
        for s in [&ws, &bs, &wh, &bh, &ww, &bw] {
            packed.extend_from_slice(s);
        }
        let mut out_ca = vec![0.0_f32; batch * hw * c_pad];
        let op_ca = LaminarCpuOp {
            kind: CpuVisionOpKind::CoordAttnFp32 as i32,
            batch: batch as i32,
            in_ch: ch as i32,
            out_ch: ch as i32,
            in_h: h as i32,
            in_w: w as i32,
            out_h: h as i32,
            out_w: w as i32,
            extra0: mid as i32,
            in_ptr: inp.as_ptr().cast::<u8>(),
            w_ptr: packed.as_ptr().cast::<u8>(),
            out_ptr: out_ca.as_mut_ptr().cast::<u8>(),
            ..LaminarCpuOp::default()
        };
        for threads in [0i32, 1i32] {
            out_ca.fill(0.0);
            // SAFETY: Valid buffers and op descriptor for the synchronous call.
            unsafe {
                (lib.run_graph)(&raw const op_ca, 1, threads);
            }
            let mut max_err = 0.0_f64;
            for b in 0..batch {
                let mut xh = vec![0.0_f64; ch * h];
                let mut xw = vec![0.0_f64; ch * w];
                for y in 0..h {
                    for x in 0..w {
                        let base = (b * hw + y * w + x) * c_pad;
                        for c in 0..ch {
                            let v = f64::from(inp[base + c]);
                            xh[c * h + y] += v / (w as f64);
                            xw[c * w + x] += v / (h as f64);
                        }
                    }
                }
                let mut yh = vec![0.0_f64; mid * h];
                let mut yw = vec![0.0_f64; mid * w];
                for m in 0..mid {
                    for y in 0..h {
                        let mut acc = f64::from(bs[m]);
                        for c in 0..ch {
                            acc += f64::from(ws[m * ch + c]) * xh[c * h + y];
                        }
                        yh[m * h + y] = acc.max(0.0);
                    }
                    for x in 0..w {
                        let mut acc = f64::from(bs[m]);
                        for c in 0..ch {
                            acc += f64::from(ws[m * ch + c]) * xw[c * w + x];
                        }
                        yw[m * w + x] = acc.max(0.0);
                    }
                }
                let mut gh = vec![0.0_f64; ch * h];
                let mut gw = vec![0.0_f64; ch * w];
                for c in 0..ch {
                    for y in 0..h {
                        let mut acc = f64::from(bh[c]);
                        for m in 0..mid {
                            acc += f64::from(wh[c * mid + m]) * yh[m * h + y];
                        }
                        gh[c * h + y] = acc;
                    }
                    for x in 0..w {
                        let mut acc = f64::from(bw[c]);
                        for m in 0..mid {
                            acc += f64::from(ww[c * mid + m]) * yw[m * w + x];
                        }
                        gw[c * w + x] = acc;
                    }
                }
                for y in 0..h {
                    for x in 0..w {
                        let base = (b * hw + y * w + x) * c_pad;
                        for c in 0..ch {
                            let gate = 1.0 + 0.5 * (gh[c * h + y] + gw[c * w + x]).tanh();
                            let expected = f64::from(inp[base + c]) * gate;
                            max_err = max_err.max((f64::from(out_ca[base + c]) - expected).abs());
                        }
                    }
                }
            }
            assert!(
                max_err < 1e-5,
                "CoordAttnFp32 threads={threads} max_err={max_err}"
            );
        }

        // 2. Verify 6-keypoint DSNT + 5-keypoint MaskedPoolMlp (batch=6) against FP64 reference.
        let (num_kp, mask_kp) = (6usize, 5usize);
        let (s16_ch, s16_h, s16_w) = (16usize, 4usize, 4usize);
        let (f8_ch, f8_h, f8_w) = (16usize, 8usize, 8usize);
        let (hidden, out_dim) = (32usize, 14usize);
        let feat_dim = s16_ch * 2 + f8_ch * 2;

        let s16: Vec<f32> = (0..batch * s16_h * s16_w * s16_ch)
            .map(|i| ((i % 17) as f32 - 8.0) * 0.05)
            .collect();
        let f8: Vec<f32> = (0..batch * f8_h * f8_w * f8_ch)
            .map(|i| ((i % 23) as f32 - 11.0) * 0.04)
            .collect();
        // Put the 6th keypoint (R-hub) far away at (0.99, 0.99) to prove mask_kp=5 ignores it!
        let mut corners = vec![0.0_f32; batch * num_kp * 2];
        for b in 0..batch {
            for kp in 0..mask_kp {
                corners[(b * num_kp + kp) * 2] = 0.25 + 0.05 * (kp as f32) + 0.01 * (b as f32);
                corners[(b * num_kp + kp) * 2 + 1] = 0.30 + 0.04 * (kp as f32);
            }
            corners[(b * num_kp + 5) * 2] = 0.99;
            corners[(b * num_kp + 5) * 2 + 1] = 0.99;
        }
        let w1: Vec<f32> = (0..hidden * feat_dim)
            .map(|i| ((i % 13) as f32 - 6.0) * 0.02)
            .collect();
        let b1: Vec<f32> = (0..hidden).map(|i| (i as f32) * 0.01 - 0.1).collect();
        let w2: Vec<f32> = (0..out_dim * hidden)
            .map(|i| ((i % 11) as f32 - 5.0) * 0.03)
            .collect();
        let b2: Vec<f32> = (0..out_dim).map(|i| (i as f32) * 0.02).collect();
        let mut out_sem = vec![0.0_f32; batch * out_dim];

        let op_mp = LaminarCpuOp {
            kind: CpuVisionOpKind::MaskedPoolMlp as i32,
            batch: batch as i32,
            in_ch: s16_ch as i32,
            out_ch: f8_ch as i32,
            in_h: s16_h as i32,
            in_w: s16_w as i32,
            out_h: num_kp as i32,
            out_w: mask_kp as i32,
            extra0: hidden as i32,
            extra1: out_dim as i32,
            extra2: f8_h as i32,
            extra3: f8_w as i32,
            in_ptr: s16.as_ptr().cast::<u8>(),
            res_ptr: f8.as_ptr().cast::<u8>(),
            scale_ptr: corners.as_ptr(),
            w_ptr: w1.as_ptr().cast::<u8>(),
            b_ptr: b1.as_ptr(),
            aux0_ptr: w2.as_ptr().cast::<u8>(),
            aux1_ptr: b2.as_ptr().cast::<u8>(),
            out_ptr: out_sem.as_mut_ptr().cast::<u8>(),
            ..LaminarCpuOp::default()
        };
        // SAFETY: Valid buffers and op descriptor for the synchronous call.
        unsafe {
            (lib.run_graph)(&raw const op_mp, 1, 0);
        }
        let mut max_mp_err = 0.0_f64;
        for b in 0..batch {
            let mut sx_sum = 0.0_f64;
            let mut sy_sum = 0.0_f64;
            let (mut min_x, mut max_x) = (f64::INFINITY, f64::NEG_INFINITY);
            let (mut min_y, mut max_y) = (f64::INFINITY, f64::NEG_INFINITY);
            for kp in 0..mask_kp {
                let kx = f64::from(corners[(b * num_kp + kp) * 2]);
                let ky = f64::from(corners[(b * num_kp + kp) * 2 + 1]);
                sx_sum += kx;
                sy_sum += ky;
                min_x = min_x.min(kx);
                max_x = max_x.max(kx);
                min_y = min_y.min(ky);
                max_y = max_y.max(ky);
            }
            let cx = sx_sum / (mask_kp as f64);
            let cy = sy_sum / (mask_kp as f64);
            let sx = ((max_x - min_x) * 0.5).clamp(0.14, 0.5);
            let sy = ((max_y - min_y) * 0.5).clamp(0.14, 0.5);
            let mut mask = vec![0.0_f64; f8_h * f8_w];
            let mut msum = 0.0_f64;
            for gy in 0..f8_h {
                let dy = ((gy as f64 + 0.5) / (f8_h as f64) - cy) / sy;
                for gx in 0..f8_w {
                    let dx = ((gx as f64 + 0.5) / (f8_w as f64) - cx) / sx;
                    let m = (-0.5 * (dx * dx + dy * dy)).exp();
                    mask[gy * f8_w + gx] = m;
                    msum += m;
                }
            }
            let mut feat = vec![0.0_f64; feat_dim];
            for c in 0..s16_ch {
                let mut sum = 0.0_f64;
                let mut mx = f64::NEG_INFINITY;
                for i in 0..s16_h * s16_w {
                    let v = f64::from(s16[(b * s16_h * s16_w + i) * s16_ch + c]);
                    sum += v;
                    mx = mx.max(v);
                }
                feat[c] = sum / ((s16_h * s16_w) as f64);
                feat[s16_ch + c] = mx;
            }
            for c in 0..f8_ch {
                let mut sum = 0.0_f64;
                let mut mx = f64::NEG_INFINITY;
                for i in 0..f8_h * f8_w {
                    let v = f64::from(f8[(b * f8_h * f8_w + i) * f8_ch + c]) * mask[i];
                    sum += v;
                    mx = mx.max(v);
                }
                feat[s16_ch * 2 + c] = sum / msum.max(1e-4);
                feat[s16_ch * 2 + f8_ch + c] = mx;
            }
            let mut hid = vec![0.0_f64; hidden];
            for h_i in 0..hidden {
                let mut acc = f64::from(b1[h_i]);
                for f_i in 0..feat_dim {
                    acc += f64::from(w1[h_i * feat_dim + f_i]) * feat[f_i];
                }
                hid[h_i] = acc.max(0.0);
            }
            for o_i in 0..out_dim {
                let mut acc = f64::from(b2[o_i]);
                for h_i in 0..hidden {
                    acc += f64::from(w2[o_i * hidden + h_i]) * hid[h_i];
                }
                max_mp_err = max_mp_err.max((f64::from(out_sem[b * out_dim + o_i]) - acc).abs());
            }
        }
        assert!(
            max_mp_err < 1e-5,
            "6-kp/5-mask MaskedPoolMlp max_err={max_mp_err}"
        );
    }

    #[test]
    fn proposal_fpn_dag_parses_three_output_p3_p4_p5_graph() {
        use crate::vision_onnx_l0::{OnnxGraph, OnnxNode, OnnxTensor};

        let mut inits: HashMap<String, OnnxTensor> = HashMap::new();
        let mut add_conv = |name: &str, oc: usize, ic: usize, k: usize| {
            inits.insert(
                format!("{name}_w"),
                OnnxTensor {
                    name: format!("{name}_w"),
                    dims: vec![oc, ic, k, k],
                    data_type: 1,
                    floats: vec![0.01_f32; oc * ic * k * k],
                    ints: Vec::new(),
                },
            );
            inits.insert(
                format!("{name}_b"),
                OnnxTensor {
                    name: format!("{name}_b"),
                    dims: vec![oc],
                    data_type: 1,
                    floats: vec![0.0_f32; oc],
                    ints: Vec::new(),
                },
            );
        };
        add_conv("stem", 16, 3, 3);
        add_conv("down4", 32, 16, 3);
        add_conv("down5", 48, 32, 3);
        add_conv("h3", 7, 16, 1);
        add_conv("h4", 7, 32, 1);
        add_conv("h5", 7, 48, 1);

        let conv_node = |name: &str, inp: &str, out: &str, stride: i64, pad: i64| OnnxNode {
            op_type: "Conv".to_owned(),
            name: name.to_owned(),
            inputs: vec![inp.to_owned(), format!("{name}_w"), format!("{name}_b")],
            outputs: vec![out.to_owned()],
            attr_ints: HashMap::from([("group".to_owned(), 1)]),
            attr_int_lists: HashMap::from([
                ("strides".to_owned(), vec![stride, stride]),
                ("pads".to_owned(), vec![pad, pad, pad, pad]),
            ]),
            attr_strings: HashMap::new(),
        };
        let relu_node = |name: &str, inp: &str, out: &str| OnnxNode {
            op_type: "Relu".to_owned(),
            name: name.to_owned(),
            inputs: vec![inp.to_owned()],
            outputs: vec![out.to_owned()],
            attr_ints: HashMap::new(),
            attr_int_lists: HashMap::new(),
            attr_strings: HashMap::new(),
        };

        let graph = OnnxGraph {
            nodes: vec![
                conv_node("stem", "images", "s1_c", 2, 1),
                relu_node("r1", "s1_c", "s1"),
                conv_node("down4", "s1", "s2_c", 2, 1),
                relu_node("r2", "s2_c", "s2"),
                conv_node("down5", "s2", "s3_c", 2, 1),
                relu_node("r3", "s3_c", "s3"),
                conv_node("h3", "s1", "p3", 1, 0),
                conv_node("h4", "s2", "p4", 1, 0),
                conv_node("h5", "s3", "p5", 1, 0),
            ],
            initializers: inits,
            input_name: "images".to_owned(),
            input_shape: vec![1, 3, 64, 64],
            output_name: "p3".to_owned(),
            output_shape: vec![1, 7, 32, 32],
            outputs: vec![
                ("p3".to_owned(), vec![1, 7, 32, 32]),
                ("p4".to_owned(), vec![1, 7, 16, 16]),
                ("p5".to_owned(), vec![1, 7, 8, 8]),
            ],
        };

        let parsed = parse_proposal_fpn_dag(&graph).expect("parse 3-output FPN");
        assert_eq!(parsed.p3_shape, [7, 32, 32]);
        assert_eq!(parsed.p4_shape, [7, 16, 16]);
        assert_eq!(parsed.p5_shape, Some([7, 8, 8]));
    }
}
