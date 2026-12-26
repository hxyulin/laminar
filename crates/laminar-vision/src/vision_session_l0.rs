//! High-level, 100% safe-API Intel Level Zero GPU vision sessions for production robotics
//! pipelines (`BgrToNv12L0Session` and `KeypointRefinerL0Session`).
//!
//! Encapsulates all Level Zero runtime management, SPIR-V kernel compilation, `fsv16` weight
//! packing, static liveness-reused USM activation arenas, and pre-recorded [`LevelZeroGraph`]
//! command lists behind ergonomic safe Rust sessions so downstream Rust applications
//! require zero `unsafe` code.
//!
//! Supported models:
//! - **`BgrToNv12L0Session`**: 1-dispatch GPU `u8` BGR → limited-range BT.601 NV12 (`Y` +
//!   interleaved `UV` planes) over persistent zero-copy USM host memory.
//! - **`KeypointRefinerL0Session`**: loads real trained `PatchKeypointNet` `.onnx` weights (both standard v2
//!   `GapGmpMlp` and v3 `MaskedPool` fused-Rep + corner-Gaussian attention pooling graphs) into a
//!   static USM activation arena and pre-records reusable Level Zero graphs fusing
//!   `WarpProjectiveCrop` + `PatchKeypointNet` + optional `BgrToNv12` in a single GPU submission.

use std::{
    collections::{HashMap, HashSet},
    fmt,
    fmt::Write as _,
    path::Path,
    sync::Arc,
};

use anyhow::{Context as _, anyhow, bail, ensure};
use laminar_core::target::TargetSpec;

use crate::{
    L0Activation, L0ResidualMode, L0VisionSpec, LevelZeroArg, LevelZeroBuffer,
    LevelZeroExternalMemory, LevelZeroGraph, LevelZeroKernel, LevelZeroRuntime, VisionDType,
    VisionKernelSpec, emit_l0_bayer_rg8_to_nv12, emit_l0_warp_projective_crop_bayer_rg8,
    emit_level_zero_cnn, emit_level_zero_vision, f32_to_f16_bits,
    l0_bayer_rg8_to_nv12_dispatch_dims, l0_warp_projective_crop_bayer_rg8_dispatch_dims,
    level_zero_cnn_dispatch_dims, level_zero_dispatch_dims, nchw_to_fsv16,
    pack_weights_oihw_to_dp4a_osv16_isv64, pack_weights_oihw_to_fsv16,
    pack_weights_oihw_to_osv16_isv16, reference_bayer_rg8_to_bgr,
    vision_onnx_l0::{OnnxGraph, parse_onnx_file},
};

// ============================================================================
// BgrToNv12L0Session
// ============================================================================

/// Pre-recorded single-dispatch Intel Level Zero GPU session converting packed `u8` BGR frames
/// (`width × height × 3`) to limited-range BT.601 NV12 (`y_plane` + interleaved `uv_plane`)
/// directly in zero-copy unified host memory (USM).
pub struct BgrToNv12L0Session {
    _rt: LevelZeroRuntime,
    width: usize,
    height: usize,
    bgr_buf: LevelZeroBuffer,
    y_buf: LevelZeroBuffer,
    uv_buf: LevelZeroBuffer,
    graph: LevelZeroGraph,
}

impl fmt::Debug for BgrToNv12L0Session {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BgrToNv12L0Session")
            .field("width", &self.width)
            .field("height", &self.height)
            .finish_non_exhaustive()
    }
}

impl BgrToNv12L0Session {
    /// Creates a new Level Zero BGR→NV12 session for `width × height` frames.
    ///
    /// Requires `width >= 4 && width % 4 == 0` and `height >= 2 && height % 2 == 0`.
    pub fn new(width: usize, height: usize) -> anyhow::Result<Self> {
        let rt = LevelZeroRuntime::new().context("initialize Level Zero runtime for BgrToNv12")?;
        Self::with_runtime(rt, width, height)
    }

    /// Creates a new BGR→NV12 session sharing an existing [`LevelZeroRuntime`].
    pub fn with_runtime(rt: LevelZeroRuntime, width: usize, height: usize) -> anyhow::Result<Self> {
        let spec = VisionKernelSpec::BgrToNv12 { width, height };
        spec.validate()?;

        let target = nuc_target()?;
        let emitted = emit_level_zero_vision(&spec, &target)?;
        let module = rt.compile_opencl_module(&emitted.source)?;
        let kernel = module.create_kernel(&emitted.entry_symbol)?;

        let bgr_bytes = width * height * 3;
        let y_bytes = width * height;
        let uv_bytes = width * (height / 2);

        let bgr_buf = rt.alloc_host(bgr_bytes)?;
        let y_buf = rt.alloc_host(y_bytes)?;
        let uv_buf = rt.alloc_host(uv_bytes)?;

        let (gc, gs) = level_zero_dispatch_dims(&spec, 1);
        let mut gb = rt.begin_graph(false)?;
        gb.add_dispatch(
            &kernel,
            &[
                LevelZeroArg::Buffer(&bgr_buf),
                LevelZeroArg::Buffer(&y_buf),
                LevelZeroArg::Buffer(&uv_buf),
                LevelZeroArg::U32(u32::try_from(width)?),
                LevelZeroArg::U32(u32::try_from(height)?),
                LevelZeroArg::U32(u32::try_from(width * 3)?),
                LevelZeroArg::U32(u32::try_from(width)?),
            ],
            gc,
            gs,
        )?;
        let graph = gb.finish()?;

        Ok(Self {
            _rt: rt,
            width,
            height,
            bgr_buf,
            y_buf,
            uv_buf,
            graph,
        })
    }

    /// Returns `(width, height)` configured for this session.
    #[must_use]
    pub const fn dimensions(&self) -> (usize, usize) {
        (self.width, self.height)
    }

    /// Converts a packed `u8` BGR frame (`width × height × 3` bytes) into NV12 on the GPU and
    /// returns zero-copy `(y_plane, uv_plane)` slices directly from unified host memory.
    pub fn convert(&mut self, bgr: &[u8]) -> anyhow::Result<(&[u8], &[u8])> {
        let expected = self.width * self.height * 3;
        ensure!(
            bgr.len() == expected,
            "BGR frame byte length {} does not match {}x{}x3 ({expected})",
            bgr.len(),
            self.width,
            self.height
        );
        self.bgr_buf.write_bytes(bgr)?;
        self.graph.replay()?;
        let y_len = self.width * self.height;
        let uv_len = self.width * (self.height / 2);
        Ok((
            &self.y_buf.as_slice()[..y_len],
            &self.uv_buf.as_slice()[..uv_len],
        ))
    }
}

// ============================================================================
// KeypointRefinerL0Session
// ============================================================================

/// Detected semantic head architecture inside a `PatchKeypointNet` ONNX model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KeypointHeadKind {
    /// Standard v2 `GapGmpMlp`: `[GAP(s16), GMP(s16)] -> Linear -> ReLU -> Linear`.
    GapGmpMlp {
        in_ch: usize,
        height: usize,
        width: usize,
        hidden: usize,
        out_dim: usize,
    },
    /// v3/v4 `MaskedPool`: `[GAP(s16), GMP(s16), CornerGaussAvg(fuse8), CornerGaussMax(fuse8)`
    /// (plus optional multi-scale `CornerGaussAvg(fuse4), CornerGaussMax(fuse4)`)] -> MLP.
    MaskedPoolMlp {
        s16_ch: usize,
        s16_h: usize,
        s16_w: usize,
        f8_ch: usize,
        f8_h: usize,
        f8_w: usize,
        f4_shape: Option<(usize, usize, usize)>,
        hidden: usize,
        out_dim: usize,
    },
}

/// Configuration for compiling a [`KeypointRefinerL0Session`].
#[derive(Clone, Copy, Debug)]
pub struct KeypointRefinerL0Config {
    /// Source camera frame width (e.g. `1440` or `1280`).
    pub frame_width: usize,
    /// Source camera frame height (e.g. `1080` or `1024`).
    pub frame_height: usize,
    /// Static GPU batch capacity `K` (`None` uses the ONNX model's batch dimension).
    pub max_batch: Option<usize>,
    /// Tensor storage precision (`VisionDType::F16` recommended on Intel Iris Xe).
    pub dtype: VisionDType,
    /// Accumulate all Conv2D layers in FP32 (`false` enables full native FP16 FMA throughput on
    /// inner layers while keeping stem and DSNT logits in FP32 accumulation for high accuracy).
    pub accumulate_f32: bool,
    /// Pre-record an optional fused `BgrToNv12` dispatch inside the same GPU graph.
    pub enable_nv12: bool,
    /// Enable Level Zero GPU global timestamps for latency profiling.
    pub enable_timestamps: bool,
}

impl KeypointRefinerL0Config {
    /// Production default for a given camera frame size: `VisionDType::F16`, native FP16 inner
    /// accumulation (FP32 on stem & DSNT logits), fused NV12 enabled, timestamps disabled.
    #[must_use]
    pub const fn for_frame(frame_width: usize, frame_height: usize) -> Self {
        Self {
            frame_width,
            frame_height,
            max_batch: None,
            dtype: VisionDType::F16,
            accumulate_f32: false,
            enable_nv12: true,
            enable_timestamps: false,
        }
    }
}

/// Summary metadata for a compiled [`KeypointRefinerL0Session`].
#[derive(Clone, Debug)]
pub struct KeypointRefinerL0Stats {
    pub max_batch: usize,
    pub patch_size: usize,
    pub frame_width: usize,
    pub frame_height: usize,
    pub num_keypoints: usize,
    pub sem_dim: usize,
    pub sem_head: KeypointHeadKind,
    pub conv_layers: usize,
    pub total_dispatches_roi: usize,
    pub total_dispatches_with_nv12: usize,
    pub arena_bytes: usize,
    pub weight_bytes: usize,
    pub dtype: VisionDType,
}

/// Output of a single [`KeypointRefinerL0Session`] inference call.
#[derive(Debug)]
pub struct KeypointRefinerOutput<'a> {
    /// Subpixel normalized corner coordinates `[active_k][4][2]` in `[0, 1]` (first 4 keypoints).
    pub corners: Vec<[[f32; 2]; 4]>,
    /// Subpixel 2D spatial variance `[active_k][4][2]` (first 4 keypoints).
    pub var: Vec<[[f32; 2]; 4]>,
    /// All subpixel normalized keypoint coordinates `[active_k][num_keypoints][2]` in `[0, 1]`.
    pub keypoints: Vec<Vec<[f32; 2]>>,
    /// All subpixel 2D spatial variances `[active_k][num_keypoints][2]`.
    pub keypoint_var: Vec<Vec<[f32; 2]>>,
    /// Semantic head logits `[active_k][sem_dim]` (14 for Rune, 15 for v2/v3, up to 25 extended).
    pub sem: Vec<Vec<f32>>,
    /// Zero-copy `(y_plane, uv_plane)` slices from USM host memory when `run_nv12 == true`.
    pub nv12: Option<(&'a [u8], &'a [u8])>,
    /// Elapsed GPU hardware timestamp nanoseconds (when `enable_timestamps == true`).
    pub gpu_ns: Option<u64>,
}

/// High-level Intel Level Zero GPU session for `WarpProjectiveCrop` + real-weight `PatchKeypointNet`
/// (+ optional fused `BgrToNv12` in the same pre-recorded command list).
pub struct KeypointRefinerL0Session {
    _rt: LevelZeroRuntime,
    stats: KeypointRefinerL0Stats,

    // Persistent zero-copy USM host buffers
    frame_a: LevelZeroBuffer,
    frame_b: LevelZeroBuffer,
    h_inv_buf: LevelZeroBuffer,
    crops_buf: LevelZeroBuffer,
    _arena_buf: LevelZeroBuffer,
    _weight_bufs: Vec<LevelZeroBuffer>,

    corners_buf: LevelZeroBuffer,
    var_buf: LevelZeroBuffer,
    sem_buf: LevelZeroBuffer,

    nv12_y_buf: Option<LevelZeroBuffer>,
    nv12_uv_buf: Option<LevelZeroBuffer>,

    // Pre-recorded closed command lists sharing the exact same USM buffers:
    // index 0 => frame_a is curr, frame_b is prev
    // index 1 => frame_b is curr, frame_a is prev
    graphs_roi: [LevelZeroGraph; 2],
    graphs_roi_nv12: Option<[LevelZeroGraph; 2]>,
    graphs_nv12_only: Option<[LevelZeroGraph; 2]>,
    graph_crops_only: LevelZeroGraph,

    // Streaming temporal ping-pong state for `infer_next_frame`
    stream_has_prev: bool,
    stream_next_slot: usize,
}

impl fmt::Debug for KeypointRefinerL0Session {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("KeypointRefinerL0Session")
            .field("stats", &self.stats)
            .finish_non_exhaustive()
    }
}

#[derive(Clone, Debug)]
pub(crate) struct TensorShape {
    pub(crate) ch: usize,
    pub(crate) h: usize,
    pub(crate) w: usize,
}

pub(crate) enum ParsedOp {
    Conv {
        spec: VisionKernelSpec,
        input: String,
        residual: Option<String>,
        output: String,
        w_name: String,
        b_name: String,
    },
    UpsampleAdd {
        spec: VisionKernelSpec,
        low: String,
        lat: String,
        output: String,
    },
    Dsnt {
        spec: VisionKernelSpec,
        logits: String,
    },
    GapGmpMlp {
        spec: VisionKernelSpec,
        input: String,
        w1_name: String,
        b1_name: String,
        w2_name: String,
        b2_name: String,
    },
    CoordAttn {
        input: String,
        output: String,
        shape: TensorShape,
        mid: usize,
        ws_name: String,
        bs_name: String,
        wh_name: String,
        bh_name: String,
        ww_name: String,
        bw_name: String,
    },
    MaskedPoolMlp {
        s16_input: String,
        f8_input: String,
        f4_input: Option<String>,
        s16_shape: TensorShape,
        f8_shape: TensorShape,
        f4_shape: Option<TensorShape>,
        num_keypoints: usize,
        mask_keypoints: usize,
        hidden: usize,
        out_dim: usize,
        w1_name: String,
        b1_name: String,
        w2_name: String,
        b2_name: String,
    },
}

enum CompiledOp {
    Conv {
        spec: VisionKernelSpec,
        kern: Arc<LevelZeroKernel>,
        input: String,
        residual: Option<String>,
        output: String,
        w_idx: usize,
        b_idx: usize,
    },
    UpsampleAdd {
        spec: VisionKernelSpec,
        kern: Arc<LevelZeroKernel>,
        low: String,
        lat: String,
        output: String,
    },
    CoordAttn {
        kern: Arc<LevelZeroKernel>,
        group_count: [u32; 3],
        group_size: [u32; 3],
        input: String,
        output: String,
        ws_idx: usize,
        bs_idx: usize,
        wh_idx: usize,
        bh_idx: usize,
        ww_idx: usize,
        bw_idx: usize,
    },
    Dsnt {
        spec: VisionKernelSpec,
        kern: Arc<LevelZeroKernel>,
        logits: String,
    },
    GapGmpMlp {
        spec: VisionKernelSpec,
        kern: Arc<LevelZeroKernel>,
        input: String,
        w1_idx: usize,
        b1_idx: usize,
        w2_idx: usize,
        b2_idx: usize,
    },
    MaskedPoolMlp {
        kern: Arc<LevelZeroKernel>,
        group_count: [u32; 3],
        group_size: [u32; 3],
        s16_input: String,
        f8_input: String,
        f4_input: Option<String>,
        w1_idx: usize,
        b1_idx: usize,
        w2_idx: usize,
        b2_idx: usize,
    },
}

impl KeypointRefinerL0Session {
    /// Loads a real trained `PatchKeypointNet` `.onnx` model (v2 or v3 `MaskedPool`), packs all weights to
    /// `fsv16`, allocates a static liveness-reused USM activation arena, and pre-records reusable
    /// Level Zero command lists.
    pub fn from_onnx_file(
        onnx_path: impl AsRef<Path>,
        config: KeypointRefinerL0Config,
    ) -> anyhow::Result<Self> {
        let rt = LevelZeroRuntime::new()
            .context("initialize Level Zero runtime for PatchKeypointNet")?;
        Self::from_onnx_file_with_runtime(rt, onnx_path, config)
    }

    /// Loads a real trained `PatchKeypointNet` `.onnx` model sharing an existing [`LevelZeroRuntime`].
    #[expect(
        clippy::too_many_lines,
        clippy::similar_names,
        reason = "parses ONNX PatchKeypointNet v2/v3 DAG, allocates static liveness USM arena, and records ping-pong Level Zero graphs"
    )]
    pub fn from_onnx_file_with_runtime(
        rt: LevelZeroRuntime,
        onnx_path: impl AsRef<Path>,
        config: KeypointRefinerL0Config,
    ) -> anyhow::Result<Self> {
        let onnx = parse_onnx_file(onnx_path.as_ref())?;
        ensure!(
            onnx.input_shape.len() == 4
                && onnx.input_shape[1] == 6
                && onnx.input_shape[2] == onnx.input_shape[3]
                && onnx.input_shape[2] > 0,
            "PatchKeypointNet ONNX expects [K, 6, P, P] input, got {:?}",
            onnx.input_shape
        );
        let onnx_batch = onnx.input_shape[0].max(1);
        let max_batch = config.max_batch.unwrap_or(onnx_batch);
        ensure!(max_batch > 0, "max_batch must be > 0");
        let patch_size = onnx.input_shape[2];

        let target = nuc_target()?;
        let (ops, shapes, sem_head) = parse_keypoint_refiner_dag(&onnx, patch_size, config)?;
        let num_keypoints = ops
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

        // Compile unique kernels + pack weights into USM host buffers.
        let mut kernel_cache: HashMap<String, Arc<LevelZeroKernel>> = HashMap::new();
        let mut get_vision_kernel =
            |spec: &VisionKernelSpec| -> anyhow::Result<Arc<LevelZeroKernel>> {
                let emitted = emit_level_zero_vision(spec, &target)?;
                if let Some(k) = kernel_cache.get(&emitted.source) {
                    return Ok(Arc::clone(k));
                }
                let module = rt.compile_opencl_module(&emitted.source)?;
                let kern = module.create_kernel(&emitted.entry_symbol)?;
                kernel_cache.insert(emitted.source, Arc::clone(&kern));
                Ok(kern)
            };

        let warp_spec = VisionKernelSpec::WarpProjectiveCrop {
            out_h: patch_size,
            out_w: patch_size,
            dtype: config.dtype,
        };
        warp_spec.validate()?;
        let k_warp = get_vision_kernel(&warp_spec)?;

        let nv12_spec = if config.enable_nv12 {
            let s = VisionKernelSpec::BgrToNv12 {
                width: config.frame_width,
                height: config.frame_height,
            };
            s.validate()?;
            Some((s.clone(), get_vision_kernel(&s)?))
        } else {
            None
        };

        let mut weight_bufs: Vec<LevelZeroBuffer> = Vec::new();
        let mut weight_bytes: usize = 0;
        let mut compiled_ops: Vec<CompiledOp> = Vec::with_capacity(ops.len());
        let mut conv_layers: usize = 0;

        for op in ops {
            match op {
                ParsedOp::Conv {
                    spec,
                    input,
                    residual,
                    output,
                    w_name,
                    b_name,
                } => {
                    let VisionKernelSpec::Conv2d3x3Fused {
                        in_ch,
                        out_ch,
                        kernel_size,
                        ..
                    } = spec
                    else {
                        unreachable!()
                    };
                    let kern = get_vision_kernel(&spec)?;
                    let w_t = onnx
                        .initializers
                        .get(&w_name)
                        .ok_or_else(|| anyhow!("missing conv weight {w_name}"))?;
                    let b_t = onnx
                        .initializers
                        .get(&b_name)
                        .ok_or_else(|| anyhow!("missing conv bias {b_name}"))?;
                    let w_packed =
                        pack_weights_oihw_to_fsv16(&w_t.floats, out_ch, in_ch, kernel_size)?;
                    let b_padded = pad_to_c16(&b_t.floats);
                    let w_buf = alloc_l0_typed(&rt, &w_packed, config.dtype)?;
                    let b_buf = alloc_l0_typed(&rt, &b_padded, config.dtype)?;
                    weight_bytes += w_buf.byte_len() + b_buf.byte_len();
                    let w_idx = weight_bufs.len();
                    weight_bufs.push(w_buf);
                    let b_idx = weight_bufs.len();
                    weight_bufs.push(b_buf);
                    conv_layers += 1;
                    compiled_ops.push(CompiledOp::Conv {
                        spec,
                        kern,
                        input,
                        residual,
                        output,
                        w_idx,
                        b_idx,
                    });
                }
                ParsedOp::UpsampleAdd {
                    spec,
                    low,
                    lat,
                    output,
                } => {
                    let kern = get_vision_kernel(&spec)?;
                    compiled_ops.push(CompiledOp::UpsampleAdd {
                        spec,
                        kern,
                        low,
                        lat,
                        output,
                    });
                }
                ParsedOp::Dsnt { spec, logits } => {
                    let kern = get_vision_kernel(&spec)?;
                    compiled_ops.push(CompiledOp::Dsnt { spec, kern, logits });
                }
                ParsedOp::GapGmpMlp {
                    spec,
                    input,
                    w1_name,
                    b1_name,
                    w2_name,
                    b2_name,
                } => {
                    let kern = get_vision_kernel(&spec)?;
                    let w1_t = onnx
                        .initializers
                        .get(&w1_name)
                        .ok_or_else(|| anyhow!("missing MLP w1 {w1_name}"))?;
                    let b1_t = onnx
                        .initializers
                        .get(&b1_name)
                        .ok_or_else(|| anyhow!("missing MLP b1 {b1_name}"))?;
                    let w2_t = onnx
                        .initializers
                        .get(&w2_name)
                        .ok_or_else(|| anyhow!("missing MLP w2 {w2_name}"))?;
                    let b2_t = onnx
                        .initializers
                        .get(&b2_name)
                        .ok_or_else(|| anyhow!("missing MLP b2 {b2_name}"))?;
                    let w1 = alloc_l0_typed(&rt, &w1_t.floats, config.dtype)?;
                    let b1 = alloc_l0_typed(&rt, &b1_t.floats, config.dtype)?;
                    let w2 = alloc_l0_typed(&rt, &w2_t.floats, config.dtype)?;
                    let b2 = alloc_l0_typed(&rt, &b2_t.floats, config.dtype)?;
                    weight_bytes += w1.byte_len() + b1.byte_len() + w2.byte_len() + b2.byte_len();
                    let w1_idx = weight_bufs.len();
                    weight_bufs.push(w1);
                    let b1_idx = weight_bufs.len();
                    weight_bufs.push(b1);
                    let w2_idx = weight_bufs.len();
                    weight_bufs.push(w2);
                    let b2_idx = weight_bufs.len();
                    weight_bufs.push(b2);
                    compiled_ops.push(CompiledOp::GapGmpMlp {
                        spec,
                        kern,
                        input,
                        w1_idx,
                        b1_idx,
                        w2_idx,
                        b2_idx,
                    });
                }
                ParsedOp::CoordAttn {
                    input,
                    output,
                    shape,
                    mid,
                    ws_name,
                    bs_name,
                    wh_name,
                    bh_name,
                    ww_name,
                    bw_name,
                } => {
                    let (src, entry, wg) =
                        emit_l0_coord_attn(&target, shape.ch, shape.h, shape.w, mid, config.dtype);
                    let module = rt.compile_opencl_module(&src)?;
                    let kern = module.create_kernel(&entry)?;
                    let mut push_f32 = |name: &str| -> anyhow::Result<usize> {
                        let t = onnx
                            .initializers
                            .get(name)
                            .ok_or_else(|| anyhow!("missing CoordAttn initializer {name}"))?;
                        let buf = rt.alloc_host_f32(&t.floats)?;
                        weight_bytes += buf.byte_len();
                        let idx = weight_bufs.len();
                        weight_bufs.push(buf);
                        Ok(idx)
                    };
                    let ws_idx = push_f32(&ws_name)?;
                    let bs_idx = push_f32(&bs_name)?;
                    let wh_idx = push_f32(&wh_name)?;
                    let bh_idx = push_f32(&bh_name)?;
                    let ww_idx = push_f32(&ww_name)?;
                    let bw_idx = push_f32(&bw_name)?;
                    compiled_ops.push(CompiledOp::CoordAttn {
                        kern,
                        group_count: [u32::try_from(max_batch)?, 1, 1],
                        group_size: [wg, 1, 1],
                        input,
                        output,
                        ws_idx,
                        bs_idx,
                        wh_idx,
                        bh_idx,
                        ww_idx,
                        bw_idx,
                    });
                }
                ParsedOp::MaskedPoolMlp {
                    s16_input,
                    f8_input,
                    f4_input,
                    s16_shape,
                    f8_shape,
                    f4_shape,
                    num_keypoints: mp_num_kp,
                    mask_keypoints: mp_mask_kp,
                    hidden,
                    out_dim,
                    w1_name,
                    b1_name,
                    w2_name,
                    b2_name,
                } => {
                    let f4_dims = f4_shape.as_ref().map(|s| (s.ch, s.h, s.w));
                    let (src, entry, wg) = emit_l0_masked_pool_corner_pool_mlp(
                        &target,
                        s16_shape.ch,
                        s16_shape.h,
                        s16_shape.w,
                        f8_shape.ch,
                        f8_shape.h,
                        f8_shape.w,
                        f4_dims,
                        mp_num_kp,
                        mp_mask_kp,
                        hidden,
                        out_dim,
                        config.dtype,
                    );
                    let module = rt.compile_opencl_module(&src)?;
                    let kern = module.create_kernel(&entry)?;
                    let w1_t = onnx
                        .initializers
                        .get(&w1_name)
                        .ok_or_else(|| anyhow!("missing MaskedPool w1 {w1_name}"))?;
                    let b1_t = onnx
                        .initializers
                        .get(&b1_name)
                        .ok_or_else(|| anyhow!("missing MaskedPool b1 {b1_name}"))?;
                    let w2_t = onnx
                        .initializers
                        .get(&w2_name)
                        .ok_or_else(|| anyhow!("missing MaskedPool w2 {w2_name}"))?;
                    let b2_t = onnx
                        .initializers
                        .get(&b2_name)
                        .ok_or_else(|| anyhow!("missing MaskedPool b2 {b2_name}"))?;
                    // Store MaskedPool MLP weights in FP32 (only ~215 KB) for crisp classification parity.
                    let w1 = rt.alloc_host_f32(&w1_t.floats)?;
                    let b1 = rt.alloc_host_f32(&b1_t.floats)?;
                    let w2 = rt.alloc_host_f32(&w2_t.floats)?;
                    let b2 = rt.alloc_host_f32(&b2_t.floats)?;
                    weight_bytes += w1.byte_len() + b1.byte_len() + w2.byte_len() + b2.byte_len();
                    let w1_idx = weight_bufs.len();
                    weight_bufs.push(w1);
                    let b1_idx = weight_bufs.len();
                    weight_bufs.push(b1);
                    let w2_idx = weight_bufs.len();
                    weight_bufs.push(w2);
                    let b2_idx = weight_bufs.len();
                    weight_bufs.push(b2);
                    compiled_ops.push(CompiledOp::MaskedPoolMlp {
                        kern,
                        group_count: [u32::try_from(max_batch)?, 1, 1],
                        group_size: [wg, 1, 1],
                        s16_input,
                        f8_input,
                        f4_input,
                        w1_idx,
                        b1_idx,
                        w2_idx,
                        b2_idx,
                    });
                }
            }
        }

        // Liveness analysis & greedy 64-byte-aligned static USM activation arena packing.
        let eb = config.dtype.elem_bytes();
        let fsv_bytes =
            |sh: &TensorShape| -> usize { max_batch * sh.ch.div_ceil(16) * sh.h * sh.w * 16 * eb };

        let mut produced_at: HashMap<String, usize> = HashMap::new();
        let mut last_use: HashMap<String, usize> = HashMap::new();
        for (step, op) in compiled_ops.iter().enumerate() {
            match op {
                CompiledOp::Conv {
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
                CompiledOp::UpsampleAdd {
                    low, lat, output, ..
                } => {
                    last_use.insert(low.clone(), step);
                    last_use.insert(lat.clone(), step);
                    produced_at.insert(output.clone(), step);
                }
                CompiledOp::CoordAttn { input, output, .. } => {
                    last_use.insert(input.clone(), step);
                    produced_at.insert(output.clone(), step);
                }
                CompiledOp::Dsnt { logits, .. } => {
                    last_use.insert(logits.clone(), step);
                }
                CompiledOp::GapGmpMlp { input, .. } => {
                    last_use.insert(input.clone(), step);
                }
                CompiledOp::MaskedPoolMlp {
                    s16_input,
                    f8_input,
                    f4_input,
                    ..
                } => {
                    last_use.insert(s16_input.clone(), step);
                    last_use.insert(f8_input.clone(), step);
                    if let Some(f4) = f4_input {
                        last_use.insert(f4.clone(), step);
                    }
                }
            }
        }

        let mut intervals: Vec<(String, usize, usize, usize)> = produced_at
            .into_iter()
            .map(|(name, start)| {
                let end = last_use.get(&name).copied().unwrap_or(start);
                let sz = fsv_bytes(&shapes[&name]).div_ceil(64) * 64;
                (name, start, end, sz)
            })
            .collect();
        intervals.sort_by_key(|(_, start, _, _)| *start);

        let mut active: Vec<(usize, usize, usize)> = Vec::new(); // (end_step, offset, size)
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

        // Allocate persistent USM host buffers.
        let frame_bytes = config.frame_width * config.frame_height * 3;
        let frame_a = rt.alloc_host(frame_bytes)?;
        let frame_b = rt.alloc_host(frame_bytes)?;
        let h_inv_buf = rt.alloc_host(max_batch * 18 * 4)?;
        let crops_buf = rt.alloc_host(max_batch * patch_size * patch_size * 16 * eb)?;
        let arena_buf = rt.alloc_host(arena_bytes)?;
        let kp_floats = num_keypoints * 2;
        let corners_buf = rt.alloc_host(max_batch * kp_floats * 4)?;
        let var_buf = rt.alloc_host(max_batch * kp_floats * 4)?;
        let sem_buf = rt.alloc_host(max_batch * sem_dim * 4)?;

        let (nv12_y_buf, nv12_uv_buf) = if config.enable_nv12 {
            (
                Some(rt.alloc_host(config.frame_width * config.frame_height)?),
                Some(rt.alloc_host(config.frame_width * (config.frame_height / 2))?),
            )
        } else {
            (None, None)
        };

        let bu = u32::try_from(max_batch)?;
        let fw_u32 = u32::try_from(config.frame_width)?;
        let fh_u32 = u32::try_from(config.frame_height)?;
        let stride_u32 = u32::try_from(config.frame_width * 3)?;

        let record_network = |gb: &mut crate::LevelZeroGraphBuilder| -> anyhow::Result<()> {
            let arg_for = |name: &str| -> anyhow::Result<LevelZeroArg<'_>> {
                if name == onnx.input_name {
                    Ok(LevelZeroArg::Buffer(&crops_buf))
                } else {
                    let off = *tensor_offsets
                        .get(name)
                        .ok_or_else(|| anyhow!("missing arena offset for tensor {name}"))?;
                    Ok(LevelZeroArg::BufferOffset(&arena_buf, off))
                }
            };

            for (idx, op) in compiled_ops.iter().enumerate() {
                if idx > 0 {
                    gb.add_barrier()?;
                }
                match op {
                    CompiledOp::Conv {
                        spec,
                        kern,
                        input,
                        residual,
                        output,
                        w_idx,
                        b_idx,
                    } => {
                        let (gc, gs) = level_zero_dispatch_dims(spec, bu);
                        let in_arg = arg_for(input)?;
                        let out_arg = arg_for(output)?;
                        if let Some(res_name) = residual {
                            let res_arg = arg_for(res_name)?;
                            gb.add_dispatch(
                                kern,
                                &[
                                    in_arg,
                                    LevelZeroArg::Buffer(&weight_bufs[*w_idx]),
                                    LevelZeroArg::Buffer(&weight_bufs[*b_idx]),
                                    res_arg,
                                    out_arg,
                                    LevelZeroArg::U32(bu),
                                ],
                                gc,
                                gs,
                            )?;
                        } else {
                            gb.add_dispatch(
                                kern,
                                &[
                                    in_arg,
                                    LevelZeroArg::Buffer(&weight_bufs[*w_idx]),
                                    LevelZeroArg::Buffer(&weight_bufs[*b_idx]),
                                    out_arg,
                                    LevelZeroArg::U32(bu),
                                ],
                                gc,
                                gs,
                            )?;
                        }
                    }
                    CompiledOp::UpsampleAdd {
                        spec,
                        kern,
                        low,
                        lat,
                        output,
                    } => {
                        let (gc, gs) = level_zero_dispatch_dims(spec, bu);
                        gb.add_dispatch(
                            kern,
                            &[
                                arg_for(low)?,
                                arg_for(lat)?,
                                arg_for(output)?,
                                LevelZeroArg::U32(bu),
                            ],
                            gc,
                            gs,
                        )?;
                    }
                    CompiledOp::CoordAttn {
                        kern,
                        group_count,
                        group_size,
                        input,
                        output,
                        ws_idx,
                        bs_idx,
                        wh_idx,
                        bh_idx,
                        ww_idx,
                        bw_idx,
                    } => {
                        gb.add_dispatch(
                            kern,
                            &[
                                arg_for(input)?,
                                LevelZeroArg::Buffer(&weight_bufs[*ws_idx]),
                                LevelZeroArg::Buffer(&weight_bufs[*bs_idx]),
                                LevelZeroArg::Buffer(&weight_bufs[*wh_idx]),
                                LevelZeroArg::Buffer(&weight_bufs[*bh_idx]),
                                LevelZeroArg::Buffer(&weight_bufs[*ww_idx]),
                                LevelZeroArg::Buffer(&weight_bufs[*bw_idx]),
                                arg_for(output)?,
                                LevelZeroArg::U32(bu),
                            ],
                            *group_count,
                            *group_size,
                        )?;
                    }
                    CompiledOp::Dsnt { spec, kern, logits } => {
                        let (gc, gs) = level_zero_dispatch_dims(spec, bu);
                        gb.add_dispatch(
                            kern,
                            &[
                                arg_for(logits)?,
                                LevelZeroArg::Buffer(&corners_buf),
                                LevelZeroArg::Buffer(&var_buf),
                                LevelZeroArg::U32(bu),
                            ],
                            gc,
                            gs,
                        )?;
                    }
                    CompiledOp::GapGmpMlp {
                        spec,
                        kern,
                        input,
                        w1_idx,
                        b1_idx,
                        w2_idx,
                        b2_idx,
                    } => {
                        let (gc, gs) = level_zero_dispatch_dims(spec, bu);
                        gb.add_dispatch(
                            kern,
                            &[
                                arg_for(input)?,
                                LevelZeroArg::Buffer(&weight_bufs[*w1_idx]),
                                LevelZeroArg::Buffer(&weight_bufs[*b1_idx]),
                                LevelZeroArg::Buffer(&weight_bufs[*w2_idx]),
                                LevelZeroArg::Buffer(&weight_bufs[*b2_idx]),
                                LevelZeroArg::Buffer(&sem_buf),
                                LevelZeroArg::U32(bu),
                            ],
                            gc,
                            gs,
                        )?;
                    }
                    CompiledOp::MaskedPoolMlp {
                        kern,
                        group_count,
                        group_size,
                        s16_input,
                        f8_input,
                        f4_input,
                        w1_idx,
                        b1_idx,
                        w2_idx,
                        b2_idx,
                    } => {
                        if let Some(f4_name) = f4_input {
                            gb.add_dispatch(
                                kern,
                                &[
                                    arg_for(s16_input)?,
                                    arg_for(f8_input)?,
                                    arg_for(f4_name)?,
                                    LevelZeroArg::Buffer(&corners_buf),
                                    LevelZeroArg::Buffer(&weight_bufs[*w1_idx]),
                                    LevelZeroArg::Buffer(&weight_bufs[*b1_idx]),
                                    LevelZeroArg::Buffer(&weight_bufs[*w2_idx]),
                                    LevelZeroArg::Buffer(&weight_bufs[*b2_idx]),
                                    LevelZeroArg::Buffer(&sem_buf),
                                    LevelZeroArg::U32(bu),
                                ],
                                *group_count,
                                *group_size,
                            )?;
                        } else {
                            gb.add_dispatch(
                                kern,
                                &[
                                    arg_for(s16_input)?,
                                    arg_for(f8_input)?,
                                    LevelZeroArg::Buffer(&corners_buf),
                                    LevelZeroArg::Buffer(&weight_bufs[*w1_idx]),
                                    LevelZeroArg::Buffer(&weight_bufs[*b1_idx]),
                                    LevelZeroArg::Buffer(&weight_bufs[*w2_idx]),
                                    LevelZeroArg::Buffer(&weight_bufs[*b2_idx]),
                                    LevelZeroArg::Buffer(&sem_buf),
                                    LevelZeroArg::U32(bu),
                                ],
                                *group_count,
                                *group_size,
                            )?;
                        }
                    }
                }
            }
            Ok(())
        };

        let record_full = |curr_buf: &LevelZeroBuffer,
                           prev_buf: &LevelZeroBuffer,
                           with_nv12: bool|
         -> anyhow::Result<LevelZeroGraph> {
            let mut gb = rt.begin_graph(config.enable_timestamps)?;
            if with_nv12
                && let (Some((n_spec, k_nv12)), Some(y_b), Some(uv_b)) =
                    (&nv12_spec, &nv12_y_buf, &nv12_uv_buf)
            {
                let (gc, gs) = level_zero_dispatch_dims(n_spec, 1);
                gb.add_dispatch(
                    k_nv12,
                    &[
                        LevelZeroArg::Buffer(curr_buf),
                        LevelZeroArg::Buffer(y_b),
                        LevelZeroArg::Buffer(uv_b),
                        LevelZeroArg::U32(fw_u32),
                        LevelZeroArg::U32(fh_u32),
                        LevelZeroArg::U32(stride_u32),
                        LevelZeroArg::U32(fw_u32),
                    ],
                    gc,
                    gs,
                )?;
            }
            let (w_gc, w_gs) = level_zero_dispatch_dims(&warp_spec, bu);
            gb.add_dispatch(
                &k_warp,
                &[
                    LevelZeroArg::Buffer(curr_buf),
                    LevelZeroArg::Buffer(prev_buf),
                    LevelZeroArg::Buffer(&h_inv_buf),
                    LevelZeroArg::Buffer(&crops_buf),
                    LevelZeroArg::U32(bu),
                    LevelZeroArg::U32(fw_u32),
                    LevelZeroArg::U32(fh_u32),
                    LevelZeroArg::U32(stride_u32),
                ],
                w_gc,
                w_gs,
            )?;
            gb.add_barrier()?;
            record_network(&mut gb)?;
            gb.finish()
        };

        let graph_ab = record_full(&frame_a, &frame_b, false)?;
        let graph_ba = record_full(&frame_b, &frame_a, false)?;
        let total_dispatches_roi = graph_ab.dispatch_count();

        let graphs_roi_nv12 = if config.enable_nv12 {
            let g_ab = record_full(&frame_a, &frame_b, true)?;
            let g_ba = record_full(&frame_b, &frame_a, true)?;
            Some([g_ab, g_ba])
        } else {
            None
        };
        let graphs_nv12_only = if config.enable_nv12
            && let (Some((n_spec, k_nv12)), Some(y_b), Some(uv_b)) =
                (&nv12_spec, &nv12_y_buf, &nv12_uv_buf)
        {
            let record_nv12_only = |curr_buf: &LevelZeroBuffer| -> anyhow::Result<LevelZeroGraph> {
                let mut gb = rt.begin_graph(config.enable_timestamps)?;
                let (gc, gs) = level_zero_dispatch_dims(n_spec, 1);
                gb.add_dispatch(
                    k_nv12,
                    &[
                        LevelZeroArg::Buffer(curr_buf),
                        LevelZeroArg::Buffer(y_b),
                        LevelZeroArg::Buffer(uv_b),
                        LevelZeroArg::U32(fw_u32),
                        LevelZeroArg::U32(fh_u32),
                        LevelZeroArg::U32(stride_u32),
                        LevelZeroArg::U32(fw_u32),
                    ],
                    gc,
                    gs,
                )?;
                gb.finish()
            };
            Some([record_nv12_only(&frame_a)?, record_nv12_only(&frame_b)?])
        } else {
            None
        };
        let total_dispatches_with_nv12 = graphs_roi_nv12
            .as_ref()
            .map_or(total_dispatches_roi, |g| g[0].dispatch_count());

        let mut gb_crops = rt.begin_graph(config.enable_timestamps)?;
        record_network(&mut gb_crops)?;
        let graph_crops_only = gb_crops.finish()?;

        let stats = KeypointRefinerL0Stats {
            max_batch,
            patch_size,
            frame_width: config.frame_width,
            frame_height: config.frame_height,
            num_keypoints,
            sem_dim,
            sem_head,
            conv_layers,
            total_dispatches_roi,
            total_dispatches_with_nv12,
            arena_bytes,
            weight_bytes,
            dtype: config.dtype,
        };

        Ok(Self {
            _rt: rt,
            stats,
            frame_a,
            frame_b,
            h_inv_buf,
            crops_buf,
            _arena_buf: arena_buf,
            _weight_bufs: weight_bufs,
            corners_buf,
            var_buf,
            sem_buf,
            nv12_y_buf,
            nv12_uv_buf,
            graphs_roi: [graph_ab, graph_ba],
            graphs_roi_nv12,
            graphs_nv12_only,
            graph_crops_only,
            stream_has_prev: false,
            stream_next_slot: 0,
        })
    }

    /// Compiled session metadata (batch capacity, patch size, arena & weight footprint, head kind).
    #[must_use]
    pub const fn stats(&self) -> &KeypointRefinerL0Stats {
        &self.stats
    }

    /// Resets the temporal frame ping-pong buffer used by [`Self::infer_next_frame`].
    pub fn reset_temporal(&mut self) {
        self.stream_has_prev = false;
        self.stream_next_slot = 0;
    }

    /// Executes `WarpProjectiveCrop` + `PatchKeypointNet` (+ optional fused `BgrToNv12`) on explicit
    /// `(bgr_curr, bgr_prev)` frames and per-ROI 3×3 inverse homographies `H_inv` (mapping crop
    /// `(u, v, 1)` to source `(x, y, w)`).
    ///
    /// Returns decoded `corners [active_k][4][2]`, `var [active_k][4][2]`,
    /// `sem [active_k][sem_dim]`, and zero-copy `(y_plane, uv_plane)` slices when `run_nv12` is
    /// `true`.
    pub fn infer_frame(
        &mut self,
        bgr_curr: &[u8],
        bgr_prev: &[u8],
        homographies_3x3: &[[f32; 9]],
        run_nv12: bool,
    ) -> anyhow::Result<KeypointRefinerOutput<'_>> {
        let expected_bytes = self.stats.frame_width * self.stats.frame_height * 3;
        ensure!(
            bgr_curr.len() == expected_bytes && bgr_prev.len() == expected_bytes,
            "BGR frame byte length mismatch: expected {expected_bytes}, got curr={} prev={}",
            bgr_curr.len(),
            bgr_prev.len()
        );
        self.frame_a.write_bytes(bgr_curr)?;
        self.frame_b.write_bytes(bgr_prev)?;
        self.stream_has_prev = false;
        self.run_slot(0, homographies_3x3, run_nv12)
    }

    /// Streaming zero-double-copy variant of [`Self::infer_frame`]: copies only `bgr_curr` into
    /// the alternating USM ping-pong buffer and reuses the previously uploaded frame in USM as
    /// `I_{t-1}` (on the first frame after construction or [`Self::reset_temporal`], duplicates
    /// `bgr_curr` into both slots).
    pub fn infer_next_frame(
        &mut self,
        bgr_curr: &[u8],
        homographies_3x3: &[[f32; 9]],
        run_nv12: bool,
    ) -> anyhow::Result<KeypointRefinerOutput<'_>> {
        let expected_bytes = self.stats.frame_width * self.stats.frame_height * 3;
        ensure!(
            bgr_curr.len() == expected_bytes,
            "BGR frame byte length mismatch: expected {expected_bytes}, got {}",
            bgr_curr.len()
        );
        let slot = if self.stream_has_prev {
            let s = self.stream_next_slot;
            if s == 0 {
                self.frame_a.write_bytes(bgr_curr)?;
            } else {
                self.frame_b.write_bytes(bgr_curr)?;
            }
            self.stream_next_slot = 1 - s;
            s
        } else {
            self.frame_a.write_bytes(bgr_curr)?;
            self.frame_b.write_bytes(bgr_curr)?;
            self.stream_has_prev = true;
            self.stream_next_slot = 1;
            0
        };
        self.run_slot(slot, homographies_3x3, run_nv12)
    }

    /// Re-runs `WarpProjectiveCrop` + `PatchKeypointNet` on the most recently uploaded frame pair
    /// `(I_t, I_{t-1})` with updated 3×3 inverse homographies, without re-uploading pixels or
    /// advancing the temporal ping-pong buffer (useful for second-pass fallback warps on missed
    /// proposals).
    pub fn re_infer_last_frame(
        &mut self,
        homographies_3x3: &[[f32; 9]],
    ) -> anyhow::Result<KeypointRefinerOutput<'_>> {
        ensure!(
            self.stream_has_prev,
            "re_infer_last_frame called before any frame was uploaded"
        );
        let last_slot = 1 - self.stream_next_slot;
        self.run_slot(last_slot, homographies_3x3, false)
    }

    /// Uploads a frame into the temporal ping-pong buffer without running Stage 2 (useful on
    /// empty frames when no proposals exist so the next frame has an accurate `I_{t-1}`).
    pub fn record_frame_only(&mut self, bgr_curr: &[u8]) -> anyhow::Result<()> {
        let _ = self.upload_frame_ping_pong(bgr_curr)?;
        Ok(())
    }

    /// Uploads a frame into the temporal ping-pong buffer and optionally executes only the
    /// pre-recorded `BgrToNv12` GPU kernel so video recorders never drop frames when 0 proposals
    /// are active.
    pub fn record_frame_with_nv12(
        &mut self,
        bgr_curr: &[u8],
        run_nv12: bool,
    ) -> anyhow::Result<Option<(&[u8], &[u8])>> {
        let slot = self.upload_frame_ping_pong(bgr_curr)?;
        if !run_nv12 {
            return Ok(None);
        }
        let graphs = self.graphs_nv12_only.as_mut().ok_or_else(|| {
            anyhow!("run_nv12=true requested, but session was created with enable_nv12=false")
        })?;
        let _ = graphs[slot].replay_timed_gpu_ns()?;
        let y_len = self.stats.frame_width * self.stats.frame_height;
        let uv_len = self.stats.frame_width * (self.stats.frame_height / 2);
        match (&self.nv12_y_buf, &self.nv12_uv_buf) {
            (Some(y), Some(uv)) => Ok(Some((&y.as_slice()[..y_len], &uv.as_slice()[..uv_len]))),
            _ => Ok(None),
        }
    }

    fn upload_frame_ping_pong(&mut self, bgr_curr: &[u8]) -> anyhow::Result<usize> {
        let expected_bytes = self.stats.frame_width * self.stats.frame_height * 3;
        ensure!(
            bgr_curr.len() == expected_bytes,
            "BGR frame byte length mismatch: expected {expected_bytes}, got {}",
            bgr_curr.len()
        );
        if self.stream_has_prev {
            let s = self.stream_next_slot;
            if s == 0 {
                self.frame_a.write_bytes(bgr_curr)?;
            } else {
                self.frame_b.write_bytes(bgr_curr)?;
            }
            self.stream_next_slot = 1 - s;
            Ok(s)
        } else {
            self.frame_a.write_bytes(bgr_curr)?;
            self.frame_b.write_bytes(bgr_curr)?;
            self.stream_has_prev = true;
            self.stream_next_slot = 1;
            Ok(0)
        }
    }

    /// Direct NCHW `[active_k, 6, P, P]` FP32 crop inference (bypasses `WarpProjectiveCrop`),
    /// ideal for strict numerical parity checks against ONNX Runtime / OpenVINO on identical
    /// floating-point input tensors.
    pub fn infer_crops_nchw_f32(
        &mut self,
        crops_nchw: &[f32],
    ) -> anyhow::Result<KeypointRefinerOutput<'_>> {
        let p = self.stats.patch_size;
        let per_crop = 6 * p * p;
        ensure!(
            !crops_nchw.is_empty() && crops_nchw.len().is_multiple_of(per_crop),
            "crops_nchw length {} must be a positive multiple of 6*{p}*{p} ({per_crop})",
            crops_nchw.len()
        );
        let active_k = crops_nchw.len() / per_crop;
        ensure!(
            active_k <= self.stats.max_batch,
            "active_k {active_k} exceeds session max_batch {}",
            self.stats.max_batch
        );

        let mut padded = vec![0.0_f32; self.stats.max_batch * per_crop];
        padded[..crops_nchw.len()].copy_from_slice(crops_nchw);
        let fsv = nchw_to_fsv16(&padded, self.stats.max_batch, 6, p, p)?;
        match self.stats.dtype {
            VisionDType::F32 => self.crops_buf.write_f32(&fsv)?,
            VisionDType::F16 => self.crops_buf.write_u16(&to_f16(&fsv))?,
        }

        let gpu_ns = self.graph_crops_only.replay_timed_gpu_ns()?;
        self.read_outputs(active_k, false, gpu_ns)
    }

    fn run_slot(
        &mut self,
        slot: usize,
        homographies_3x3: &[[f32; 9]],
        run_nv12: bool,
    ) -> anyhow::Result<KeypointRefinerOutput<'_>> {
        let active_k = homographies_3x3.len();
        ensure!(
            active_k <= self.stats.max_batch,
            "ROI batch {active_k} exceeds session max_batch {}",
            self.stats.max_batch
        );
        if run_nv12 {
            ensure!(
                self.graphs_roi_nv12.is_some(),
                "run_nv12=true requested, but session was created with enable_nv12=false"
            );
        }

        let mut h_flat = vec![0.0_f32; self.stats.max_batch * 18];
        for (k, h) in homographies_3x3.iter().enumerate() {
            let base = k * 18;
            h_flat[base..base + 9].copy_from_slice(h);
            h_flat[base + 9..base + 18].copy_from_slice(h);
        }
        // Safe identity for unused static batch slots to prevent divide-by-zero in h_inv[8].
        for k in active_k..self.stats.max_batch {
            let base = k * 18;
            h_flat[base + 8] = 1.0;
            h_flat[base + 17] = 1.0;
        }
        self.h_inv_buf.write_f32(&h_flat)?;

        let gpu_ns = if run_nv12 {
            let graphs = self
                .graphs_roi_nv12
                .as_mut()
                .ok_or_else(|| anyhow!("NV12 graph unavailable"))?;
            graphs[slot].replay_timed_gpu_ns()?
        } else {
            self.graphs_roi[slot].replay_timed_gpu_ns()?
        };

        self.read_outputs(active_k, run_nv12, gpu_ns)
    }

    fn read_outputs(
        &self,
        active_k: usize,
        run_nv12: bool,
        gpu_ns: Option<u64>,
    ) -> anyhow::Result<KeypointRefinerOutput<'_>> {
        let num_kp = self.stats.num_keypoints;
        let kp_floats = num_kp * 2;
        let corners_raw = self.corners_buf.read_f32(active_k * kp_floats)?;
        let var_raw = self.var_buf.read_f32(active_k * kp_floats)?;
        let sem_dim = self.stats.sem_dim;
        let sem_raw = self.sem_buf.read_f32(active_k * sem_dim)?;

        let mut corners = Vec::with_capacity(active_k);
        let mut var = Vec::with_capacity(active_k);
        let mut keypoints = Vec::with_capacity(active_k);
        let mut keypoint_var = Vec::with_capacity(active_k);
        let mut sem = Vec::with_capacity(active_k);

        for k in 0..active_k {
            let c = &corners_raw[k * kp_floats..(k + 1) * kp_floats];
            corners.push([[c[0], c[1]], [c[2], c[3]], [c[4], c[5]], [c[6], c[7]]]);
            let v = &var_raw[k * kp_floats..(k + 1) * kp_floats];
            var.push([[v[0], v[1]], [v[2], v[3]], [v[4], v[5]], [v[6], v[7]]]);
            let mut kps = Vec::with_capacity(num_kp);
            let mut kvs = Vec::with_capacity(num_kp);
            for j in 0..num_kp {
                kps.push([c[j * 2], c[j * 2 + 1]]);
                kvs.push([v[j * 2], v[j * 2 + 1]]);
            }
            keypoints.push(kps);
            keypoint_var.push(kvs);
            sem.push(sem_raw[k * sem_dim..(k + 1) * sem_dim].to_vec());
        }

        let nv12 = if run_nv12 {
            let y_len = self.stats.frame_width * self.stats.frame_height;
            let uv_len = self.stats.frame_width * (self.stats.frame_height / 2);
            match (&self.nv12_y_buf, &self.nv12_uv_buf) {
                (Some(y), Some(uv)) => Some((&y.as_slice()[..y_len], &uv.as_slice()[..uv_len])),
                _ => None,
            }
        } else {
            None
        };

        Ok(KeypointRefinerOutput {
            corners,
            var,
            keypoints,
            keypoint_var,
            sem,
            nv12,
            gpu_ns,
        })
    }
}

// ============================================================================
// ONNX DAG Parser for PatchKeypointNet v2 & v3 (MaskedPool)
// ============================================================================

#[expect(
    clippy::too_many_lines,
    clippy::similar_names,
    reason = "parses ONNX Conv+Add+Relu, Resize+Add, DSNT softmax, and GapGmpMlp/MaskedPool semantic heads"
)]
pub(crate) fn parse_keypoint_refiner_dag(
    onnx: &OnnxGraph,
    patch_size: usize,
    config: KeypointRefinerL0Config,
) -> anyhow::Result<(
    Vec<ParsedOp>,
    HashMap<String, TensorShape>,
    KeypointHeadKind,
)> {
    let mut consumers: HashMap<String, Vec<usize>> = HashMap::new();
    let mut producer: HashMap<String, usize> = HashMap::new();
    for (idx, n) in onnx.nodes.iter().enumerate() {
        for inp in &n.inputs {
            if !inp.is_empty() {
                consumers.entry(inp.clone()).or_default().push(idx);
            }
        }
        for out in &n.outputs {
            if !out.is_empty() {
                producer.insert(out.clone(), idx);
            }
        }
    }

    let mut shapes: HashMap<String, TensorShape> = HashMap::new();
    shapes.insert(
        onnx.input_name.clone(),
        TensorShape {
            ch: 6,
            h: patch_size,
            w: patch_size,
        },
    );

    let mut consumed: HashSet<usize> = HashSet::new();
    let mut ops: Vec<ParsedOp> = Vec::new();
    let mut dsnt_logits_tensor: Option<(String, TensorShape)> = None;
    let mut gemm_nodes: Vec<usize> = Vec::new();

    for idx in 0..onnx.nodes.len() {
        if consumed.contains(&idx) {
            continue;
        }
        let n = &onnx.nodes[idx];
        match n.op_type.as_str() {
            "Conv" => {
                let x_name = &n.inputs[0];
                let w_name = &n.inputs[1];
                let b_name = n
                    .inputs
                    .get(2)
                    .ok_or_else(|| anyhow!("Conv {} missing bias", n.name))?;
                let x_sh = shapes
                    .get(x_name)
                    .ok_or_else(|| anyhow!("missing shape for conv input {x_name}"))?
                    .clone();
                let w_t = onnx
                    .initializers
                    .get(w_name)
                    .ok_or_else(|| anyhow!("missing weight initializer {w_name}"))?;
                ensure!(
                    w_t.dims.len() == 4,
                    "expected 4D conv weight for {}",
                    n.name
                );
                let out_ch = w_t.dims[0];
                let in_ch = w_t.dims[1];
                let kh = w_t.dims[2];
                let kw = w_t.dims[3];
                ensure!(
                    in_ch == x_sh.ch && kh == kw && (kh == 1 || kh == 3),
                    "unsupported conv {} ({in_ch}->{out_ch}, {kh}x{kw})",
                    n.name
                );
                let group = usize::try_from(n.attr_ints.get("group").copied().unwrap_or(1))?;
                ensure!(group == 1, "grouped conv unsupported in PatchKeypointNet");
                let stride = usize::try_from(
                    n.attr_int_lists
                        .get("strides")
                        .and_then(|v| v.first().copied())
                        .unwrap_or(1),
                )?;
                let pad = usize::try_from(
                    n.attr_int_lists
                        .get("pads")
                        .and_then(|v| v.first().copied())
                        .unwrap_or(0),
                )?;
                let out_h = (x_sh.h + 2 * pad - kh) / stride + 1;
                let out_w = (x_sh.w + 2 * pad - kw) / stride + 1;

                let mut cur_out = n.outputs[0].clone();
                let mut residual_name: Option<String> = None;
                let mut relu = false;

                // Pattern 1: Conv -> Add(residual) -> Relu (ResBlock)
                if let Some(cons) = consumers.get(&cur_out)
                    && cons.len() == 1
                    && onnx.nodes[cons[0]].op_type == "Add"
                {
                    let add_i = cons[0];
                    let add_n = &onnx.nodes[add_i];
                    let other = if add_n.inputs[0] == cur_out {
                        &add_n.inputs[1]
                    } else {
                        &add_n.inputs[0]
                    };
                    if let Some(osh) = shapes.get(other)
                        && osh.ch == out_ch
                        && osh.h == out_h
                        && osh.w == out_w
                    {
                        consumed.insert(add_i);
                        residual_name = Some(other.clone());
                        cur_out.clone_from(&add_n.outputs[0]);
                    }
                }

                // Pattern 2: (Conv or Conv+Add) -> Relu
                if let Some(cons) = consumers.get(&cur_out)
                    && cons.len() == 1
                    && onnx.nodes[cons[0]].op_type == "Relu"
                {
                    let relu_i = cons[0];
                    consumed.insert(relu_i);
                    relu = true;
                    cur_out.clone_from(&onnx.nodes[relu_i].outputs[0]);
                }

                let is_stem = x_name == &onnx.input_name;
                let is_logits = !relu && residual_name.is_none() && kh == 1 && out_ch <= 16;
                let layer_acc32 = config.accumulate_f32 || is_stem || is_logits;

                let spec = VisionKernelSpec::Conv2d3x3Fused {
                    in_ch,
                    out_ch,
                    in_h: x_sh.h,
                    in_w: x_sh.w,
                    kernel_size: kh,
                    stride,
                    pad,
                    relu,
                    has_residual: residual_name.is_some(),
                    packed_oc4: out_ch.is_multiple_of(4),
                    dtype: config.dtype,
                    accumulate_f32: layer_acc32,
                };
                spec.validate()?;

                let out_sh = TensorShape {
                    ch: out_ch,
                    h: out_h,
                    w: out_w,
                };
                shapes.insert(cur_out.clone(), out_sh.clone());
                if is_logits {
                    dsnt_logits_tensor = Some((cur_out.clone(), out_sh));
                }

                ops.push(ParsedOp::Conv {
                    spec,
                    input: x_name.clone(),
                    residual: residual_name,
                    output: cur_out,
                    w_name: w_name.clone(),
                    b_name: b_name.clone(),
                });
            }
            "Resize" => {
                let low_name = &n.inputs[0];
                let low_sh = shapes
                    .get(low_name)
                    .ok_or_else(|| anyhow!("missing shape for Resize input {low_name}"))?
                    .clone();
                let res_out = &n.outputs[0];
                let cons = consumers
                    .get(res_out)
                    .ok_or_else(|| anyhow!("Resize {} has no consumer", n.name))?;
                ensure!(
                    cons.len() == 1 && onnx.nodes[cons[0]].op_type == "Add",
                    "expected Resize -> Add lateral fusion at {}",
                    n.name
                );
                let add_i = cons[0];
                consumed.insert(add_i);
                let add_n = &onnx.nodes[add_i];
                let lat_name = if add_n.inputs[0] == *res_out {
                    &add_n.inputs[1]
                } else {
                    &add_n.inputs[0]
                };
                let lat_sh = shapes
                    .get(lat_name)
                    .ok_or_else(|| anyhow!("missing shape for lateral skip {lat_name}"))?
                    .clone();
                ensure!(
                    lat_sh.ch == low_sh.ch && lat_sh.h == low_sh.h * 2 && lat_sh.w == low_sh.w * 2,
                    "Resize+Add shape mismatch: low={low_sh:?} vs lat={lat_sh:?}"
                );
                let spec = VisionKernelSpec::BilinearUpsampleAdd {
                    channels: low_sh.ch,
                    in_h: low_sh.h,
                    in_w: low_sh.w,
                    dtype: config.dtype,
                };
                spec.validate()?;
                let out_name = add_n.outputs[0].clone();
                shapes.insert(out_name.clone(), lat_sh);
                ops.push(ParsedOp::UpsampleAdd {
                    spec,
                    low: low_name.clone(),
                    lat: lat_name.clone(),
                    output: out_name,
                });
            }
            "ReduceMean" => {
                // Match zero-init residual Coordinate Attention subgraph:
                //   ReduceMean(x, axes=[3], keepdims=1) + Transpose(ReduceMean(x, axes=[2], keepdims=1))
                //   -> Concat(axis=2) -> Conv1x1(C->mid) -> Relu
                //   -> Slice_h -> Conv1x1(mid->C)  &  Slice_w -> Transpose -> Conv1x1(mid->C)
                //   -> Add -> Tanh -> Mul(0.5) -> Add(1.0) -> Mul(x, gate)
                let axes = n.attr_int_lists.get("axes");
                let keepdims = n.attr_ints.get("keepdims").copied().unwrap_or(0);
                if axes.map(Vec::as_slice) == Some(&[3])
                    && keepdims == 1
                    && let Some(x_name) = n.inputs.first()
                    && let Some(x_sh) = shapes.get(x_name).cloned()
                    && let Some(c_rm) = consumers.get(&n.outputs[0])
                    && c_rm.len() == 1
                    && onnx.nodes[c_rm[0]].op_type == "Concat"
                    && onnx.nodes[c_rm[0]].inputs.len() == 2
                {
                    let cat_i = c_rm[0];
                    let cat_n = &onnx.nodes[cat_i];
                    let other_cat = if cat_n.inputs[0] == n.outputs[0] {
                        &cat_n.inputs[1]
                    } else {
                        &cat_n.inputs[0]
                    };
                    let rm_w_i = producer
                        .get(other_cat)
                        .and_then(|&tr_i| {
                            let tr_n = &onnx.nodes[tr_i];
                            (tr_n.op_type == "Transpose")
                                .then(|| tr_n.inputs.first().and_then(|s| producer.get(s)).copied())
                                .flatten()
                        })
                        .filter(|&ri| {
                            let rn = &onnx.nodes[ri];
                            rn.op_type == "ReduceMean"
                                && rn.inputs.first().map(String::as_str) == Some(x_name.as_str())
                        });
                    let conv_s_i = consumers
                        .get(&cat_n.outputs[0])
                        .filter(|c| c.len() == 1 && onnx.nodes[c[0]].op_type == "Conv")
                        .map(|c| c[0]);
                    let relu_s_i = conv_s_i.and_then(|ci| {
                        consumers
                            .get(&onnx.nodes[ci].outputs[0])
                            .filter(|c| c.len() == 1 && onnx.nodes[c[0]].op_type == "Relu")
                            .map(|c| c[0])
                    });
                    if let (Some(rm_w_i), Some(conv_s_i), Some(relu_s_i)) =
                        (rm_w_i, conv_s_i, relu_s_i)
                        && let Some(sl_cons) = consumers.get(&onnx.nodes[relu_s_i].outputs[0])
                        && sl_cons.len() == 2
                        && sl_cons.iter().all(|&si| onnx.nodes[si].op_type == "Slice")
                    {
                        let mut conv_h_i: Option<usize> = None;
                        let mut conv_w_i: Option<usize> = None;
                        for &si in sl_cons {
                            if let Some(sc) = consumers.get(&onnx.nodes[si].outputs[0])
                                && sc.len() == 1
                            {
                                let c0 = sc[0];
                                if onnx.nodes[c0].op_type == "Conv" {
                                    conv_h_i = Some(c0);
                                } else if onnx.nodes[c0].op_type == "Transpose"
                                    && let Some(tc) = consumers.get(&onnx.nodes[c0].outputs[0])
                                    && tc.len() == 1
                                    && onnx.nodes[tc[0]].op_type == "Conv"
                                {
                                    conv_w_i = Some(tc[0]);
                                }
                            }
                        }
                        if let (Some(ch_i), Some(cw_i)) = (conv_h_i, conv_w_i) {
                            let ch_n = &onnx.nodes[ch_i];
                            let cw_n = &onnx.nodes[cw_i];
                            let add_hw_i = consumers
                                .get(&ch_n.outputs[0])
                                .filter(|c| c.len() == 1 && onnx.nodes[c[0]].op_type == "Add")
                                .map(|c| c[0])
                                .filter(|&ai| {
                                    consumers
                                        .get(&cw_n.outputs[0])
                                        .is_some_and(|c| c.len() == 1 && c[0] == ai)
                                });
                            let single_op = |src_i: usize, op: &str| -> Option<usize> {
                                consumers
                                    .get(&onnx.nodes[src_i].outputs[0])
                                    .filter(|c| c.len() == 1 && onnx.nodes[c[0]].op_type == op)
                                    .map(|c| c[0])
                            };
                            if let Some(add_hw_i) = add_hw_i
                                && let Some(tanh_i) = single_op(add_hw_i, "Tanh")
                                && let Some(mul_half_i) = single_op(tanh_i, "Mul")
                                && let Some(add_one_i) = single_op(mul_half_i, "Add")
                                && let Some(mul_out_i) = single_op(add_one_i, "Mul")
                                && onnx.nodes[mul_out_i].inputs.iter().any(|inp| inp == x_name)
                            {
                                let cs_n = &onnx.nodes[conv_s_i];
                                let ws_name = cs_n.inputs[1].clone();
                                let bs_name = cs_n
                                    .inputs
                                    .get(2)
                                    .ok_or_else(|| anyhow!("CoordAttn shared conv missing bias"))?
                                    .clone();
                                let wh_name = ch_n.inputs[1].clone();
                                let bh_name = ch_n
                                    .inputs
                                    .get(2)
                                    .ok_or_else(|| anyhow!("CoordAttn h conv missing bias"))?
                                    .clone();
                                let ww_name = cw_n.inputs[1].clone();
                                let bw_name = cw_n
                                    .inputs
                                    .get(2)
                                    .ok_or_else(|| anyhow!("CoordAttn w conv missing bias"))?
                                    .clone();
                                let ws_t = onnx
                                    .initializers
                                    .get(&ws_name)
                                    .ok_or_else(|| anyhow!("missing CoordAttn weight {ws_name}"))?;
                                ensure!(
                                    ws_t.dims.len() == 4
                                        && ws_t.dims[1] == x_sh.ch
                                        && ws_t.dims[2] == 1
                                        && ws_t.dims[3] == 1,
                                    "unexpected CoordAttn shared weight dims {:?}",
                                    ws_t.dims
                                );
                                let mid = ws_t.dims[0];
                                for ci in [
                                    rm_w_i, conv_s_i, relu_s_i, ch_i, cw_i, add_hw_i, tanh_i,
                                    mul_half_i, add_one_i, mul_out_i,
                                ] {
                                    consumed.insert(ci);
                                }
                                let out_name = onnx.nodes[mul_out_i].outputs[0].clone();
                                shapes.insert(out_name.clone(), x_sh.clone());
                                ops.push(ParsedOp::CoordAttn {
                                    input: x_name.clone(),
                                    output: out_name,
                                    shape: x_sh,
                                    mid,
                                    ws_name,
                                    bs_name,
                                    wh_name,
                                    bh_name,
                                    ww_name,
                                    bw_name,
                                });
                            }
                        }
                    }
                }
            }
            "Gemm" => {
                gemm_nodes.push(idx);
            }
            _ => {}
        }
    }

    // Emit DSNT 2D soft-argmax right after the last conv / logits layer.
    let (logits_name, logits_sh) = dsnt_logits_tensor
        .ok_or_else(|| anyhow!("PatchKeypointNet ONNX missing DSNT logits conv"))?;
    let num_keypoints = logits_sh.ch;
    ensure!(
        num_keypoints >= 4,
        "PatchKeypointNet DSNT requires at least 4 keypoints, got {num_keypoints}"
    );
    let dsnt_spec = VisionKernelSpec::Dsnt2dSoftArgmax {
        num_keypoints,
        height: logits_sh.h,
        width: logits_sh.w,
        dtype: config.dtype,
    };
    dsnt_spec.validate()?;
    ops.push(ParsedOp::Dsnt {
        spec: dsnt_spec,
        logits: logits_name,
    });

    // Identify semantic MLP head (`Gemm -> Relu -> Gemm`) and determine v2 vs v3 MaskedPool.
    ensure!(
        gemm_nodes.len() == 2,
        "expected 2 Gemm layers in PatchKeypointNet semantic head, found {}",
        gemm_nodes.len()
    );
    let g1 = &onnx.nodes[gemm_nodes[0]];
    let g2 = &onnx.nodes[gemm_nodes[1]];
    let w1_name = g1.inputs[1].clone();
    let b1_name = g1.inputs[2].clone();
    let w2_name = g2.inputs[1].clone();
    let b2_name = g2.inputs[2].clone();
    let w1_t = onnx
        .initializers
        .get(&w1_name)
        .ok_or_else(|| anyhow!("missing semantic w1 {w1_name}"))?;
    let w2_t = onnx
        .initializers
        .get(&w2_name)
        .ok_or_else(|| anyhow!("missing semantic w2 {w2_name}"))?;
    ensure!(
        w1_t.dims.len() == 2 && w2_t.dims.len() == 2,
        "expected 2D Gemm weights in semantic head"
    );
    let hidden = w1_t.dims[0];
    let feat_dim = w1_t.dims[1];
    let out_dim = w2_t.dims[0];
    ensure!(
        w2_t.dims[1] == hidden,
        "semantic head Gemm dim mismatch: hidden={hidden}, w2_in={}",
        w2_t.dims[1]
    );

    let concat_i = *producer
        .get(&g1.inputs[0])
        .ok_or_else(|| anyhow!("missing producer for semantic Gemm input {}", g1.inputs[0]))?;
    let concat_n = &onnx.nodes[concat_i];
    ensure!(
        concat_n.op_type == "Concat",
        "expected Concat feeding semantic Gemm, got {}",
        concat_n.op_type
    );

    let sem_head = match concat_n.inputs.len() {
        2 => {
            // Standard v2: Concat([ReduceMean(s16), ReduceMax(s16)])
            let rm_i = *producer
                .get(&concat_n.inputs[0])
                .ok_or_else(|| anyhow!("missing ReduceMean producer"))?;
            let s16_name = onnx.nodes[rm_i].inputs[0].clone();
            let s16_sh = shapes
                .get(&s16_name)
                .ok_or_else(|| anyhow!("missing shape for s16 tensor {s16_name}"))?
                .clone();
            ensure!(
                s16_sh.ch * 2 == feat_dim,
                "GapGmpMlp feat_dim {feat_dim} != 2 * s16.ch ({})",
                s16_sh.ch * 2
            );
            let spec = VisionKernelSpec::GapGmpMlp {
                in_ch: s16_sh.ch,
                height: s16_sh.h,
                width: s16_sh.w,
                hidden,
                out_dim,
                dtype: config.dtype,
            };
            spec.validate()?;
            ops.push(ParsedOp::GapGmpMlp {
                spec,
                input: s16_name,
                w1_name,
                b1_name,
                w2_name,
                b2_name,
            });
            KeypointHeadKind::GapGmpMlp {
                in_ch: s16_sh.ch,
                height: s16_sh.h,
                width: s16_sh.w,
                hidden,
                out_dim,
            }
        }
        4 | 6 => {
            // v3 MaskedPool (arity 4): [GAP(s16), GMP(s16), MaskAvg(f8), MaskMax(f8)]
            // v4 Multi-Scale MaskedPool (arity 6): + [MaskAvg(f4), MaskMax(f4)]
            let rm_i = *producer
                .get(&concat_n.inputs[0])
                .ok_or_else(|| anyhow!("missing MaskedPool ReduceMean producer"))?;
            let s16_name = onnx.nodes[rm_i].inputs[0].clone();
            let s16_sh = shapes
                .get(&s16_name)
                .ok_or_else(|| anyhow!("missing shape for MaskedPool s16 tensor {s16_name}"))?
                .clone();

            let trace_masked_branch =
                |rmax_out: &str,
                 label: &str|
                 -> anyhow::Result<(String, TensorShape, Option<String>)> {
                    let rmax_i = *producer
                        .get(rmax_out)
                        .ok_or_else(|| anyhow!("missing MaskedPool {label} ReduceMax producer"))?;
                    let mul_i = *producer
                        .get(&onnx.nodes[rmax_i].inputs[0])
                        .ok_or_else(|| anyhow!("missing MaskedPool {label} Mul producer"))?;
                    let mul_n = &onnx.nodes[mul_i];
                    let feat_name = mul_n
                        .inputs
                        .iter()
                        .find(|inp| shapes.contains_key(*inp))
                        .ok_or_else(|| {
                            anyhow!("could not locate MaskedPool {label} feature tensor")
                        })?
                        .clone();
                    let mask_name = mul_n.inputs.iter().find(|inp| **inp != feat_name).cloned();
                    let feat_sh = shapes[&feat_name].clone();
                    Ok((feat_name, feat_sh, mask_name))
                };

            let (f8_name, f8_sh, f8_mask_name) = trace_masked_branch(&concat_n.inputs[3], "f8")?;
            let (f4_input, f4_shape) = if concat_n.inputs.len() == 6 {
                let (n4, s4, _) = trace_masked_branch(&concat_n.inputs[5], "f4")?;
                (Some(n4), Some(s4))
            } else {
                (None, None)
            };
            let f4_ch = f4_shape.as_ref().map_or(0, |s| s.ch);

            // Detect whether the Gaussian mask pools over a leading slice of keypoints (e.g.
            // `kpts[:, :5, :]` for 5 blade keypoints in a 6-keypoint Rune model) or all keypoints.
            let resolve_const_ints = |tensor_name: &str| -> Option<Vec<i64>> {
                if let Some(t) = onnx.initializers.get(tensor_name)
                    && !t.ints.is_empty()
                {
                    return Some(t.ints.clone());
                }
                if let Some(&pi) = producer.get(tensor_name) {
                    let pn = &onnx.nodes[pi];
                    if pn.op_type == "Constant" {
                        if let Some(v) = pn.attr_int_lists.get("value") {
                            return Some(v.clone());
                        }
                        if let Some(&v) = pn.attr_ints.get("value") {
                            return Some(vec![v]);
                        }
                    }
                }
                None
            };
            let mut mask_keypoints = num_keypoints;
            if let Some(mask_root) = f8_mask_name {
                let mut stack = vec![mask_root];
                let mut visited: HashSet<String> = HashSet::new();
                while let Some(cur) = stack.pop() {
                    if visited.len() > 96 || !visited.insert(cur.clone()) {
                        continue;
                    }
                    let Some(&pi) = producer.get(&cur) else {
                        continue;
                    };
                    let pn = &onnx.nodes[pi];
                    if pn.op_type == "Slice" && pn.inputs.len() >= 4 {
                        let starts = resolve_const_ints(&pn.inputs[1]);
                        let ends = resolve_const_ints(&pn.inputs[2]);
                        let axes = resolve_const_ints(&pn.inputs[3]);
                        if let (Some(st), Some(en), Some(ax)) = (starts, ends, axes)
                            && ax.first().copied() == Some(1)
                            && st.first().copied() == Some(0)
                            && let Some(&e) = en.first()
                            && let Ok(e_u) = usize::try_from(e)
                            && (1..=num_keypoints).contains(&e_u)
                        {
                            mask_keypoints = e_u;
                            break;
                        }
                    }
                    if pn.op_type == "Softmax" || pn.op_type == "Conv" {
                        continue;
                    }
                    for inp in &pn.inputs {
                        if !inp.is_empty() {
                            stack.push(inp.clone());
                        }
                    }
                }
            }

            ensure!(
                s16_sh.ch * 2 + f8_sh.ch * 2 + f4_ch * 2 == feat_dim,
                "MaskedPool feat_dim {feat_dim} != 2*{} + 2*{} + 2*{f4_ch}",
                s16_sh.ch,
                f8_sh.ch
            );
            let f4_dims = f4_shape.as_ref().map(|s| (s.ch, s.h, s.w));
            ops.push(ParsedOp::MaskedPoolMlp {
                s16_input: s16_name,
                f8_input: f8_name,
                f4_input,
                s16_shape: s16_sh.clone(),
                f8_shape: f8_sh.clone(),
                f4_shape,
                num_keypoints,
                mask_keypoints,
                hidden,
                out_dim,
                w1_name,
                b1_name,
                w2_name,
                b2_name,
            });
            KeypointHeadKind::MaskedPoolMlp {
                s16_ch: s16_sh.ch,
                s16_h: s16_sh.h,
                s16_w: s16_sh.w,
                f8_ch: f8_sh.ch,
                f8_h: f8_sh.h,
                f8_w: f8_sh.w,
                f4_shape: f4_dims,
                hidden,
                out_dim,
            }
        }
        other => bail!("unsupported semantic head Concat arity {other} (expected 2, 4, or 6)"),
    };

    Ok((ops, shapes, sem_head))
}

// ============================================================================
// Level Zero OpenCL-C Emitters for CoordAttn and MaskedPool + MLP
// ============================================================================

/// Emits a single fused SLM workgroup kernel for zero-init residual Coordinate Attention
/// directly in `fsv16` tensor layout:
/// `y = relu(Conv1x1_s([mean_W(x), mean_H(x)]))`, `out = x * (1 + 0.5 * tanh(Conv1x1_h(y_h) + Conv1x1_w(y_w)))`.
#[expect(
    clippy::too_many_lines,
    reason = "emits fused 1D H/W pooling + bottleneck 1x1 convs + residual tanh gate in fsv16 layout"
)]
fn emit_l0_coord_attn(
    target: &TargetSpec,
    ch: usize,
    h: usize,
    w: usize,
    mid: usize,
    dtype: VisionDType,
) -> (String, String, u32) {
    let c16 = ch.div_ceil(16);
    let hw = h * w;
    let wg: u32 = if ch * hw <= 4096 { 128 } else { 256 };
    let need_f16 = dtype == VisionDType::F16;
    let s_ty = if need_f16 { "half" } else { "float" };
    let entry = format!("l0_coord_attn_c{ch}x{h}x{w}_m{mid}_{}", dtype.label());

    let mut out = String::with_capacity(4096);
    let _ = writeln!(
        out,
        "// Auto-generated by Laminar Level Zero Coordinate Attention Emitter\n\
         // Target: {}",
        target.id
    );
    if need_f16 {
        let _ = writeln!(out, "#pragma OPENCL EXTENSION cl_khr_fp16 : enable");
    }
    let _ = writeln!(
        out,
        "__attribute__((reqd_work_group_size({wg}, 1, 1)))\n\
         kernel void {entry}(\n\
             global const {s_ty}* restrict in_data,\n\
             global const float* restrict ws_data,\n\
             global const float* restrict bs_data,\n\
             global const float* restrict wh_data,\n\
             global const float* restrict bh_data,\n\
             global const float* restrict ww_data,\n\
             global const float* restrict bw_data,\n\
             global {s_ty}* restrict out_data,\n\
             uint batch\n\
         ) {{\n\
             const uint C = {ch}u;\n\
             const uint C16 = {c16}u;\n\
             const uint H = {h}u;\n\
             const uint W = {w}u;\n\
             const uint HW = {hw}u;\n\
             const uint MID = {mid}u;\n\
             const uint WG = {wg}u;\n\
             const float INV_W = {inv_w:.10e}f;\n\
             const float INV_H = {inv_h:.10e}f;\n\
             local float s_xh[{ch_h}];\n\
             local float s_xw[{ch_w}];\n\
             local float s_yh[{mid_h}];\n\
             local float s_yw[{mid_w}];\n\
             \n\
             uint b = get_group_id(0);\n\
             if (b >= batch) return;\n\
             uint tid = get_local_id(0);\n\
             \n\
             // 1. Directional 1D average pooling along W (s_xh[C, H]) and H (s_xw[C, W]).\n\
             for (uint idx = tid; idx < C * H; idx += WG) {{\n\
                 uint c = idx / H;\n\
                 uint y = idx - c * H;\n\
                 uint c16 = c >> 4u;\n\
                 uint lane = c & 15u;\n\
                 uint row_base = ((b * C16 + c16) * HW + y * W) * 16u + lane;\n\
                 float sum = 0.0f;\n\
                 for (uint x = 0u; x < W; ++x) {{\n\
                     sum += (float)in_data[row_base + x * 16u];\n\
                 }}\n\
                 s_xh[idx] = sum * INV_W;\n\
             }}\n\
             for (uint idx = tid; idx < C * W; idx += WG) {{\n\
                 uint c = idx / W;\n\
                 uint x = idx - c * W;\n\
                 uint c16 = c >> 4u;\n\
                 uint lane = c & 15u;\n\
                 uint col_base = ((b * C16 + c16) * HW + x) * 16u + lane;\n\
                 float sum = 0.0f;\n\
                 for (uint y = 0u; y < H; ++y) {{\n\
                     sum += (float)in_data[col_base + y * W * 16u];\n\
                 }}\n\
                 s_xw[idx] = sum * INV_H;\n\
             }}\n\
             barrier(CLK_LOCAL_MEM_FENCE);\n\
             \n\
             // 2. Shared 1x1 bottleneck projection + ReLU.\n\
             for (uint idx = tid; idx < MID * H; idx += WG) {{\n\
                 uint m = idx / H;\n\
                 uint y = idx - m * H;\n\
                 float acc = bs_data[m];\n\
                 uint wrow = m * C;\n\
                 for (uint c = 0u; c < C; ++c) {{\n\
                     acc = fma(ws_data[wrow + c], s_xh[c * H + y], acc);\n\
                 }}\n\
                 s_yh[idx] = fmax(acc, 0.0f);\n\
             }}\n\
             for (uint idx = tid; idx < MID * W; idx += WG) {{\n\
                 uint m = idx / W;\n\
                 uint x = idx - m * W;\n\
                 float acc = bs_data[m];\n\
                 uint wrow = m * C;\n\
                 for (uint c = 0u; c < C; ++c) {{\n\
                     acc = fma(ws_data[wrow + c], s_xw[c * W + x], acc);\n\
                 }}\n\
                 s_yw[idx] = fmax(acc, 0.0f);\n\
             }}\n\
             barrier(CLK_LOCAL_MEM_FENCE);\n\
             \n\
             // 3. Directional 1x1 expansions (reuse s_xh/s_xw SLM for g_h/g_w).\n\
             for (uint idx = tid; idx < C * H; idx += WG) {{\n\
                 uint c = idx / H;\n\
                 uint y = idx - c * H;\n\
                 float acc = bh_data[c];\n\
                 uint wrow = c * MID;\n\
                 for (uint m = 0u; m < MID; ++m) {{\n\
                     acc = fma(wh_data[wrow + m], s_yh[m * H + y], acc);\n\
                 }}\n\
                 s_xh[idx] = acc;\n\
             }}\n\
             for (uint idx = tid; idx < C * W; idx += WG) {{\n\
                 uint c = idx / W;\n\
                 uint x = idx - c * W;\n\
                 float acc = bw_data[c];\n\
                 uint wrow = c * MID;\n\
                 for (uint m = 0u; m < MID; ++m) {{\n\
                     acc = fma(ww_data[wrow + m], s_yw[m * W + x], acc);\n\
                 }}\n\
                 s_xw[idx] = acc;\n\
             }}\n\
             barrier(CLK_LOCAL_MEM_FENCE);\n\
             \n\
             // 4. Apply residual gate x * (1 + 0.5 * tanh(g_h + g_w)) in coalesced fsv16 order.\n\
             const uint total_fsv = C16 * HW * 16u;\n\
             const uint batch_off = b * total_fsv;\n\
             for (uint idx = tid; idx < total_fsv; idx += WG) {{\n\
                 uint lane = idx & 15u;\n\
                 uint tmp = idx >> 4u;\n\
                 uint c16 = tmp / HW;\n\
                 uint hw = tmp - c16 * HW;\n\
                 uint c = (c16 << 4u) + lane;\n\
                 if (c < C) {{\n\
                     uint y = hw / W;\n\
                     uint x = hw - y * W;\n\
                     float v = (float)in_data[batch_off + idx];\n\
                     float gate = fma(0.5f, tanh(s_xh[c * H + y] + s_xw[c * W + x]), 1.0f);\n\
                     out_data[batch_off + idx] = ({s_ty})(v * gate);\n\
                 }} else {{\n\
                     out_data[batch_off + idx] = ({s_ty})(0.0f);\n\
                 }}\n\
             }}\n\
         }}",
        inv_w = 1.0f64 / (w as f64),
        inv_h = 1.0f64 / (h as f64),
        ch_h = ch * h,
        ch_w = ch * w,
        mid_h = mid * h,
        mid_w = mid * w,
    );

    (out, entry, wg)
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::similar_names,
    reason = "emits fused MaskedPool GAP/GMP(s16) + single/multi-scale corner-Gaussian masked pool + 2-layer MLP kernel"
)]
fn emit_l0_masked_pool_corner_pool_mlp(
    target: &TargetSpec,
    s16_ch: usize,
    s16_h: usize,
    s16_w: usize,
    f8_ch: usize,
    f8_h: usize,
    f8_w: usize,
    f4: Option<(usize, usize, usize)>,
    num_keypoints: usize,
    mask_keypoints: usize,
    hidden: usize,
    out_dim: usize,
    dtype: VisionDType,
) -> (String, String, u32) {
    let s16_c16 = s16_ch.div_ceil(16);
    let f8_c16 = f8_ch.div_ceil(16);
    let s16_hw = s16_h * s16_w;
    let f8_hw = f8_h * f8_w;
    let (f4_ch, f4_h, f4_w) = f4.unwrap_or((0, 0, 0));
    let f4_c16 = f4_ch.div_ceil(16);
    let f4_hw = f4_h * f4_w;
    let has_f4 = f4.is_some();
    let kp_stride = num_keypoints * 2;
    let mask_kp = mask_keypoints.clamp(1, num_keypoints);
    let inv_mask_kp = 1.0_f64 / (mask_kp as f64);
    let feat_dim = s16_ch * 2 + f8_ch * 2 + f4_ch * 2;
    let wg = s16_ch
        .max(f8_ch)
        .max(f4_ch)
        .max(f8_hw)
        .max(f4_hw)
        .max(hidden)
        .max(out_dim)
        .next_power_of_two()
        .clamp(64, 256) as u32;
    let need_f16 = dtype == VisionDType::F16;
    let s_ty = if need_f16 { "half" } else { "float" };
    let kp_tag = if num_keypoints == 4 && mask_kp == 4 {
        String::new()
    } else {
        format!("_k{num_keypoints}m{mask_kp}")
    };
    let entry = if has_f4 {
        format!(
            "l0_masked_pool_c{s16_ch}x{s16_h}x{s16_w}_f{f8_ch}x{f8_h}x{f8_w}_m{f4_ch}x{f4_h}x{f4_w}{kp_tag}_h{hidden}_o{out_dim}_{}",
            dtype.label()
        )
    } else {
        format!(
            "l0_masked_pool_c{s16_ch}x{s16_h}x{s16_w}_f{f8_ch}x{f8_h}x{f8_w}{kp_tag}_h{hidden}_o{out_dim}_{}",
            dtype.label()
        )
    };

    let mut out = String::with_capacity(5120);
    let _ = writeln!(
        out,
        "// Auto-generated by Laminar Level Zero MaskedPool Corner-Gaussian Pool + MLP Emitter\n\
         // Target: {}",
        target.id
    );
    if need_f16 {
        let _ = writeln!(out, "#pragma OPENCL EXTENSION cl_khr_fp16 : enable");
    }
    let f4_param = if has_f4 {
        format!("             global const {s_ty}* restrict f4_data,\n")
    } else {
        String::new()
    };
    let f4_decls = if has_f4 {
        format!(
            "             const uint F4_CH = {f4_ch}u;\n\
             const uint F4_C16 = {f4_c16}u;\n\
             const uint F4_H = {f4_h}u;\n\
             const uint F4_W = {f4_w}u;\n\
             const uint F4_HW = {f4_hw}u;\n\
             local float s_mask4[{f4_hw}];\n\
             local float s_mask4_sum;\n"
        )
    } else {
        String::new()
    };
    let f4_mask_fill = if has_f4 {
        format!(
            "             for (uint i = tid; i < F4_HW; i += {wg}u) {{\n\
                 uint gy_i = i / F4_W;\n\
                 uint gx_i = i - gy_i * F4_W;\n\
                 float gx = ((float)gx_i + 0.5f) / (float)F4_W;\n\
                 float gy = ((float)gy_i + 0.5f) / (float)F4_H;\n\
                 float dx = (gx - cx) / sx;\n\
                 float dy = (gy - cy) / sy;\n\
                 s_mask4[i] = exp(-0.5f * (dx * dx + dy * dy));\n\
             }}\n"
        )
    } else {
        String::new()
    };
    let f4_mask_sum = if has_f4 {
        "                 float ms4 = 0.0f;\n\
                 for (uint i = 0u; i < F4_HW; ++i) ms4 += s_mask4[i];\n\
                 s_mask4_sum = fmax(ms4, 1e-4f);\n"
    } else {
        ""
    };
    let f4_pool = if has_f4 {
        "             // 3b. Pool high-res feature map with Gaussian mask into s_feat[2*S16_CH + 2*F8_CH ..].\n\
             if (tid < F4_CH) {\n\
                 uint c16 = tid >> 4u;\n\
                 uint lane = tid & 15u;\n\
                 uint base = (b * F4_C16 + c16) * (F4_HW * 16u) + lane;\n\
                 float sum_v = 0.0f;\n\
                 float max_v = -3.402823466e+38f;\n\
                 for (uint i = 0u; i < F4_HW; ++i) {\n\
                     float v = (float)f4_data[base + i * 16u] * s_mask4[i];\n\
                     sum_v += v;\n\
                     max_v = fmax(max_v, v);\n\
                 }\n\
                 uint f4_off = S16_CH * 2u + F8_CH * 2u;\n\
                 s_feat[f4_off + tid] = sum_v / s_mask4_sum;\n\
                 s_feat[f4_off + F4_CH + tid] = max_v;\n\
             }\n"
    } else {
        ""
    };
    let _ = writeln!(
        out,
        "__attribute__((reqd_work_group_size({wg}, 1, 1)))\n\
         kernel void {entry}(\n\
             global const {s_ty}* restrict s16_data,\n\
             global const {s_ty}* restrict f8_data,\n\
{f4_param}\
             global const float* restrict corners_data,\n\
             global const float* restrict w1_data,\n\
             global const float* restrict b1_data,\n\
             global const float* restrict w2_data,\n\
             global const float* restrict b2_data,\n\
             global float* restrict out_data,\n\
             uint batch\n\
         ) {{\n\
             const uint S16_CH = {s16_ch}u;\n\
             const uint S16_C16 = {s16_c16}u;\n\
             const uint S16_HW = {s16_hw}u;\n\
             const uint F8_CH = {f8_ch}u;\n\
             const uint F8_C16 = {f8_c16}u;\n\
             const uint F8_H = {f8_h}u;\n\
             const uint F8_W = {f8_w}u;\n\
             const uint F8_HW = {f8_hw}u;\n\
             const uint FEAT_DIM = {feat_dim}u;\n\
             const uint HIDDEN = {hidden}u;\n\
             const uint OUT_DIM = {out_dim}u;\n\
             local float s_mask[{f8_hw}];\n\
             local float s_mask_sum;\n\
{f4_decls}\
             local float s_feat[{feat_dim}];\n\
             local float s_hid[{hidden}];\n\
             \n\
             uint b = get_group_id(0);\n\
             if (b >= batch) return;\n\
             uint tid = get_local_id(0);\n\
             \n\
             // 1. Compute keypoint-centered Gaussian spatial mask(s) from DSNT keypoints [b, num_keypoints, 2].\n\
             uint cb = b * {kp_stride}u;\n\
             float sum_x = 0.0f;\n\
             float sum_y = 0.0f;\n\
             float min_x = 3.402823466e+38f;\n\
             float max_x = -3.402823466e+38f;\n\
             float min_y = 3.402823466e+38f;\n\
             float max_y = -3.402823466e+38f;\n\
             for (uint kp = 0u; kp < {mask_kp}u; ++kp) {{\n\
                 float kx = corners_data[cb + kp * 2u];\n\
                 float ky = corners_data[cb + kp * 2u + 1u];\n\
                 sum_x += kx;\n\
                 sum_y += ky;\n\
                 min_x = fmin(min_x, kx);\n\
                 max_x = fmax(max_x, kx);\n\
                 min_y = fmin(min_y, ky);\n\
                 max_y = fmax(max_y, ky);\n\
             }}\n\
             float cx = sum_x * {inv_mask_kp:.10e}f;\n\
             float cy = sum_y * {inv_mask_kp:.10e}f;\n\
             float sx = clamp((max_x - min_x) * 0.5f, 0.14f, 0.5f);\n\
             float sy = clamp((max_y - min_y) * 0.5f, 0.14f, 0.5f);\n\
             for (uint i = tid; i < F8_HW; i += {wg}u) {{\n\
                 uint gy_i = i / F8_W;\n\
                 uint gx_i = i - gy_i * F8_W;\n\
                 float gx = ((float)gx_i + 0.5f) / (float)F8_W;\n\
                 float gy = ((float)gy_i + 0.5f) / (float)F8_H;\n\
                 float dx = (gx - cx) / sx;\n\
                 float dy = (gy - cy) / sy;\n\
                 s_mask[i] = exp(-0.5f * (dx * dx + dy * dy));\n\
             }}\n\
{f4_mask_fill}\
             barrier(CLK_LOCAL_MEM_FENCE);\n\
             if (tid == 0u) {{\n\
                 float ms = 0.0f;\n\
                 for (uint i = 0u; i < F8_HW; ++i) ms += s_mask[i];\n\
                 s_mask_sum = fmax(ms, 1e-4f);\n\
{f4_mask_sum}\
             }}\n\
             barrier(CLK_LOCAL_MEM_FENCE);\n\
             \n\
             // 2. Pool s16 (GAP + GMP) into s_feat[0 .. 2*S16_CH].\n\
             if (tid < S16_CH) {{\n\
                 uint c16 = tid >> 4u;\n\
                 uint lane = tid & 15u;\n\
                 uint base = (b * S16_C16 + c16) * (S16_HW * 16u) + lane;\n\
                 float sum_v = 0.0f;\n\
                 float max_v = -3.402823466e+38f;\n\
                 for (uint i = 0u; i < S16_HW; ++i) {{\n\
                     float v = (float)s16_data[base + i * 16u];\n\
                     sum_v += v;\n\
                     max_v = fmax(max_v, v);\n\
                 }}\n\
                 s_feat[tid] = sum_v / (float)S16_HW;\n\
                 s_feat[S16_CH + tid] = max_v;\n\
             }}\n\
             // 3. Pool fuse8 with Gaussian mask (weighted avg + weighted max) into s_feat[2*S16_CH ..].\n\
             if (tid < F8_CH) {{\n\
                 uint c16 = tid >> 4u;\n\
                 uint lane = tid & 15u;\n\
                 uint base = (b * F8_C16 + c16) * (F8_HW * 16u) + lane;\n\
                 float sum_v = 0.0f;\n\
                 float max_v = -3.402823466e+38f;\n\
                 for (uint i = 0u; i < F8_HW; ++i) {{\n\
                     float v = (float)f8_data[base + i * 16u] * s_mask[i];\n\
                     sum_v += v;\n\
                     max_v = fmax(max_v, v);\n\
                 }}\n\
                 uint f8_off = S16_CH * 2u;\n\
                 s_feat[f8_off + tid] = sum_v / s_mask_sum;\n\
                 s_feat[f8_off + F8_CH + tid] = max_v;\n\
             }}\n\
{f4_pool}\
             barrier(CLK_LOCAL_MEM_FENCE);\n\
             \n\
             // 4. 2-layer semantic MLP (FEAT_DIM -> HIDDEN -> OUT_DIM).\n\
             if (tid < HIDDEN) {{\n\
                 float acc = b1_data[tid];\n\
                 uint row = tid * FEAT_DIM;\n\
                 for (uint i = 0u; i < FEAT_DIM; ++i) {{\n\
                     acc = fma(w1_data[row + i], s_feat[i], acc);\n\
                 }}\n\
                 s_hid[tid] = fmax(acc, 0.0f);\n\
             }}\n\
             barrier(CLK_LOCAL_MEM_FENCE);\n\
             if (tid < OUT_DIM) {{\n\
                 float acc = b2_data[tid];\n\
                 uint row = tid * HIDDEN;\n\
                 for (uint i = 0u; i < HIDDEN; ++i) {{\n\
                     acc = fma(w2_data[row + i], s_hid[i], acc);\n\
                 }}\n\
                 out_data[b * OUT_DIM + tid] = acc;\n\
             }}\n\
         }}"
    );
    (out, entry, wg)
}

// ============================================================================
// Internal Helpers
// ============================================================================

fn nuc_target() -> anyhow::Result<TargetSpec> {
    TargetSpec::from_preset("nuc-iris-xe")
        .ok_or_else(|| anyhow!("missing nuc-iris-xe TargetSpec preset"))
}

fn pad_to_c16(v: &[f32]) -> Vec<f32> {
    let n = v.len().div_ceil(16) * 16;
    let mut out = vec![0.0_f32; n];
    out[..v.len()].copy_from_slice(v);
    out
}

fn to_f16(v: &[f32]) -> Vec<u16> {
    v.iter().map(|&x| f32_to_f16_bits(x)).collect()
}

fn alloc_l0_typed(
    rt: &LevelZeroRuntime,
    data: &[f32],
    dtype: VisionDType,
) -> anyhow::Result<LevelZeroBuffer> {
    match dtype {
        VisionDType::F32 => rt.alloc_host_f32(data),
        VisionDType::F16 => rt.alloc_host_u16(&to_f16(data)),
    }
}

// ============================================================================
// ProposalFpnNet Shared ONNX DAG Parser & Activation Calibration
// ============================================================================

/// Execution precision for [`ProposalFpnL0Session`] and CPU FPN proposal detectors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProposalFpnPrecision {
    /// Native FP16 (`osv16_isv16` + `fsv16`, FP16 inner accumulation, FP32 stem & heads).
    Fp16,
    /// FP16 storage with FP32 accumulation on all Conv2D layers.
    Fp16Acc32,
    /// Full FP32 storage and accumulation.
    Fp32,
    /// Hardware Gen12.2 `dp4a` INT8 (`dot_4x8packed_us_int`: `u8` ReLU activations × `i8`
    /// per-channel symmetric weights, keeping stem and final 5-ch head convs in FP32).
    Int8Dp4a,
}

#[derive(Clone, Debug)]
pub(crate) enum FpnOp {
    StemConv {
        node_name: String,
        out_ch: usize,
        in_h: usize,
        in_w: usize,
        kernel_size: usize,
        stride: usize,
        pad: usize,
        relu: bool,
        output: String,
        weights: Vec<f32>,
        bias: Vec<f32>,
    },
    Conv {
        node_name: String,
        in_ch: usize,
        out_ch: usize,
        in_h: usize,
        in_w: usize,
        kernel_size: usize,
        stride: usize,
        pad: usize,
        relu: bool,
        input: String,
        residual: Option<String>,
        output: String,
        weights: Vec<f32>,
        bias: Vec<f32>,
    },
    UpsampleAdd {
        channels: usize,
        in_h: usize,
        in_w: usize,
        low: String,
        lat: String,
        output: String,
    },
    Head1x1 {
        in_ch: usize,
        out_ch: usize,
        height: usize,
        width: usize,
        input: String,
        weights: Vec<f32>,
        bias: Vec<f32>,
        output_index: usize,
    },
}

#[derive(Clone, Debug)]
pub(crate) struct FpnParsedGraph {
    pub(crate) model_h: usize,
    pub(crate) model_w: usize,
    pub(crate) p3_shape: [usize; 3],
    pub(crate) p4_shape: [usize; 3],
    pub(crate) p5_shape: Option<[usize; 3]>,
    pub(crate) shapes: HashMap<String, TensorShape>,
    pub(crate) ops: Vec<FpnOp>,
}

#[expect(
    clippy::too_many_lines,
    clippy::similar_names,
    reason = "parses multi-scale P3-P4 or P3-P5 FPN ONNX graphs with stem conv3x3/conv6x6, PreAct ResBlocks, Resize+Add, and fused obj+box heads"
)]
pub(crate) fn parse_proposal_fpn_dag(onnx: &OnnxGraph) -> anyhow::Result<FpnParsedGraph> {
    ensure!(
        onnx.input_shape.len() == 4
            && onnx.input_shape[0] == 1
            && onnx.input_shape[1] == 3
            && onnx.input_shape[2] > 0
            && onnx.input_shape[3] > 0,
        "ProposalFpnNet ONNX expects [1, 3, H, W] input, got {:?}",
        onnx.input_shape
    );
    ensure!(
        matches!(onnx.outputs.len(), 2 | 3),
        "ProposalFpnNet ONNX expects 2 or 3 outputs (p3, p4[, p5]), got {}",
        onnx.outputs.len()
    );
    let model_h = onnx.input_shape[2];
    let model_w = onnx.input_shape[3];

    let mut out_name_to_idx: HashMap<String, usize> = HashMap::new();
    for (idx, (name, sh)) in onnx.outputs.iter().enumerate() {
        ensure!(
            sh.len() == 4 && sh[0] == 1 && sh[1] > 0 && sh[2] > 0 && sh[3] > 0,
            "ProposalFpnNet output {name} expects [1, C, H, W], got {sh:?}"
        );
        out_name_to_idx.insert(name.clone(), idx);
    }

    let mut consumers: HashMap<String, Vec<usize>> = HashMap::new();
    let mut producer: HashMap<String, usize> = HashMap::new();
    for (idx, n) in onnx.nodes.iter().enumerate() {
        for inp in &n.inputs {
            if !inp.is_empty() {
                consumers.entry(inp.clone()).or_default().push(idx);
            }
        }
        for out in &n.outputs {
            if !out.is_empty() {
                producer.insert(out.clone(), idx);
            }
        }
    }

    // Detect fused head pattern: Concat(axis=1) of sibling 1x1 Convs feeding a graph output.
    let mut head_concat_members: HashMap<usize, usize> = HashMap::new(); // conv_idx -> concat_idx
    for (c_idx, n) in onnx.nodes.iter().enumerate() {
        if n.op_type == "Concat"
            && n.outputs.len() == 1
            && out_name_to_idx.contains_key(&n.outputs[0])
        {
            for inp in &n.inputs {
                if let Some(&p_idx) = producer.get(inp)
                    && onnx.nodes[p_idx].op_type == "Conv"
                {
                    head_concat_members.insert(p_idx, c_idx);
                }
            }
        }
    }

    let mut shapes: HashMap<String, TensorShape> = HashMap::new();
    shapes.insert(
        onnx.input_name.clone(),
        TensorShape {
            ch: 3,
            h: model_h,
            w: model_w,
        },
    );

    let mut consumed: HashSet<usize> = HashSet::new();
    let mut ops: Vec<FpnOp> = Vec::new();
    let mut head_shapes: [Option<[usize; 3]>; 3] = [None, None, None];

    for idx in 0..onnx.nodes.len() {
        if consumed.contains(&idx) {
            continue;
        }
        let n = &onnx.nodes[idx];
        match n.op_type.as_str() {
            "Conv" => {
                if let Some(&concat_idx) = head_concat_members.get(&idx) {
                    // Fuse all sibling 1x1 head Convs feeding this Concat into one Head1x1 op.
                    let concat_n = &onnx.nodes[concat_idx];
                    consumed.insert(concat_idx);
                    let out_idx = out_name_to_idx[&concat_n.outputs[0]];
                    let mut shared_in: Option<String> = None;
                    let mut in_ch = 0usize;
                    let mut total_oc = 0usize;
                    let mut fused_w: Vec<f32> = Vec::new();
                    let mut fused_b: Vec<f32> = Vec::new();
                    for c_inp in &concat_n.inputs {
                        let p_idx = *producer
                            .get(c_inp)
                            .ok_or_else(|| anyhow!("missing head conv producer for {c_inp}"))?;
                        consumed.insert(p_idx);
                        let cn = &onnx.nodes[p_idx];
                        let x_name = &cn.inputs[0];
                        if let Some(ref prev) = shared_in {
                            ensure!(
                                prev == x_name,
                                "head Concat sibling convs have mismatched inputs: {prev} vs {x_name}"
                            );
                        } else {
                            shared_in = Some(x_name.clone());
                        }
                        let w_t = onnx
                            .initializers
                            .get(&cn.inputs[1])
                            .ok_or_else(|| anyhow!("missing head weight {}", cn.inputs[1]))?;
                        let b_t = onnx
                            .initializers
                            .get(&cn.inputs[2])
                            .ok_or_else(|| anyhow!("missing head bias {}", cn.inputs[2]))?;
                        ensure!(
                            w_t.dims.len() == 4 && w_t.dims[2] == 1 && w_t.dims[3] == 1,
                            "expected 1x1 head conv weight, got {:?}",
                            w_t.dims
                        );
                        if in_ch == 0 {
                            in_ch = w_t.dims[1];
                        } else {
                            ensure!(in_ch == w_t.dims[1], "head conv in_ch mismatch");
                        }
                        total_oc += w_t.dims[0];
                        fused_w.extend_from_slice(&w_t.floats);
                        fused_b.extend_from_slice(&b_t.floats);
                    }
                    let in_name = shared_in.ok_or_else(|| anyhow!("empty head Concat"))?;
                    let in_sh = shapes
                        .get(&in_name)
                        .ok_or_else(|| anyhow!("missing shape for head input {in_name}"))?
                        .clone();
                    ensure!(in_sh.ch == in_ch, "head input channels mismatch");
                    head_shapes[out_idx] = Some([total_oc, in_sh.h, in_sh.w]);
                    ops.push(FpnOp::Head1x1 {
                        in_ch,
                        out_ch: total_oc,
                        height: in_sh.h,
                        width: in_sh.w,
                        input: in_name,
                        weights: fused_w,
                        bias: fused_b,
                        output_index: out_idx,
                    });
                    continue;
                }

                let x_name = &n.inputs[0];
                let w_name = &n.inputs[1];
                let b_name = n
                    .inputs
                    .get(2)
                    .ok_or_else(|| anyhow!("Conv {} missing bias", n.name))?;
                let x_sh = shapes
                    .get(x_name)
                    .ok_or_else(|| anyhow!("missing shape for conv input {x_name}"))?
                    .clone();
                let w_t = onnx
                    .initializers
                    .get(w_name)
                    .ok_or_else(|| anyhow!("missing weight initializer {w_name}"))?;
                let b_t = onnx
                    .initializers
                    .get(b_name)
                    .ok_or_else(|| anyhow!("missing bias initializer {b_name}"))?;
                ensure!(
                    w_t.dims.len() == 4,
                    "expected 4D conv weight for {}",
                    n.name
                );
                let out_ch = w_t.dims[0];
                let in_ch = w_t.dims[1];
                let kh = w_t.dims[2];
                let kw = w_t.dims[3];
                ensure!(in_ch == x_sh.ch && kh == kw, "conv {} dim mismatch", n.name);
                let group = usize::try_from(n.attr_ints.get("group").copied().unwrap_or(1))?;
                ensure!(group == 1, "grouped conv unsupported in ProposalFpnNet");
                let stride = usize::try_from(
                    n.attr_int_lists
                        .get("strides")
                        .and_then(|v| v.first().copied())
                        .unwrap_or(1),
                )?;
                let pad = usize::try_from(
                    n.attr_int_lists
                        .get("pads")
                        .and_then(|v| v.first().copied())
                        .unwrap_or(0),
                )?;
                let out_h = (x_sh.h + 2 * pad - kh) / stride + 1;
                let out_w = (x_sh.w + 2 * pad - kw) / stride + 1;

                // Direct single-conv head feeding a graph output.
                if let Some(&out_idx) = out_name_to_idx.get(&n.outputs[0]) {
                    ensure!(
                        kh == 1 && stride == 1 && pad == 0,
                        "expected 1x1 head conv at {}",
                        n.name
                    );
                    head_shapes[out_idx] = Some([out_ch, out_h, out_w]);
                    ops.push(FpnOp::Head1x1 {
                        in_ch,
                        out_ch,
                        height: out_h,
                        width: out_w,
                        input: x_name.clone(),
                        weights: w_t.floats.clone(),
                        bias: b_t.floats.clone(),
                        output_index: out_idx,
                    });
                    continue;
                }

                let mut cur_out = n.outputs[0].clone();
                let mut residual_name: Option<String> = None;
                let mut relu = false;

                // Pattern 1: Conv -> Add(residual) -> Relu (PreAct ResBlock)
                if let Some(cons) = consumers.get(&cur_out)
                    && cons.len() == 1
                    && onnx.nodes[cons[0]].op_type == "Add"
                {
                    let add_i = cons[0];
                    let add_n = &onnx.nodes[add_i];
                    let other = if add_n.inputs[0] == cur_out {
                        &add_n.inputs[1]
                    } else {
                        &add_n.inputs[0]
                    };
                    if let Some(osh) = shapes.get(other)
                        && osh.ch == out_ch
                        && osh.h == out_h
                        && osh.w == out_w
                    {
                        consumed.insert(add_i);
                        residual_name = Some(other.clone());
                        cur_out.clone_from(&add_n.outputs[0]);
                    }
                }

                // Pattern 2: (Conv or Conv+Add) -> Relu
                if let Some(cons) = consumers.get(&cur_out)
                    && cons.len() == 1
                    && onnx.nodes[cons[0]].op_type == "Relu"
                {
                    let relu_i = cons[0];
                    consumed.insert(relu_i);
                    relu = true;
                    cur_out.clone_from(&onnx.nodes[relu_i].outputs[0]);
                }

                shapes.insert(
                    cur_out.clone(),
                    TensorShape {
                        ch: out_ch,
                        h: out_h,
                        w: out_w,
                    },
                );

                if x_name == &onnx.input_name {
                    ensure!(
                        (kh == 3 && stride == 2) || (kh == 6 && stride == 4),
                        "ProposalFpnNet stem expects 3x3 s=2 or 6x6 s=4, got {kh}x{kw} s={stride}"
                    );
                    ops.push(FpnOp::StemConv {
                        node_name: n.name.clone(),
                        out_ch,
                        in_h: x_sh.h,
                        in_w: x_sh.w,
                        kernel_size: kh,
                        stride,
                        pad,
                        relu,
                        output: cur_out,
                        weights: w_t.floats.clone(),
                        bias: b_t.floats.clone(),
                    });
                } else {
                    ensure!(
                        (kh == 1 || kh == 3) && (stride == 1 || stride == 2),
                        "unsupported ProposalFpnNet conv {} ({kh}x{kw} s={stride})",
                        n.name
                    );
                    ops.push(FpnOp::Conv {
                        node_name: n.name.clone(),
                        in_ch,
                        out_ch,
                        in_h: x_sh.h,
                        in_w: x_sh.w,
                        kernel_size: kh,
                        stride,
                        pad,
                        relu,
                        input: x_name.clone(),
                        residual: residual_name,
                        output: cur_out,
                        weights: w_t.floats.clone(),
                        bias: b_t.floats.clone(),
                    });
                }
            }
            "Resize" => {
                let low_name = &n.inputs[0];
                let low_sh = shapes
                    .get(low_name)
                    .ok_or_else(|| anyhow!("missing shape for Resize input {low_name}"))?
                    .clone();
                let res_out = &n.outputs[0];
                let cons = consumers
                    .get(res_out)
                    .ok_or_else(|| anyhow!("Resize {} has no consumer", n.name))?;
                ensure!(
                    cons.len() == 1 && onnx.nodes[cons[0]].op_type == "Add",
                    "expected Resize -> Add lateral fusion at {}",
                    n.name
                );
                let add_i = cons[0];
                consumed.insert(add_i);
                let add_n = &onnx.nodes[add_i];
                let lat_name = if add_n.inputs[0] == *res_out {
                    &add_n.inputs[1]
                } else {
                    &add_n.inputs[0]
                };
                let lat_sh = shapes
                    .get(lat_name)
                    .ok_or_else(|| anyhow!("missing shape for lateral skip {lat_name}"))?
                    .clone();
                ensure!(
                    lat_sh.ch == low_sh.ch && lat_sh.h == low_sh.h * 2 && lat_sh.w == low_sh.w * 2,
                    "Resize+Add shape mismatch: low={low_sh:?} vs lat={lat_sh:?}"
                );
                let out_name = add_n.outputs[0].clone();
                shapes.insert(out_name.clone(), lat_sh);
                ops.push(FpnOp::UpsampleAdd {
                    channels: low_sh.ch,
                    in_h: low_sh.h,
                    in_w: low_sh.w,
                    low: low_name.clone(),
                    lat: lat_name.clone(),
                    output: out_name,
                });
            }
            _ => {}
        }
    }

    let p3_shape = head_shapes[0].ok_or_else(|| anyhow!("ProposalFpnNet missing p3 head"))?;
    let p4_shape = head_shapes[1].ok_or_else(|| anyhow!("ProposalFpnNet missing p4 head"))?;
    let p5_shape = if onnx.outputs.len() == 3 {
        Some(head_shapes[2].ok_or_else(|| anyhow!("ProposalFpnNet missing p5 head"))?)
    } else {
        None
    };

    Ok(FpnParsedGraph {
        model_h,
        model_w,
        p3_shape,
        p4_shape,
        p5_shape,
        shapes,
        ops,
    })
}

/// Computes per-channel symmetric `i8` weights (`[-127, 127]`) and per-channel scales.
pub(crate) fn quantize_weights_per_channel_i8(
    weights: &[f32],
    out_ch: usize,
) -> (Vec<i8>, Vec<f32>) {
    let per_oc = weights.len() / out_ch;
    let mut w_i8 = vec![0i8; weights.len()];
    let mut w_scale = vec![0.0_f32; out_ch];
    for oc in 0..out_ch {
        let row = &weights[oc * per_oc..(oc + 1) * per_oc];
        let max_abs = row.iter().fold(0.0_f32, |m, &v| m.max(v.abs()));
        let sc = (max_abs / 127.0_f32).max(1e-8_f32);
        w_scale[oc] = sc;
        let inv = 1.0_f32 / sc;
        let dst = &mut w_i8[oc * per_oc..(oc + 1) * per_oc];
        for (d, &v) in dst.iter_mut().zip(row) {
            *d = (v * inv).round().clamp(-127.0, 127.0) as i8;
        }
    }
    (w_i8, w_scale)
}

fn tensor_calibration_max_abs(vals: &[f32]) -> f32 {
    vals.iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(1e-3_f32, |m, v| m.max(v.abs()))
}

/// Normalizes a PyTorch ONNX Conv node path (e.g. `"/stem/stem.4/body/body.0/body.0.0/Conv"`
/// or `"/stem/stem.2/fused/Conv"`) to its dotted module key (`"stem.4.body.0.0"`, `"stem.2.fused"`).
pub(crate) fn normalize_onnx_conv_module_name(node_name: &str) -> String {
    let mut parts: Vec<&str> = node_name.split('/').filter(|s| !s.is_empty()).collect();
    if parts
        .last()
        .is_some_and(|s| *s == "Conv" || s.starts_with("Conv_"))
    {
        parts.pop();
    }
    let mut out: Vec<String> = Vec::with_capacity(parts.len());
    for seg in parts {
        if let Some(last) = out.last_mut()
            && seg.starts_with(last.as_str())
            && seg.as_bytes().get(last.len()) == Some(&b'.')
        {
            *last = seg.to_string();
        } else {
            out.push(seg.to_string());
        }
    }
    out.join(".")
}

/// Loads exported QAT per-layer activation ranges (`quant_scales.json`) into a tensor-name
/// activation maximum map for [`ProposalFpnCpuSession`], [`ProposalFpnL0Session`], and
/// [`UnifiedVisionL0Session`].
///
/// Each JSON entry maps a module name (e.g. `"stem.1.0"`, `"p3_fuse.fused"`) to an object
/// containing `"act_max"` (input activation max observed during QAT) and optional `"out_act_max"`.
/// Any graph tensor not directly observed by a QAT conv (such as final head inputs) falls back to
/// fast `144×192` synthetic calibration with `1.05×` safety headroom, while all QAT-matched
/// tensors receive their exact `1.0×` trained `act_max`.
pub(crate) fn load_fpn_quant_scales_json(
    parsed: &FpnParsedGraph,
    path: &Path,
) -> anyhow::Result<(HashMap<String, f32>, usize)> {
    let text = std::fs::read_to_string(path)
        .with_context(|| format!("read QAT quant_scales JSON {}", path.display()))?;
    let root: serde_json::Value = serde_json::from_str(&text)
        .with_context(|| format!("parse QAT quant_scales JSON {}", path.display()))?;
    let obj = root
        .as_object()
        .ok_or_else(|| anyhow!("expected top-level JSON object in {}", path.display()))?;

    // Initialize fallback maxima for any tensors not directly consumed by a QAT Conv
    // (e.g. lateral upsample inputs and final 1x1 head inputs) using fast 144x192 calibration.
    let syn = synthetic_calibration_nchw_144x192();
    let mut max_map = calibrate_fpn_tensor_max_nchw(parsed, &syn, 144, 192);
    for v in max_map.values_mut() {
        *v = (*v * 1.05).max(1e-3);
    }

    let mut qat_tensors: HashMap<String, f32> = HashMap::new();
    let mut matched = 0usize;
    for op in &parsed.ops {
        let (node_name, in_name, out_name) = match op {
            FpnOp::StemConv {
                node_name, output, ..
            } => (node_name.as_str(), None, output.as_str()),
            FpnOp::Conv {
                node_name,
                input,
                output,
                ..
            } => (node_name.as_str(), Some(input.as_str()), output.as_str()),
            FpnOp::UpsampleAdd { .. } | FpnOp::Head1x1 { .. } => continue,
        };
        let norm = normalize_onnx_conv_module_name(node_name);
        let entry = obj.get(&norm).or_else(|| obj.get(node_name));
        let Some(val) = entry.and_then(serde_json::Value::as_object) else {
            continue;
        };
        let mut hit = false;
        if let (Some(inp), Some(act_max)) = (
            in_name,
            val.get("act_max").and_then(serde_json::Value::as_f64),
        ) && act_max.is_finite()
            && act_max > 0.0
        {
            let m = (act_max as f32).max(1e-3);
            qat_tensors
                .entry(inp.to_string())
                .and_modify(|prev| *prev = prev.max(m))
                .or_insert(m);
            hit = true;
        }
        if let Some(out_max) = val.get("out_act_max").and_then(serde_json::Value::as_f64)
            && out_max.is_finite()
            && out_max > 0.0
        {
            let m = (out_max as f32).max(1e-3);
            qat_tensors
                .entry(out_name.to_string())
                .and_modify(|prev| *prev = prev.max(m))
                .or_insert(m);
            hit = true;
        }
        if hit {
            matched += 1;
        }
    }
    ensure!(
        matched > 0,
        "no layers in {} matched any FPN conv node in ONNX graph",
        path.display()
    );
    for (k, v) in qat_tensors {
        max_map.insert(k, v);
    }
    Ok((max_map, matched))
}

/// Evaluates an [`FpnParsedGraph`] in FP32 on a compact NCHW `[3, eval_h, eval_w]` image (with
/// `eval_h` & `eval_w` multiples of 16) to measure exact per-tensor activation maxima for
/// INT8 quantization calibration (preserving sparse high-peak object features without clipping).
#[expect(
    clippy::too_many_lines,
    clippy::cast_sign_loss,
    reason = "compact FP32 calibration pass across all FPN ops with clamped non-negative coordinates"
)]
pub(crate) fn calibrate_fpn_tensor_max_nchw(
    graph: &FpnParsedGraph,
    rgb_nchw: &[f32],
    eval_h: usize,
    eval_w: usize,
) -> HashMap<String, f32> {
    let mut tensors: HashMap<String, (Vec<f32>, usize, usize, usize)> = HashMap::new();
    let mut max_map: HashMap<String, f32> = HashMap::new();

    for op in &graph.ops {
        match op {
            FpnOp::StemConv {
                out_ch,
                kernel_size,
                stride,
                pad,
                relu,
                output,
                weights,
                bias,
                ..
            } => {
                let oh = (eval_h + 2 * pad - kernel_size) / stride + 1;
                let ow = (eval_w + 2 * pad - kernel_size) / stride + 1;
                let mut out = vec![0.0_f32; out_ch * oh * ow];
                for oc in 0..*out_ch {
                    let b = bias[oc];
                    for oy in 0..oh {
                        for ox in 0..ow {
                            let mut acc = b;
                            for ic in 0..3 {
                                let w_base = (oc * 3 + ic) * kernel_size * kernel_size;
                                let in_base = ic * eval_h * eval_w;
                                for ky in 0..*kernel_size {
                                    let iy = (oy * stride + ky).cast_signed() - pad.cast_signed();
                                    if iy < 0 || iy >= eval_h.cast_signed() {
                                        continue;
                                    }
                                    let iy_u = iy.cast_unsigned();
                                    for kx in 0..*kernel_size {
                                        let ix =
                                            (ox * stride + kx).cast_signed() - pad.cast_signed();
                                        if ix < 0 || ix >= eval_w.cast_signed() {
                                            continue;
                                        }
                                        acc += rgb_nchw
                                            [in_base + iy_u * eval_w + ix.cast_unsigned()]
                                            * weights[w_base + ky * kernel_size + kx];
                                    }
                                }
                            }
                            if *relu && acc < 0.0 {
                                acc = 0.0;
                            }
                            out[(oc * oh + oy) * ow + ox] = acc;
                        }
                    }
                }
                let mx = tensor_calibration_max_abs(&out);
                max_map.insert(output.clone(), mx);
                tensors.insert(output.clone(), (out, *out_ch, oh, ow));
            }
            FpnOp::Conv {
                in_ch,
                out_ch,
                kernel_size,
                stride,
                pad,
                relu,
                input,
                residual,
                output,
                weights,
                bias,
                ..
            } => {
                let (ref inp, _, ih, iw) = tensors[input];
                let oh = (ih + 2 * pad - kernel_size) / stride + 1;
                let ow = (iw + 2 * pad - kernel_size) / stride + 1;
                let res_buf = residual.as_ref().map(|r| &tensors[r].0);
                let mut out = vec![0.0_f32; out_ch * oh * ow];
                let kk = kernel_size * kernel_size;
                for oc in 0..*out_ch {
                    let b = bias[oc];
                    for oy in 0..oh {
                        for ox in 0..ow {
                            let mut acc = b;
                            if *kernel_size == 1 {
                                let pix = (oy * stride) * iw + (ox * stride);
                                for ic in 0..*in_ch {
                                    acc += inp[ic * ih * iw + pix] * weights[oc * in_ch + ic];
                                }
                            } else {
                                for ic in 0..*in_ch {
                                    let w_base = (oc * in_ch + ic) * kk;
                                    let in_base = ic * ih * iw;
                                    for ky in 0..*kernel_size {
                                        let iy =
                                            (oy * stride + ky).cast_signed() - pad.cast_signed();
                                        if iy < 0 || iy >= ih.cast_signed() {
                                            continue;
                                        }
                                        let iy_u = iy.cast_unsigned();
                                        for kx in 0..*kernel_size {
                                            let ix = (ox * stride + kx).cast_signed()
                                                - pad.cast_signed();
                                            if ix < 0 || ix >= iw.cast_signed() {
                                                continue;
                                            }
                                            acc += inp[in_base + iy_u * iw + ix.cast_unsigned()]
                                                * weights[w_base + ky * kernel_size + kx];
                                        }
                                    }
                                }
                            }
                            let oidx = (oc * oh + oy) * ow + ox;
                            if let Some(rb) = res_buf {
                                acc += rb[oidx];
                            }
                            if *relu && acc < 0.0 {
                                acc = 0.0;
                            }
                            out[oidx] = acc;
                        }
                    }
                }
                let mx = tensor_calibration_max_abs(&out);
                max_map.insert(output.clone(), mx);
                tensors.insert(output.clone(), (out, *out_ch, oh, ow));
            }
            FpnOp::UpsampleAdd {
                channels,
                low,
                lat,
                output,
                ..
            } => {
                let (ref low_d, _, lh, lw) = tensors[low];
                let (ref lat_d, _, oh, ow) = tensors[lat];
                let mut out = vec![0.0_f32; channels * oh * ow];
                for c in 0..*channels {
                    let lb = c * lh * lw;
                    let ob = c * oh * ow;
                    for oy in 0..oh {
                        let sy = (f32::midpoint(oy as f32, 0.5) - 0.5).clamp(0.0, (lh - 1) as f32);
                        let y0 = sy.floor() as usize;
                        let y1 = (y0 + 1).min(lh - 1);
                        let wy = sy - y0 as f32;
                        for ox in 0..ow {
                            let sx =
                                (f32::midpoint(ox as f32, 0.5) - 0.5).clamp(0.0, (lw - 1) as f32);
                            let x0 = sx.floor() as usize;
                            let x1 = (x0 + 1).min(lw - 1);
                            let wx = sx - x0 as f32;
                            let v00 = low_d[lb + y0 * lw + x0];
                            let v01 = low_d[lb + y0 * lw + x1];
                            let v10 = low_d[lb + y1 * lw + x0];
                            let v11 = low_d[lb + y1 * lw + x1];
                            let up = (v00 * (1.0 - wx) + v01 * wx) * (1.0 - wy)
                                + (v10 * (1.0 - wx) + v11 * wx) * wy;
                            let v = up + lat_d[ob + oy * ow + ox];
                            out[ob + oy * ow + ox] = v;
                        }
                    }
                }
                let mx = tensor_calibration_max_abs(&out);
                max_map.insert(output.clone(), mx);
                tensors.insert(output.clone(), (out, *channels, oh, ow));
            }
            FpnOp::Head1x1 { .. } => {}
        }
    }

    max_map
}

/// Generates a rich multi-contrast synthetic `[3, 144, 192]` NCHW calibration pattern spanning
/// full `[0, 1]` intensity range, saturated primaries, sharp edges, and dark regions for fast
/// zero-frame startup calibration.
#[expect(
    clippy::many_single_char_names,
    reason = "2D RGB image coordinates (x, y, r, g, b)"
)]
pub(crate) fn synthetic_calibration_nchw_144x192() -> Vec<f32> {
    let (h, w) = (144usize, 192usize);
    let plane = h * w;
    let mut rgb = vec![0.0_f32; 3 * plane];
    for y in 0..h {
        for x in 0..w {
            let fx = x as f32 / w as f32;
            let fy = y as f32 / h as f32;
            let checker = if ((x / 8) ^ (y / 8)) & 1 == 0 {
                0.95_f32
            } else {
                0.05_f32
            };
            let (r, g, b) = if y < 36 {
                (fx, fy * 4.0, 1.0 - fx)
            } else if y < 72 {
                // Bright saturated red/blue/white bars on dark background
                if (x % 32) < 6 {
                    (1.0, 0.15, 0.15)
                } else if (x % 32) >= 16 && (x % 32) < 22 {
                    (0.15, 0.35, 1.0)
                } else if (x % 32) >= 8 && (x % 32) < 12 {
                    (1.0, 1.0, 1.0)
                } else {
                    (0.08, 0.08, 0.10)
                }
            } else if y < 108 {
                (checker, checker * 0.85, 1.0 - checker)
            } else {
                // Fine 2px high-frequency edges + mid-gray letterbox region
                let hi = if ((x / 2) + (y / 2)) & 1 == 0 {
                    0.9
                } else {
                    0.1
                };
                if x >= 160 {
                    (114.0 / 255.0, 114.0 / 255.0, 114.0 / 255.0)
                } else {
                    (hi, fx, fy)
                }
            };
            let p = y * w + x;
            rgb[p] = r.clamp(0.0, 1.0);
            rgb[plane + p] = g.clamp(0.0, 1.0);
            rgb[2 * plane + p] = b.clamp(0.0, 1.0);
        }
    }
    rgb
}

/// Bilinearly letterboxes a real `u8` BGR frame into an exact `(model_h, model_w)` NCHW RGB
/// `[0, 1]` tensor (matching [`BgrLetterboxStem`] 1:1 in spatial scale and letterbox padding) for
/// accurate per-tensor INT8 activation calibration.
#[expect(
    clippy::similar_names,
    clippy::cast_sign_loss,
    reason = "bilinear letterbox interpolation with strictly non-negative clamped pixel coordinates"
)]
pub(crate) fn extract_calibration_nchw_from_bgr(
    bgr: &[u8],
    src_h: usize,
    src_w: usize,
    model_h: usize,
    model_w: usize,
    pad_value: u8,
) -> (Vec<f32>, usize, usize) {
    let ch = model_h;
    let cw = model_w;
    let scale = (cw as f64 / src_w as f64).min(ch as f64 / src_h as f64);
    let lb_w = ((src_w as f64 * scale).round() as usize).clamp(1, cw);
    let lb_h = ((src_h as f64 * scale).round() as usize).clamp(1, ch);
    let inv_sx = src_w as f64 / lb_w as f64;
    let inv_sy = src_h as f64 / lb_h as f64;
    let pad_f = f32::from(pad_value) / 255.0_f32;
    let plane = ch * cw;
    let mut rgb = vec![pad_f; 3 * plane];

    for iy in 0..lb_h {
        let fy = ((iy as f64 + 0.5) * inv_sy - 0.5).clamp(0.0, (src_h - 1) as f64);
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(src_h - 1);
        let wy = fy - y0 as f64;
        let iwy = 1.0 - wy;
        for ix in 0..lb_w {
            let fx = ((ix as f64 + 0.5) * inv_sx - 0.5).clamp(0.0, (src_w - 1) as f64);
            let x0 = fx.floor() as usize;
            let x1 = (x0 + 1).min(src_w - 1);
            let wx = fx - x0 as f64;
            let iwx = 1.0 - wx;
            let w00 = iwy * iwx;
            let w01 = iwy * wx;
            let w10 = wy * iwx;
            let w11 = wy * wx;
            let o00 = (y0 * src_w + x0) * 3;
            let o01 = (y0 * src_w + x1) * 3;
            let o10 = (y1 * src_w + x0) * 3;
            let o11 = (y1 * src_w + x1) * 3;
            let b = (w00 * f64::from(bgr[o00])
                + w01 * f64::from(bgr[o01])
                + w10 * f64::from(bgr[o10])
                + w11 * f64::from(bgr[o11]))
                / 255.0;
            let g = (w00 * f64::from(bgr[o00 + 1])
                + w01 * f64::from(bgr[o01 + 1])
                + w10 * f64::from(bgr[o10 + 1])
                + w11 * f64::from(bgr[o11 + 1]))
                / 255.0;
            let r = (w00 * f64::from(bgr[o00 + 2])
                + w01 * f64::from(bgr[o01 + 2])
                + w10 * f64::from(bgr[o10 + 2])
                + w11 * f64::from(bgr[o11 + 2]))
                / 255.0;
            let p = iy * cw + ix;
            rgb[p] = r as f32;
            rgb[plane + p] = g as f32;
            rgb[2 * plane + p] = b as f32;
        }
    }
    (rgb, ch, cw)
}

// ============================================================================
// ProposalFpnL0Session
// ============================================================================

/// Configuration for compiling a [`ProposalFpnL0Session`].
#[derive(Clone, Copy, Debug)]
pub struct ProposalFpnL0Config {
    /// Source camera frame width (e.g. `1440`).
    pub frame_width: usize,
    /// Source camera frame height (e.g. `1080`).
    pub frame_height: usize,
    /// Constant letterbox pad value in `[0, 255]` (default `114`).
    pub pad_value: u8,
    /// Compute precision (`Fp16`, `Fp16Acc32`, `Fp32`, or hardware Gen12.2 `Int8Dp4a`).
    pub precision: ProposalFpnPrecision,
    /// Pre-record an optional fused `BgrToNv12` dispatch inside the same GPU graph.
    pub enable_nv12: bool,
    /// Enable Level Zero GPU global timestamps for latency profiling.
    pub enable_timestamps: bool,
}

impl ProposalFpnL0Config {
    /// Production default for a given camera frame size: `Fp16`, pad `114`, NV12 off, timestamps off.
    #[must_use]
    pub const fn for_frame(frame_width: usize, frame_height: usize) -> Self {
        Self {
            frame_width,
            frame_height,
            pad_value: 114,
            precision: ProposalFpnPrecision::Fp16,
            enable_nv12: false,
            enable_timestamps: false,
        }
    }
}

/// Summary metadata for a compiled [`ProposalFpnL0Session`].
#[derive(Clone, Debug)]
pub struct ProposalFpnL0Stats {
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
    pub total_dispatches: usize,
    pub total_dispatches_with_nv12: usize,
    pub arena_bytes: usize,
    pub weight_bytes: usize,
}

/// Zero-copy output of a single [`ProposalFpnL0Session`] or CPU FPN inference call.
#[derive(Debug)]
pub struct ProposalFpnOutput<'a> {
    /// Contiguous NCHW FP32 `[C, p3_h, p3_w]` slice (zero-copy from USM host memory on L0).
    pub p3: &'a [f32],
    pub p3_shape: [usize; 3],
    /// Contiguous NCHW FP32 `[C, p4_h, p4_w]` slice.
    pub p4: &'a [f32],
    pub p4_shape: [usize; 3],
    /// Optional contiguous NCHW FP32 `[C, p5_h, p5_w]` slice (present for 3-output P3-P5 models).
    pub p5: Option<&'a [f32]>,
    pub p5_shape: Option<[usize; 3]>,
    /// Letterbox scale mapping source `(frame_width, frame_height)` into `(model_width, model_height)`.
    pub letterbox_scale: f32,
    /// Zero-copy `(y_plane, uv_plane)` slices when `run_nv12 == true`.
    pub nv12: Option<(&'a [u8], &'a [u8])>,
    /// Elapsed GPU hardware timestamp nanoseconds (when `enable_timestamps == true`).
    pub gpu_ns: Option<u64>,
}

struct Dp4aScaleBinding {
    stem_out_name: String,
    stem_inv_buf_idx: usize,
    conv_bindings: Vec<Dp4aConvScaleBinding>,
    upsample_bindings: Vec<Dp4aUpsampleScaleBinding>,
    head_bindings: Vec<(String, usize)>, // (input_tensor_name, scale_buf_idx)
}

struct Dp4aConvScaleBinding {
    in_name: String,
    out_name: String,
    res_name: Option<String>,
    w_scale: Vec<f32>,
    scale_out_buf_idx: usize,
    inv_out_buf_idx: usize,
    res_scale_buf_idx: Option<usize>,
}

struct Dp4aUpsampleScaleBinding {
    low_name: String,
    lat_name: String,
    out_name: String,
    scales_buf_idx: usize,
}

/// High-level Intel Level Zero GPU session for multi-scale P3/P4 FPN proposal detection fusing
/// `u8` BGR bilinear letterbox resize + stem Conv (`3×3 s=2` or `6×6 s=4`) + FPN backbone
/// (`FP16`/`FP32` or hardware Gen12.2 `dp4a` INT8) + FP32 5-channel heads (+ optional `BgrToNv12`)
/// inside a single pre-recorded [`LevelZeroGraph`] backed by a static USM activation arena.
pub struct ProposalFpnL0Session {
    _rt: LevelZeroRuntime,
    stats: ProposalFpnL0Stats,
    parsed: FpnParsedGraph,

    bgr_buf: LevelZeroBuffer,
    nchw_buf: LevelZeroBuffer,
    _nchw_stem_tmp: Option<LevelZeroBuffer>,
    _arena_buf: LevelZeroBuffer,
    _weight_bufs: Vec<LevelZeroBuffer>,
    scale_bufs: Vec<LevelZeroBuffer>,
    dp4a_scales: Option<Dp4aScaleBinding>,

    p3_buf: LevelZeroBuffer,
    p4_buf: LevelZeroBuffer,
    p5_buf: Option<LevelZeroBuffer>,
    nv12_y_buf: Option<LevelZeroBuffer>,
    nv12_uv_buf: Option<LevelZeroBuffer>,

    graph_bgr: LevelZeroGraph,
    graph_bgr_nv12: Option<LevelZeroGraph>,
    graph_nchw: LevelZeroGraph,
}

impl fmt::Debug for ProposalFpnL0Session {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ProposalFpnL0Session")
            .field("stats", &self.stats)
            .finish_non_exhaustive()
    }
}

impl ProposalFpnL0Session {
    /// Loads a real trained P3/P4 FPN `.onnx` model, compiles all Level Zero SPIR-V kernels,
    /// allocates a static liveness-reused USM arena, and pre-records reusable GPU command lists.
    pub fn from_onnx_file(
        onnx_path: impl AsRef<Path>,
        config: ProposalFpnL0Config,
    ) -> anyhow::Result<Self> {
        let rt = LevelZeroRuntime::new()
            .context("initialize Level Zero runtime for ProposalFpnL0Session")?;
        Self::from_onnx_file_with_runtime(rt, onnx_path, config)
    }

    /// Loads a real trained P3/P4 FPN `.onnx` model sharing an existing [`LevelZeroRuntime`].
    #[expect(
        clippy::too_many_lines,
        clippy::items_after_statements,
        reason = "compiles FP16/FP32 or dp4a INT8 FPN DAG, packs static USM arena, and pre-records BGR/NCHW Level Zero graphs"
    )]
    pub fn from_onnx_file_with_runtime(
        rt: LevelZeroRuntime,
        onnx_path: impl AsRef<Path>,
        config: ProposalFpnL0Config,
    ) -> anyhow::Result<Self> {
        ensure!(
            config.frame_width > 0 && config.frame_height > 0,
            "frame dimensions must be non-zero"
        );
        let onnx = parse_onnx_file(onnx_path.as_ref())?;
        let parsed = parse_proposal_fpn_dag(&onnx)?;
        let target = nuc_target()?;

        let is_dp4a = config.precision == ProposalFpnPrecision::Int8Dp4a;
        let fsv_dtype = match config.precision {
            ProposalFpnPrecision::Fp32 => VisionDType::F32,
            ProposalFpnPrecision::Fp16
            | ProposalFpnPrecision::Fp16Acc32
            | ProposalFpnPrecision::Int8Dp4a => VisionDType::F16,
        };
        let acc32 = matches!(
            config.precision,
            ProposalFpnPrecision::Fp16Acc32 | ProposalFpnPrecision::Fp32
        );

        let scale_f64 = (parsed.model_w as f64 / config.frame_width as f64)
            .min(parsed.model_h as f64 / config.frame_height as f64);
        let letterbox_scale = scale_f64 as f32;

        // Compile unique OpenCL-C kernels with source-level deduplication.
        let mut kernel_cache: HashMap<String, Arc<LevelZeroKernel>> = HashMap::new();
        let compile_or_get = |cache: &mut HashMap<String, Arc<LevelZeroKernel>>,
                              source: String,
                              entry_symbol: &str|
         -> anyhow::Result<Arc<LevelZeroKernel>> {
            if let Some(k) = cache.get(&source) {
                return Ok(Arc::clone(k));
            }
            let module = rt.compile_opencl_module(&source)?;
            let kern = module.create_kernel(entry_symbol)?;
            cache.insert(source, Arc::clone(&kern));
            Ok(kern)
        };

        let nv12_spec = if config.enable_nv12 {
            let s = VisionKernelSpec::BgrToNv12 {
                width: config.frame_width,
                height: config.frame_height,
            };
            s.validate()?;
            let em = emit_level_zero_vision(&s, &target)?;
            let k = compile_or_get(&mut kernel_cache, em.source, &em.entry_symbol)?;
            Some((s, k))
        } else {
            None
        };

        // Liveness-based static USM activation arena allocation.
        let tensor_bytes = |sh: &TensorShape| -> usize {
            if is_dp4a {
                sh.ch.div_ceil(64) * sh.h * sh.w * 16 * 4
            } else {
                sh.ch.div_ceil(16) * sh.h * sh.w * 16 * fsv_dtype.elem_bytes()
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

        let bgr_buf = rt.alloc_host(config.frame_width * config.frame_height * 3)?;
        let nchw_buf = rt.alloc_host(3 * parsed.model_h * parsed.model_w * 4)?;
        let mut arena_buf = rt.alloc_host(arena_bytes)?;
        // Zero-initialize USM arena once so unused padded lanes in dp4a_isv64 are always 0.
        arena_buf.as_mut_slice().fill(0);

        let p3_len = parsed.p3_shape[0] * parsed.p3_shape[1] * parsed.p3_shape[2];
        let p4_len = parsed.p4_shape[0] * parsed.p4_shape[1] * parsed.p4_shape[2];
        let p3_buf = rt.alloc_host(p3_len * 4)?;
        let p4_buf = rt.alloc_host(p4_len * 4)?;
        let p5_buf = if let Some(p5_sh) = parsed.p5_shape {
            let p5_len = p5_sh[0] * p5_sh[1] * p5_sh[2];
            Some(rt.alloc_host(p5_len * 4)?)
        } else {
            None
        };

        let (nv12_y_buf, nv12_uv_buf) = if config.enable_nv12 {
            (
                Some(rt.alloc_host(config.frame_width * config.frame_height)?),
                Some(rt.alloc_host(config.frame_width * (config.frame_height / 2))?),
            )
        } else {
            (None, None)
        };

        let mut weight_bufs: Vec<LevelZeroBuffer> = Vec::new();
        let mut scale_bufs: Vec<LevelZeroBuffer> = Vec::new();
        let mut weight_bytes = 0usize;
        let mut conv_layers = 0usize;
        let mut nchw_stem_tmp: Option<LevelZeroBuffer> = None;

        // Default synthetic calibration for dp4a INT8 (runs in ~5 ms at load time).
        let init_max = if is_dp4a {
            let synth = synthetic_calibration_nchw_144x192();
            calibrate_fpn_tensor_max_nchw(&parsed, &synth, 144, 192)
        } else {
            HashMap::new()
        };
        let get_act_max =
            |name: &str| -> f32 { (init_max.get(name).copied().unwrap_or(8.0) * 1.10).max(1e-3) };

        let mut dp4a_stem_out_name = String::new();
        let mut dp4a_stem_inv_idx = 0usize;
        let mut dp4a_conv_bindings: Vec<Dp4aConvScaleBinding> = Vec::new();
        let mut dp4a_upsample_bindings: Vec<Dp4aUpsampleScaleBinding> = Vec::new();
        let mut dp4a_head_bindings: Vec<(String, usize)> = Vec::new();

        enum CompiledFpnOp {
            Stem {
                bgr_spec: L0VisionSpec,
                bgr_kern: Arc<LevelZeroKernel>,
                nchw_spec: L0VisionSpec,
                nchw_kern: Arc<LevelZeroKernel>,
                quant_spec: Option<L0VisionSpec>,
                quant_kern: Option<Arc<LevelZeroKernel>>,
                output: String,
                w_idx: usize,
                b_idx: usize,
                inv_scale_idx: Option<usize>,
            },
            ConvFsv {
                spec: L0VisionSpec,
                kern: Arc<LevelZeroKernel>,
                input: String,
                residual: Option<String>,
                output: String,
                w_idx: usize,
                b_idx: usize,
            },
            ConvDp4a {
                spec: L0VisionSpec,
                kern: Arc<LevelZeroKernel>,
                input: String,
                residual: Option<String>,
                output: String,
                w_idx: usize,
                b_idx: usize,
                scale_out_idx: usize,
                inv_out_idx: usize,
                res_scale_idx: Option<usize>,
            },
            UpsampleFsv {
                spec: VisionKernelSpec,
                kern: Arc<LevelZeroKernel>,
                low: String,
                lat: String,
                output: String,
            },
            UpsampleDp4a {
                spec: L0VisionSpec,
                kern: Arc<LevelZeroKernel>,
                low: String,
                lat: String,
                output: String,
                scales_idx: usize,
            },
            Head {
                spec: L0VisionSpec,
                kern: Arc<LevelZeroKernel>,
                input: String,
                w_idx: usize,
                b_idx: usize,
                act_scale_idx: Option<usize>,
                output_index: usize,
            },
        }

        let mut compiled_ops: Vec<CompiledFpnOp> = Vec::with_capacity(parsed.ops.len());

        for op in &parsed.ops {
            match op {
                FpnOp::StemConv {
                    out_ch,
                    in_h,
                    in_w,
                    kernel_size,
                    stride,
                    pad,
                    relu,
                    output,
                    weights,
                    bias,
                    ..
                } => {
                    let act = if *relu {
                        L0Activation::ReLU
                    } else {
                        L0Activation::Identity
                    };
                    let stem_dtype = if is_dp4a { VisionDType::F32 } else { fsv_dtype };
                    let bgr_spec = L0VisionSpec::BgrLetterboxStem {
                        src_h: config.frame_height,
                        src_w: config.frame_width,
                        dst_h: *in_h,
                        dst_w: *in_w,
                        out_ch: *out_ch,
                        kernel_size: *kernel_size,
                        stride: *stride,
                        pad: *pad,
                        pad_value: config.pad_value,
                        activation: act,
                        dtype: stem_dtype,
                        out_dp4a_u8: is_dp4a,
                    };
                    let nchw_spec = L0VisionSpec::Conv2dFused {
                        in_ch: 3,
                        out_ch: *out_ch,
                        in_h: *in_h,
                        in_w: *in_w,
                        kernel_size: *kernel_size,
                        stride: *stride,
                        pad: *pad,
                        activation: act,
                        residual: L0ResidualMode::None,
                        in_nchw_f32: true,
                        dtype: stem_dtype,
                        accumulate_f32: true,
                    };
                    let bgr_em = emit_level_zero_cnn(&bgr_spec, &target)?;
                    let bgr_kern =
                        compile_or_get(&mut kernel_cache, bgr_em.source, &bgr_em.entry_symbol)?;
                    let nchw_em = emit_level_zero_cnn(&nchw_spec, &target)?;
                    let nchw_kern =
                        compile_or_get(&mut kernel_cache, nchw_em.source, &nchw_em.entry_symbol)?;

                    let w_packed =
                        pack_weights_oihw_to_osv16_isv16(weights, *out_ch, 3, *kernel_size)?;
                    let b_padded = pad_to_c16(bias);
                    let w_buf = alloc_l0_typed(&rt, &w_packed, stem_dtype)?;
                    let b_buf = alloc_l0_typed(&rt, &b_padded, stem_dtype)?;
                    weight_bytes += w_buf.byte_len() + b_buf.byte_len();
                    let w_idx = weight_bufs.len();
                    weight_bufs.push(w_buf);
                    let b_idx = weight_bufs.len();
                    weight_bufs.push(b_buf);

                    let (quant_spec, quant_kern, inv_scale_idx) = if is_dp4a {
                        let out_sh = &parsed.shapes[output];
                        let q_spec = L0VisionSpec::Fsv16ToDp4aU8 {
                            channels: out_sh.ch,
                            height: out_sh.h,
                            width: out_sh.w,
                            dtype: VisionDType::F32,
                        };
                        let q_em = emit_level_zero_cnn(&q_spec, &target)?;
                        let q_kern =
                            compile_or_get(&mut kernel_cache, q_em.source, &q_em.entry_symbol)?;
                        nchw_stem_tmp = Some(
                            rt.alloc_host(out_sh.ch.div_ceil(16) * out_sh.h * out_sh.w * 16 * 4)?,
                        );
                        let inv_s = 255.0_f32 / get_act_max(output);
                        let inv_buf = rt.alloc_host_f32(&[inv_s])?;
                        let idx = scale_bufs.len();
                        scale_bufs.push(inv_buf);
                        dp4a_stem_out_name.clone_from(output);
                        dp4a_stem_inv_idx = idx;
                        (Some(q_spec), Some(q_kern), Some(idx))
                    } else {
                        (None, None, None)
                    };

                    conv_layers += 1;
                    compiled_ops.push(CompiledFpnOp::Stem {
                        bgr_spec,
                        bgr_kern,
                        nchw_spec,
                        nchw_kern,
                        quant_spec,
                        quant_kern,
                        output: output.clone(),
                        w_idx,
                        b_idx,
                        inv_scale_idx,
                    });
                }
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
                    weights,
                    bias,
                    ..
                } => {
                    let act = if *relu {
                        L0Activation::ReLU
                    } else {
                        L0Activation::Identity
                    };
                    conv_layers += 1;
                    if is_dp4a {
                        let spec = L0VisionSpec::Conv2dDp4aU8 {
                            in_ch: *in_ch,
                            out_ch: *out_ch,
                            in_h: *in_h,
                            in_w: *in_w,
                            kernel_size: *kernel_size,
                            stride: *stride,
                            pad: *pad,
                            activation: act,
                            has_residual: residual.is_some(),
                        };
                        let em = emit_level_zero_cnn(&spec, &target)?;
                        let kern = compile_or_get(&mut kernel_cache, em.source, &em.entry_symbol)?;
                        let (w_i8, w_scale) = quantize_weights_per_channel_i8(weights, *out_ch);
                        let w_packed = pack_weights_oihw_to_dp4a_osv16_isv64(
                            &w_i8,
                            *out_ch,
                            *in_ch,
                            *kernel_size,
                        )?;
                        let w_buf = rt.alloc_host_u32(&w_packed)?;
                        let b_buf = rt.alloc_host_f32(&pad_to_c16(bias))?;
                        weight_bytes += w_buf.byte_len() + b_buf.byte_len();
                        let w_idx = weight_bufs.len();
                        weight_bufs.push(w_buf);
                        let b_idx = weight_bufs.len();
                        weight_bufs.push(b_buf);

                        let in_scale = get_act_max(input) / 255.0_f32;
                        let mut sc_out = vec![0.0_f32; out_ch.div_ceil(16) * 16];
                        for (c, &ws) in w_scale.iter().enumerate() {
                            sc_out[c] = in_scale * ws;
                        }
                        let scale_out_idx = scale_bufs.len();
                        scale_bufs.push(rt.alloc_host_f32(&sc_out)?);

                        let inv_out = 255.0_f32 / get_act_max(output);
                        let inv_out_idx = scale_bufs.len();
                        scale_bufs.push(rt.alloc_host_f32(&[inv_out])?);

                        let res_scale_idx = if let Some(r_name) = residual {
                            let r_sc = get_act_max(r_name) / 255.0_f32;
                            let idx = scale_bufs.len();
                            scale_bufs.push(rt.alloc_host_f32(&[r_sc])?);
                            Some(idx)
                        } else {
                            None
                        };

                        dp4a_conv_bindings.push(Dp4aConvScaleBinding {
                            in_name: input.clone(),
                            out_name: output.clone(),
                            res_name: residual.clone(),
                            w_scale,
                            scale_out_buf_idx: scale_out_idx,
                            inv_out_buf_idx: inv_out_idx,
                            res_scale_buf_idx: res_scale_idx,
                        });

                        compiled_ops.push(CompiledFpnOp::ConvDp4a {
                            spec,
                            kern,
                            input: input.clone(),
                            residual: residual.clone(),
                            output: output.clone(),
                            w_idx,
                            b_idx,
                            scale_out_idx,
                            inv_out_idx,
                            res_scale_idx,
                        });
                    } else {
                        let spec = L0VisionSpec::Conv2dFused {
                            in_ch: *in_ch,
                            out_ch: *out_ch,
                            in_h: *in_h,
                            in_w: *in_w,
                            kernel_size: *kernel_size,
                            stride: *stride,
                            pad: *pad,
                            activation: act,
                            residual: if residual.is_some() {
                                L0ResidualMode::PreAct
                            } else {
                                L0ResidualMode::None
                            },
                            in_nchw_f32: false,
                            dtype: fsv_dtype,
                            accumulate_f32: acc32,
                        };
                        let em = emit_level_zero_cnn(&spec, &target)?;
                        let kern = compile_or_get(&mut kernel_cache, em.source, &em.entry_symbol)?;
                        let w_packed = pack_weights_oihw_to_osv16_isv16(
                            weights,
                            *out_ch,
                            *in_ch,
                            *kernel_size,
                        )?;
                        let b_padded = pad_to_c16(bias);
                        let w_buf = alloc_l0_typed(&rt, &w_packed, fsv_dtype)?;
                        let b_buf = alloc_l0_typed(&rt, &b_padded, fsv_dtype)?;
                        weight_bytes += w_buf.byte_len() + b_buf.byte_len();
                        let w_idx = weight_bufs.len();
                        weight_bufs.push(w_buf);
                        let b_idx = weight_bufs.len();
                        weight_bufs.push(b_buf);
                        compiled_ops.push(CompiledFpnOp::ConvFsv {
                            spec,
                            kern,
                            input: input.clone(),
                            residual: residual.clone(),
                            output: output.clone(),
                            w_idx,
                            b_idx,
                        });
                    }
                }
                FpnOp::UpsampleAdd {
                    channels,
                    in_h,
                    in_w,
                    low,
                    lat,
                    output,
                } => {
                    if is_dp4a {
                        let spec = L0VisionSpec::BilinearUpsampleAddDp4aU8 {
                            channels: *channels,
                            in_h: *in_h,
                            in_w: *in_w,
                        };
                        let em = emit_level_zero_cnn(&spec, &target)?;
                        let kern = compile_or_get(&mut kernel_cache, em.source, &em.entry_symbol)?;
                        let scales = [
                            get_act_max(low) / 255.0_f32,
                            get_act_max(lat) / 255.0_f32,
                            255.0_f32 / get_act_max(output),
                        ];
                        let scales_idx = scale_bufs.len();
                        scale_bufs.push(rt.alloc_host_f32(&scales)?);
                        dp4a_upsample_bindings.push(Dp4aUpsampleScaleBinding {
                            low_name: low.clone(),
                            lat_name: lat.clone(),
                            out_name: output.clone(),
                            scales_buf_idx: scales_idx,
                        });
                        compiled_ops.push(CompiledFpnOp::UpsampleDp4a {
                            spec,
                            kern,
                            low: low.clone(),
                            lat: lat.clone(),
                            output: output.clone(),
                            scales_idx,
                        });
                    } else {
                        let spec = VisionKernelSpec::BilinearUpsampleAdd {
                            channels: *channels,
                            in_h: *in_h,
                            in_w: *in_w,
                            dtype: fsv_dtype,
                        };
                        let em = emit_level_zero_vision(&spec, &target)?;
                        let kern = compile_or_get(&mut kernel_cache, em.source, &em.entry_symbol)?;
                        compiled_ops.push(CompiledFpnOp::UpsampleFsv {
                            spec,
                            kern,
                            low: low.clone(),
                            lat: lat.clone(),
                            output: output.clone(),
                        });
                    }
                }
                FpnOp::Head1x1 {
                    in_ch,
                    out_ch,
                    height,
                    width,
                    input,
                    weights,
                    bias,
                    output_index,
                } => {
                    let spec = L0VisionSpec::HeadConv1x1NchwF32 {
                        in_ch: *in_ch,
                        out_ch: *out_ch,
                        height: *height,
                        width: *width,
                        in_dp4a_u8: is_dp4a,
                        in_dtype: fsv_dtype,
                    };
                    let em = emit_level_zero_cnn(&spec, &target)?;
                    let kern = compile_or_get(&mut kernel_cache, em.source, &em.entry_symbol)?;
                    let w_buf = rt.alloc_host_f32(weights)?;
                    let b_buf = rt.alloc_host_f32(bias)?;
                    weight_bytes += w_buf.byte_len() + b_buf.byte_len();
                    let w_idx = weight_bufs.len();
                    weight_bufs.push(w_buf);
                    let b_idx = weight_bufs.len();
                    weight_bufs.push(b_buf);

                    let act_scale_idx = if is_dp4a {
                        let sc = get_act_max(input) / 255.0_f32;
                        let idx = scale_bufs.len();
                        scale_bufs.push(rt.alloc_host_f32(&[sc])?);
                        dp4a_head_bindings.push((input.clone(), idx));
                        Some(idx)
                    } else {
                        None
                    };
                    conv_layers += 1;
                    compiled_ops.push(CompiledFpnOp::Head {
                        spec,
                        kern,
                        input: input.clone(),
                        w_idx,
                        b_idx,
                        act_scale_idx,
                        output_index: *output_index,
                    });
                }
            }
        }

        let record_fpn =
            |gb: &mut crate::LevelZeroGraphBuilder, from_bgr: bool| -> anyhow::Result<()> {
                let arg_for = |name: &str| -> anyhow::Result<LevelZeroArg<'_>> {
                    let off = *tensor_offsets
                        .get(name)
                        .ok_or_else(|| anyhow!("missing arena offset for tensor {name}"))?;
                    Ok(LevelZeroArg::BufferOffset(&arena_buf, off))
                };

                for (idx, op) in compiled_ops.iter().enumerate() {
                    if idx > 0 {
                        gb.add_barrier()?;
                    }
                    match op {
                        CompiledFpnOp::Stem {
                            bgr_spec,
                            bgr_kern,
                            nchw_spec,
                            nchw_kern,
                            quant_spec,
                            quant_kern,
                            output,
                            w_idx,
                            b_idx,
                            inv_scale_idx,
                        } => {
                            let out_arg = arg_for(output)?;
                            if from_bgr {
                                let (gc, gs) = level_zero_cnn_dispatch_dims(bgr_spec);
                                if let Some(inv_idx) = inv_scale_idx {
                                    gb.add_dispatch(
                                        bgr_kern,
                                        &[
                                            LevelZeroArg::Buffer(&bgr_buf),
                                            LevelZeroArg::Buffer(&weight_bufs[*w_idx]),
                                            LevelZeroArg::Buffer(&weight_bufs[*b_idx]),
                                            LevelZeroArg::Buffer(&scale_bufs[*inv_idx]),
                                            out_arg,
                                        ],
                                        gc,
                                        gs,
                                    )?;
                                } else {
                                    gb.add_dispatch(
                                        bgr_kern,
                                        &[
                                            LevelZeroArg::Buffer(&bgr_buf),
                                            LevelZeroArg::Buffer(&weight_bufs[*w_idx]),
                                            LevelZeroArg::Buffer(&weight_bufs[*b_idx]),
                                            out_arg,
                                        ],
                                        gc,
                                        gs,
                                    )?;
                                }
                            } else {
                                let (gc, gs) = level_zero_cnn_dispatch_dims(nchw_spec);
                                if let (Some(tmp), Some(q_spec), Some(q_kern), Some(inv_idx)) =
                                    (&nchw_stem_tmp, quant_spec, quant_kern, inv_scale_idx)
                                {
                                    gb.add_dispatch(
                                        nchw_kern,
                                        &[
                                            LevelZeroArg::Buffer(&nchw_buf),
                                            LevelZeroArg::Buffer(&weight_bufs[*w_idx]),
                                            LevelZeroArg::Buffer(&weight_bufs[*b_idx]),
                                            LevelZeroArg::Buffer(tmp),
                                        ],
                                        gc,
                                        gs,
                                    )?;
                                    gb.add_barrier()?;
                                    let (qgc, qgs) = level_zero_cnn_dispatch_dims(q_spec);
                                    gb.add_dispatch(
                                        q_kern,
                                        &[
                                            LevelZeroArg::Buffer(tmp),
                                            LevelZeroArg::Buffer(&scale_bufs[*inv_idx]),
                                            out_arg,
                                        ],
                                        qgc,
                                        qgs,
                                    )?;
                                } else {
                                    gb.add_dispatch(
                                        nchw_kern,
                                        &[
                                            LevelZeroArg::Buffer(&nchw_buf),
                                            LevelZeroArg::Buffer(&weight_bufs[*w_idx]),
                                            LevelZeroArg::Buffer(&weight_bufs[*b_idx]),
                                            out_arg,
                                        ],
                                        gc,
                                        gs,
                                    )?;
                                }
                            }
                        }
                        CompiledFpnOp::ConvFsv {
                            spec,
                            kern,
                            input,
                            residual,
                            output,
                            w_idx,
                            b_idx,
                        } => {
                            let (gc, gs) = level_zero_cnn_dispatch_dims(spec);
                            let in_arg = arg_for(input)?;
                            let out_arg = arg_for(output)?;
                            if let Some(res_name) = residual {
                                gb.add_dispatch(
                                    kern,
                                    &[
                                        in_arg,
                                        LevelZeroArg::Buffer(&weight_bufs[*w_idx]),
                                        LevelZeroArg::Buffer(&weight_bufs[*b_idx]),
                                        arg_for(res_name)?,
                                        out_arg,
                                    ],
                                    gc,
                                    gs,
                                )?;
                            } else {
                                gb.add_dispatch(
                                    kern,
                                    &[
                                        in_arg,
                                        LevelZeroArg::Buffer(&weight_bufs[*w_idx]),
                                        LevelZeroArg::Buffer(&weight_bufs[*b_idx]),
                                        out_arg,
                                    ],
                                    gc,
                                    gs,
                                )?;
                            }
                        }
                        CompiledFpnOp::ConvDp4a {
                            spec,
                            kern,
                            input,
                            residual,
                            output,
                            w_idx,
                            b_idx,
                            scale_out_idx,
                            inv_out_idx,
                            res_scale_idx,
                        } => {
                            let (gc, gs) = level_zero_cnn_dispatch_dims(spec);
                            let in_arg = arg_for(input)?;
                            let out_arg = arg_for(output)?;
                            if let (Some(res_name), Some(rs_idx)) = (residual, res_scale_idx) {
                                gb.add_dispatch(
                                    kern,
                                    &[
                                        in_arg,
                                        LevelZeroArg::Buffer(&weight_bufs[*w_idx]),
                                        LevelZeroArg::Buffer(&scale_bufs[*scale_out_idx]),
                                        LevelZeroArg::Buffer(&weight_bufs[*b_idx]),
                                        arg_for(res_name)?,
                                        LevelZeroArg::Buffer(&scale_bufs[*rs_idx]),
                                        LevelZeroArg::Buffer(&scale_bufs[*inv_out_idx]),
                                        out_arg,
                                    ],
                                    gc,
                                    gs,
                                )?;
                            } else {
                                gb.add_dispatch(
                                    kern,
                                    &[
                                        in_arg,
                                        LevelZeroArg::Buffer(&weight_bufs[*w_idx]),
                                        LevelZeroArg::Buffer(&scale_bufs[*scale_out_idx]),
                                        LevelZeroArg::Buffer(&weight_bufs[*b_idx]),
                                        LevelZeroArg::Buffer(&scale_bufs[*inv_out_idx]),
                                        out_arg,
                                    ],
                                    gc,
                                    gs,
                                )?;
                            }
                        }
                        CompiledFpnOp::UpsampleFsv {
                            spec,
                            kern,
                            low,
                            lat,
                            output,
                        } => {
                            let (gc, gs) = level_zero_dispatch_dims(spec, 1);
                            gb.add_dispatch(
                                kern,
                                &[
                                    arg_for(low)?,
                                    arg_for(lat)?,
                                    arg_for(output)?,
                                    LevelZeroArg::U32(1),
                                ],
                                gc,
                                gs,
                            )?;
                        }
                        CompiledFpnOp::UpsampleDp4a {
                            spec,
                            kern,
                            low,
                            lat,
                            output,
                            scales_idx,
                        } => {
                            let (gc, gs) = level_zero_cnn_dispatch_dims(spec);
                            gb.add_dispatch(
                                kern,
                                &[
                                    arg_for(low)?,
                                    arg_for(lat)?,
                                    LevelZeroArg::Buffer(&scale_bufs[*scales_idx]),
                                    arg_for(output)?,
                                ],
                                gc,
                                gs,
                            )?;
                        }
                        CompiledFpnOp::Head {
                            spec,
                            kern,
                            input,
                            w_idx,
                            b_idx,
                            act_scale_idx,
                            output_index,
                        } => {
                            let (gc, gs) = level_zero_cnn_dispatch_dims(spec);
                            let dst_buf = match *output_index {
                                0 => &p3_buf,
                                1 => &p4_buf,
                                2 => p5_buf
                                    .as_ref()
                                    .ok_or_else(|| anyhow!("missing p5 output buffer"))?,
                                other => bail!("unexpected FPN output_index {other}"),
                            };
                            if let Some(as_idx) = act_scale_idx {
                                gb.add_dispatch(
                                    kern,
                                    &[
                                        arg_for(input)?,
                                        LevelZeroArg::Buffer(&scale_bufs[*as_idx]),
                                        LevelZeroArg::Buffer(&weight_bufs[*w_idx]),
                                        LevelZeroArg::Buffer(&weight_bufs[*b_idx]),
                                        LevelZeroArg::Buffer(dst_buf),
                                    ],
                                    gc,
                                    gs,
                                )?;
                            } else {
                                gb.add_dispatch(
                                    kern,
                                    &[
                                        arg_for(input)?,
                                        LevelZeroArg::Buffer(&weight_bufs[*w_idx]),
                                        LevelZeroArg::Buffer(&weight_bufs[*b_idx]),
                                        LevelZeroArg::Buffer(dst_buf),
                                    ],
                                    gc,
                                    gs,
                                )?;
                            }
                        }
                    }
                }
                Ok(())
            };

        let mut gb_bgr = rt.begin_graph(config.enable_timestamps)?;
        record_fpn(&mut gb_bgr, true)?;
        let graph_bgr = gb_bgr.finish()?;
        let total_dispatches = graph_bgr.dispatch_count();

        let (graph_bgr_nv12, total_dispatches_with_nv12) =
            if let (Some((n_spec, n_kern)), Some(y_b), Some(uv_b)) =
                (&nv12_spec, &nv12_y_buf, &nv12_uv_buf)
            {
                let mut gb = rt.begin_graph(config.enable_timestamps)?;
                record_fpn(&mut gb, true)?;
                let (ngc, ngs) = level_zero_dispatch_dims(n_spec, 1);
                gb.add_dispatch(
                    n_kern,
                    &[
                        LevelZeroArg::Buffer(&bgr_buf),
                        LevelZeroArg::Buffer(y_b),
                        LevelZeroArg::Buffer(uv_b),
                        LevelZeroArg::U32(u32::try_from(config.frame_width)?),
                        LevelZeroArg::U32(u32::try_from(config.frame_height)?),
                        LevelZeroArg::U32(u32::try_from(config.frame_width * 3)?),
                        LevelZeroArg::U32(u32::try_from(config.frame_width)?),
                    ],
                    ngc,
                    ngs,
                )?;
                let g = gb.finish()?;
                let d = g.dispatch_count();
                (Some(g), d)
            } else {
                (None, total_dispatches)
            };

        let mut gb_nchw = rt.begin_graph(config.enable_timestamps)?;
        record_fpn(&mut gb_nchw, false)?;
        let graph_nchw = gb_nchw.finish()?;

        let dp4a_scales = if is_dp4a {
            Some(Dp4aScaleBinding {
                stem_out_name: dp4a_stem_out_name,
                stem_inv_buf_idx: dp4a_stem_inv_idx,
                conv_bindings: dp4a_conv_bindings,
                upsample_bindings: dp4a_upsample_bindings,
                head_bindings: dp4a_head_bindings,
            })
        } else {
            None
        };

        let stats = ProposalFpnL0Stats {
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
            total_dispatches,
            total_dispatches_with_nv12,
            arena_bytes,
            weight_bytes,
        };

        Ok(Self {
            _rt: rt,
            stats,
            parsed,
            bgr_buf,
            nchw_buf,
            _nchw_stem_tmp: nchw_stem_tmp,
            _arena_buf: arena_buf,
            _weight_bufs: weight_bufs,
            scale_bufs,
            dp4a_scales,
            p3_buf,
            p4_buf,
            p5_buf,
            nv12_y_buf,
            nv12_uv_buf,
            graph_bgr,
            graph_bgr_nv12,
            graph_nchw,
        })
    }

    /// Returns static compilation & arena metadata for this session.
    #[must_use]
    pub const fn stats(&self) -> &ProposalFpnL0Stats {
        &self.stats
    }

    /// Calibrates per-tensor INT8 `dp4a` activation scales in-place on a real `u8` BGR camera
    /// frame (no kernel recompilation or graph re-recording). No-op for FP16/FP32 sessions.
    pub fn calibrate_bgr(&mut self, bgr: &[u8]) -> anyhow::Result<()> {
        let expected = self.stats.frame_width * self.stats.frame_height * 3;
        ensure!(
            bgr.len() == expected,
            "calibrate_bgr byte len {} != {}x{}x3 ({expected})",
            bgr.len(),
            self.stats.frame_width,
            self.stats.frame_height
        );
        if self.dp4a_scales.is_none() {
            return Ok(());
        }
        let (cal_rgb, ch, cw) = extract_calibration_nchw_from_bgr(
            bgr,
            self.stats.frame_height,
            self.stats.frame_width,
            self.stats.model_height,
            self.stats.model_width,
            114,
        );
        let max_map = calibrate_fpn_tensor_max_nchw(&self.parsed, &cal_rgb, ch, cw);
        self.apply_dp4a_scales(&max_map, 1.05)
    }

    /// Loads exported QAT activation scales (`quant_scales.json`) into the `dp4a` INT8 scale
    /// buffers in-place (instant startup, zero single-frame calibration stall, exact QAT scales).
    /// Returns the number of matched conv layers. No-op (`Ok(0)`) for FP16/FP32 sessions.
    pub fn load_quant_scales_json(&mut self, path: impl AsRef<Path>) -> anyhow::Result<usize> {
        if self.dp4a_scales.is_none() {
            return Ok(0);
        }
        let (max_map, matched) = load_fpn_quant_scales_json(&self.parsed, path.as_ref())?;
        self.apply_dp4a_scales(&max_map, 1.0)?;
        Ok(matched)
    }

    /// Calibrates per-tensor INT8 `dp4a` activation scales in-place on an NCHW FP32 input tensor.
    pub fn calibrate_nchw_f32(&mut self, nchw: &[f32]) -> anyhow::Result<()> {
        let expected = 3 * self.stats.model_height * self.stats.model_width;
        ensure!(
            nchw.len() == expected,
            "calibrate_nchw_f32 len {} != {expected}",
            nchw.len()
        );
        if self.dp4a_scales.is_none() {
            return Ok(());
        }
        let max_map = calibrate_fpn_tensor_max_nchw(
            &self.parsed,
            nchw,
            self.stats.model_height,
            self.stats.model_width,
        );
        self.apply_dp4a_scales(&max_map, 1.05)
    }

    fn apply_dp4a_scales(
        &mut self,
        max_map: &HashMap<String, f32>,
        headroom: f32,
    ) -> anyhow::Result<()> {
        let Some(ref binding) = self.dp4a_scales else {
            return Ok(());
        };
        let get_max = |name: &str| -> f32 {
            (max_map.get(name).copied().unwrap_or(8.0) * headroom).max(1e-3)
        };

        let stem_inv = 255.0_f32 / get_max(&binding.stem_out_name);
        self.scale_bufs[binding.stem_inv_buf_idx].write_f32(&[stem_inv])?;

        for cb in &binding.conv_bindings {
            let in_sc = get_max(&cb.in_name) / 255.0_f32;
            let mut sc_out = vec![0.0_f32; cb.w_scale.len().div_ceil(16) * 16];
            for (c, &ws) in cb.w_scale.iter().enumerate() {
                sc_out[c] = in_sc * ws;
            }
            self.scale_bufs[cb.scale_out_buf_idx].write_f32(&sc_out)?;
            let inv_out = 255.0_f32 / get_max(&cb.out_name);
            self.scale_bufs[cb.inv_out_buf_idx].write_f32(&[inv_out])?;
            if let (Some(r_name), Some(rs_idx)) = (&cb.res_name, cb.res_scale_buf_idx) {
                self.scale_bufs[rs_idx].write_f32(&[get_max(r_name) / 255.0_f32])?;
            }
        }

        for ub in &binding.upsample_bindings {
            let scales = [
                get_max(&ub.low_name) / 255.0_f32,
                get_max(&ub.lat_name) / 255.0_f32,
                255.0_f32 / get_max(&ub.out_name),
            ];
            self.scale_bufs[ub.scales_buf_idx].write_f32(&scales)?;
        }

        for (in_name, idx) in &binding.head_bindings {
            self.scale_bufs[*idx].write_f32(&[get_max(in_name) / 255.0_f32])?;
        }

        Ok(())
    }

    /// Runs fused `u8` BGR letterbox resize + stem + FPN + P3/P4 heads (+ optional `BgrToNv12`) in
    /// one pre-recorded Level Zero GPU submission, returning zero-copy NCHW FP32 output slices.
    pub fn infer_bgr(
        &mut self,
        bgr: &[u8],
        run_nv12: bool,
    ) -> anyhow::Result<ProposalFpnOutput<'_>> {
        let expected = self.stats.frame_width * self.stats.frame_height * 3;
        ensure!(
            bgr.len() == expected,
            "BGR frame byte len {} != {}x{}x3 ({expected})",
            bgr.len(),
            self.stats.frame_width,
            self.stats.frame_height
        );
        if run_nv12 {
            ensure!(
                self.graph_bgr_nv12.is_some(),
                "run_nv12=true requested, but session was created with enable_nv12=false"
            );
        }
        self.bgr_buf.write_bytes(bgr)?;
        let gpu_ns = if run_nv12 {
            self.graph_bgr_nv12
                .as_mut()
                .ok_or_else(|| anyhow!("NV12 graph unavailable"))?
                .replay_timed_gpu_ns()?
        } else {
            self.graph_bgr.replay_timed_gpu_ns()?
        };
        Ok(self.view_outputs(run_nv12, gpu_ns))
    }

    /// Runs the FPN directly on a pre-formatted NCHW FP32 `[1, 3, model_h, model_w]` tensor
    /// (for exact tensor-to-tensor numerical parity verification against external references).
    pub fn infer_nchw_f32(&mut self, nchw: &[f32]) -> anyhow::Result<ProposalFpnOutput<'_>> {
        let expected = 3 * self.stats.model_height * self.stats.model_width;
        ensure!(
            nchw.len() == expected,
            "NCHW input len {} != {expected}",
            nchw.len()
        );
        self.nchw_buf.write_f32(nchw)?;
        let gpu_ns = self.graph_nchw.replay_timed_gpu_ns()?;
        Ok(self.view_outputs(false, gpu_ns))
    }

    fn view_outputs(&self, run_nv12: bool, gpu_ns: Option<u64>) -> ProposalFpnOutput<'_> {
        let p3_len = self.stats.p3_shape[0] * self.stats.p3_shape[1] * self.stats.p3_shape[2];
        let p4_len = self.stats.p4_shape[0] * self.stats.p4_shape[1] * self.stats.p4_shape[2];
        let p5 = match (&self.p5_buf, self.stats.p5_shape) {
            (Some(buf), Some(sh)) => Some(&buf.as_f32_slice()[..sh[0] * sh[1] * sh[2]]),
            _ => None,
        };
        let nv12 = if run_nv12 {
            let y_len = self.stats.frame_width * self.stats.frame_height;
            let uv_len = self.stats.frame_width * (self.stats.frame_height / 2);
            match (&self.nv12_y_buf, &self.nv12_uv_buf) {
                (Some(y), Some(uv)) => Some((&y.as_slice()[..y_len], &uv.as_slice()[..uv_len])),
                _ => None,
            }
        } else {
            None
        };
        ProposalFpnOutput {
            p3: &self.p3_buf.as_f32_slice()[..p3_len],
            p3_shape: self.stats.p3_shape,
            p4: &self.p4_buf.as_f32_slice()[..p4_len],
            p4_shape: self.stats.p4_shape,
            p5,
            p5_shape: self.stats.p5_shape,
            letterbox_scale: self.stats.letterbox_scale,
            nv12,
            gpu_ns,
        }
    }
}

// ============================================================================
// Nv12DmabufTarget & BayerRg8ToNv12L0Session
// ============================================================================

/// External `DMA-BUF` NV12 surface layout for zero-copy GPU color conversion (e.g. VA-API).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Nv12DmabufTarget {
    /// Linux `DMA-BUF` file descriptor exported from the consumer (e.g. VA-API surface).
    pub fd: i32,
    /// Total byte size of the backing `DMA-BUF` allocation.
    pub byte_len: usize,
    /// Byte offset of the `Y` luma plane inside the `DMA-BUF` allocation (typically `0`).
    pub offset_y: usize,
    /// Byte offset of the interleaved `UV` chroma plane inside the `DMA-BUF` allocation.
    pub offset_uv: usize,
    /// Row stride in bytes of the `Y` plane (multiple of 4; multiple of 128 when `tile_y`).
    pub stride_y: usize,
    /// Row stride in bytes of the `UV` plane (multiple of 4; multiple of 128 when `tile_y`).
    pub stride_uv: usize,
    /// `true` for Intel Gen12 legacy `TileY` (`I915_FORMAT_MOD_Y_TILED`), `false` for linear.
    pub tile_y: bool,
}

impl Nv12DmabufTarget {
    fn validate(&self, width: usize, height: usize) -> anyhow::Result<()> {
        ensure!(self.fd >= 0, "invalid DMA-BUF fd {}", self.fd);
        ensure!(
            self.stride_y >= width && self.stride_y.is_multiple_of(4),
            "invalid NV12 DMA-BUF stride_y {} for width {width}",
            self.stride_y
        );
        ensure!(
            self.stride_uv >= width && self.stride_uv.is_multiple_of(4),
            "invalid NV12 DMA-BUF stride_uv {} for width {width}",
            self.stride_uv
        );
        if self.tile_y {
            ensure!(
                self.stride_y.is_multiple_of(128) && self.stride_uv.is_multiple_of(128),
                "TileY NV12 requires 128-byte aligned strides, got y={} uv={}",
                self.stride_y,
                self.stride_uv
            );
            ensure!(
                self.offset_y.is_multiple_of(4096) && self.offset_uv.is_multiple_of(4096),
                "TileY NV12 requires 4096-byte aligned plane offsets, got y={} uv={}",
                self.offset_y,
                self.offset_uv
            );
        }
        let min_y_end = self.offset_y + self.stride_y * height;
        let min_uv_end = self.offset_uv + self.stride_uv * (height / 2);
        ensure!(
            min_y_end <= self.byte_len && min_uv_end <= self.byte_len,
            "DMA-BUF size {} too small for NV12 planes (y_end={min_y_end}, uv_end={min_uv_end})",
            self.byte_len
        );
        Ok(())
    }
}

/// Pre-recorded single-dispatch Intel Level Zero GPU session converting raw `u8` `BayerRG8`
/// (`width × height`) via exact `3×3` bilinear demosaicing directly into limited-range BT.601
/// NV12 — targeting either zero-copy unified host memory (USM) or imported `DMA-BUF` surfaces.
pub struct BayerRg8ToNv12L0Session {
    rt: LevelZeroRuntime,
    width: usize,
    height: usize,
    bayer_buf: LevelZeroBuffer,
    y_buf: Option<LevelZeroBuffer>,
    uv_buf: Option<LevelZeroBuffer>,
    graph_usm: Option<LevelZeroGraph>,
    _dmabuf_mems: Vec<LevelZeroExternalMemory>,
    dmabuf_graphs: Vec<LevelZeroGraph>,
}

impl fmt::Debug for BayerRg8ToNv12L0Session {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BayerRg8ToNv12L0Session")
            .field("width", &self.width)
            .field("height", &self.height)
            .field("dmabuf_slots", &self.dmabuf_graphs.len())
            .finish_non_exhaustive()
    }
}

impl BayerRg8ToNv12L0Session {
    /// Creates a new Level Zero `BayerRG8` → linear USM NV12 session for `width × height` frames.
    pub fn new(width: usize, height: usize) -> anyhow::Result<Self> {
        let rt =
            LevelZeroRuntime::new().context("initialize Level Zero runtime for BayerRg8ToNv12")?;
        Self::with_runtime(rt, width, height)
    }

    /// Creates a new `BayerRG8` → linear USM NV12 session sharing an existing [`LevelZeroRuntime`].
    pub fn with_runtime(rt: LevelZeroRuntime, width: usize, height: usize) -> anyhow::Result<Self> {
        let target = nuc_target()?;
        let emitted = emit_l0_bayer_rg8_to_nv12(width, height, &target)?;
        let module = rt.compile_opencl_module(&emitted.source)?;
        let kernel = module.create_kernel(&emitted.entry_symbol)?;

        let bayer_buf = rt.alloc_host(width * height)?;
        let y_buf = rt.alloc_host(width * height)?;
        let uv_buf = rt.alloc_host(width * (height / 2))?;

        let (gc, gs) = l0_bayer_rg8_to_nv12_dispatch_dims(width, height);
        let mut gb = rt.begin_graph(false)?;
        gb.add_dispatch(
            &kernel,
            &[
                LevelZeroArg::Buffer(&bayer_buf),
                LevelZeroArg::Buffer(&y_buf),
                LevelZeroArg::Buffer(&uv_buf),
                LevelZeroArg::U32(u32::try_from(width)?),
                LevelZeroArg::U32(u32::try_from(height)?),
                LevelZeroArg::U32(u32::try_from(width)?),
                LevelZeroArg::U32(u32::try_from(width)?),
                LevelZeroArg::U32(u32::try_from(width)?),
                LevelZeroArg::U32(0),
            ],
            gc,
            gs,
        )?;
        let graph_usm = gb.finish()?;

        Ok(Self {
            rt,
            width,
            height,
            bayer_buf,
            y_buf: Some(y_buf),
            uv_buf: Some(uv_buf),
            graph_usm: Some(graph_usm),
            _dmabuf_mems: Vec::new(),
            dmabuf_graphs: Vec::new(),
        })
    }

    /// Creates a zero-copy `BayerRG8` → `DMA-BUF` NV12 session importing each target `DMA-BUF`
    /// surface (linear or Intel Gen12 `TileY`) and pre-recording one Level Zero graph per slot.
    pub fn with_dmabuf_targets(
        rt: LevelZeroRuntime,
        width: usize,
        height: usize,
        targets: &[Nv12DmabufTarget],
    ) -> anyhow::Result<Self> {
        ensure!(
            !targets.is_empty(),
            "at least one DMA-BUF target is required"
        );
        let target_spec = nuc_target()?;
        let emitted = emit_l0_bayer_rg8_to_nv12(width, height, &target_spec)?;
        let module = rt.compile_opencl_module(&emitted.source)?;
        let kernel = module.create_kernel(&emitted.entry_symbol)?;

        let bayer_buf = rt.alloc_host(width * height)?;
        let (gc, gs) = l0_bayer_rg8_to_nv12_dispatch_dims(width, height);

        let mut dmabuf_mems = Vec::with_capacity(targets.len());
        let mut dmabuf_graphs = Vec::with_capacity(targets.len());
        for t in targets {
            t.validate(width, height)?;
            let ext = rt.import_dmabuf(t.fd, t.byte_len)?;
            let mut gb = rt.begin_graph(false)?;
            gb.add_dispatch(
                &kernel,
                &[
                    LevelZeroArg::Buffer(&bayer_buf),
                    LevelZeroArg::BufferOffset(ext.buffer(), t.offset_y),
                    LevelZeroArg::BufferOffset(ext.buffer(), t.offset_uv),
                    LevelZeroArg::U32(u32::try_from(width)?),
                    LevelZeroArg::U32(u32::try_from(height)?),
                    LevelZeroArg::U32(u32::try_from(width)?),
                    LevelZeroArg::U32(u32::try_from(t.stride_y)?),
                    LevelZeroArg::U32(u32::try_from(t.stride_uv)?),
                    LevelZeroArg::U32(u32::from(t.tile_y)),
                ],
                gc,
                gs,
            )?;
            dmabuf_graphs.push(gb.finish()?);
            dmabuf_mems.push(ext);
        }

        Ok(Self {
            rt,
            width,
            height,
            bayer_buf,
            y_buf: None,
            uv_buf: None,
            graph_usm: None,
            _dmabuf_mems: dmabuf_mems,
            dmabuf_graphs,
        })
    }

    /// Returns a cloned handle to the underlying [`LevelZeroRuntime`].
    #[must_use]
    pub fn runtime(&self) -> LevelZeroRuntime {
        self.rt.clone()
    }

    /// Returns `(width, height)` configured for this session.
    #[must_use]
    pub const fn dimensions(&self) -> (usize, usize) {
        (self.width, self.height)
    }

    /// Returns the number of imported `DMA-BUF` target slots (`0` for linear USM mode).
    #[must_use]
    pub fn dmabuf_slot_count(&self) -> usize {
        self.dmabuf_graphs.len()
    }

    /// Converts a raw `u8` `BayerRG8` frame (`width × height` bytes) into linear USM NV12.
    pub fn convert(&mut self, bayer: &[u8]) -> anyhow::Result<(&[u8], &[u8])> {
        let expected = self.width * self.height;
        ensure!(
            bayer.len() == expected,
            "BayerRG8 frame byte length {} does not match {}x{} ({expected})",
            bayer.len(),
            self.width,
            self.height
        );
        let graph = self
            .graph_usm
            .as_mut()
            .ok_or_else(|| anyhow!("BayerRg8ToNv12L0Session was created in DMA-BUF-only mode"))?;
        self.bayer_buf.write_bytes(bayer)?;
        graph.replay()?;
        let y_len = self.width * self.height;
        let uv_len = self.width * (self.height / 2);
        let y_buf = self
            .y_buf
            .as_ref()
            .ok_or_else(|| anyhow!("missing USM Y buffer"))?;
        let uv_buf = self
            .uv_buf
            .as_ref()
            .ok_or_else(|| anyhow!("missing USM UV buffer"))?;
        Ok((&y_buf.as_slice()[..y_len], &uv_buf.as_slice()[..uv_len]))
    }

    /// Converts a raw `u8` `BayerRG8` frame (`width × height` bytes) directly into the imported
    /// `DMA-BUF` surface at `slot` with zero CPU debayer and zero CPU NV12 copy.
    pub fn convert_to_dmabuf(&mut self, bayer: &[u8], slot: usize) -> anyhow::Result<()> {
        let expected = self.width * self.height;
        ensure!(
            bayer.len() == expected,
            "BayerRG8 frame byte length {} does not match {}x{} ({expected})",
            bayer.len(),
            self.width,
            self.height
        );
        ensure!(
            slot < self.dmabuf_graphs.len(),
            "DMA-BUF slot {slot} out of range (len={})",
            self.dmabuf_graphs.len()
        );
        self.bayer_buf.write_bytes(bayer)?;
        self.dmabuf_graphs[slot].replay()
    }
}

// ============================================================================
// UnifiedVisionL0Session (Single-Submit BayerRG8 Stage 1 -> PeakExtract -> Stage 2 -> NV12)
// ============================================================================

/// Configuration for compiling a single-submit [`UnifiedVisionL0Session`].
#[expect(
    clippy::struct_excessive_bools,
    reason = "explicit flat configuration struct mirroring runtime feature switches"
)]
#[derive(Clone, Copy, Debug)]
pub struct UnifiedVisionL0Config {
    /// Source raw `BayerRG8` camera frame width (e.g. `1440`).
    pub frame_width: usize,
    /// Source raw `BayerRG8` camera frame height (e.g. `1080`).
    pub frame_height: usize,
    /// Constant letterbox pad value in `[0, 255]` (default `114`).
    pub pad_value: u8,
    /// Stage 1 FPN precision (`Fp16`, `Fp16Acc32`, `Fp32`, or `Int8Dp4a`).
    pub router_precision: ProposalFpnPrecision,
    /// Stage 2 static GPU batch capacity `K` (`None` uses the ONNX model's batch dimension).
    pub roi_max_batch: Option<usize>,
    /// Stage 2 storage precision (`VisionDType::F16` recommended on Intel Iris Xe).
    pub roi_dtype: VisionDType,
    /// Stage 2 FP32 accumulation on all Conv2D layers (`false` = native FP16 inner FMA).
    pub roi_accumulate_f32: bool,
    /// Stage 1 objectness confidence threshold in `(0, 1)`.
    pub router_conf: f32,
    /// Greedy NMS IoU threshold for Stage 1 + prior box merging (e.g. `0.55`).
    pub nms_iou: f32,
    /// Priority score assigned to tracked prior boxes during NMS (`> 1.0`, e.g. `1.05`).
    pub prior_priority: f32,
    /// Stage 2 square crop expansion factor relative to max box side (e.g. `2.05`).
    pub crop_scale: f32,
    /// Minimum Stage 2 square crop side in source pixels (e.g. `20.0`).
    pub min_crop_side: f32,
    /// Maximum Stage 2 square crop side in source pixels (e.g. `640.0`).
    pub max_crop_side: f32,
    /// Enable `3×3` local-maximum filtering in `FpnPeakExtract` before NMS.
    pub local_max_3x3: bool,
    /// Decode `ltrb` box distances with `softplus` (`true`) or `max(v, 0)` (`false`).
    pub use_softplus_ltrb: bool,
    /// Pre-record optional fused linear USM `BayerRg8ToNv12` graphs.
    pub enable_nv12: bool,
    /// Enable Level Zero GPU global timestamps for latency profiling.
    pub enable_timestamps: bool,
}

impl UnifiedVisionL0Config {
    /// Production default for raw `BayerRG8` frames on Intel NUC Iris Xe.
    #[must_use]
    pub const fn for_frame(frame_width: usize, frame_height: usize) -> Self {
        Self {
            frame_width,
            frame_height,
            pad_value: 114,
            router_precision: ProposalFpnPrecision::Fp16,
            roi_max_batch: None,
            roi_dtype: VisionDType::F16,
            roi_accumulate_f32: false,
            router_conf: 0.15,
            nms_iou: 0.55,
            prior_priority: 1.05,
            crop_scale: 2.05,
            min_crop_side: 20.0,
            max_crop_side: 640.0,
            local_max_3x3: true,
            use_softplus_ltrb: false,
            enable_nv12: false,
            enable_timestamps: false,
        }
    }
}

/// Summary metadata for a compiled [`UnifiedVisionL0Session`].
#[derive(Clone, Debug)]
pub struct UnifiedVisionL0Stats {
    pub frame_width: usize,
    pub frame_height: usize,
    pub model_width: usize,
    pub model_height: usize,
    pub letterbox_scale: f32,
    pub p3_shape: [usize; 3],
    pub p4_shape: [usize; 3],
    pub max_batch: usize,
    pub patch_size: usize,
    pub num_keypoints: usize,
    pub sem_dim: usize,
    pub sem_head: KeypointHeadKind,
    pub router_precision: ProposalFpnPrecision,
    pub roi_dtype: VisionDType,
    pub discovery_dispatches: usize,
    pub tracked_dispatches: usize,
    pub arena_bytes: usize,
    pub weight_bytes: usize,
}

/// Zero-round-trip output of a single [`UnifiedVisionL0Session`] submission.
#[derive(Debug)]
pub struct UnifiedVisionOutput<'a> {
    /// Kept proposal bounding boxes `[active_k][4]` (`[x1, y1, x2, y2]` in source pixels).
    pub boxes: Vec<[f32; 4]>,
    /// Proposal scores `[active_k]` (`prior_priority` for kept tracked priors).
    pub scores: Vec<f32>,
    /// Inverse affine crop transforms `([inv_s, 0, inv_tx, 0, inv_s, inv_ty], side)` per slot.
    pub inv_transforms: Vec<([f32; 6], f32)>,
    /// Full row-major 3×3 inverse projective homographies (`patch_px -> src_px`) per slot.
    pub inv_homographies: Vec<[f32; 9]>,
    /// Subpixel normalized corner coordinates `[active_k][4][2]` in `[0, 1]` (first 4 keypoints).
    pub corners: Vec<[[f32; 2]; 4]>,
    /// Subpixel 2D spatial variance `[active_k][4][2]` (first 4 keypoints).
    pub var: Vec<[[f32; 2]; 4]>,
    /// All subpixel normalized keypoint coordinates `[active_k][num_keypoints][2]` in `[0, 1]`.
    pub keypoints: Vec<Vec<[f32; 2]>>,
    /// All subpixel 2D spatial variances `[active_k][num_keypoints][2]`.
    pub keypoint_var: Vec<Vec<[f32; 2]>>,
    /// Semantic head logits `[active_k][sem_dim]`.
    pub sem: Vec<Vec<f32>>,
    /// Zero-copy `(y_plane, uv_plane)` USM slices when `run_nv12 == true`.
    pub nv12: Option<(&'a [u8], &'a [u8])>,
    /// Elapsed GPU hardware timestamp nanoseconds (when `enable_timestamps == true`).
    pub gpu_ns: Option<u64>,
}

enum UnifiedFpnOp {
    Stem {
        bayer_spec: L0VisionSpec,
        bayer_kern: Arc<LevelZeroKernel>,
        output: String,
        w_idx: usize,
        b_idx: usize,
        inv_scale_idx: Option<usize>,
    },
    ConvFsv {
        spec: L0VisionSpec,
        kern: Arc<LevelZeroKernel>,
        input: String,
        residual: Option<String>,
        output: String,
        w_idx: usize,
        b_idx: usize,
    },
    ConvDp4a {
        spec: L0VisionSpec,
        kern: Arc<LevelZeroKernel>,
        input: String,
        residual: Option<String>,
        output: String,
        w_idx: usize,
        b_idx: usize,
        scale_out_idx: usize,
        inv_out_idx: usize,
        res_scale_idx: Option<usize>,
    },
    UpsampleFsv {
        spec: VisionKernelSpec,
        kern: Arc<LevelZeroKernel>,
        low: String,
        lat: String,
        output: String,
    },
    UpsampleDp4a {
        spec: L0VisionSpec,
        kern: Arc<LevelZeroKernel>,
        low: String,
        lat: String,
        output: String,
        scales_idx: usize,
    },
    Head {
        spec: L0VisionSpec,
        kern: Arc<LevelZeroKernel>,
        input: String,
        w_idx: usize,
        b_idx: usize,
        act_scale_idx: Option<usize>,
        output_index: usize,
    },
}

/// Single-submit unified Intel Level Zero GPU vision session fusing:
/// - Shared raw `BayerRG8` (`W×H`, 3× smaller than BGR8) ping-pong USM frame pair `(bayer_a, bayer_b)`
/// - **Full Discovery Graph (1 submit, ~640 B readback)**: `BayerRg8LetterboxStem → ProposalFpnNet
///   → FpnPeakExtract → WarpProjectiveCropBayerRg8 → PatchKeypointNet` (+ optional `BayerRg8ToNv12`
///   into USM or imported VA-API `DMA-BUF`!)
/// - **Tracked Steady-State Graph (1 submit)**: `WarpProjectiveCropBayerRg8 (from tracked priors)
///   → PatchKeypointNet` (+ optional `BayerRg8ToNv12`!)
pub struct UnifiedVisionL0Session {
    rt: LevelZeroRuntime,
    config: UnifiedVisionL0Config,
    stats: UnifiedVisionL0Stats,
    parsed_fpn: FpnParsedGraph,

    // Shared raw BayerRG8 ping-pong USM pair
    bayer_a: LevelZeroBuffer,
    bayer_b: LevelZeroBuffer,

    // Stage 1 buffers & weights
    s1_arena_buf: LevelZeroBuffer,
    s1_weight_bufs: Vec<LevelZeroBuffer>,
    s1_scale_bufs: Vec<LevelZeroBuffer>,
    s1_dp4a_scales: Option<Dp4aScaleBinding>,
    p3_buf: LevelZeroBuffer,
    p4_buf: LevelZeroBuffer,

    // FpnPeakExtract bridge buffers (Stage 1 -> Stage 2 directly on GPU!)
    priors_buf: LevelZeroBuffer,
    peak_params_buf: LevelZeroBuffer,
    proposals_buf: LevelZeroBuffer,
    h_inv_buf: LevelZeroBuffer,
    active_count_buf: LevelZeroBuffer,

    // Stage 2 buffers & weights
    crops_buf: LevelZeroBuffer,
    s2_arena_buf: LevelZeroBuffer,
    s2_weight_bufs: Vec<LevelZeroBuffer>,
    corners_buf: LevelZeroBuffer,
    var_buf: LevelZeroBuffer,
    sem_buf: LevelZeroBuffer,

    // Optional linear USM NV12 outputs
    nv12_y_buf: Option<LevelZeroBuffer>,
    nv12_uv_buf: Option<LevelZeroBuffer>,

    // Retained compiled ops/offsets so `attach_nv12_dmabuf_targets` can pre-record DMA-BUF graphs
    s1_ops: Vec<UnifiedFpnOp>,
    s1_offsets: HashMap<String, usize>,
    peak_spec: L0VisionSpec,
    peak_kern: Arc<LevelZeroKernel>,
    warp_kern: Arc<LevelZeroKernel>,
    nv12_kern: Arc<LevelZeroKernel>,
    s2_input_name: String,
    s2_ops: Vec<CompiledOp>,
    s2_offsets: HashMap<String, usize>,

    // Pre-recorded closed command lists (index 0: a=curr, b=prev; index 1: b=curr, a=prev)
    graphs_discovery: [LevelZeroGraph; 2],
    graphs_discovery_nv12: Option<[LevelZeroGraph; 2]>,
    graphs_tracked: [LevelZeroGraph; 2],
    graphs_tracked_nv12: Option<[LevelZeroGraph; 2]>,

    // Optional attached VA-API DMA-BUF NV12 targets + pre-recorded graphs per DMA-BUF slot
    dmabuf_mems: Vec<LevelZeroExternalMemory>,
    graphs_discovery_dmabuf: Vec<[LevelZeroGraph; 2]>,
    graphs_tracked_dmabuf: Vec<[LevelZeroGraph; 2]>,

    // Temporal ping-pong state
    stream_has_prev: bool,
    stream_next_slot: usize,
}

impl fmt::Debug for UnifiedVisionL0Session {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("UnifiedVisionL0Session")
            .field("stats", &self.stats)
            .field("dmabuf_slots", &self.dmabuf_mems.len())
            .finish_non_exhaustive()
    }
}

impl UnifiedVisionL0Session {
    /// Loads both Stage 1 (`ProposalFpnNet`) and Stage 2 (`PatchKeypointNet`) `.onnx` models into
    /// one unified single-submit Level Zero GPU session accepting raw `BayerRG8` frames.
    pub fn from_onnx_files(
        fpn_onnx_path: impl AsRef<Path>,
        refiner_onnx_path: impl AsRef<Path>,
        config: UnifiedVisionL0Config,
    ) -> anyhow::Result<Self> {
        let rt = LevelZeroRuntime::new()
            .context("initialize Level Zero runtime for UnifiedVisionL0Session")?;
        Self::from_onnx_files_with_runtime(rt, fpn_onnx_path, refiner_onnx_path, config)
    }

    /// Loads both ONNX models sharing an existing [`LevelZeroRuntime`].
    #[expect(
        clippy::too_many_lines,
        reason = "compiles Stage 1 FPN, GPU FpnPeakExtract, Bayer warp, Stage 2 Refiner, and BayerRg8ToNv12 into unified single-submit graphs"
    )]
    pub fn from_onnx_files_with_runtime(
        rt: LevelZeroRuntime,
        fpn_onnx_path: impl AsRef<Path>,
        refiner_onnx_path: impl AsRef<Path>,
        config: UnifiedVisionL0Config,
    ) -> anyhow::Result<Self> {
        ensure!(
            config.frame_width >= 4
                && config.frame_width.is_multiple_of(4)
                && config.frame_height >= 4
                && config.frame_height.is_multiple_of(2),
            "UnifiedVisionL0Session requires frame_width >= 4 (multiple of 4) and frame_height >= 4 (even), got {}x{}",
            config.frame_width,
            config.frame_height
        );

        let fpn_onnx = parse_onnx_file(fpn_onnx_path.as_ref())?;
        let parsed_fpn = parse_proposal_fpn_dag(&fpn_onnx)?;
        ensure!(
            parsed_fpn.p5_shape.is_none(),
            "UnifiedVisionL0Session currently expects a 2-output (P3, P4) FPN router; use ProposalFpnL0Session for 3-output P3-P5 models"
        );

        let roi_onnx = parse_onnx_file(refiner_onnx_path.as_ref())?;
        ensure!(
            roi_onnx.input_shape.len() == 4
                && roi_onnx.input_shape[1] == 6
                && roi_onnx.input_shape[2] == roi_onnx.input_shape[3]
                && roi_onnx.input_shape[2] > 0,
            "PatchKeypointNet ONNX expects [K, 6, P, P] input, got {:?}",
            roi_onnx.input_shape
        );
        let max_batch = config
            .roi_max_batch
            .unwrap_or(roi_onnx.input_shape[0].max(1));
        ensure!(
            max_batch > 0 && max_batch <= 64,
            "max_batch must be in 1..=64"
        );
        let patch_size = roi_onnx.input_shape[2];

        let target = nuc_target()?;

        let mut kernel_cache: HashMap<String, Arc<LevelZeroKernel>> = HashMap::new();
        let compile_or_get = |cache: &mut HashMap<String, Arc<LevelZeroKernel>>,
                              source: String,
                              entry_symbol: &str|
         -> anyhow::Result<Arc<LevelZeroKernel>> {
            if let Some(k) = cache.get(&source) {
                return Ok(Arc::clone(k));
            }
            let module = rt.compile_opencl_module(&source)?;
            let kern = module.create_kernel(entry_symbol)?;
            cache.insert(source, Arc::clone(&kern));
            Ok(kern)
        };

        // ---- Stage 1 FPN compilation (BayerRg8LetterboxStem) ----
        let is_dp4a = config.router_precision == ProposalFpnPrecision::Int8Dp4a;
        let s1_dtype = match config.router_precision {
            ProposalFpnPrecision::Fp32 => VisionDType::F32,
            ProposalFpnPrecision::Fp16
            | ProposalFpnPrecision::Fp16Acc32
            | ProposalFpnPrecision::Int8Dp4a => VisionDType::F16,
        };
        let s1_acc32 = matches!(
            config.router_precision,
            ProposalFpnPrecision::Fp16Acc32 | ProposalFpnPrecision::Fp32
        );
        let scale_f64 = (parsed_fpn.model_w as f64 / config.frame_width as f64)
            .min(parsed_fpn.model_h as f64 / config.frame_height as f64);
        let letterbox_scale = scale_f64 as f32;

        let s1_tensor_bytes = |sh: &TensorShape| -> usize {
            if is_dp4a {
                sh.ch.div_ceil(64) * sh.h * sh.w * 16 * 4
            } else {
                sh.ch.div_ceil(16) * sh.h * sh.w * 16 * s1_dtype.elem_bytes()
            }
        };
        let mut s1_prod: HashMap<String, usize> = HashMap::new();
        let mut s1_last: HashMap<String, usize> = HashMap::new();
        for (step, op) in parsed_fpn.ops.iter().enumerate() {
            match op {
                FpnOp::StemConv { output, .. } => {
                    s1_prod.insert(output.clone(), step);
                }
                FpnOp::Conv {
                    input,
                    residual,
                    output,
                    ..
                } => {
                    s1_last.insert(input.clone(), step);
                    if let Some(r) = residual {
                        s1_last.insert(r.clone(), step);
                    }
                    s1_prod.insert(output.clone(), step);
                }
                FpnOp::UpsampleAdd {
                    low, lat, output, ..
                } => {
                    s1_last.insert(low.clone(), step);
                    s1_last.insert(lat.clone(), step);
                    s1_prod.insert(output.clone(), step);
                }
                FpnOp::Head1x1 { input, .. } => {
                    s1_last.insert(input.clone(), step);
                }
            }
        }
        let mut s1_intervals: Vec<(String, usize, usize, usize)> = s1_prod
            .into_iter()
            .map(|(name, start)| {
                let end = s1_last.get(&name).copied().unwrap_or(start);
                let sz = s1_tensor_bytes(&parsed_fpn.shapes[&name]).div_ceil(64) * 64;
                (name, start, end, sz)
            })
            .collect();
        s1_intervals.sort_by_key(|(_, start, _, _)| *start);
        let mut s1_active: Vec<(usize, usize, usize)> = Vec::new();
        let mut s1_offsets: HashMap<String, usize> = HashMap::new();
        let mut s1_arena_bytes = 64usize;
        for (name, start, end, sz) in s1_intervals {
            s1_active.retain(|&(e, _, _)| e >= start);
            s1_active.sort_by_key(|&(_, off, _)| off);
            let mut cand = 0usize;
            for &(_, off, len) in &s1_active {
                if cand + sz <= off {
                    break;
                }
                cand = (off + len).div_ceil(64) * 64;
            }
            s1_arena_bytes = s1_arena_bytes.max(cand + sz);
            s1_active.push((end, cand, sz));
            s1_offsets.insert(name, cand);
        }

        let init_max = if is_dp4a {
            let synth = synthetic_calibration_nchw_144x192();
            calibrate_fpn_tensor_max_nchw(&parsed_fpn, &synth, 144, 192)
        } else {
            HashMap::new()
        };
        let get_act_max =
            |name: &str| -> f32 { (init_max.get(name).copied().unwrap_or(8.0) * 1.10).max(1e-3) };

        let mut s1_weight_bufs: Vec<LevelZeroBuffer> = Vec::new();
        let mut s1_scale_bufs: Vec<LevelZeroBuffer> = Vec::new();
        let mut weight_bytes = 0usize;
        let mut dp4a_stem_out_name = String::new();
        let mut dp4a_stem_inv_idx = 0usize;
        let mut dp4a_conv_bindings: Vec<Dp4aConvScaleBinding> = Vec::new();
        let mut dp4a_upsample_bindings: Vec<Dp4aUpsampleScaleBinding> = Vec::new();
        let mut dp4a_head_bindings: Vec<(String, usize)> = Vec::new();
        let mut s1_ops: Vec<UnifiedFpnOp> = Vec::with_capacity(parsed_fpn.ops.len());

        for op in &parsed_fpn.ops {
            match op {
                FpnOp::StemConv {
                    out_ch,
                    in_h,
                    in_w,
                    kernel_size,
                    stride,
                    pad,
                    relu,
                    output,
                    weights,
                    bias,
                    ..
                } => {
                    let act = if *relu {
                        L0Activation::ReLU
                    } else {
                        L0Activation::Identity
                    };
                    let stem_dtype = if is_dp4a { VisionDType::F32 } else { s1_dtype };
                    let bayer_spec = L0VisionSpec::BayerRg8LetterboxStem {
                        src_h: config.frame_height,
                        src_w: config.frame_width,
                        dst_h: *in_h,
                        dst_w: *in_w,
                        out_ch: *out_ch,
                        kernel_size: *kernel_size,
                        stride: *stride,
                        pad: *pad,
                        pad_value: config.pad_value,
                        activation: act,
                        dtype: stem_dtype,
                        out_dp4a_u8: is_dp4a,
                    };
                    let bayer_em = emit_level_zero_cnn(&bayer_spec, &target)?;
                    let bayer_kern =
                        compile_or_get(&mut kernel_cache, bayer_em.source, &bayer_em.entry_symbol)?;
                    let w_packed =
                        pack_weights_oihw_to_osv16_isv16(weights, *out_ch, 3, *kernel_size)?;
                    let b_padded = pad_to_c16(bias);
                    let w_buf = alloc_l0_typed(&rt, &w_packed, stem_dtype)?;
                    let b_buf = alloc_l0_typed(&rt, &b_padded, stem_dtype)?;
                    weight_bytes += w_buf.byte_len() + b_buf.byte_len();
                    let w_idx = s1_weight_bufs.len();
                    s1_weight_bufs.push(w_buf);
                    let b_idx = s1_weight_bufs.len();
                    s1_weight_bufs.push(b_buf);

                    let inv_scale_idx = if is_dp4a {
                        let inv_s = 255.0_f32 / get_act_max(output);
                        let idx = s1_scale_bufs.len();
                        s1_scale_bufs.push(rt.alloc_host_f32(&[inv_s])?);
                        dp4a_stem_out_name.clone_from(output);
                        dp4a_stem_inv_idx = idx;
                        Some(idx)
                    } else {
                        None
                    };
                    s1_ops.push(UnifiedFpnOp::Stem {
                        bayer_spec,
                        bayer_kern,
                        output: output.clone(),
                        w_idx,
                        b_idx,
                        inv_scale_idx,
                    });
                }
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
                    weights,
                    bias,
                    ..
                } => {
                    let act = if *relu {
                        L0Activation::ReLU
                    } else {
                        L0Activation::Identity
                    };
                    if is_dp4a {
                        let spec = L0VisionSpec::Conv2dDp4aU8 {
                            in_ch: *in_ch,
                            out_ch: *out_ch,
                            in_h: *in_h,
                            in_w: *in_w,
                            kernel_size: *kernel_size,
                            stride: *stride,
                            pad: *pad,
                            activation: act,
                            has_residual: residual.is_some(),
                        };
                        let em = emit_level_zero_cnn(&spec, &target)?;
                        let kern = compile_or_get(&mut kernel_cache, em.source, &em.entry_symbol)?;
                        let (w_i8, w_scale) = quantize_weights_per_channel_i8(weights, *out_ch);
                        let w_packed = pack_weights_oihw_to_dp4a_osv16_isv64(
                            &w_i8,
                            *out_ch,
                            *in_ch,
                            *kernel_size,
                        )?;
                        let w_buf = rt.alloc_host_u32(&w_packed)?;
                        let b_buf = rt.alloc_host_f32(&pad_to_c16(bias))?;
                        weight_bytes += w_buf.byte_len() + b_buf.byte_len();
                        let w_idx = s1_weight_bufs.len();
                        s1_weight_bufs.push(w_buf);
                        let b_idx = s1_weight_bufs.len();
                        s1_weight_bufs.push(b_buf);

                        let in_scale = get_act_max(input) / 255.0_f32;
                        let mut sc_out = vec![0.0_f32; out_ch.div_ceil(16) * 16];
                        for (c, &ws) in w_scale.iter().enumerate() {
                            sc_out[c] = in_scale * ws;
                        }
                        let scale_out_idx = s1_scale_bufs.len();
                        s1_scale_bufs.push(rt.alloc_host_f32(&sc_out)?);
                        let inv_out = 255.0_f32 / get_act_max(output);
                        let inv_out_idx = s1_scale_bufs.len();
                        s1_scale_bufs.push(rt.alloc_host_f32(&[inv_out])?);
                        let res_scale_idx = if let Some(r_name) = residual {
                            let idx = s1_scale_bufs.len();
                            s1_scale_bufs
                                .push(rt.alloc_host_f32(&[get_act_max(r_name) / 255.0_f32])?);
                            Some(idx)
                        } else {
                            None
                        };
                        dp4a_conv_bindings.push(Dp4aConvScaleBinding {
                            in_name: input.clone(),
                            out_name: output.clone(),
                            res_name: residual.clone(),
                            w_scale,
                            scale_out_buf_idx: scale_out_idx,
                            inv_out_buf_idx: inv_out_idx,
                            res_scale_buf_idx: res_scale_idx,
                        });
                        s1_ops.push(UnifiedFpnOp::ConvDp4a {
                            spec,
                            kern,
                            input: input.clone(),
                            residual: residual.clone(),
                            output: output.clone(),
                            w_idx,
                            b_idx,
                            scale_out_idx,
                            inv_out_idx,
                            res_scale_idx,
                        });
                    } else {
                        let spec = L0VisionSpec::Conv2dFused {
                            in_ch: *in_ch,
                            out_ch: *out_ch,
                            in_h: *in_h,
                            in_w: *in_w,
                            kernel_size: *kernel_size,
                            stride: *stride,
                            pad: *pad,
                            activation: act,
                            residual: if residual.is_some() {
                                L0ResidualMode::PreAct
                            } else {
                                L0ResidualMode::None
                            },
                            in_nchw_f32: false,
                            dtype: s1_dtype,
                            accumulate_f32: s1_acc32,
                        };
                        let em = emit_level_zero_cnn(&spec, &target)?;
                        let kern = compile_or_get(&mut kernel_cache, em.source, &em.entry_symbol)?;
                        let w_packed = pack_weights_oihw_to_osv16_isv16(
                            weights,
                            *out_ch,
                            *in_ch,
                            *kernel_size,
                        )?;
                        let b_padded = pad_to_c16(bias);
                        let w_buf = alloc_l0_typed(&rt, &w_packed, s1_dtype)?;
                        let b_buf = alloc_l0_typed(&rt, &b_padded, s1_dtype)?;
                        weight_bytes += w_buf.byte_len() + b_buf.byte_len();
                        let w_idx = s1_weight_bufs.len();
                        s1_weight_bufs.push(w_buf);
                        let b_idx = s1_weight_bufs.len();
                        s1_weight_bufs.push(b_buf);
                        s1_ops.push(UnifiedFpnOp::ConvFsv {
                            spec,
                            kern,
                            input: input.clone(),
                            residual: residual.clone(),
                            output: output.clone(),
                            w_idx,
                            b_idx,
                        });
                    }
                }
                FpnOp::UpsampleAdd {
                    channels,
                    in_h,
                    in_w,
                    low,
                    lat,
                    output,
                } => {
                    if is_dp4a {
                        let spec = L0VisionSpec::BilinearUpsampleAddDp4aU8 {
                            channels: *channels,
                            in_h: *in_h,
                            in_w: *in_w,
                        };
                        let em = emit_level_zero_cnn(&spec, &target)?;
                        let kern = compile_or_get(&mut kernel_cache, em.source, &em.entry_symbol)?;
                        let scales = [
                            get_act_max(low) / 255.0_f32,
                            get_act_max(lat) / 255.0_f32,
                            255.0_f32 / get_act_max(output),
                        ];
                        let scales_idx = s1_scale_bufs.len();
                        s1_scale_bufs.push(rt.alloc_host_f32(&scales)?);
                        dp4a_upsample_bindings.push(Dp4aUpsampleScaleBinding {
                            low_name: low.clone(),
                            lat_name: lat.clone(),
                            out_name: output.clone(),
                            scales_buf_idx: scales_idx,
                        });
                        s1_ops.push(UnifiedFpnOp::UpsampleDp4a {
                            spec,
                            kern,
                            low: low.clone(),
                            lat: lat.clone(),
                            output: output.clone(),
                            scales_idx,
                        });
                    } else {
                        let spec = VisionKernelSpec::BilinearUpsampleAdd {
                            channels: *channels,
                            in_h: *in_h,
                            in_w: *in_w,
                            dtype: s1_dtype,
                        };
                        let em = emit_level_zero_vision(&spec, &target)?;
                        let kern = compile_or_get(&mut kernel_cache, em.source, &em.entry_symbol)?;
                        s1_ops.push(UnifiedFpnOp::UpsampleFsv {
                            spec,
                            kern,
                            low: low.clone(),
                            lat: lat.clone(),
                            output: output.clone(),
                        });
                    }
                }
                FpnOp::Head1x1 {
                    in_ch,
                    out_ch,
                    height,
                    width,
                    input,
                    weights,
                    bias,
                    output_index,
                } => {
                    let spec = L0VisionSpec::HeadConv1x1NchwF32 {
                        in_ch: *in_ch,
                        out_ch: *out_ch,
                        height: *height,
                        width: *width,
                        in_dp4a_u8: is_dp4a,
                        in_dtype: s1_dtype,
                    };
                    let em = emit_level_zero_cnn(&spec, &target)?;
                    let kern = compile_or_get(&mut kernel_cache, em.source, &em.entry_symbol)?;
                    let w_buf = rt.alloc_host_f32(weights)?;
                    let b_buf = rt.alloc_host_f32(bias)?;
                    weight_bytes += w_buf.byte_len() + b_buf.byte_len();
                    let w_idx = s1_weight_bufs.len();
                    s1_weight_bufs.push(w_buf);
                    let b_idx = s1_weight_bufs.len();
                    s1_weight_bufs.push(b_buf);
                    let act_scale_idx = if is_dp4a {
                        let idx = s1_scale_bufs.len();
                        s1_scale_bufs.push(rt.alloc_host_f32(&[get_act_max(input) / 255.0_f32])?);
                        dp4a_head_bindings.push((input.clone(), idx));
                        Some(idx)
                    } else {
                        None
                    };
                    s1_ops.push(UnifiedFpnOp::Head {
                        spec,
                        kern,
                        input: input.clone(),
                        w_idx,
                        b_idx,
                        act_scale_idx,
                        output_index: *output_index,
                    });
                }
            }
        }

        // ---- GPU FpnPeakExtract + WarpProjectiveCropBayerRg8 + BayerRg8ToNv12 ----
        let peak_spec = L0VisionSpec::FpnPeakExtract {
            p3_h: parsed_fpn.p3_shape[1],
            p3_w: parsed_fpn.p3_shape[2],
            p4_h: parsed_fpn.p4_shape[1],
            p4_w: parsed_fpn.p4_shape[2],
            max_k: max_batch,
            patch_size,
            local_max_3x3: config.local_max_3x3,
            use_softplus: config.use_softplus_ltrb,
        };
        let peak_em = emit_level_zero_cnn(&peak_spec, &target)?;
        let peak_kern = compile_or_get(&mut kernel_cache, peak_em.source, &peak_em.entry_symbol)?;

        let warp_em = emit_l0_warp_projective_crop_bayer_rg8(
            patch_size,
            patch_size,
            config.roi_dtype,
            &target,
        )?;
        let warp_kern = compile_or_get(&mut kernel_cache, warp_em.source, &warp_em.entry_symbol)?;

        let nv12_em = emit_l0_bayer_rg8_to_nv12(config.frame_width, config.frame_height, &target)?;
        let nv12_kern = compile_or_get(&mut kernel_cache, nv12_em.source, &nv12_em.entry_symbol)?;

        // ---- Stage 2 PatchKeypointNet compilation ----
        let s2_cfg = KeypointRefinerL0Config {
            frame_width: config.frame_width,
            frame_height: config.frame_height,
            max_batch: Some(max_batch),
            dtype: config.roi_dtype,
            accumulate_f32: config.roi_accumulate_f32,
            enable_nv12: false,
            enable_timestamps: config.enable_timestamps,
        };
        let (parsed_s2_ops, s2_shapes, sem_head) =
            parse_keypoint_refiner_dag(&roi_onnx, patch_size, s2_cfg)?;
        let num_keypoints = parsed_s2_ops
            .iter()
            .find_map(|op| match op {
                ParsedOp::Dsnt {
                    spec: VisionKernelSpec::Dsnt2dSoftArgmax { num_keypoints, .. },
                    ..
                } => Some(*num_keypoints),
                _ => None,
            })
            .ok_or_else(|| anyhow!("Stage 2 PatchKeypointNet DAG missing DSNT op"))?;
        let sem_dim = match sem_head {
            KeypointHeadKind::GapGmpMlp { out_dim, .. }
            | KeypointHeadKind::MaskedPoolMlp { out_dim, .. } => out_dim,
        };

        let mut s2_weight_bufs: Vec<LevelZeroBuffer> = Vec::new();
        let mut s2_ops: Vec<CompiledOp> = Vec::with_capacity(parsed_s2_ops.len());
        for op in parsed_s2_ops {
            match op {
                ParsedOp::Conv {
                    spec,
                    input,
                    residual,
                    output,
                    w_name,
                    b_name,
                } => {
                    let VisionKernelSpec::Conv2d3x3Fused {
                        in_ch,
                        out_ch,
                        kernel_size,
                        ..
                    } = spec
                    else {
                        bail!("unexpected non-conv spec");
                    };
                    let em = emit_level_zero_vision(&spec, &target)?;
                    let kern = compile_or_get(&mut kernel_cache, em.source, &em.entry_symbol)?;
                    let w_t = roi_onnx
                        .initializers
                        .get(&w_name)
                        .ok_or_else(|| anyhow!("missing Stage 2 weight {w_name}"))?;
                    let b_t = roi_onnx
                        .initializers
                        .get(&b_name)
                        .ok_or_else(|| anyhow!("missing Stage 2 bias {b_name}"))?;
                    let w_packed =
                        pack_weights_oihw_to_fsv16(&w_t.floats, out_ch, in_ch, kernel_size)?;
                    let b_padded = pad_to_c16(&b_t.floats);
                    let w_buf = alloc_l0_typed(&rt, &w_packed, config.roi_dtype)?;
                    let b_buf = alloc_l0_typed(&rt, &b_padded, config.roi_dtype)?;
                    weight_bytes += w_buf.byte_len() + b_buf.byte_len();
                    let w_idx = s2_weight_bufs.len();
                    s2_weight_bufs.push(w_buf);
                    let b_idx = s2_weight_bufs.len();
                    s2_weight_bufs.push(b_buf);
                    s2_ops.push(CompiledOp::Conv {
                        spec,
                        kern,
                        input,
                        residual,
                        output,
                        w_idx,
                        b_idx,
                    });
                }
                ParsedOp::UpsampleAdd {
                    spec,
                    low,
                    lat,
                    output,
                } => {
                    let em = emit_level_zero_vision(&spec, &target)?;
                    let kern = compile_or_get(&mut kernel_cache, em.source, &em.entry_symbol)?;
                    s2_ops.push(CompiledOp::UpsampleAdd {
                        spec,
                        kern,
                        low,
                        lat,
                        output,
                    });
                }
                ParsedOp::Dsnt { spec, logits } => {
                    let em = emit_level_zero_vision(&spec, &target)?;
                    let kern = compile_or_get(&mut kernel_cache, em.source, &em.entry_symbol)?;
                    s2_ops.push(CompiledOp::Dsnt { spec, kern, logits });
                }
                ParsedOp::GapGmpMlp {
                    spec,
                    input,
                    w1_name,
                    b1_name,
                    w2_name,
                    b2_name,
                } => {
                    let em = emit_level_zero_vision(&spec, &target)?;
                    let kern = compile_or_get(&mut kernel_cache, em.source, &em.entry_symbol)?;
                    let w1_t = roi_onnx
                        .initializers
                        .get(&w1_name)
                        .ok_or_else(|| anyhow!("missing MLP w1 {w1_name}"))?;
                    let b1_t = roi_onnx
                        .initializers
                        .get(&b1_name)
                        .ok_or_else(|| anyhow!("missing MLP b1 {b1_name}"))?;
                    let w2_t = roi_onnx
                        .initializers
                        .get(&w2_name)
                        .ok_or_else(|| anyhow!("missing MLP w2 {w2_name}"))?;
                    let b2_t = roi_onnx
                        .initializers
                        .get(&b2_name)
                        .ok_or_else(|| anyhow!("missing MLP b2 {b2_name}"))?;
                    let w1 = alloc_l0_typed(&rt, &w1_t.floats, config.roi_dtype)?;
                    let b1 = alloc_l0_typed(&rt, &b1_t.floats, config.roi_dtype)?;
                    let w2 = alloc_l0_typed(&rt, &w2_t.floats, config.roi_dtype)?;
                    let b2 = alloc_l0_typed(&rt, &b2_t.floats, config.roi_dtype)?;
                    weight_bytes += w1.byte_len() + b1.byte_len() + w2.byte_len() + b2.byte_len();
                    let w1_idx = s2_weight_bufs.len();
                    s2_weight_bufs.push(w1);
                    let b1_idx = s2_weight_bufs.len();
                    s2_weight_bufs.push(b1);
                    let w2_idx = s2_weight_bufs.len();
                    s2_weight_bufs.push(w2);
                    let b2_idx = s2_weight_bufs.len();
                    s2_weight_bufs.push(b2);
                    s2_ops.push(CompiledOp::GapGmpMlp {
                        spec,
                        kern,
                        input,
                        w1_idx,
                        b1_idx,
                        w2_idx,
                        b2_idx,
                    });
                }
                ParsedOp::CoordAttn {
                    input,
                    output,
                    shape,
                    mid,
                    ws_name,
                    bs_name,
                    wh_name,
                    bh_name,
                    ww_name,
                    bw_name,
                } => {
                    let (src, entry, wg) = emit_l0_coord_attn(
                        &target,
                        shape.ch,
                        shape.h,
                        shape.w,
                        mid,
                        config.roi_dtype,
                    );
                    let kern = compile_or_get(&mut kernel_cache, src, &entry)?;
                    let mut push_f32 = |name: &str| -> anyhow::Result<usize> {
                        let t = roi_onnx
                            .initializers
                            .get(name)
                            .ok_or_else(|| anyhow!("missing CoordAttn initializer {name}"))?;
                        let buf = rt.alloc_host_f32(&t.floats)?;
                        weight_bytes += buf.byte_len();
                        let idx = s2_weight_bufs.len();
                        s2_weight_bufs.push(buf);
                        Ok(idx)
                    };
                    s2_ops.push(CompiledOp::CoordAttn {
                        kern,
                        group_count: [u32::try_from(max_batch)?, 1, 1],
                        group_size: [wg, 1, 1],
                        input,
                        output,
                        ws_idx: push_f32(&ws_name)?,
                        bs_idx: push_f32(&bs_name)?,
                        wh_idx: push_f32(&wh_name)?,
                        bh_idx: push_f32(&bh_name)?,
                        ww_idx: push_f32(&ww_name)?,
                        bw_idx: push_f32(&bw_name)?,
                    });
                }
                ParsedOp::MaskedPoolMlp {
                    s16_input,
                    f8_input,
                    f4_input,
                    s16_shape,
                    f8_shape,
                    f4_shape,
                    num_keypoints: mp_num_kp,
                    mask_keypoints: mp_mask_kp,
                    hidden,
                    out_dim,
                    w1_name,
                    b1_name,
                    w2_name,
                    b2_name,
                } => {
                    let f4_dims = f4_shape.as_ref().map(|s| (s.ch, s.h, s.w));
                    let (src, entry, wg) = emit_l0_masked_pool_corner_pool_mlp(
                        &target,
                        s16_shape.ch,
                        s16_shape.h,
                        s16_shape.w,
                        f8_shape.ch,
                        f8_shape.h,
                        f8_shape.w,
                        f4_dims,
                        mp_num_kp,
                        mp_mask_kp,
                        hidden,
                        out_dim,
                        config.roi_dtype,
                    );
                    let kern = compile_or_get(&mut kernel_cache, src, &entry)?;
                    let w1_t = roi_onnx
                        .initializers
                        .get(&w1_name)
                        .ok_or_else(|| anyhow!("missing MaskedPool w1 {w1_name}"))?;
                    let b1_t = roi_onnx
                        .initializers
                        .get(&b1_name)
                        .ok_or_else(|| anyhow!("missing MaskedPool b1 {b1_name}"))?;
                    let w2_t = roi_onnx
                        .initializers
                        .get(&w2_name)
                        .ok_or_else(|| anyhow!("missing MaskedPool w2 {w2_name}"))?;
                    let b2_t = roi_onnx
                        .initializers
                        .get(&b2_name)
                        .ok_or_else(|| anyhow!("missing MaskedPool b2 {b2_name}"))?;
                    let w1 = rt.alloc_host_f32(&w1_t.floats)?;
                    let b1 = rt.alloc_host_f32(&b1_t.floats)?;
                    let w2 = rt.alloc_host_f32(&w2_t.floats)?;
                    let b2 = rt.alloc_host_f32(&b2_t.floats)?;
                    weight_bytes += w1.byte_len() + b1.byte_len() + w2.byte_len() + b2.byte_len();
                    let w1_idx = s2_weight_bufs.len();
                    s2_weight_bufs.push(w1);
                    let b1_idx = s2_weight_bufs.len();
                    s2_weight_bufs.push(b1);
                    let w2_idx = s2_weight_bufs.len();
                    s2_weight_bufs.push(w2);
                    let b2_idx = s2_weight_bufs.len();
                    s2_weight_bufs.push(b2);
                    s2_ops.push(CompiledOp::MaskedPoolMlp {
                        kern,
                        group_count: [u32::try_from(max_batch)?, 1, 1],
                        group_size: [wg, 1, 1],
                        s16_input,
                        f8_input,
                        f4_input,
                        w1_idx,
                        b1_idx,
                        w2_idx,
                        b2_idx,
                    });
                }
            }
        }

        // Stage 2 liveness arena
        let eb2 = config.roi_dtype.elem_bytes();
        let fsv2_bytes =
            |sh: &TensorShape| -> usize { max_batch * sh.ch.div_ceil(16) * sh.h * sh.w * 16 * eb2 };
        let mut s2_prod: HashMap<String, usize> = HashMap::new();
        let mut s2_last: HashMap<String, usize> = HashMap::new();
        for (step, op) in s2_ops.iter().enumerate() {
            match op {
                CompiledOp::Conv {
                    input,
                    residual,
                    output,
                    ..
                } => {
                    if input != &roi_onnx.input_name {
                        s2_last.insert(input.clone(), step);
                    }
                    if let Some(r) = residual
                        && r != &roi_onnx.input_name
                    {
                        s2_last.insert(r.clone(), step);
                    }
                    s2_prod.insert(output.clone(), step);
                }
                CompiledOp::UpsampleAdd {
                    low, lat, output, ..
                } => {
                    s2_last.insert(low.clone(), step);
                    s2_last.insert(lat.clone(), step);
                    s2_prod.insert(output.clone(), step);
                }
                CompiledOp::CoordAttn { input, output, .. } => {
                    s2_last.insert(input.clone(), step);
                    s2_prod.insert(output.clone(), step);
                }
                CompiledOp::Dsnt { logits, .. } => {
                    s2_last.insert(logits.clone(), step);
                }
                CompiledOp::GapGmpMlp { input, .. } => {
                    s2_last.insert(input.clone(), step);
                }
                CompiledOp::MaskedPoolMlp {
                    s16_input,
                    f8_input,
                    f4_input,
                    ..
                } => {
                    s2_last.insert(s16_input.clone(), step);
                    s2_last.insert(f8_input.clone(), step);
                    if let Some(f4) = f4_input {
                        s2_last.insert(f4.clone(), step);
                    }
                }
            }
        }
        let mut s2_intervals: Vec<(String, usize, usize, usize)> = s2_prod
            .into_iter()
            .map(|(name, start)| {
                let end = s2_last.get(&name).copied().unwrap_or(start);
                let sz = fsv2_bytes(&s2_shapes[&name]).div_ceil(64) * 64;
                (name, start, end, sz)
            })
            .collect();
        s2_intervals.sort_by_key(|(_, start, _, _)| *start);
        let mut s2_active: Vec<(usize, usize, usize)> = Vec::new();
        let mut s2_offsets: HashMap<String, usize> = HashMap::new();
        let mut s2_arena_bytes = 64usize;
        for (name, start, end, sz) in s2_intervals {
            s2_active.retain(|&(e, _, _)| e >= start);
            s2_active.sort_by_key(|&(_, off, _)| off);
            let mut cand = 0usize;
            for &(_, off, len) in &s2_active {
                if cand + sz <= off {
                    break;
                }
                cand = (off + len).div_ceil(64) * 64;
            }
            s2_arena_bytes = s2_arena_bytes.max(cand + sz);
            s2_active.push((end, cand, sz));
            s2_offsets.insert(name, cand);
        }

        // ---- Allocate shared USM host buffers ----
        let bayer_bytes = config.frame_width * config.frame_height;
        let bayer_a = rt.alloc_host(bayer_bytes)?;
        let bayer_b = rt.alloc_host(bayer_bytes)?;
        let mut s1_arena_buf = rt.alloc_host(s1_arena_bytes)?;
        s1_arena_buf.as_mut_slice().fill(0);
        let p3_len = parsed_fpn.p3_shape[0] * parsed_fpn.p3_shape[1] * parsed_fpn.p3_shape[2];
        let p4_len = parsed_fpn.p4_shape[0] * parsed_fpn.p4_shape[1] * parsed_fpn.p4_shape[2];
        let p3_buf = rt.alloc_host(p3_len * 4)?;
        let p4_buf = rt.alloc_host(p4_len * 4)?;

        let priors_buf = rt.alloc_host(max_batch * 4 * 4)?;
        let conf_clamped = config.router_conf.clamp(1e-4, 1.0 - 1e-4);
        let logit_thr = (conf_clamped / (1.0 - conf_clamped)).ln();
        let init_params = [
            0.0_f32,
            logit_thr,
            config.nms_iou,
            config.prior_priority,
            1.0 / letterbox_scale,
            config.frame_width as f32,
            config.frame_height as f32,
            config.crop_scale,
            config.min_crop_side,
            config.max_crop_side,
        ];
        let peak_params_buf = rt.alloc_host_f32(&init_params)?;
        let proposals_buf = rt.alloc_host(max_batch * 5 * 4)?;
        let h_inv_buf = rt.alloc_host(max_batch * 18 * 4)?;
        let active_count_buf = rt.alloc_host_u32(&[0])?;

        let crops_buf = rt.alloc_host(max_batch * patch_size * patch_size * 16 * eb2)?;
        let s2_arena_buf = rt.alloc_host(s2_arena_bytes)?;
        let kp_floats = num_keypoints * 2;
        let corners_buf = rt.alloc_host(max_batch * kp_floats * 4)?;
        let var_buf = rt.alloc_host(max_batch * kp_floats * 4)?;
        let sem_buf = rt.alloc_host(max_batch * sem_dim * 4)?;

        let (nv12_y_buf, nv12_uv_buf) = if config.enable_nv12 {
            (
                Some(rt.alloc_host(config.frame_width * config.frame_height)?),
                Some(rt.alloc_host(config.frame_width * (config.frame_height / 2))?),
            )
        } else {
            (None, None)
        };

        let s1_dp4a_scales = if is_dp4a {
            Some(Dp4aScaleBinding {
                stem_out_name: dp4a_stem_out_name,
                stem_inv_buf_idx: dp4a_stem_inv_idx,
                conv_bindings: dp4a_conv_bindings,
                upsample_bindings: dp4a_upsample_bindings,
                head_bindings: dp4a_head_bindings,
            })
        } else {
            None
        };

        let placeholder_stats = UnifiedVisionL0Stats {
            frame_width: config.frame_width,
            frame_height: config.frame_height,
            model_width: parsed_fpn.model_w,
            model_height: parsed_fpn.model_h,
            letterbox_scale,
            p3_shape: parsed_fpn.p3_shape,
            p4_shape: parsed_fpn.p4_shape,
            max_batch,
            patch_size,
            num_keypoints,
            sem_dim,
            sem_head,
            router_precision: config.router_precision,
            roi_dtype: config.roi_dtype,
            discovery_dispatches: 0,
            tracked_dispatches: 0,
            arena_bytes: s1_arena_bytes + s2_arena_bytes,
            weight_bytes,
        };

        // Temporarily build dummy graphs then record all real pre-recorded command lists via helper.
        let dummy_disc = [
            rt.begin_graph(false)?.finish()?,
            rt.begin_graph(false)?.finish()?,
        ];
        let dummy_trk = [
            rt.begin_graph(false)?.finish()?,
            rt.begin_graph(false)?.finish()?,
        ];
        let mut sess = Self {
            rt,
            config,
            stats: placeholder_stats,
            parsed_fpn,
            bayer_a,
            bayer_b,
            s1_arena_buf,
            s1_weight_bufs,
            s1_scale_bufs,
            s1_dp4a_scales,
            p3_buf,
            p4_buf,
            priors_buf,
            peak_params_buf,
            proposals_buf,
            h_inv_buf,
            active_count_buf,
            crops_buf,
            s2_arena_buf,
            s2_weight_bufs,
            corners_buf,
            var_buf,
            sem_buf,
            nv12_y_buf,
            nv12_uv_buf,
            s1_ops,
            s1_offsets,
            peak_spec,
            peak_kern,
            warp_kern,
            nv12_kern,
            s2_input_name: roi_onnx.input_name,
            s2_ops,
            s2_offsets,
            graphs_discovery: dummy_disc,
            graphs_discovery_nv12: None,
            graphs_tracked: dummy_trk,
            graphs_tracked_nv12: None,
            dmabuf_mems: Vec::new(),
            graphs_discovery_dmabuf: Vec::new(),
            graphs_tracked_dmabuf: Vec::new(),
            stream_has_prev: false,
            stream_next_slot: 0,
        };

        let disc_0 = sess.record_graph(0, true, None)?;
        let disc_1 = sess.record_graph(1, true, None)?;
        let trk_0 = sess.record_graph(0, false, None)?;
        let trk_1 = sess.record_graph(1, false, None)?;
        sess.stats.discovery_dispatches = disc_0.dispatch_count();
        sess.stats.tracked_dispatches = trk_0.dispatch_count();
        sess.graphs_discovery = [disc_0, disc_1];
        sess.graphs_tracked = [trk_0, trk_1];

        if config.enable_nv12 {
            let d0 = sess.record_graph(0, true, Some(Nv12OutputTarget::Usm))?;
            let d1 = sess.record_graph(1, true, Some(Nv12OutputTarget::Usm))?;
            let t0 = sess.record_graph(0, false, Some(Nv12OutputTarget::Usm))?;
            let t1 = sess.record_graph(1, false, Some(Nv12OutputTarget::Usm))?;
            sess.graphs_discovery_nv12 = Some([d0, d1]);
            sess.graphs_tracked_nv12 = Some([t0, t1]);
        }

        Ok(sess)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "records unified Stage 1 -> FpnPeakExtract -> Bayer warp -> Stage 2 (+ optional NV12) into a single LevelZeroGraph"
    )]
    fn record_graph(
        &self,
        slot: usize,
        include_stage1: bool,
        nv12_target: Option<Nv12OutputTarget<'_>>,
    ) -> anyhow::Result<LevelZeroGraph> {
        let (curr_buf, prev_buf) = if slot == 0 {
            (&self.bayer_a, &self.bayer_b)
        } else {
            (&self.bayer_b, &self.bayer_a)
        };
        let src_width_u32 = u32::try_from(self.stats.frame_width)?;
        let src_height_u32 = u32::try_from(self.stats.frame_height)?;
        let bu = u32::try_from(self.stats.max_batch)?;
        let mut gb = self.rt.begin_graph(self.config.enable_timestamps)?;
        let mut need_barrier = false;

        if include_stage1 {
            let s1_arg = |name: &str| -> anyhow::Result<LevelZeroArg<'_>> {
                let off = *self
                    .s1_offsets
                    .get(name)
                    .ok_or_else(|| anyhow!("missing Stage 1 arena offset for {name}"))?;
                Ok(LevelZeroArg::BufferOffset(&self.s1_arena_buf, off))
            };
            for op in &self.s1_ops {
                if need_barrier {
                    gb.add_barrier()?;
                }
                need_barrier = true;
                match op {
                    UnifiedFpnOp::Stem {
                        bayer_spec,
                        bayer_kern,
                        output,
                        w_idx,
                        b_idx,
                        inv_scale_idx,
                    } => {
                        let (gc, gs) = level_zero_cnn_dispatch_dims(bayer_spec);
                        let out_arg = s1_arg(output)?;
                        if let Some(inv_idx) = inv_scale_idx {
                            gb.add_dispatch(
                                bayer_kern,
                                &[
                                    LevelZeroArg::Buffer(curr_buf),
                                    LevelZeroArg::Buffer(&self.s1_weight_bufs[*w_idx]),
                                    LevelZeroArg::Buffer(&self.s1_weight_bufs[*b_idx]),
                                    LevelZeroArg::Buffer(&self.s1_scale_bufs[*inv_idx]),
                                    out_arg,
                                ],
                                gc,
                                gs,
                            )?;
                        } else {
                            gb.add_dispatch(
                                bayer_kern,
                                &[
                                    LevelZeroArg::Buffer(curr_buf),
                                    LevelZeroArg::Buffer(&self.s1_weight_bufs[*w_idx]),
                                    LevelZeroArg::Buffer(&self.s1_weight_bufs[*b_idx]),
                                    out_arg,
                                ],
                                gc,
                                gs,
                            )?;
                        }
                    }
                    UnifiedFpnOp::ConvFsv {
                        spec,
                        kern,
                        input,
                        residual,
                        output,
                        w_idx,
                        b_idx,
                    } => {
                        let (gc, gs) = level_zero_cnn_dispatch_dims(spec);
                        if let Some(r_name) = residual {
                            gb.add_dispatch(
                                kern,
                                &[
                                    s1_arg(input)?,
                                    LevelZeroArg::Buffer(&self.s1_weight_bufs[*w_idx]),
                                    LevelZeroArg::Buffer(&self.s1_weight_bufs[*b_idx]),
                                    s1_arg(r_name)?,
                                    s1_arg(output)?,
                                ],
                                gc,
                                gs,
                            )?;
                        } else {
                            gb.add_dispatch(
                                kern,
                                &[
                                    s1_arg(input)?,
                                    LevelZeroArg::Buffer(&self.s1_weight_bufs[*w_idx]),
                                    LevelZeroArg::Buffer(&self.s1_weight_bufs[*b_idx]),
                                    s1_arg(output)?,
                                ],
                                gc,
                                gs,
                            )?;
                        }
                    }
                    UnifiedFpnOp::ConvDp4a {
                        spec,
                        kern,
                        input,
                        residual,
                        output,
                        w_idx,
                        b_idx,
                        scale_out_idx,
                        inv_out_idx,
                        res_scale_idx,
                    } => {
                        let (gc, gs) = level_zero_cnn_dispatch_dims(spec);
                        if let (Some(r_name), Some(rs_idx)) = (residual, res_scale_idx) {
                            gb.add_dispatch(
                                kern,
                                &[
                                    s1_arg(input)?,
                                    LevelZeroArg::Buffer(&self.s1_weight_bufs[*w_idx]),
                                    LevelZeroArg::Buffer(&self.s1_weight_bufs[*b_idx]),
                                    LevelZeroArg::Buffer(&self.s1_scale_bufs[*scale_out_idx]),
                                    LevelZeroArg::Buffer(&self.s1_scale_bufs[*inv_out_idx]),
                                    s1_arg(r_name)?,
                                    LevelZeroArg::Buffer(&self.s1_scale_bufs[*rs_idx]),
                                    s1_arg(output)?,
                                ],
                                gc,
                                gs,
                            )?;
                        } else {
                            gb.add_dispatch(
                                kern,
                                &[
                                    s1_arg(input)?,
                                    LevelZeroArg::Buffer(&self.s1_weight_bufs[*w_idx]),
                                    LevelZeroArg::Buffer(&self.s1_weight_bufs[*b_idx]),
                                    LevelZeroArg::Buffer(&self.s1_scale_bufs[*scale_out_idx]),
                                    LevelZeroArg::Buffer(&self.s1_scale_bufs[*inv_out_idx]),
                                    s1_arg(output)?,
                                ],
                                gc,
                                gs,
                            )?;
                        }
                    }
                    UnifiedFpnOp::UpsampleFsv {
                        spec,
                        kern,
                        low,
                        lat,
                        output,
                    } => {
                        let (gc, gs) = level_zero_dispatch_dims(spec, 1);
                        gb.add_dispatch(
                            kern,
                            &[
                                s1_arg(low)?,
                                s1_arg(lat)?,
                                s1_arg(output)?,
                                LevelZeroArg::U32(1),
                            ],
                            gc,
                            gs,
                        )?;
                    }
                    UnifiedFpnOp::UpsampleDp4a {
                        spec,
                        kern,
                        low,
                        lat,
                        output,
                        scales_idx,
                    } => {
                        let (gc, gs) = level_zero_cnn_dispatch_dims(spec);
                        gb.add_dispatch(
                            kern,
                            &[
                                s1_arg(low)?,
                                s1_arg(lat)?,
                                LevelZeroArg::Buffer(&self.s1_scale_bufs[*scales_idx]),
                                s1_arg(output)?,
                            ],
                            gc,
                            gs,
                        )?;
                    }
                    UnifiedFpnOp::Head {
                        spec,
                        kern,
                        input,
                        w_idx,
                        b_idx,
                        act_scale_idx,
                        output_index,
                    } => {
                        let (gc, gs) = level_zero_cnn_dispatch_dims(spec);
                        let out_buf = if *output_index == 0 {
                            &self.p3_buf
                        } else {
                            &self.p4_buf
                        };
                        if let Some(sc_idx) = act_scale_idx {
                            gb.add_dispatch(
                                kern,
                                &[
                                    s1_arg(input)?,
                                    LevelZeroArg::Buffer(&self.s1_weight_bufs[*w_idx]),
                                    LevelZeroArg::Buffer(&self.s1_weight_bufs[*b_idx]),
                                    LevelZeroArg::Buffer(&self.s1_scale_bufs[*sc_idx]),
                                    LevelZeroArg::Buffer(out_buf),
                                ],
                                gc,
                                gs,
                            )?;
                        } else {
                            gb.add_dispatch(
                                kern,
                                &[
                                    s1_arg(input)?,
                                    LevelZeroArg::Buffer(&self.s1_weight_bufs[*w_idx]),
                                    LevelZeroArg::Buffer(&self.s1_weight_bufs[*b_idx]),
                                    LevelZeroArg::Buffer(out_buf),
                                ],
                                gc,
                                gs,
                            )?;
                        }
                    }
                }
            }

            // Stage 1 -> FpnPeakExtract (single workgroup directly on GPU!)
            gb.add_barrier()?;
            let (pgc, pgs) = level_zero_cnn_dispatch_dims(&self.peak_spec);
            gb.add_dispatch(
                &self.peak_kern,
                &[
                    LevelZeroArg::Buffer(&self.p3_buf),
                    LevelZeroArg::Buffer(&self.p4_buf),
                    LevelZeroArg::Buffer(&self.priors_buf),
                    LevelZeroArg::Buffer(&self.peak_params_buf),
                    LevelZeroArg::Buffer(&self.proposals_buf),
                    LevelZeroArg::Buffer(&self.h_inv_buf),
                    LevelZeroArg::Buffer(&self.active_count_buf),
                ],
                pgc,
                pgs,
            )?;
        }

        // Optional BayerRg8ToNv12 runs alongside / before Stage 2 using the exact same Bayer USM buffer!
        if let Some(nv12) = nv12_target {
            if need_barrier {
                gb.add_barrier()?;
            }
            need_barrier = true;
            let (ngc, ngs) =
                l0_bayer_rg8_to_nv12_dispatch_dims(self.stats.frame_width, self.stats.frame_height);
            match nv12 {
                Nv12OutputTarget::Usm => {
                    let y_b = self
                        .nv12_y_buf
                        .as_ref()
                        .ok_or_else(|| anyhow!("missing USM NV12 Y buffer"))?;
                    let uv_b = self
                        .nv12_uv_buf
                        .as_ref()
                        .ok_or_else(|| anyhow!("missing USM NV12 UV buffer"))?;
                    gb.add_dispatch(
                        &self.nv12_kern,
                        &[
                            LevelZeroArg::Buffer(curr_buf),
                            LevelZeroArg::Buffer(y_b),
                            LevelZeroArg::Buffer(uv_b),
                            LevelZeroArg::U32(src_width_u32),
                            LevelZeroArg::U32(src_height_u32),
                            LevelZeroArg::U32(src_width_u32),
                            LevelZeroArg::U32(src_width_u32),
                            LevelZeroArg::U32(src_width_u32),
                            LevelZeroArg::U32(0),
                        ],
                        ngc,
                        ngs,
                    )?;
                }
                Nv12OutputTarget::Dmabuf(ext, desc) => {
                    gb.add_dispatch(
                        &self.nv12_kern,
                        &[
                            LevelZeroArg::Buffer(curr_buf),
                            LevelZeroArg::BufferOffset(ext.buffer(), desc.offset_y),
                            LevelZeroArg::BufferOffset(ext.buffer(), desc.offset_uv),
                            LevelZeroArg::U32(src_width_u32),
                            LevelZeroArg::U32(src_height_u32),
                            LevelZeroArg::U32(src_width_u32),
                            LevelZeroArg::U32(u32::try_from(desc.stride_y)?),
                            LevelZeroArg::U32(u32::try_from(desc.stride_uv)?),
                            LevelZeroArg::U32(u32::from(desc.tile_y)),
                        ],
                        ngc,
                        ngs,
                    )?;
                }
            }
        }

        // WarpProjectiveCropBayerRg8 -> Stage 2 PatchKeypointNet
        if need_barrier {
            gb.add_barrier()?;
        }
        let (wgc, wgs) = l0_warp_projective_crop_bayer_rg8_dispatch_dims(
            self.stats.patch_size,
            self.stats.patch_size,
            bu,
        );
        gb.add_dispatch(
            &self.warp_kern,
            &[
                LevelZeroArg::Buffer(curr_buf),
                LevelZeroArg::Buffer(prev_buf),
                LevelZeroArg::Buffer(&self.h_inv_buf),
                LevelZeroArg::Buffer(&self.crops_buf),
                LevelZeroArg::U32(bu),
                LevelZeroArg::U32(src_width_u32),
                LevelZeroArg::U32(src_height_u32),
                LevelZeroArg::U32(src_width_u32),
            ],
            wgc,
            wgs,
        )?;

        let s2_arg = |name: &str| -> anyhow::Result<LevelZeroArg<'_>> {
            if name == self.s2_input_name {
                Ok(LevelZeroArg::Buffer(&self.crops_buf))
            } else {
                let off = *self
                    .s2_offsets
                    .get(name)
                    .ok_or_else(|| anyhow!("missing Stage 2 arena offset for {name}"))?;
                Ok(LevelZeroArg::BufferOffset(&self.s2_arena_buf, off))
            }
        };
        for op in &self.s2_ops {
            gb.add_barrier()?;
            match op {
                CompiledOp::Conv {
                    spec,
                    kern,
                    input,
                    residual,
                    output,
                    w_idx,
                    b_idx,
                } => {
                    let (gc, gs) = level_zero_dispatch_dims(spec, bu);
                    if let Some(res_name) = residual {
                        gb.add_dispatch(
                            kern,
                            &[
                                s2_arg(input)?,
                                LevelZeroArg::Buffer(&self.s2_weight_bufs[*w_idx]),
                                LevelZeroArg::Buffer(&self.s2_weight_bufs[*b_idx]),
                                s2_arg(res_name)?,
                                s2_arg(output)?,
                                LevelZeroArg::U32(bu),
                            ],
                            gc,
                            gs,
                        )?;
                    } else {
                        gb.add_dispatch(
                            kern,
                            &[
                                s2_arg(input)?,
                                LevelZeroArg::Buffer(&self.s2_weight_bufs[*w_idx]),
                                LevelZeroArg::Buffer(&self.s2_weight_bufs[*b_idx]),
                                s2_arg(output)?,
                                LevelZeroArg::U32(bu),
                            ],
                            gc,
                            gs,
                        )?;
                    }
                }
                CompiledOp::UpsampleAdd {
                    spec,
                    kern,
                    low,
                    lat,
                    output,
                } => {
                    let (gc, gs) = level_zero_dispatch_dims(spec, bu);
                    gb.add_dispatch(
                        kern,
                        &[
                            s2_arg(low)?,
                            s2_arg(lat)?,
                            s2_arg(output)?,
                            LevelZeroArg::U32(bu),
                        ],
                        gc,
                        gs,
                    )?;
                }
                CompiledOp::CoordAttn {
                    kern,
                    group_count,
                    group_size,
                    input,
                    output,
                    ws_idx,
                    bs_idx,
                    wh_idx,
                    bh_idx,
                    ww_idx,
                    bw_idx,
                } => {
                    gb.add_dispatch(
                        kern,
                        &[
                            s2_arg(input)?,
                            LevelZeroArg::Buffer(&self.s2_weight_bufs[*ws_idx]),
                            LevelZeroArg::Buffer(&self.s2_weight_bufs[*bs_idx]),
                            LevelZeroArg::Buffer(&self.s2_weight_bufs[*wh_idx]),
                            LevelZeroArg::Buffer(&self.s2_weight_bufs[*bh_idx]),
                            LevelZeroArg::Buffer(&self.s2_weight_bufs[*ww_idx]),
                            LevelZeroArg::Buffer(&self.s2_weight_bufs[*bw_idx]),
                            s2_arg(output)?,
                            LevelZeroArg::U32(bu),
                        ],
                        *group_count,
                        *group_size,
                    )?;
                }
                CompiledOp::Dsnt { spec, kern, logits } => {
                    let (gc, gs) = level_zero_dispatch_dims(spec, bu);
                    gb.add_dispatch(
                        kern,
                        &[
                            s2_arg(logits)?,
                            LevelZeroArg::Buffer(&self.corners_buf),
                            LevelZeroArg::Buffer(&self.var_buf),
                            LevelZeroArg::U32(bu),
                        ],
                        gc,
                        gs,
                    )?;
                }
                CompiledOp::GapGmpMlp {
                    spec,
                    kern,
                    input,
                    w1_idx,
                    b1_idx,
                    w2_idx,
                    b2_idx,
                } => {
                    let (gc, gs) = level_zero_dispatch_dims(spec, bu);
                    gb.add_dispatch(
                        kern,
                        &[
                            s2_arg(input)?,
                            LevelZeroArg::Buffer(&self.s2_weight_bufs[*w1_idx]),
                            LevelZeroArg::Buffer(&self.s2_weight_bufs[*b1_idx]),
                            LevelZeroArg::Buffer(&self.s2_weight_bufs[*w2_idx]),
                            LevelZeroArg::Buffer(&self.s2_weight_bufs[*b2_idx]),
                            LevelZeroArg::Buffer(&self.sem_buf),
                            LevelZeroArg::U32(bu),
                        ],
                        gc,
                        gs,
                    )?;
                }
                CompiledOp::MaskedPoolMlp {
                    kern,
                    group_count,
                    group_size,
                    s16_input,
                    f8_input,
                    f4_input,
                    w1_idx,
                    b1_idx,
                    w2_idx,
                    b2_idx,
                } => {
                    if let Some(f4_name) = f4_input {
                        gb.add_dispatch(
                            kern,
                            &[
                                s2_arg(s16_input)?,
                                s2_arg(f8_input)?,
                                s2_arg(f4_name)?,
                                LevelZeroArg::Buffer(&self.corners_buf),
                                LevelZeroArg::Buffer(&self.s2_weight_bufs[*w1_idx]),
                                LevelZeroArg::Buffer(&self.s2_weight_bufs[*b1_idx]),
                                LevelZeroArg::Buffer(&self.s2_weight_bufs[*w2_idx]),
                                LevelZeroArg::Buffer(&self.s2_weight_bufs[*b2_idx]),
                                LevelZeroArg::Buffer(&self.sem_buf),
                                LevelZeroArg::U32(bu),
                            ],
                            *group_count,
                            *group_size,
                        )?;
                    } else {
                        gb.add_dispatch(
                            kern,
                            &[
                                s2_arg(s16_input)?,
                                s2_arg(f8_input)?,
                                LevelZeroArg::Buffer(&self.corners_buf),
                                LevelZeroArg::Buffer(&self.s2_weight_bufs[*w1_idx]),
                                LevelZeroArg::Buffer(&self.s2_weight_bufs[*b1_idx]),
                                LevelZeroArg::Buffer(&self.s2_weight_bufs[*w2_idx]),
                                LevelZeroArg::Buffer(&self.s2_weight_bufs[*b2_idx]),
                                LevelZeroArg::Buffer(&self.sem_buf),
                                LevelZeroArg::U32(bu),
                            ],
                            *group_count,
                            *group_size,
                        )?;
                    }
                }
            }
        }
        gb.finish()
    }

    /// Returns a cloned handle to the underlying [`LevelZeroRuntime`].
    #[must_use]
    pub fn runtime(&self) -> LevelZeroRuntime {
        self.rt.clone()
    }

    /// Returns compiled session metadata.
    #[must_use]
    pub const fn stats(&self) -> &UnifiedVisionL0Stats {
        &self.stats
    }

    /// Resets the temporal raw `BayerRG8` ping-pong frame buffer.
    pub fn reset_temporal(&mut self) {
        self.stream_has_prev = false;
        self.stream_next_slot = 0;
    }

    /// Updates runtime `FpnPeakExtract` confidence & NMS thresholds without recompiling graphs.
    pub fn update_thresholds(&mut self, router_conf: f32, nms_iou: f32) -> anyhow::Result<()> {
        self.config.router_conf = router_conf;
        self.config.nms_iou = nms_iou;
        let conf_clamped = router_conf.clamp(1e-4, 1.0 - 1e-4);
        let logit_thr = (conf_clamped / (1.0 - conf_clamped)).ln();
        let params = [
            0.0_f32,
            logit_thr,
            nms_iou,
            self.config.prior_priority,
            1.0 / self.stats.letterbox_scale,
            self.stats.frame_width as f32,
            self.stats.frame_height as f32,
            self.config.crop_scale,
            self.config.min_crop_side,
            self.config.max_crop_side,
        ];
        self.peak_params_buf.write_f32(&params)
    }

    /// Attaches external `DMA-BUF` NV12 surface targets (e.g. from VA-API) and pre-records
    /// single-submit Discovery and Tracked graphs that write `BayerRg8ToNv12` directly into each
    /// `DMA-BUF` slot inside the exact same Level Zero submission as detection.
    pub fn attach_nv12_dmabuf_targets(
        &mut self,
        targets: &[Nv12DmabufTarget],
    ) -> anyhow::Result<()> {
        self.dmabuf_mems.clear();
        self.graphs_discovery_dmabuf.clear();
        self.graphs_tracked_dmabuf.clear();
        for t in targets {
            t.validate(self.stats.frame_width, self.stats.frame_height)?;
            let ext = self.rt.import_dmabuf(t.fd, t.byte_len)?;
            let d0 = self.record_graph(0, true, Some(Nv12OutputTarget::Dmabuf(&ext, *t)))?;
            let d1 = self.record_graph(1, true, Some(Nv12OutputTarget::Dmabuf(&ext, *t)))?;
            let t0 = self.record_graph(0, false, Some(Nv12OutputTarget::Dmabuf(&ext, *t)))?;
            let t1 = self.record_graph(1, false, Some(Nv12OutputTarget::Dmabuf(&ext, *t)))?;
            self.dmabuf_mems.push(ext);
            self.graphs_discovery_dmabuf.push([d0, d1]);
            self.graphs_tracked_dmabuf.push([t0, t1]);
        }
        Ok(())
    }

    /// Calibrates Stage 1 `dp4a` INT8 activation scales from a real raw `BayerRG8` frame.
    /// No-op when `router_precision != Int8Dp4a`.
    pub fn calibrate_bayer(&mut self, bayer: &[u8]) -> anyhow::Result<()> {
        let expected = self.stats.frame_width * self.stats.frame_height;
        ensure!(
            bayer.len() == expected,
            "calibrate_bayer byte len {} != {}x{} ({expected})",
            bayer.len(),
            self.stats.frame_width,
            self.stats.frame_height
        );
        if self.s1_dp4a_scales.is_none() {
            return Ok(());
        }
        let bgr =
            reference_bayer_rg8_to_bgr(bayer, self.stats.frame_width, self.stats.frame_height);
        let (cal_rgb, ch, cw) = extract_calibration_nchw_from_bgr(
            &bgr,
            self.stats.frame_height,
            self.stats.frame_width,
            self.stats.model_height,
            self.stats.model_width,
            self.config.pad_value,
        );
        let max_map = calibrate_fpn_tensor_max_nchw(&self.parsed_fpn, &cal_rgb, ch, cw);
        self.apply_s1_dp4a_scales(&max_map, 1.05)
    }

    /// Loads exported QAT activation scales (`quant_scales.json`) into Stage 1's `dp4a` INT8
    /// scale buffers in-place. Returns the number of matched conv layers (`0` for FP16/FP32).
    pub fn load_quant_scales_json(&mut self, path: impl AsRef<Path>) -> anyhow::Result<usize> {
        if self.s1_dp4a_scales.is_none() {
            return Ok(0);
        }
        let (max_map, matched) = load_fpn_quant_scales_json(&self.parsed_fpn, path.as_ref())?;
        self.apply_s1_dp4a_scales(&max_map, 1.0)?;
        Ok(matched)
    }

    fn apply_s1_dp4a_scales(
        &mut self,
        max_map: &HashMap<String, f32>,
        headroom: f32,
    ) -> anyhow::Result<()> {
        let Some(ref binding) = self.s1_dp4a_scales else {
            return Ok(());
        };
        let get_max = |name: &str| -> f32 {
            (max_map.get(name).copied().unwrap_or(8.0) * headroom).max(1e-3)
        };
        self.s1_scale_bufs[binding.stem_inv_buf_idx]
            .write_f32(&[255.0_f32 / get_max(&binding.stem_out_name)])?;
        for cb in &binding.conv_bindings {
            let in_sc = get_max(&cb.in_name) / 255.0_f32;
            let mut sc_out = vec![0.0_f32; cb.w_scale.len().div_ceil(16) * 16];
            for (c, &ws) in cb.w_scale.iter().enumerate() {
                sc_out[c] = in_sc * ws;
            }
            self.s1_scale_bufs[cb.scale_out_buf_idx].write_f32(&sc_out)?;
            self.s1_scale_bufs[cb.inv_out_buf_idx]
                .write_f32(&[255.0_f32 / get_max(&cb.out_name)])?;
            if let (Some(r_name), Some(rs_idx)) = (&cb.res_name, cb.res_scale_buf_idx) {
                self.s1_scale_bufs[rs_idx].write_f32(&[get_max(r_name) / 255.0_f32])?;
            }
        }
        for ub in &binding.upsample_bindings {
            let scales = [
                get_max(&ub.low_name) / 255.0_f32,
                get_max(&ub.lat_name) / 255.0_f32,
                255.0_f32 / get_max(&ub.out_name),
            ];
            self.s1_scale_bufs[ub.scales_buf_idx].write_f32(&scales)?;
        }
        for (in_name, idx) in &binding.head_bindings {
            self.s1_scale_bufs[*idx].write_f32(&[get_max(in_name) / 255.0_f32])?;
        }
        Ok(())
    }

    /// Uploads a raw `BayerRG8` frame into the ping-pong USM buffer without running inference.
    pub fn record_bayer_only(&mut self, bayer: &[u8]) -> anyhow::Result<()> {
        let _ = self.upload_bayer_ping_pong(bayer)?;
        Ok(())
    }

    fn upload_bayer_ping_pong(&mut self, bayer: &[u8]) -> anyhow::Result<usize> {
        let expected = self.stats.frame_width * self.stats.frame_height;
        ensure!(
            bayer.len() == expected,
            "BayerRG8 frame byte len {} != {}x{} ({expected})",
            bayer.len(),
            self.stats.frame_width,
            self.stats.frame_height
        );
        if self.stream_has_prev {
            let slot = self.stream_next_slot;
            if slot == 0 {
                self.bayer_a.write_bytes(bayer)?;
            } else {
                self.bayer_b.write_bytes(bayer)?;
            }
            self.stream_next_slot = 1 - slot;
            Ok(slot)
        } else {
            self.bayer_a.write_bytes(bayer)?;
            self.bayer_b.write_bytes(bayer)?;
            self.stream_has_prev = true;
            self.stream_next_slot = 1;
            Ok(0)
        }
    }

    /// Executes the single-submit unified GPU graph on a raw `BayerRG8` frame (`width × height`):
    /// - When `run_router || priors.is_empty()`: runs **Full Discovery** (`BayerRg8LetterboxStem
    ///   → ProposalFpnNet → FpnPeakExtract → WarpProjectiveCropBayerRg8 → PatchKeypointNet` +
    ///   optional USM `BayerRg8ToNv12`) in ONE Level Zero submit!
    /// - Otherwise: runs **Tracked Steady-State** (`WarpProjectiveCropBayerRg8 → PatchKeypointNet`
    ///   + optional USM `BayerRg8ToNv12`) in ONE Level Zero submit!
    pub fn infer_bayer(
        &mut self,
        bayer: &[u8],
        priors: &[[f32; 4]],
        run_router: bool,
        run_nv12: bool,
    ) -> anyhow::Result<UnifiedVisionOutput<'_>> {
        self.infer_bayer_with_homographies(bayer, priors, &[], run_router, run_nv12)
    }

    /// Executes the single-submit unified GPU graph on a raw `BayerRG8` frame with optional
    /// per-prior 3×3 inverse projective homographies (`patch_px -> src_px`) used on tracked
    /// steady-state frames. Any entry with `None` (or beyond `prior_h_invs.len()`) falls back to
    /// the standard axis-aligned crop derived from `priors[k]`.
    pub fn infer_bayer_with_homographies(
        &mut self,
        bayer: &[u8],
        priors: &[[f32; 4]],
        prior_h_invs: &[Option<[f32; 9]>],
        run_router: bool,
        run_nv12: bool,
    ) -> anyhow::Result<UnifiedVisionOutput<'_>> {
        if run_nv12 {
            ensure!(
                self.graphs_discovery_nv12.is_some(),
                "run_nv12=true requested, but session was created with enable_nv12=false"
            );
        }
        let slot = self.upload_bayer_ping_pong(bayer)?;
        let need_router = run_router || priors.is_empty();
        let active_override = self.prepare_inputs(priors, prior_h_invs, need_router)?;
        let gpu_ns = match (need_router, run_nv12) {
            (true, false) => self.graphs_discovery[slot].replay_timed_gpu_ns()?,
            (true, true) => self
                .graphs_discovery_nv12
                .as_mut()
                .ok_or_else(|| anyhow!("missing discovery NV12 graph"))?[slot]
                .replay_timed_gpu_ns()?,
            (false, false) => self.graphs_tracked[slot].replay_timed_gpu_ns()?,
            (false, true) => self
                .graphs_tracked_nv12
                .as_mut()
                .ok_or_else(|| anyhow!("missing tracked NV12 graph"))?[slot]
                .replay_timed_gpu_ns()?,
        };
        Ok(self.read_outputs(active_override, run_nv12, gpu_ns))
    }

    /// Executes the single-submit unified GPU graph on a raw `BayerRG8` frame AND writes
    /// `BayerRg8ToNv12` directly into the attached `DMA-BUF` surface at `dmabuf_slot` in the
    /// exact same Level Zero submission!
    pub fn infer_bayer_to_dmabuf(
        &mut self,
        bayer: &[u8],
        priors: &[[f32; 4]],
        run_router: bool,
        dmabuf_slot: usize,
    ) -> anyhow::Result<UnifiedVisionOutput<'_>> {
        self.infer_bayer_with_homographies_to_dmabuf(bayer, priors, &[], run_router, dmabuf_slot)
    }

    /// Single-submit unified GPU graph with optional per-prior 3×3 inverse projective
    /// homographies and zero-copy VA-API `DMA-BUF` NV12 write.
    pub fn infer_bayer_with_homographies_to_dmabuf(
        &mut self,
        bayer: &[u8],
        priors: &[[f32; 4]],
        prior_h_invs: &[Option<[f32; 9]>],
        run_router: bool,
        dmabuf_slot: usize,
    ) -> anyhow::Result<UnifiedVisionOutput<'_>> {
        ensure!(
            dmabuf_slot < self.graphs_discovery_dmabuf.len(),
            "DMA-BUF slot {dmabuf_slot} out of range (attached={})",
            self.graphs_discovery_dmabuf.len()
        );
        let slot = self.upload_bayer_ping_pong(bayer)?;
        let need_router = run_router || priors.is_empty();
        let active_override = self.prepare_inputs(priors, prior_h_invs, need_router)?;
        let gpu_ns = if need_router {
            self.graphs_discovery_dmabuf[dmabuf_slot][slot].replay_timed_gpu_ns()?
        } else {
            self.graphs_tracked_dmabuf[dmabuf_slot][slot].replay_timed_gpu_ns()?
        };
        Ok(self.read_outputs(active_override, false, gpu_ns))
    }

    /// Re-runs only the tracked Stage-2 graph (`WarpProjectiveCropBayerRg8 → PatchKeypointNet`)
    /// on the most recently uploaded Bayer frame pair `(I_t, I_{t-1})` with updated priors /
    /// homographies, without re-uploading pixels, modifying `I_{t-1}`, or rewriting NV12.
    pub fn re_infer_last_bayer_with_homographies(
        &mut self,
        priors: &[[f32; 4]],
        prior_h_invs: &[Option<[f32; 9]>],
    ) -> anyhow::Result<UnifiedVisionOutput<'_>> {
        ensure!(
            self.stream_has_prev,
            "re_infer_last_bayer_with_homographies called before any frame was uploaded"
        );
        ensure!(
            !priors.is_empty(),
            "re_infer_last_bayer_with_homographies requires at least one prior box"
        );
        let last_slot = 1 - self.stream_next_slot;
        let active_override = self.prepare_inputs(priors, prior_h_invs, false)?;
        let gpu_ns = self.graphs_tracked[last_slot].replay_timed_gpu_ns()?;
        Ok(self.read_outputs(active_override, false, gpu_ns))
    }

    /// Zero-copy read access to raw Stage 1 `P3` and `P4` slices from the most recent discovery run.
    #[must_use]
    pub fn last_fpn_slices(&self) -> (&[f32], &[f32]) {
        let p3_len = self.stats.p3_shape[0] * self.stats.p3_shape[1] * self.stats.p3_shape[2];
        let p4_len = self.stats.p4_shape[0] * self.stats.p4_shape[1] * self.stats.p4_shape[2];
        (
            &self.p3_buf.as_f32_slice()[..p3_len],
            &self.p4_buf.as_f32_slice()[..p4_len],
        )
    }

    fn prepare_inputs(
        &mut self,
        priors: &[[f32; 4]],
        prior_h_invs: &[Option<[f32; 9]>],
        need_router: bool,
    ) -> anyhow::Result<Option<usize>> {
        let max_k = self.stats.max_batch;
        let num_priors = priors.len().min(max_k);
        if need_router {
            if num_priors > 0 {
                let mut flat = [0.0_f32; 64 * 4];
                for (i, b) in priors.iter().take(num_priors).enumerate() {
                    flat[i * 4..i * 4 + 4].copy_from_slice(b);
                }
                self.priors_buf.write_f32(&flat[..num_priors * 4])?;
            }
            self.peak_params_buf.write_f32(&[num_priors as f32])?;
            Ok(None)
        } else {
            let p_f = self.stats.patch_size as f32;
            let mut h_flat = vec![0.0_f32; max_k * 18];
            let mut p_flat = vec![0.0_f32; max_k * 5];
            for (k, &[x1, y1, x2, y2]) in priors.iter().take(num_priors).enumerate() {
                let h9 = if let Some(custom) = prior_h_invs.get(k).copied().flatten() {
                    custom
                } else {
                    let cx = f32::midpoint(x1, x2);
                    let cy = f32::midpoint(y1, y2);
                    let side = ((x2 - x1).max(y2 - y1) * self.config.crop_scale)
                        .clamp(self.config.min_crop_side, self.config.max_crop_side);
                    let inv_s = side / p_f;
                    let origin_x = cx - 0.5 * side;
                    let origin_y = cy - 0.5 * side;
                    [inv_s, 0.0, origin_x, 0.0, inv_s, origin_y, 0.0, 0.0, 1.0]
                };
                h_flat[k * 18..k * 18 + 9].copy_from_slice(&h9);
                h_flat[k * 18 + 9..k * 18 + 18].copy_from_slice(&h9);
                p_flat[k * 5..k * 5 + 5].copy_from_slice(&[
                    x1,
                    y1,
                    x2,
                    y2,
                    self.config.prior_priority,
                ]);
            }
            let id9 = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
            for k in num_priors..max_k {
                h_flat[k * 18..k * 18 + 9].copy_from_slice(&id9);
                h_flat[k * 18 + 9..k * 18 + 18].copy_from_slice(&id9);
            }
            self.h_inv_buf.write_f32(&h_flat)?;
            self.proposals_buf.write_f32(&p_flat)?;
            Ok(Some(num_priors))
        }
    }

    fn read_outputs(
        &self,
        active_override: Option<usize>,
        run_nv12: bool,
        gpu_ns: Option<u64>,
    ) -> UnifiedVisionOutput<'_> {
        let active_k = active_override
            .unwrap_or_else(|| self.active_count_buf.as_u32_slice()[0] as usize)
            .min(self.stats.max_batch);
        let p_f = self.stats.patch_size as f32;
        let props_raw = self.proposals_buf.as_f32_slice();
        let h_raw = self.h_inv_buf.as_f32_slice();
        let c_raw = self.corners_buf.as_f32_slice();
        let v_raw = self.var_buf.as_f32_slice();
        let s_raw = self.sem_buf.as_f32_slice();
        let num_kp = self.stats.num_keypoints;
        let kp_floats = num_kp * 2;
        let sem_dim = self.stats.sem_dim;

        let mut boxes = Vec::with_capacity(active_k);
        let mut scores = Vec::with_capacity(active_k);
        let mut inv_transforms = Vec::with_capacity(active_k);
        let mut inv_homographies = Vec::with_capacity(active_k);
        let mut corners = Vec::with_capacity(active_k);
        let mut var = Vec::with_capacity(active_k);
        let mut keypoints = Vec::with_capacity(active_k);
        let mut keypoint_var = Vec::with_capacity(active_k);
        let mut sem = Vec::with_capacity(active_k);

        for k in 0..active_k {
            let po = k * 5;
            boxes.push([
                props_raw[po],
                props_raw[po + 1],
                props_raw[po + 2],
                props_raw[po + 3],
            ]);
            scores.push(props_raw[po + 4]);
            let ho = k * 18;
            let h9 = [
                h_raw[ho],
                h_raw[ho + 1],
                h_raw[ho + 2],
                h_raw[ho + 3],
                h_raw[ho + 4],
                h_raw[ho + 5],
                h_raw[ho + 6],
                h_raw[ho + 7],
                h_raw[ho + 8],
            ];
            let w_center = (h9[6] * 0.5 * p_f + h9[7] * 0.5 * p_f + h9[8])
                .abs()
                .max(1e-6);
            let scale_x = h9[0].hypot(h9[3]) / w_center;
            let scale_y = h9[1].hypot(h9[4]) / w_center;
            let side = f32::midpoint(scale_x, scale_y) * p_f;
            inv_transforms.push(([h9[0], h9[1], h9[2], h9[3], h9[4], h9[5]], side));
            inv_homographies.push(h9);

            let co = k * kp_floats;
            corners.push([
                [c_raw[co], c_raw[co + 1]],
                [c_raw[co + 2], c_raw[co + 3]],
                [c_raw[co + 4], c_raw[co + 5]],
                [c_raw[co + 6], c_raw[co + 7]],
            ]);
            var.push([
                [v_raw[co], v_raw[co + 1]],
                [v_raw[co + 2], v_raw[co + 3]],
                [v_raw[co + 4], v_raw[co + 5]],
                [v_raw[co + 6], v_raw[co + 7]],
            ]);
            let mut kps = Vec::with_capacity(num_kp);
            let mut kvs = Vec::with_capacity(num_kp);
            for j in 0..num_kp {
                kps.push([c_raw[co + j * 2], c_raw[co + j * 2 + 1]]);
                kvs.push([v_raw[co + j * 2], v_raw[co + j * 2 + 1]]);
            }
            keypoints.push(kps);
            keypoint_var.push(kvs);
            sem.push(s_raw[k * sem_dim..(k + 1) * sem_dim].to_vec());
        }

        let nv12 = if run_nv12 {
            let y_len = self.stats.frame_width * self.stats.frame_height;
            let uv_len = self.stats.frame_width * (self.stats.frame_height / 2);
            match (&self.nv12_y_buf, &self.nv12_uv_buf) {
                (Some(y), Some(uv)) => Some((&y.as_slice()[..y_len], &uv.as_slice()[..uv_len])),
                _ => None,
            }
        } else {
            None
        };

        UnifiedVisionOutput {
            boxes,
            scores,
            inv_transforms,
            inv_homographies,
            corners,
            var,
            keypoints,
            keypoint_var,
            sem,
            nv12,
            gpu_ns,
        }
    }
}

enum Nv12OutputTarget<'a> {
    Usm,
    Dmabuf(&'a LevelZeroExternalMemory, Nv12DmabufTarget),
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn masked_pool_opencl_emitter_produces_valid_kernel() {
        let target = nuc_target().expect("nuc-iris-xe preset");
        let (src, entry, wg) = emit_l0_masked_pool_corner_pool_mlp(
            &target,
            96,
            4,
            4,
            64,
            8,
            8,
            None,
            4,
            4,
            128,
            15,
            VisionDType::F16,
        );
        assert!(src.contains(&entry));
        assert!(src.contains("cl_khr_fp16"));
        assert!(src.contains("s_mask[64]"));
        assert!(src.contains("s_feat[320]"));
        assert_eq!(wg, 128);

        let (src_rune, entry_rune, wg_rune) = emit_l0_masked_pool_corner_pool_mlp(
            &target,
            96,
            4,
            4,
            64,
            8,
            8,
            None,
            6,
            5,
            128,
            14,
            VisionDType::F16,
        );
        assert!(src_rune.contains(&entry_rune));
        assert!(entry_rune.contains("_k6m5_"));
        assert!(src_rune.contains("b * 12u"));
        assert!(src_rune.contains("kp < 5u"));
        assert_eq!(wg_rune, 128);

        let (src_ms, entry_ms, wg_ms) = emit_l0_masked_pool_corner_pool_mlp(
            &target,
            96,
            4,
            4,
            64,
            8,
            8,
            Some((48, 16, 16)),
            4,
            4,
            128,
            25,
            VisionDType::F16,
        );
        assert!(src_ms.contains(&entry_ms));
        assert!(src_ms.contains("s_mask4[256]"));
        assert!(src_ms.contains("s_feat[416]"));
        assert_eq!(wg_ms, 256);

        let (src_ca, entry_ca, wg_ca) =
            emit_l0_coord_attn(&target, 48, 16, 16, 16, VisionDType::F16);
        assert!(src_ca.contains(&entry_ca));
        assert!(src_ca.contains("s_xh[768]"));
        assert!(src_ca.contains("tanh("));
        assert_eq!(wg_ca, 256);
    }

    #[test]
    fn bgr_to_nv12_session_live_parity_when_available() {
        if !LevelZeroRuntime::is_available() || crate::find_opencl_spirv_compiler().is_none() {
            return;
        }
        let (w, h) = (320usize, 240usize);
        let mut sess = BgrToNv12L0Session::new(w, h).expect("BgrToNv12L0Session::new");
        let bgr: Vec<u8> = (0..w * h * 3)
            .map(|i| ((i.wrapping_mul(37) ^ (i >> 3)) & 0xff) as u8)
            .collect();
        let (y, uv) = sess.convert(&bgr).expect("convert");
        let (ref_y, ref_uv) =
            crate::reference_bgr_to_nv12_f64(&bgr, w, h, w * 3, w).expect("ref nv12");
        assert_eq!(y.len(), ref_y.len());
        assert_eq!(uv.len(), ref_uv.len());
        let max_y = y
            .iter()
            .zip(&ref_y)
            .map(|(&a, &b)| a.abs_diff(b))
            .max()
            .unwrap_or(0);
        let max_uv = uv
            .iter()
            .zip(&ref_uv)
            .map(|(&a, &b)| a.abs_diff(b))
            .max()
            .unwrap_or(0);
        assert!(max_y <= 1, "Y plane max diff {max_y}");
        assert!(max_uv <= 1, "UV plane max diff {max_uv}");
    }

    #[test]
    fn bayer_rg8_to_nv12_session_live_parity_when_available() {
        if !LevelZeroRuntime::is_available() || crate::find_opencl_spirv_compiler().is_none() {
            return;
        }
        let (w, h) = (320usize, 240usize);
        let mut sess = BayerRg8ToNv12L0Session::new(w, h).expect("BayerRg8ToNv12L0Session::new");
        let bayer: Vec<u8> = (0..w * h)
            .map(|i| ((i.wrapping_mul(53) ^ (i >> 4)) & 0xff) as u8)
            .collect();
        let (y, uv) = sess.convert(&bayer).expect("convert bayer");
        let ref_bgr = reference_bayer_rg8_to_bgr(&bayer, w, h);
        let (ref_y, ref_uv) =
            crate::reference_bgr_to_nv12_f64(&ref_bgr, w, h, w * 3, w).expect("ref nv12");
        assert_eq!(y.len(), ref_y.len());
        assert_eq!(uv.len(), ref_uv.len());
        let max_y = y
            .iter()
            .zip(&ref_y)
            .map(|(&a, &b)| a.abs_diff(b))
            .max()
            .unwrap_or(0);
        let max_uv = uv
            .iter()
            .zip(&ref_uv)
            .map(|(&a, &b)| a.abs_diff(b))
            .max()
            .unwrap_or(0);
        assert!(max_y <= 1, "Bayer Y plane max diff {max_y}");
        assert!(max_uv <= 1, "Bayer UV plane max diff {max_uv}");
    }
}
