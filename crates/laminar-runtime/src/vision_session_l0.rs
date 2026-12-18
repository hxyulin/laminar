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
use laminar_core::{
    dsl::{
        VisionDType, VisionKernelSpec, emit_level_zero_vision, f32_to_f16_bits,
        level_zero_dispatch_dims, nchw_to_fsv16, pack_weights_oihw_to_fsv16,
    },
    target::TargetSpec,
};

use crate::{
    LevelZeroArg, LevelZeroBuffer, LevelZeroGraph, LevelZeroKernel, LevelZeroRuntime,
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
    /// v3 `MaskedPool`: `[GAP(s16), GMP(s16), CornerGaussAvg(fuse8), CornerGaussMax(fuse8)] -> MLP`.
    MaskedPoolMlp {
        s16_ch: usize,
        s16_h: usize,
        s16_w: usize,
        f8_ch: usize,
        f8_h: usize,
        f8_w: usize,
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
    /// Subpixel normalized corner coordinates `[active_k][4][2]` in `[0, 1]`.
    pub corners: Vec<[[f32; 2]; 4]>,
    /// Subpixel 2D spatial variance `[active_k][4][2]`.
    pub var: Vec<[[f32; 2]; 4]>,
    /// Semantic head logits `[active_k][sem_dim]` (15 for v2/v3, up to 17 for extended heads).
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
struct TensorShape {
    ch: usize,
    h: usize,
    w: usize,
}

enum ParsedOp {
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
    MaskedPoolMlp {
        s16_input: String,
        f8_input: String,
        s16_shape: TensorShape,
        f8_shape: TensorShape,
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
                ParsedOp::MaskedPoolMlp {
                    s16_input,
                    f8_input,
                    s16_shape,
                    f8_shape,
                    hidden,
                    out_dim,
                    w1_name,
                    b1_name,
                    w2_name,
                    b2_name,
                } => {
                    let (src, entry, wg) = emit_l0_masked_pool_corner_pool_mlp(
                        &target,
                        s16_shape.ch,
                        s16_shape.h,
                        s16_shape.w,
                        f8_shape.ch,
                        f8_shape.h,
                        f8_shape.w,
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
                    // Store MaskedPool MLP weights in FP32 (only ~170 KB) for crisp classification parity.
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
                CompiledOp::Dsnt { logits, .. } => {
                    last_use.insert(logits.clone(), step);
                }
                CompiledOp::GapGmpMlp { input, .. } => {
                    last_use.insert(input.clone(), step);
                }
                CompiledOp::MaskedPoolMlp {
                    s16_input,
                    f8_input,
                    ..
                } => {
                    last_use.insert(s16_input.clone(), step);
                    last_use.insert(f8_input.clone(), step);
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
        let corners_buf = rt.alloc_host(max_batch * 8 * 4)?;
        let var_buf = rt.alloc_host(max_batch * 8 * 4)?;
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
                        w1_idx,
                        b1_idx,
                        w2_idx,
                        b2_idx,
                    } => {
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

    /// Uploads a frame into the temporal ping-pong buffer without running Stage 2 (useful on
    /// empty frames when no proposals exist so the next frame has an accurate `I_{t-1}`).
    pub fn record_frame_only(&mut self, bgr_curr: &[u8]) -> anyhow::Result<()> {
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
        } else {
            self.frame_a.write_bytes(bgr_curr)?;
            self.frame_b.write_bytes(bgr_curr)?;
            self.stream_has_prev = true;
            self.stream_next_slot = 1;
        }
        Ok(())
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
        let corners_raw = self.corners_buf.read_f32(active_k * 8)?;
        let var_raw = self.var_buf.read_f32(active_k * 8)?;
        let sem_dim = self.stats.sem_dim;
        let sem_raw = self.sem_buf.read_f32(active_k * sem_dim)?;

        let mut corners = Vec::with_capacity(active_k);
        let mut var = Vec::with_capacity(active_k);
        let mut sem = Vec::with_capacity(active_k);

        for k in 0..active_k {
            let c = &corners_raw[k * 8..(k + 1) * 8];
            corners.push([[c[0], c[1]], [c[2], c[3]], [c[4], c[5]], [c[6], c[7]]]);
            let v = &var_raw[k * 8..(k + 1) * 8];
            var.push([[v[0], v[1]], [v[2], v[3]], [v[4], v[5]], [v[6], v[7]]]);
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
fn parse_keypoint_refiner_dag(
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
                let is_logits = !relu && residual_name.is_none() && kh == 1 && out_ch <= 8;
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
            "Gemm" => {
                gemm_nodes.push(idx);
            }
            _ => {}
        }
    }

    // Emit DSNT 2D soft-argmax right after the last conv / logits layer.
    let (logits_name, logits_sh) = dsnt_logits_tensor
        .ok_or_else(|| anyhow!("PatchKeypointNet ONNX missing DSNT logits conv"))?;
    let dsnt_spec = VisionKernelSpec::Dsnt2dSoftArgmax {
        num_keypoints: logits_sh.ch,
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
        4 => {
            // v3 MaskedPool: Concat([ReduceMean(s16), ReduceMax(s16), Div(ReduceSum(f8*M), clip), ReduceMax(f8*M)])
            let rm_i = *producer
                .get(&concat_n.inputs[0])
                .ok_or_else(|| anyhow!("missing MaskedPool ReduceMean producer"))?;
            let s16_name = onnx.nodes[rm_i].inputs[0].clone();
            let s16_sh = shapes
                .get(&s16_name)
                .ok_or_else(|| anyhow!("missing shape for MaskedPool s16 tensor {s16_name}"))?
                .clone();

            // Trace input 3 (ReduceMax(Mul(fuse8, exp_mask))) back to fuse8 tensor.
            let rmax_f8_i = *producer
                .get(&concat_n.inputs[3])
                .ok_or_else(|| anyhow!("missing MaskedPool masked ReduceMax producer"))?;
            let mul_i = *producer
                .get(&onnx.nodes[rmax_f8_i].inputs[0])
                .ok_or_else(|| anyhow!("missing MaskedPool masked Mul producer"))?;
            let mul_n = &onnx.nodes[mul_i];
            let f8_name = mul_n
                .inputs
                .iter()
                .find(|inp| shapes.contains_key(*inp))
                .ok_or_else(|| anyhow!("could not locate MaskedPool fuse8 feature tensor"))?
                .clone();
            let f8_sh = shapes[&f8_name].clone();

            ensure!(
                s16_sh.ch * 2 + f8_sh.ch * 2 == feat_dim,
                "MaskedPool feat_dim {feat_dim} != 2*{} + 2*{}",
                s16_sh.ch,
                f8_sh.ch
            );
            ops.push(ParsedOp::MaskedPoolMlp {
                s16_input: s16_name,
                f8_input: f8_name,
                s16_shape: s16_sh.clone(),
                f8_shape: f8_sh.clone(),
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
                hidden,
                out_dim,
            }
        }
        other => bail!("unsupported semantic head Concat arity {other} (expected 2 or 4)"),
    };

    Ok((ops, shapes, sem_head))
}

// ============================================================================
// Level Zero OpenCL-C Emitter for MaskedPool Corner-Gaussian Masked Pool + MLP
// ============================================================================

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::similar_names,
    reason = "emits fused MaskedPool GAP/GMP(s16) + corner-Gaussian masked pool(fuse8) + 2-layer MLP kernel"
)]
fn emit_l0_masked_pool_corner_pool_mlp(
    target: &TargetSpec,
    s16_ch: usize,
    s16_h: usize,
    s16_w: usize,
    f8_ch: usize,
    f8_h: usize,
    f8_w: usize,
    hidden: usize,
    out_dim: usize,
    dtype: VisionDType,
) -> (String, String, u32) {
    let s16_c16 = s16_ch.div_ceil(16);
    let f8_c16 = f8_ch.div_ceil(16);
    let s16_hw = s16_h * s16_w;
    let f8_hw = f8_h * f8_w;
    let feat_dim = s16_ch * 2 + f8_ch * 2;
    let wg = s16_ch
        .max(f8_ch)
        .max(f8_hw)
        .max(hidden)
        .max(out_dim)
        .next_power_of_two()
        .clamp(64, 256) as u32;
    let need_f16 = dtype == VisionDType::F16;
    let s_ty = if need_f16 { "half" } else { "float" };
    let entry = format!(
        "l0_masked_pool_c{s16_ch}x{s16_h}x{s16_w}_f{f8_ch}x{f8_h}x{f8_w}_h{hidden}_o{out_dim}_{}",
        dtype.label()
    );

    let mut out = String::with_capacity(4096);
    let _ = writeln!(
        out,
        "// Auto-generated by Laminar Level Zero MaskedPool Corner-Gaussian Pool + MLP Emitter\n\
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
             global const {s_ty}* restrict s16_data,\n\
             global const {s_ty}* restrict f8_data,\n\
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
             local float s_feat[{feat_dim}];\n\
             local float s_hid[{hidden}];\n\
             \n\
             uint b = get_group_id(0);\n\
             if (b >= batch) return;\n\
             uint tid = get_local_id(0);\n\
             \n\
             // 1. Compute 8x8 corner-centered Gaussian spatial mask from DSNT corners [b, 4, 2].\n\
             if (tid < F8_HW) {{\n\
                 uint cb = b * 8u;\n\
                 float x0 = corners_data[cb + 0u]; float y0 = corners_data[cb + 1u];\n\
                 float x1 = corners_data[cb + 2u]; float y1 = corners_data[cb + 3u];\n\
                 float x2 = corners_data[cb + 4u]; float y2 = corners_data[cb + 5u];\n\
                 float x3 = corners_data[cb + 6u]; float y3 = corners_data[cb + 7u];\n\
                 float cx = 0.25f * (x0 + x1 + x2 + x3);\n\
                 float cy = 0.25f * (y0 + y1 + y2 + y3);\n\
                 float min_x = fmin(fmin(x0, x1), fmin(x2, x3));\n\
                 float max_x = fmax(fmax(x0, x1), fmax(x2, x3));\n\
                 float min_y = fmin(fmin(y0, y1), fmin(y2, y3));\n\
                 float max_y = fmax(fmax(y0, y1), fmax(y2, y3));\n\
                 float sx = clamp((max_x - min_x) * 0.5f, 0.14f, 0.5f);\n\
                 float sy = clamp((max_y - min_y) * 0.5f, 0.14f, 0.5f);\n\
                 uint gy_i = tid / F8_W;\n\
                 uint gx_i = tid - gy_i * F8_W;\n\
                 float gx = ((float)gx_i + 0.5f) / (float)F8_W;\n\
                 float gy = ((float)gy_i + 0.5f) / (float)F8_H;\n\
                 float dx = (gx - cx) / sx;\n\
                 float dy = (gy - cy) / sy;\n\
                 s_mask[tid] = exp(-0.5f * (dx * dx + dy * dy));\n\
             }}\n\
             barrier(CLK_LOCAL_MEM_FENCE);\n\
             if (tid == 0u) {{\n\
                 float ms = 0.0f;\n\
                 for (uint i = 0u; i < F8_HW; ++i) ms += s_mask[i];\n\
                 s_mask_sum = fmax(ms, 1e-4f);\n\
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
            128,
            15,
            VisionDType::F16,
        );
        assert!(src.contains(&entry));
        assert!(src.contains("cl_khr_fp16"));
        assert!(src.contains("s_mask[64]"));
        assert!(src.contains("s_feat[320]"));
        assert_eq!(wg, 128);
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
            laminar_core::dsl::reference_bgr_to_nv12_f64(&bgr, w, h, w * 3, w).expect("ref nv12");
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
}
