//! Zero-dependency ONNX Vision Graph Loader & Intel Level Zero Executor for stock YOLO11 and
//! YOLO26 E2E models (`yolo11.onnx`, `yolo26e2e_pose.onnx`).
//!
//! Features:
//! - Minimal built-in ONNX protobuf decoder (zero external crate dependencies).
//! - Automatic graph fusion:
//!   - `Conv + Sigmoid + Mul` → `SiLU` fused conv,
//!   - `Conv(+SiLU) + Add` → fused pre/post-activation residual conv,
//!   - `3× MaxPool(5×5) + Concat` → single-dispatch SLM `SppfMaxPool5x5Fused`,
//!   - `C2PSA` (`Reshape + Split + QKV MatMul/Softmax + PE DWConv3x3 + Add`, 11 ONNX ops) →
//!     single-dispatch `SpatialSelfAttentionPeFused`,
//!   - `Yolo11` DFL head → single-dispatch `Yolo11DetectHead`,
//!   - `Yolo26` E2E TopK-300 head → 2-dispatch `Yolo26E2eScoreMax + Yolo26E2eTopK300Gather`.
//! - Zero-copy `Split` and `Concat` channel-block aliasing: **all 24–25 `Concat` and 11–12 `Split`
//!   ops compile to 0 GPU dispatches and 0 byte copies**.
//! - Static liveness-reused USM activation arena (`LevelZeroBuffer`) + single pre-recorded
//!   [`LevelZeroGraph`] with per-stage GPU hardware timestamps.

use std::{
    collections::{HashMap, HashSet},
    fs,
    path::Path,
    sync::Arc,
};

use anyhow::{Context as _, anyhow, bail, ensure};
use laminar_core::target::TargetSpec;

use crate::{
    L0Activation, L0ResidualMode, L0VisionSpec, LevelZeroArg, LevelZeroBuffer, LevelZeroGraph,
    LevelZeroKernel, LevelZeroRuntime, VisionDType, emit_level_zero_cnn, f32_to_f16_bits,
    level_zero_cnn_dispatch_dims, pack_weights_dw3x3_to_fsv16, pack_weights_oihw_to_osv16_isv16,
};

// ============================================================================
// Minimal Zero-Dependency ONNX Protobuf Parser
// ============================================================================

/// Decoded ONNX tensor initializer.
#[derive(Clone, Debug)]
pub struct OnnxTensor {
    pub name: String,
    pub dims: Vec<usize>,
    pub data_type: i32,
    pub floats: Vec<f32>,
    pub ints: Vec<i64>,
}

/// Decoded ONNX graph node.
#[derive(Clone, Debug)]
pub struct OnnxNode {
    pub op_type: String,
    pub name: String,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    pub attr_ints: HashMap<String, i64>,
    pub attr_int_lists: HashMap<String, Vec<i64>>,
    pub attr_strings: HashMap<String, String>,
}

/// Decoded ONNX model graph.
#[derive(Clone, Debug)]
pub struct OnnxGraph {
    pub nodes: Vec<OnnxNode>,
    pub initializers: HashMap<String, OnnxTensor>,
    pub input_name: String,
    pub input_shape: Vec<usize>,
    pub output_name: String,
    pub output_shape: Vec<usize>,
    /// All graph outputs in ONNX declaration order `(name, shape)`.
    pub outputs: Vec<(String, Vec<usize>)>,
}

fn read_varint(buf: &[u8], pos: &mut usize) -> anyhow::Result<u64> {
    let mut shift = 0u32;
    let mut val = 0u64;
    loop {
        ensure!(*pos < buf.len(), "truncated protobuf varint");
        let b = buf[*pos];
        *pos += 1;
        val |= u64::from(b & 0x7f) << shift;
        if (b & 0x80) == 0 {
            return Ok(val);
        }
        shift += 7;
        ensure!(shift < 70, "varint overflow");
    }
}

enum PbVal<'a> {
    Varint(u64),
    Fixed64,
    Bytes(&'a [u8]),
    Fixed32(&'a [u8]),
}

fn parse_pb_fields(buf: &[u8]) -> anyhow::Result<Vec<(u32, PbVal<'_>)>> {
    let mut pos = 0usize;
    let mut fields = Vec::new();
    while pos < buf.len() {
        let tag = read_varint(buf, &mut pos)?;
        let fnum = (tag >> 3) as u32;
        let wtype = (tag & 7) as u32;
        let v = match wtype {
            0 => PbVal::Varint(read_varint(buf, &mut pos)?),
            1 => {
                ensure!(pos + 8 <= buf.len(), "truncated fixed64");
                pos += 8;
                PbVal::Fixed64
            }
            2 => {
                let len = read_varint(buf, &mut pos)? as usize;
                ensure!(pos + len <= buf.len(), "truncated length-delimited field");
                let s = &buf[pos..pos + len];
                pos += len;
                PbVal::Bytes(s)
            }
            5 => {
                ensure!(pos + 4 <= buf.len(), "truncated fixed32");
                let s = &buf[pos..pos + 4];
                pos += 4;
                PbVal::Fixed32(s)
            }
            other => bail!("unsupported protobuf wire type {other}"),
        };
        fields.push((fnum, v));
    }
    Ok(fields)
}

fn parse_onnx_tensor(buf: &[u8]) -> anyhow::Result<OnnxTensor> {
    let mut name = String::new();
    let mut dims = Vec::new();
    let mut data_type = 0i32;
    let mut floats = Vec::new();
    let mut ints = Vec::new();
    let mut raw: Option<&[u8]> = None;

    for (f, v) in parse_pb_fields(buf)? {
        match (f, v) {
            (1, PbVal::Varint(d)) => dims.push(d as usize),
            (1, PbVal::Bytes(b)) => {
                let mut p = 0;
                while p < b.len() {
                    dims.push(read_varint(b, &mut p)? as usize);
                }
            }
            (2, PbVal::Varint(dt)) => data_type = dt as i32,
            (4, PbVal::Fixed32(b)) => {
                floats.push(f32::from_le_bytes([b[0], b[1], b[2], b[3]]));
            }
            (4, PbVal::Bytes(b)) => {
                for &c in b.as_chunks::<4>().0 {
                    floats.push(f32::from_le_bytes(c));
                }
            }
            (7, PbVal::Varint(x)) => ints.push(x.cast_signed()),
            (7, PbVal::Bytes(b)) => {
                let mut p = 0;
                while p < b.len() {
                    ints.push(read_varint(b, &mut p)?.cast_signed());
                }
            }
            (8, PbVal::Bytes(b)) => name = String::from_utf8_lossy(b).into_owned(),
            (9, PbVal::Bytes(b)) => raw = Some(b),
            _ => {}
        }
    }

    if let Some(raw_bytes) = raw {
        match data_type {
            1 => {
                floats.reserve(raw_bytes.len() / 4);
                for &c in raw_bytes.as_chunks::<4>().0 {
                    floats.push(f32::from_le_bytes(c));
                }
            }
            7 => {
                ints.reserve(raw_bytes.len() / 8);
                for &c in raw_bytes.as_chunks::<8>().0 {
                    ints.push(i64::from_le_bytes(c));
                }
            }
            _ => {}
        }
    }

    Ok(OnnxTensor {
        name,
        dims,
        data_type,
        floats,
        ints,
    })
}

fn parse_value_info(buf: &[u8]) -> anyhow::Result<(String, Vec<usize>)> {
    let mut name = String::new();
    let mut dims = Vec::new();
    for (f, v) in parse_pb_fields(buf)? {
        match (f, v) {
            (1, PbVal::Bytes(b)) => name = String::from_utf8_lossy(b).into_owned(),
            (2, PbVal::Bytes(type_proto)) => {
                for (tf, tv) in parse_pb_fields(type_proto)? {
                    if tf == 1
                        && let PbVal::Bytes(tensor_type) = tv
                    {
                        for (sf, sv) in parse_pb_fields(tensor_type)? {
                            if sf == 2
                                && let PbVal::Bytes(shape_proto) = sv
                            {
                                for (df, dv) in parse_pb_fields(shape_proto)? {
                                    if df == 1
                                        && let PbVal::Bytes(dim_proto) = dv
                                    {
                                        let mut dv_val = 0usize;
                                        for (ddf, ddv) in parse_pb_fields(dim_proto)? {
                                            if ddf == 1
                                                && let PbVal::Varint(x) = ddv
                                            {
                                                dv_val = x as usize;
                                            }
                                        }
                                        dims.push(dv_val);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }
    Ok((name, dims))
}

fn parse_onnx_node(buf: &[u8]) -> anyhow::Result<OnnxNode> {
    let mut node = OnnxNode {
        op_type: String::new(),
        name: String::new(),
        inputs: Vec::new(),
        outputs: Vec::new(),
        attr_ints: HashMap::new(),
        attr_int_lists: HashMap::new(),
        attr_strings: HashMap::new(),
    };
    for (f, v) in parse_pb_fields(buf)? {
        match (f, v) {
            (1, PbVal::Bytes(b)) => node.inputs.push(String::from_utf8_lossy(b).into_owned()),
            (2, PbVal::Bytes(b)) => node.outputs.push(String::from_utf8_lossy(b).into_owned()),
            (3, PbVal::Bytes(b)) => node.name = String::from_utf8_lossy(b).into_owned(),
            (4, PbVal::Bytes(b)) => node.op_type = String::from_utf8_lossy(b).into_owned(),
            (5, PbVal::Bytes(attr_buf)) => {
                let mut aname = String::new();
                let mut atype = 0u64;
                let mut i_val = 0i64;
                let mut s_val = String::new();
                let mut ints = Vec::new();
                let mut t_ints = Vec::new();
                for (af, av) in parse_pb_fields(attr_buf)? {
                    match (af, av) {
                        (1, PbVal::Bytes(b)) => aname = String::from_utf8_lossy(b).into_owned(),
                        (3, PbVal::Varint(x)) => i_val = x.cast_signed(),
                        (4, PbVal::Bytes(b)) => s_val = String::from_utf8_lossy(b).into_owned(),
                        (5, PbVal::Bytes(b)) => {
                            let t = parse_onnx_tensor(b)?;
                            if !t.ints.is_empty() {
                                t_ints = t.ints;
                            }
                        }
                        (8, PbVal::Varint(x)) => ints.push(x.cast_signed()),
                        (8, PbVal::Bytes(b)) => {
                            let mut p = 0;
                            while p < b.len() {
                                ints.push(read_varint(b, &mut p)?.cast_signed());
                            }
                        }
                        (20, PbVal::Varint(x)) => atype = x,
                        _ => {}
                    }
                }
                match atype {
                    2 => {
                        node.attr_ints.insert(aname, i_val);
                    }
                    3 => {
                        node.attr_strings.insert(aname, s_val);
                    }
                    4 => {
                        if !t_ints.is_empty() {
                            node.attr_int_lists.insert(aname, t_ints);
                        }
                    }
                    7 => {
                        node.attr_int_lists.insert(aname, ints);
                    }
                    _ => {}
                }
            }
            _ => {}
        }
    }
    Ok(node)
}

/// Parses an ONNX model file into an [`OnnxGraph`].
pub fn parse_onnx_file(path: &Path) -> anyhow::Result<OnnxGraph> {
    let bytes =
        fs::read(path).with_context(|| format!("failed to read ONNX {}", path.display()))?;
    parse_onnx_bytes(&bytes)
}

/// Parses ONNX protobuf bytes into an [`OnnxGraph`].
pub fn parse_onnx_bytes(bytes: &[u8]) -> anyhow::Result<OnnxGraph> {
    let mut graph_bytes = None;
    for (f, v) in parse_pb_fields(bytes)? {
        if f == 7
            && let PbVal::Bytes(b) = v
        {
            graph_bytes = Some(b);
            break;
        }
    }
    let gbuf = graph_bytes.ok_or_else(|| anyhow!("ONNX ModelProto missing graph field"))?;

    let mut nodes = Vec::new();
    let mut initializers = HashMap::new();
    let mut inputs = Vec::new();
    let mut outputs = Vec::new();

    for (f, v) in parse_pb_fields(gbuf)? {
        match (f, v) {
            (1, PbVal::Bytes(b)) => nodes.push(parse_onnx_node(b)?),
            (5, PbVal::Bytes(b)) => {
                let t = parse_onnx_tensor(b)?;
                initializers.insert(t.name.clone(), t);
            }
            (11, PbVal::Bytes(b)) => inputs.push(parse_value_info(b)?),
            (12, PbVal::Bytes(b)) => outputs.push(parse_value_info(b)?),
            _ => {}
        }
    }

    let (input_name, input_shape) = inputs
        .into_iter()
        .find(|(n, _)| !initializers.contains_key(n))
        .ok_or_else(|| anyhow!("ONNX graph has no primary input"))?;
    let (output_name, output_shape) = outputs
        .first()
        .cloned()
        .ok_or_else(|| anyhow!("ONNX graph has no output"))?;

    Ok(OnnxGraph {
        nodes,
        initializers,
        input_name,
        input_shape,
        output_name,
        output_shape,
        outputs,
    })
}

// ============================================================================
// Graph Fusion, Zero-Copy Split/Concat Aliasing & Static USM Arena Execution
// ============================================================================

/// Detected YOLO head variant in the ONNX model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum YoloHeadKind {
    /// Stock YOLO11 DFL box + class + keypoint decode (`[1, 4 + C + 2K, 8400]`).
    Yolo11Dfl {
        num_classes: usize,
        num_kpts: usize,
        reg_max: usize,
    },
    /// Stock YOLO26 end-to-end two-stage TopK-300 head (`[1, 300, 6 + 2K]`).
    Yolo26E2e {
        num_classes: usize,
        num_kpts: usize,
        top_k: usize,
    },
}

/// Summary statistics for a compiled Level Zero YOLO execution graph.
#[derive(Clone, Debug)]
pub struct YoloL0GraphStats {
    pub head_kind: YoloHeadKind,
    pub total_onnx_nodes: usize,
    pub fused_dispatches: usize,
    pub unique_kernels: usize,
    pub eliminated_concats: usize,
    pub eliminated_splits: usize,
    pub total_conv_flops: u64,
    pub arena_bytes: usize,
    pub weight_bytes: usize,
    pub output_shape: Vec<usize>,
}

/// Compiled, pre-recorded Level Zero YOLO executor holding its static USM activation arena,
/// packed weights, input/output USM buffers, and reusable [`LevelZeroGraph`].
pub struct YoloL0Executor {
    pub stats: YoloL0GraphStats,
    pub input_buf: LevelZeroBuffer,
    pub output_buf: LevelZeroBuffer,
    _arena_buf: LevelZeroBuffer,
    _weight_bufs: Vec<LevelZeroBuffer>,
    pub graph: LevelZeroGraph,
}

impl YoloL0Executor {
    /// Writes a planar NCHW `[1, 3, H, W]` FP32 input tensor into zero-copy USM host memory,
    /// replays the pre-recorded Level Zero graph, and returns the FP32 output tensor.
    pub fn infer_f32(&mut self, input_nchw_f32: &[f32]) -> anyhow::Result<Vec<f32>> {
        self.input_buf.write_f32(input_nchw_f32)?;
        self.graph.replay()?;
        let out_elems: usize = self.stats.output_shape.iter().product();
        self.output_buf.read_f32(out_elems)
    }

    /// Replays the pre-recorded graph on the currently loaded input buffer and returns the
    /// GPU hardware timestamp elapsed nanoseconds (when timestamps were enabled).
    pub fn replay_timed_gpu_ns(&mut self) -> anyhow::Result<Option<u64>> {
        self.graph.replay_timed_gpu_ns()
    }
}

#[derive(Clone, Debug)]
struct TensorShape {
    ch: usize,
    h: usize,
    w: usize,
}

enum FusedOp {
    Conv {
        name: String,
        spec: L0VisionSpec,
        input: String,
        residual: Option<String>,
        output: String,
        w_name: String,
        b_name: String,
    },
    DwConv {
        name: String,
        spec: L0VisionSpec,
        input: String,
        residual: Option<String>,
        output: String,
        w_name: String,
        b_name: String,
    },
    Sppf {
        name: String,
        spec: L0VisionSpec,
        concat_tensor: String,
    },
    Upsample {
        name: String,
        spec: L0VisionSpec,
        input: String,
        output: String,
    },
    C2psaAttnPe {
        name: String,
        spec: L0VisionSpec,
        qkv_input: String,
        output: String,
        pe_w_name: String,
        pe_b_name: String,
    },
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

type HeadScale = ((String, usize), (String, usize), (String, usize));

/// Compiles a stock YOLO11 or YOLO26 E2E ONNX model into a single pre-recorded [`LevelZeroGraph`]
/// backed by a static USM activation arena with zero-copy Split/Concat aliasing.
#[expect(
    clippy::too_many_lines,
    clippy::similar_names,
    reason = "end-to-end ONNX fusion, zero-copy Split/Concat alias resolution, liveness arena packing, and Level Zero command list recording"
)]
pub fn compile_yolo_onnx_l0(
    rt: &LevelZeroRuntime,
    target: &TargetSpec,
    onnx_path: &Path,
    dtype: VisionDType,
    accumulate_f32: bool,
    enable_timestamps: bool,
) -> anyhow::Result<YoloL0Executor> {
    let graph = parse_onnx_file(onnx_path)?;
    ensure!(
        graph.input_shape.len() == 4 && graph.input_shape[0] == 1 && graph.input_shape[1] == 3,
        "expected [1, 3, H, W] input, got {:?}",
        graph.input_shape
    );
    let in_h = graph.input_shape[2];
    let in_w = graph.input_shape[3];

    // Map each tensor name to its consuming node indices.
    let mut consumers: HashMap<String, Vec<usize>> = HashMap::new();
    for (idx, n) in graph.nodes.iter().enumerate() {
        for inp in &n.inputs {
            if !inp.is_empty() {
                consumers.entry(inp.clone()).or_default().push(idx);
            }
        }
    }

    // Detect head kind from graph nodes.
    let is_yolo26_e2e = graph.nodes.iter().any(|n| n.op_type == "TopK");
    let is_yolo11_dfl = graph.nodes.iter().any(|n| n.name.contains("/dfl/"));
    ensure!(
        is_yolo26_e2e || is_yolo11_dfl,
        "unrecognized YOLO head (expected YOLO11 DFL or YOLO26 E2E TopK)"
    );

    // Track shapes, fused ops, consumed node indices, and zero-copy Split/Concat relationships.
    let mut shapes: HashMap<String, TensorShape> = HashMap::new();
    shapes.insert(
        graph.input_name.clone(),
        TensorShape {
            ch: 3,
            h: in_h,
            w: in_w,
        },
    );

    let mut consumed: HashSet<usize> = HashSet::new();
    let mut fused_ops: Vec<FusedOp> = Vec::new();
    let mut splits: Vec<(String, Vec<(String, usize)>)> = Vec::new(); // (src, [(out, ch)])
    let mut concats: Vec<(String, Vec<(String, usize)>)> = Vec::new(); // (dst, [(in, ch)])
    let mut sppf_concats: HashSet<String> = HashSet::new();

    // Collect head scale final conv outputs: scale_idx (0=80x80, 1=40x40, 2=20x20) -> (box, cls, kpt)
    let mut head_box: [Option<(String, usize)>; 3] = [None, None, None];
    let mut head_cls: [Option<(String, usize)>; 3] = [None, None, None];
    let mut head_kpt: [Option<(String, usize)>; 3] = [None, None, None];
    let mut total_conv_flops: u64 = 0;

    for idx in 0..graph.nodes.len() {
        if consumed.contains(&idx) {
            continue;
        }
        let n = &graph.nodes[idx];

        // Skip head postprocessing ops (handled by fused Yolo11DetectHead / Yolo26E2eHead).
        if n.name.starts_with("/model.23/")
            && n.op_type != "Conv"
            && n.op_type != "Sigmoid"
            && n.op_type != "Mul"
        {
            continue;
        }
        if n.name.starts_with("/model.23/dfl/") {
            continue;
        }

        match n.op_type.as_str() {
            "Conv" => {
                // Skip DFL 1x1 conv or C2PSA PE conv (absorbed into SpatialSelfAttentionPeFused).
                if n.name.contains("/dfl/") || n.name.contains("/attn/pe/") {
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
                let w_t = graph
                    .initializers
                    .get(w_name)
                    .ok_or_else(|| anyhow!("missing weight initializer {w_name}"))?;
                ensure!(
                    w_t.dims.len() == 4,
                    "expected 4D conv weight for {}",
                    n.name
                );
                let out_ch = w_t.dims[0];
                let ic_g = w_t.dims[1];
                let kh = w_t.dims[2];
                let kw = w_t.dims[3];
                ensure!(kh == kw, "non-square kernel in {}", n.name);
                let group = usize::try_from(n.attr_ints.get("group").copied().unwrap_or(1))?;
                let strides = n
                    .attr_int_lists
                    .get("strides")
                    .cloned()
                    .unwrap_or_else(|| vec![1, 1]);
                let pads = n
                    .attr_int_lists
                    .get("pads")
                    .cloned()
                    .unwrap_or_else(|| vec![0, 0, 0, 0]);
                let stride = usize::try_from(strides[0])?;
                let pad = usize::try_from(pads[0])?;
                let out_h = (x_sh.h + 2 * pad - kh) / stride + 1;
                let out_w = (x_sh.w + 2 * pad - kw) / stride + 1;

                // Check for Conv -> SiLU (Sigmoid + Mul) fusion
                let conv_out = n.outputs[0].clone();
                let mut cur_out = conv_out.clone();
                let mut activation = L0Activation::Identity;
                if let Some(cons) = consumers.get(&conv_out)
                    && cons.len() == 2
                {
                    let (sig_i, mul_i) = if graph.nodes[cons[0]].op_type == "Sigmoid"
                        && graph.nodes[cons[1]].op_type == "Mul"
                    {
                        (cons[0], cons[1])
                    } else if graph.nodes[cons[1]].op_type == "Sigmoid"
                        && graph.nodes[cons[0]].op_type == "Mul"
                    {
                        (cons[1], cons[0])
                    } else {
                        (usize::MAX, usize::MAX)
                    };
                    if sig_i != usize::MAX {
                        let sig_out = &graph.nodes[sig_i].outputs[0];
                        let mul_ins = &graph.nodes[mul_i].inputs;
                        if mul_ins.contains(&conv_out) && mul_ins.contains(sig_out) {
                            consumed.insert(sig_i);
                            consumed.insert(mul_i);
                            activation = L0Activation::SiLU;
                            cur_out.clone_from(&graph.nodes[mul_i].outputs[0]);
                        }
                    }
                }

                // Check for single-consumer residual Add fusion
                let mut residual_name = None;
                let mut residual_mode = L0ResidualMode::None;
                if let Some(cons) = consumers.get(&cur_out)
                    && cons.len() == 1
                {
                    let add_i = cons[0];
                    let add_n = &graph.nodes[add_i];
                    if add_n.op_type == "Add" && !add_n.name.starts_with("/model.23/") {
                        let other = if add_n.inputs[0] == cur_out {
                            &add_n.inputs[1]
                        } else {
                            &add_n.inputs[0]
                        };
                        if shapes.contains_key(other) {
                            consumed.insert(add_i);
                            residual_name = Some(other.clone());
                            residual_mode = match activation {
                                L0Activation::Identity => L0ResidualMode::PreAct,
                                L0Activation::ReLU | L0Activation::SiLU => L0ResidualMode::PostAct,
                            };
                            cur_out.clone_from(&add_n.outputs[0]);
                        }
                    }
                }

                shapes.insert(
                    cur_out.clone(),
                    TensorShape {
                        ch: out_ch,
                        h: out_h,
                        w: out_w,
                    },
                );

                let flops = (2 * out_ch * ic_g * kh * kw * out_h * out_w) as u64;
                total_conv_flops += flops;

                // Record head outputs (final linear 1x1 convs inside /model.23/)
                if n.name.starts_with("/model.23/") && activation == L0Activation::Identity {
                    let scale_idx = if out_h == in_h / 8 {
                        Some(0)
                    } else if out_h == in_h / 16 {
                        Some(1)
                    } else if out_h == in_h / 32 {
                        Some(2)
                    } else {
                        None
                    };
                    if let Some(si) = scale_idx {
                        if n.name.contains("cv2.") {
                            head_box[si] = Some((cur_out.clone(), out_ch));
                        } else if n.name.contains("cv3.") {
                            head_cls[si] = Some((cur_out.clone(), out_ch));
                        } else if n.name.contains("cv4") {
                            head_kpt[si] = Some((cur_out.clone(), out_ch));
                        }
                    }
                }

                if group > 1 {
                    ensure!(
                        group == x_sh.ch && group == out_ch && kh == 3 && stride == 1 && pad == 1,
                        "unsupported grouped conv {} (g={group}, in={}, out={}, k={kh}, s={stride})",
                        n.name,
                        x_sh.ch,
                        out_ch
                    );
                    let spec = L0VisionSpec::DepthwiseConv3x3Fused {
                        channels: out_ch,
                        in_h: x_sh.h,
                        in_w: x_sh.w,
                        activation,
                        residual: residual_mode,
                        dtype,
                    };
                    fused_ops.push(FusedOp::DwConv {
                        name: n.name.clone(),
                        spec,
                        input: x_name.clone(),
                        residual: residual_name,
                        output: cur_out,
                        w_name: w_name.clone(),
                        b_name: b_name.clone(),
                    });
                } else {
                    let is_stem = x_name == &graph.input_name;
                    // Use FP32 accumulation on final linear head convs + stem for rock-solid parity
                    let layer_acc32 = accumulate_f32
                        || is_stem
                        || (n.name.starts_with("/model.23/")
                            && activation == L0Activation::Identity);
                    let spec = L0VisionSpec::Conv2dFused {
                        in_ch: x_sh.ch,
                        out_ch,
                        in_h: x_sh.h,
                        in_w: x_sh.w,
                        kernel_size: kh,
                        stride,
                        pad,
                        activation,
                        residual: residual_mode,
                        in_nchw_f32: is_stem,
                        dtype,
                        accumulate_f32: layer_acc32,
                    };
                    fused_ops.push(FusedOp::Conv {
                        name: n.name.clone(),
                        spec,
                        input: x_name.clone(),
                        residual: residual_name,
                        output: cur_out,
                        w_name: w_name.clone(),
                        b_name: b_name.clone(),
                    });
                }
            }
            "Split" => {
                // C2PSA internal Split is consumed by the C2PSA pattern below.
                if n.name.contains("/attn/") {
                    continue;
                }
                let x_name = &n.inputs[0];
                let x_sh = shapes
                    .get(x_name)
                    .ok_or_else(|| anyhow!("missing shape for Split input {x_name}"))?
                    .clone();
                let split_sizes: Vec<usize> = if let Some(sp_name) = n.inputs.get(1)
                    && let Some(t) = graph.initializers.get(sp_name)
                {
                    t.ints
                        .iter()
                        .map(|&v| usize::try_from(v))
                        .collect::<Result<Vec<_>, _>>()?
                } else {
                    let c_each = x_sh.ch / n.outputs.len();
                    vec![c_each; n.outputs.len()]
                };
                let mut outs = Vec::new();
                for (o_name, &c_sz) in n.outputs.iter().zip(&split_sizes) {
                    ensure!(
                        c_sz.is_multiple_of(16),
                        "Split {} chunk {} is not 16-aligned",
                        n.name,
                        c_sz
                    );
                    shapes.insert(
                        o_name.clone(),
                        TensorShape {
                            ch: c_sz,
                            h: x_sh.h,
                            w: x_sh.w,
                        },
                    );
                    outs.push((o_name.clone(), c_sz));
                }
                splits.push((x_name.clone(), outs));
            }
            "Concat" => {
                if n.name.starts_with("/model.23/") {
                    continue;
                }
                let mut ins = Vec::new();
                let mut total_c = 0usize;
                let (mut h, mut w) = (0usize, 0usize);
                for inp in &n.inputs {
                    let sh = shapes.get(inp).ok_or_else(|| {
                        anyhow!("missing shape for Concat {} input {inp}", n.name)
                    })?;
                    ensure!(
                        sh.ch.is_multiple_of(16),
                        "Concat {} input {inp} ch={} not 16-aligned",
                        n.name,
                        sh.ch
                    );
                    total_c += sh.ch;
                    h = sh.h;
                    w = sh.w;
                    ins.push((inp.clone(), sh.ch));
                }
                let out_name = n.outputs[0].clone();
                shapes.insert(out_name.clone(), TensorShape { ch: total_c, h, w });
                concats.push((out_name, ins));
            }
            "MaxPool" => {
                // Fuse 3 chained 5x5 MaxPool ops + their 4-way Concat into one SLM SppfMaxPool5x5Fused!
                let x0 = n.inputs[0].clone();
                let p1 = n.outputs[0].clone();
                let m1_idx = consumers
                    .get(&p1)
                    .and_then(|v| {
                        v.iter()
                            .copied()
                            .find(|&ci| graph.nodes[ci].op_type == "MaxPool")
                    })
                    .ok_or_else(|| anyhow!("expected 2nd SPPF MaxPool after {}", n.name))?;
                let p2 = graph.nodes[m1_idx].outputs[0].clone();
                let m2_idx = consumers
                    .get(&p2)
                    .and_then(|v| {
                        v.iter()
                            .copied()
                            .find(|&ci| graph.nodes[ci].op_type == "MaxPool")
                    })
                    .ok_or_else(|| anyhow!("expected 3rd SPPF MaxPool after {}", n.name))?;
                let p3 = graph.nodes[m2_idx].outputs[0].clone();
                let cat_idx = consumers
                    .get(&p3)
                    .and_then(|v| {
                        v.iter()
                            .copied()
                            .find(|&ci| graph.nodes[ci].op_type == "Concat")
                    })
                    .ok_or_else(|| anyhow!("expected SPPF Concat after {}", n.name))?;
                consumed.insert(m1_idx);
                consumed.insert(m2_idx);
                consumed.insert(cat_idx);

                let x_sh = shapes
                    .get(&x0)
                    .ok_or_else(|| anyhow!("missing shape for SPPF input {x0}"))?
                    .clone();
                let cat_out = graph.nodes[cat_idx].outputs[0].clone();
                shapes.insert(
                    cat_out.clone(),
                    TensorShape {
                        ch: x_sh.ch * 4,
                        h: x_sh.h,
                        w: x_sh.w,
                    },
                );
                concats.push((
                    cat_out.clone(),
                    vec![(x0, x_sh.ch), (p1, x_sh.ch), (p2, x_sh.ch), (p3, x_sh.ch)],
                ));
                sppf_concats.insert(cat_out.clone());
                fused_ops.push(FusedOp::Sppf {
                    name: format!("{}_sppf_fused", n.name),
                    spec: L0VisionSpec::SppfMaxPool5x5Fused {
                        channels: x_sh.ch,
                        height: x_sh.h,
                        width: x_sh.w,
                        dtype,
                    },
                    concat_tensor: cat_out,
                });
            }
            "Resize" => {
                let x_name = &n.inputs[0];
                let x_sh = shapes
                    .get(x_name)
                    .ok_or_else(|| anyhow!("missing shape for Resize input {x_name}"))?
                    .clone();
                let out_name = n.outputs[0].clone();
                shapes.insert(
                    out_name.clone(),
                    TensorShape {
                        ch: x_sh.ch,
                        h: x_sh.h * 2,
                        w: x_sh.w * 2,
                    },
                );
                fused_ops.push(FusedOp::Upsample {
                    name: n.name.clone(),
                    spec: L0VisionSpec::NearestUpsample2x {
                        channels: x_sh.ch,
                        in_h: x_sh.h,
                        in_w: x_sh.w,
                        dtype,
                    },
                    input: x_name.clone(),
                    output: out_name,
                });
            }
            "Reshape" if n.name.contains("/attn/") && n.name.ends_with("/Reshape") => {
                // Fuse the entire 11-node C2PSA Attention + PE block into SpatialSelfAttentionPeFused!
                let prefix = n
                    .name
                    .strip_suffix("/Reshape")
                    .ok_or_else(|| anyhow!("bad C2PSA Reshape name {}", n.name))?;
                let qkv_input = n.inputs[0].clone();
                let qkv_sh = shapes
                    .get(&qkv_input)
                    .ok_or_else(|| anyhow!("missing shape for C2PSA QKV {qkv_input}"))?
                    .clone();
                let shape_init = graph
                    .initializers
                    .get(&n.inputs[1])
                    .ok_or_else(|| anyhow!("missing C2PSA shape constant"))?;
                let num_heads = usize::try_from(shape_init.ints[1])?;

                // Locate Split, PE Conv, and Add within the same `prefix`
                let mut dim_qk = 32usize;
                let mut dim_v = 64usize;
                let mut pe_w_name = String::new();
                let mut pe_b_name = String::new();
                let mut attn_add_out = String::new();

                for (j, m) in graph.nodes.iter().enumerate() {
                    if !m.name.starts_with(prefix) {
                        continue;
                    }
                    // Keep `qkv` and `proj` convs separate; absorb everything between them.
                    if m.name.contains("/qkv/") || m.name.contains("/proj/") {
                        continue;
                    }
                    consumed.insert(j);
                    if m.op_type == "Split"
                        && let Some(sp) = m.inputs.get(1).and_then(|s| graph.initializers.get(s))
                        && sp.ints.len() == 3
                    {
                        dim_qk = usize::try_from(sp.ints[0])?;
                        dim_v = usize::try_from(sp.ints[2])?;
                    } else if m.op_type == "Conv" && m.name.contains("/pe/") {
                        pe_w_name.clone_from(&m.inputs[1]);
                        pe_b_name.clone_from(&m.inputs[2]);
                    } else if m.op_type == "Add" {
                        attn_add_out.clone_from(&m.outputs[0]);
                    }
                }
                ensure!(
                    !pe_w_name.is_empty() && !attn_add_out.is_empty(),
                    "failed to match C2PSA block under {prefix}"
                );
                let out_ch = num_heads * dim_v;
                shapes.insert(
                    attn_add_out.clone(),
                    TensorShape {
                        ch: out_ch,
                        h: qkv_sh.h,
                        w: qkv_sh.w,
                    },
                );
                let n_tok = (qkv_sh.h * qkv_sh.w) as u64;
                let attn_flops = (num_heads as u64) * 2 * n_tok * n_tok * ((dim_qk + dim_v) as u64)
                    + 2 * (out_ch as u64) * 9 * n_tok;
                total_conv_flops += attn_flops;
                fused_ops.push(FusedOp::C2psaAttnPe {
                    name: format!("{prefix}/SpatialSelfAttentionPeFused"),
                    spec: L0VisionSpec::SpatialSelfAttentionPeFused {
                        num_heads,
                        dim_qk,
                        dim_v,
                        height: qkv_sh.h,
                        width: qkv_sh.w,
                        dtype,
                    },
                    qkv_input,
                    output: attn_add_out,
                    pe_w_name,
                    pe_b_name,
                });
            }
            _ => {}
        }
    }

    // Partition head convs (`/model.23/`) after all backbone/neck ops (valid since `/model.23/` is
    // strictly a sink) for clean per-stage GPU timestamps and smaller peak arena footprint.
    let (head_ops, mut non_head_ops): (Vec<FusedOp>, Vec<FusedOp>) =
        fused_ops.into_iter().partition(|op| {
            let nm = match op {
                FusedOp::Conv { name, .. }
                | FusedOp::DwConv { name, .. }
                | FusedOp::Sppf { name, .. }
                | FusedOp::Upsample { name, .. }
                | FusedOp::C2psaAttnPe { name, .. } => name.as_str(),
            };
            nm.starts_with("/model.23/")
        });
    non_head_ops.extend(head_ops);
    let fused_ops = non_head_ops;

    // Verify all 3 detection head scales were captured.
    let head_scales: [HeadScale; 3] = [
        (
            head_box[0]
                .clone()
                .ok_or_else(|| anyhow!("missing head scale 0 box"))?,
            head_cls[0]
                .clone()
                .ok_or_else(|| anyhow!("missing head scale 0 cls"))?,
            head_kpt[0]
                .clone()
                .ok_or_else(|| anyhow!("missing head scale 0 kpt"))?,
        ),
        (
            head_box[1]
                .clone()
                .ok_or_else(|| anyhow!("missing head scale 1 box"))?,
            head_cls[1]
                .clone()
                .ok_or_else(|| anyhow!("missing head scale 1 cls"))?,
            head_kpt[1]
                .clone()
                .ok_or_else(|| anyhow!("missing head scale 1 kpt"))?,
        ),
        (
            head_box[2]
                .clone()
                .ok_or_else(|| anyhow!("missing head scale 2 box"))?,
            head_cls[2]
                .clone()
                .ok_or_else(|| anyhow!("missing head scale 2 cls"))?,
            head_kpt[2]
                .clone()
                .ok_or_else(|| anyhow!("missing head scale 2 kpt"))?,
        ),
    ];

    let num_classes = head_scales[0].1.1;
    let num_kpts = head_scales[0].2.1 / 2;
    let head_kind = if is_yolo26_e2e {
        YoloHeadKind::Yolo26E2e {
            num_classes,
            num_kpts,
            top_k: 300,
        }
    } else {
        YoloHeadKind::Yolo11Dfl {
            num_classes,
            num_kpts,
            reg_max: head_scales[0].0.1 / 4,
        }
    };

    // ========================================================================
    // Zero-Copy Split & Concat Alias Resolution
    // ========================================================================
    // Every tensor maps to `(parent_tensor, c16_offset_within_parent)`.
    let mut alias_parent: HashMap<String, (String, usize)> = HashMap::new();
    let mut split_of: HashMap<String, (String, usize)> = HashMap::new();
    for (src, outs) in &splits {
        let mut off = 0usize;
        for (o_name, ch) in outs {
            split_of.insert(o_name.clone(), (src.clone(), off));
            alias_parent.insert(o_name.clone(), (src.clone(), off));
            off += ch / 16;
        }
    }

    // For every Concat(axis=1): place each input directly into its channel slice of the Concat root!
    // If an input is Split_0(X) at slice 0, redirect X itself to start at slice 0 of the Concat!
    for (cat_dst, ins) in &concats {
        let mut off = 0usize;
        for (inp, ch) in ins {
            let c16_sz = ch / 16;
            if let Some((split_src, split_off)) = split_of.get(inp) {
                if *split_off == 0 {
                    // Place the Split's producer tensor directly at `cat_dst + off`!
                    alias_parent.insert(split_src.clone(), (cat_dst.clone(), off));
                }
                // Split_1(X) automatically follows `split_src` at `off == split_off`!
            } else {
                alias_parent.insert(inp.clone(), (cat_dst.clone(), off));
            }
            off += c16_sz;
        }
    }

    // Path-compressed root resolution: returns `(root_name, c16_offset_in_root)`.
    let resolve_root = |name: &str, map: &HashMap<String, (String, usize)>| -> (String, usize) {
        let mut cur = name.to_owned();
        let mut total_off = 0usize;
        let mut guard = 0usize;
        while let Some((p, off)) = map.get(&cur) {
            total_off += *off;
            cur = p.clone();
            guard += 1;
            if guard > 64 {
                break;
            }
        }
        (cur, total_off)
    };

    // ========================================================================
    // Liveness Interval Analysis & Static USM Arena Packing
    // ========================================================================
    // Each root buffer has `(size_bytes, first_step, last_step)`.
    let elem_bytes = dtype.elem_bytes();
    let mut root_info: HashMap<String, (usize, usize, usize)> = HashMap::new();
    let mut touch = |t_name: &str, step: usize| {
        if t_name == graph.input_name {
            return;
        }
        let (root, _) = resolve_root(t_name, &alias_parent);
        let sh = &shapes[&root];
        let bytes = sh.ch.div_ceil(16) * sh.h * sh.w * 16 * elem_bytes;
        root_info
            .entry(root)
            .and_modify(|e| {
                e.1 = e.1.min(step);
                e.2 = e.2.max(step);
            })
            .or_insert((bytes, step, step));
    };

    for (step, op) in fused_ops.iter().enumerate() {
        match op {
            FusedOp::Conv {
                input,
                residual,
                output,
                ..
            }
            | FusedOp::DwConv {
                input,
                residual,
                output,
                ..
            } => {
                touch(input, step);
                if let Some(r) = residual {
                    touch(r, step);
                }
                touch(output, step);
            }
            FusedOp::Sppf { concat_tensor, .. } => touch(concat_tensor, step),
            FusedOp::Upsample { input, output, .. } => {
                touch(input, step);
                touch(output, step);
            }
            FusedOp::C2psaAttnPe {
                qkv_input, output, ..
            } => {
                touch(qkv_input, step);
                touch(output, step);
            }
        }
    }
    let head_step = fused_ops.len();
    let head_end_step = if is_yolo26_e2e {
        head_step + 1
    } else {
        head_step
    };
    for (b, c, k) in &head_scales {
        touch(&b.0, head_end_step);
        touch(&c.0, head_end_step);
        touch(&k.0, head_end_step);
    }

    // Add tiny scratch buffers for YOLO26 E2E TopK-300 (`max_scores[8400]` + `scratch[300*C]`).
    let total_anchors =
        (in_h / 8) * (in_w / 8) + (in_h / 16) * (in_w / 16) + (in_h / 32) * (in_w / 32);
    let max_scores_key = "__yolo26_max_scores__".to_owned();
    let scratch2_key = "__yolo26_scratch2__".to_owned();
    if is_yolo26_e2e {
        root_info.insert(
            max_scores_key.clone(),
            (total_anchors * 4, head_step, head_step + 1),
        );
        root_info.insert(
            scratch2_key.clone(),
            (300 * num_classes * 4, head_step + 1, head_step + 1),
        );
    }

    // Greedy interval coloring into ONE 256-byte-aligned static USM activation arena!
    let mut intervals: Vec<(String, usize, usize, usize)> = root_info
        .into_iter()
        .map(|(k, (sz, s, e))| (k, sz.div_ceil(256) * 256, s, e))
        .collect();
    intervals.sort_by_key(|a| (a.2, std::cmp::Reverse(a.1)));

    let mut placed: Vec<(usize, usize, usize, usize)> = Vec::new(); // (offset, size, start, end)
    let mut root_byte_off: HashMap<String, usize> = HashMap::new();
    let mut arena_bytes = 0usize;

    for (name, sz, start, end) in intervals {
        let mut active: Vec<(usize, usize)> = placed
            .iter()
            .filter(|&&(_, _, ps, pe)| !(pe < start || ps > end))
            .map(|&(po, psz, _, _)| (po, po + psz))
            .collect();
        active.sort_unstable();
        let mut cand = 0usize;
        for (a_lo, a_hi) in active {
            if cand + sz <= a_lo {
                break;
            }
            if cand < a_hi {
                cand = a_hi;
            }
        }
        placed.push((cand, sz, start, end));
        root_byte_off.insert(name, cand);
        arena_bytes = arena_bytes.max(cand + sz);
    }

    let tensor_byte_offset = |t_name: &str| -> usize {
        let (root, c16_off) = resolve_root(t_name, &alias_parent);
        let sh = &shapes[&root];
        let plane_bytes = sh.h * sh.w * 16 * elem_bytes;
        root_byte_off[&root] + c16_off * plane_bytes
    };

    // ========================================================================
    // Compile Unique SPIR-V Kernels, Pack Weights, and Record LevelZeroGraph
    // ========================================================================
    let mut kernel_cache: HashMap<L0VisionSpec, Arc<LevelZeroKernel>> = HashMap::new();
    let mut compile_spec = |spec: &L0VisionSpec| -> anyhow::Result<Arc<LevelZeroKernel>> {
        if let Some(k) = kernel_cache.get(spec) {
            return Ok(Arc::clone(k));
        }
        let emitted = emit_level_zero_cnn(spec, target)?;
        let module = rt.compile_opencl_module(&emitted.source)?;
        let kernel = module.create_kernel(&emitted.entry_symbol)?;
        kernel_cache.insert(spec.clone(), Arc::clone(&kernel));
        Ok(kernel)
    };

    let input_buf = rt.alloc_host(3 * in_h * in_w * 4)?;
    let arena_buf = rt.alloc_host(arena_bytes.max(256))?;
    let out_elems: usize = graph.output_shape.iter().product();
    let output_buf = rt.alloc_host(out_elems * 4)?;

    let mut weight_bufs: Vec<LevelZeroBuffer> = Vec::new();
    let mut weight_bytes = 0usize;

    let mut builder = rt.begin_graph(enable_timestamps)?;
    let mut marked_backbone = false;
    let mut marked_sppf_c2psa = false;
    let mut marked_neck = false;

    for op in &fused_ops {
        let op_name = match op {
            FusedOp::Conv { name, .. }
            | FusedOp::DwConv { name, .. }
            | FusedOp::Sppf { name, .. }
            | FusedOp::Upsample { name, .. }
            | FusedOp::C2psaAttnPe { name, .. } => name.as_str(),
        };
        if !marked_backbone && op_name.starts_with("/model.9/") {
            builder.add_timestamp_mark("backbone")?;
            marked_backbone = true;
        } else if !marked_sppf_c2psa && op_name.starts_with("/model.11/") {
            builder.add_timestamp_mark("sppf_c2psa")?;
            marked_sppf_c2psa = true;
        } else if !marked_neck && op_name.starts_with("/model.23/") {
            builder.add_timestamp_mark("neck")?;
            marked_neck = true;
        }

        match op {
            FusedOp::Conv {
                spec,
                input,
                residual,
                output,
                w_name,
                b_name,
                ..
            } => {
                let L0VisionSpec::Conv2dFused {
                    in_ch,
                    out_ch,
                    kernel_size,
                    in_nchw_f32,
                    ..
                } = *spec
                else {
                    unreachable!()
                };
                let kernel = compile_spec(spec)?;
                let w_packed = pack_weights_oihw_to_osv16_isv16(
                    &graph.initializers[w_name].floats,
                    out_ch,
                    in_ch,
                    kernel_size,
                )?;
                let b_pad = pad_to_c16(&graph.initializers[b_name].floats);
                let w_buf = alloc_l0_typed(rt, &w_packed, dtype)?;
                let b_buf = alloc_l0_typed(rt, &b_pad, dtype)?;
                weight_bytes += w_buf.byte_len() + b_buf.byte_len();
                let w_idx = weight_bufs.len();
                weight_bufs.push(w_buf);
                let b_idx = weight_bufs.len();
                weight_bufs.push(b_buf);

                let in_arg = if in_nchw_f32 {
                    LevelZeroArg::Buffer(&input_buf)
                } else {
                    LevelZeroArg::BufferOffset(&arena_buf, tensor_byte_offset(input))
                };
                let out_arg = LevelZeroArg::BufferOffset(&arena_buf, tensor_byte_offset(output));
                let (gc, gs) = level_zero_cnn_dispatch_dims(spec);
                if let Some(res_name) = residual {
                    let res_arg =
                        LevelZeroArg::BufferOffset(&arena_buf, tensor_byte_offset(res_name));
                    builder.add_dispatch(
                        &kernel,
                        &[
                            in_arg,
                            LevelZeroArg::Buffer(&weight_bufs[w_idx]),
                            LevelZeroArg::Buffer(&weight_bufs[b_idx]),
                            res_arg,
                            out_arg,
                        ],
                        gc,
                        gs,
                    )?;
                } else {
                    builder.add_dispatch(
                        &kernel,
                        &[
                            in_arg,
                            LevelZeroArg::Buffer(&weight_bufs[w_idx]),
                            LevelZeroArg::Buffer(&weight_bufs[b_idx]),
                            out_arg,
                        ],
                        gc,
                        gs,
                    )?;
                }
                builder.add_barrier()?;
            }
            FusedOp::DwConv {
                spec,
                input,
                residual,
                output,
                w_name,
                b_name,
                ..
            } => {
                let L0VisionSpec::DepthwiseConv3x3Fused { channels, .. } = *spec else {
                    unreachable!()
                };
                let kernel = compile_spec(spec)?;
                let w_packed =
                    pack_weights_dw3x3_to_fsv16(&graph.initializers[w_name].floats, channels)?;
                let b_pad = pad_to_c16(&graph.initializers[b_name].floats);
                let w_buf = alloc_l0_typed(rt, &w_packed, dtype)?;
                let b_buf = alloc_l0_typed(rt, &b_pad, dtype)?;
                weight_bytes += w_buf.byte_len() + b_buf.byte_len();
                let w_idx = weight_bufs.len();
                weight_bufs.push(w_buf);
                let b_idx = weight_bufs.len();
                weight_bufs.push(b_buf);

                let in_arg = LevelZeroArg::BufferOffset(&arena_buf, tensor_byte_offset(input));
                let out_arg = LevelZeroArg::BufferOffset(&arena_buf, tensor_byte_offset(output));
                let (gc, gs) = level_zero_cnn_dispatch_dims(spec);
                if let Some(res_name) = residual {
                    let res_arg =
                        LevelZeroArg::BufferOffset(&arena_buf, tensor_byte_offset(res_name));
                    builder.add_dispatch(
                        &kernel,
                        &[
                            in_arg,
                            LevelZeroArg::Buffer(&weight_bufs[w_idx]),
                            LevelZeroArg::Buffer(&weight_bufs[b_idx]),
                            res_arg,
                            out_arg,
                        ],
                        gc,
                        gs,
                    )?;
                } else {
                    builder.add_dispatch(
                        &kernel,
                        &[
                            in_arg,
                            LevelZeroArg::Buffer(&weight_bufs[w_idx]),
                            LevelZeroArg::Buffer(&weight_bufs[b_idx]),
                            out_arg,
                        ],
                        gc,
                        gs,
                    )?;
                }
                builder.add_barrier()?;
            }
            FusedOp::Sppf {
                spec,
                concat_tensor,
                ..
            } => {
                let kernel = compile_spec(spec)?;
                let (gc, gs) = level_zero_cnn_dispatch_dims(spec);
                let arg = LevelZeroArg::BufferOffset(&arena_buf, tensor_byte_offset(concat_tensor));
                builder.add_dispatch(&kernel, &[arg], gc, gs)?;
                builder.add_barrier()?;
            }
            FusedOp::Upsample {
                spec,
                input,
                output,
                ..
            } => {
                let kernel = compile_spec(spec)?;
                let (gc, gs) = level_zero_cnn_dispatch_dims(spec);
                builder.add_dispatch(
                    &kernel,
                    &[
                        LevelZeroArg::BufferOffset(&arena_buf, tensor_byte_offset(input)),
                        LevelZeroArg::BufferOffset(&arena_buf, tensor_byte_offset(output)),
                    ],
                    gc,
                    gs,
                )?;
                builder.add_barrier()?;
            }
            FusedOp::C2psaAttnPe {
                spec,
                qkv_input,
                output,
                pe_w_name,
                pe_b_name,
                ..
            } => {
                let L0VisionSpec::SpatialSelfAttentionPeFused {
                    num_heads, dim_v, ..
                } = *spec
                else {
                    unreachable!()
                };
                let kernel = compile_spec(spec)?;
                let pe_ch = num_heads * dim_v;
                let w_packed =
                    pack_weights_dw3x3_to_fsv16(&graph.initializers[pe_w_name].floats, pe_ch)?;
                let b_pad = pad_to_c16(&graph.initializers[pe_b_name].floats);
                let w_buf = alloc_l0_typed(rt, &w_packed, dtype)?;
                let b_buf = alloc_l0_typed(rt, &b_pad, dtype)?;
                weight_bytes += w_buf.byte_len() + b_buf.byte_len();
                let w_idx = weight_bufs.len();
                weight_bufs.push(w_buf);
                let b_idx = weight_bufs.len();
                weight_bufs.push(b_buf);

                let (gc, gs) = level_zero_cnn_dispatch_dims(spec);
                builder.add_dispatch(
                    &kernel,
                    &[
                        LevelZeroArg::BufferOffset(&arena_buf, tensor_byte_offset(qkv_input)),
                        LevelZeroArg::Buffer(&weight_bufs[w_idx]),
                        LevelZeroArg::Buffer(&weight_bufs[b_idx]),
                        LevelZeroArg::BufferOffset(&arena_buf, tensor_byte_offset(output)),
                    ],
                    gc,
                    gs,
                )?;
                builder.add_barrier()?;
            }
        }
    }

    builder.add_timestamp_mark("head_convs")?;

    // Append final fused Detection / E2E TopK-300 head dispatches.
    let (h0, w0) = (in_h / 8, in_w / 8);
    let b0 = LevelZeroArg::BufferOffset(&arena_buf, tensor_byte_offset(&head_scales[0].0.0));
    let c0 = LevelZeroArg::BufferOffset(&arena_buf, tensor_byte_offset(&head_scales[0].1.0));
    let k0 = LevelZeroArg::BufferOffset(&arena_buf, tensor_byte_offset(&head_scales[0].2.0));
    let b1 = LevelZeroArg::BufferOffset(&arena_buf, tensor_byte_offset(&head_scales[1].0.0));
    let c1 = LevelZeroArg::BufferOffset(&arena_buf, tensor_byte_offset(&head_scales[1].1.0));
    let k1 = LevelZeroArg::BufferOffset(&arena_buf, tensor_byte_offset(&head_scales[1].2.0));
    let b2 = LevelZeroArg::BufferOffset(&arena_buf, tensor_byte_offset(&head_scales[2].0.0));
    let c2 = LevelZeroArg::BufferOffset(&arena_buf, tensor_byte_offset(&head_scales[2].1.0));
    let k2 = LevelZeroArg::BufferOffset(&arena_buf, tensor_byte_offset(&head_scales[2].2.0));

    match head_kind {
        YoloHeadKind::Yolo11Dfl {
            num_classes,
            num_kpts,
            reg_max,
        } => {
            let spec = L0VisionSpec::Yolo11DetectHead {
                num_classes,
                num_kpts,
                reg_max,
                h0,
                w0,
                dtype,
            };
            let kernel = compile_spec(&spec)?;
            let (gc, gs) = level_zero_cnn_dispatch_dims(&spec);
            builder.add_dispatch(
                &kernel,
                &[
                    b0,
                    c0,
                    k0,
                    b1,
                    c1,
                    k1,
                    b2,
                    c2,
                    k2,
                    LevelZeroArg::Buffer(&output_buf),
                ],
                gc,
                gs,
            )?;
        }
        YoloHeadKind::Yolo26E2e {
            num_classes,
            num_kpts,
            top_k,
        } => {
            let smax_spec = L0VisionSpec::Yolo26E2eScoreMax {
                num_classes,
                h0,
                w0,
                dtype,
            };
            let smax_k = compile_spec(&smax_spec)?;
            let (gc1, gs1) = level_zero_cnn_dispatch_dims(&smax_spec);
            let max_arg = LevelZeroArg::BufferOffset(&arena_buf, root_byte_off[&max_scores_key]);
            builder.add_dispatch(&smax_k, &[c0, c1, c2, max_arg], gc1, gs1)?;
            builder.add_barrier()?;

            let topk_spec = L0VisionSpec::Yolo26E2eTopK300Gather {
                num_classes,
                num_kpts,
                top_k,
                h0,
                w0,
                dtype,
            };
            let topk_k = compile_spec(&topk_spec)?;
            let (gc2, gs2) = level_zero_cnn_dispatch_dims(&topk_spec);
            let sc2_arg = LevelZeroArg::BufferOffset(&arena_buf, root_byte_off[&scratch2_key]);
            builder.add_dispatch(
                &topk_k,
                &[
                    b0,
                    c0,
                    k0,
                    b1,
                    c1,
                    k1,
                    b2,
                    c2,
                    k2,
                    max_arg,
                    sc2_arg,
                    LevelZeroArg::Buffer(&output_buf),
                ],
                gc2,
                gs2,
            )?;
        }
    }

    let l0_graph = builder.finish()?;
    let stats = YoloL0GraphStats {
        head_kind,
        total_onnx_nodes: graph.nodes.len(),
        fused_dispatches: l0_graph.dispatch_count(),
        unique_kernels: kernel_cache.len(),
        eliminated_concats: concats.len(),
        eliminated_splits: splits.len(),
        total_conv_flops,
        arena_bytes,
        weight_bytes,
        output_shape: graph.output_shape,
    };

    Ok(YoloL0Executor {
        stats,
        input_buf,
        output_buf,
        _arena_buf: arena_buf,
        _weight_bufs: weight_bufs,
        graph: l0_graph,
    })
}
