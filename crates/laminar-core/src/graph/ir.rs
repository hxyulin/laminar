//! Canonical declarative graph IR for Siphon model lowering, optimization, and planning.
//!
//! A [`ModelGraph`] represents a model's forward pass as a topologically ordered SSA DAG of
//! ~20 canonical [`OpKind`] operators (plus backend-fused operators produced by
//! [`crate::graph::lowering`]). Tensor shapes use symbolic dimensions ([`Dim`]) so one graph
//! can be statically analyzed and memory-planned for any `(batch, seq_len)` configuration.

use std::{collections::BTreeMap, fmt, fmt::Write as _};

use anyhow::{bail, ensure};
use serde::{Deserialize, Serialize};

use crate::{KvFormat, LmHeadFormat, WeightFormat};

/// Default byte alignment for device activation buffers (256 B for CUDA/Metal/Vulkan coalescing).
pub const DEFAULT_BUFFER_ALIGN: usize = 256;

/// Opaque identifier for a tensor in a [`ModelGraph`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct TensorId(pub u32);

impl TensorId {
    /// Zero-based index into [`ModelGraph::tensors`].
    #[must_use]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

impl fmt::Display for TensorId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "t{}", self.0)
    }
}

/// Opaque identifier for a node in a [`ModelGraph`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct NodeId(pub u32);

impl NodeId {
    /// Zero-based index into [`ModelGraph::nodes`].
    #[must_use]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

impl fmt::Display for NodeId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "n{}", self.0)
    }
}

/// Element / block-quantized storage format for tensors in a [`ModelGraph`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DType {
    /// IEEE 754 32-bit float (4 B/elem).
    F32,
    /// Brain float 16 (2 B/elem).
    Bf16,
    /// IEEE 754 16-bit float (2 B/elem).
    F16,
    /// FP8 E4M3 without block scales (1 B/elem).
    Fp8E4m3,
    /// Signed 8-bit integer (1 B/elem, native INT8 Tensor Core `m16n8k32` and `dp4a`).
    Int8,
    /// Microscaling FP8: E4M3 payload + 1 byte UE8M0 scale per 32 elements (1.03125 B/elem).
    Mxfp8,
    /// NVIDIA FP4: packed 4-bit E2M1 payload + 1 byte E4M3 scale per 16 elements (4.5 bits/elem).
    Nvfp4,
    /// Block-quantized 4-bit integer: packed 4-bit payload + FP16 scale per 32 elements (4.5 bits/elem).
    Int4,
    /// Unsigned 32-bit integer (4 B/elem).
    U32,
    /// Unsigned 64-bit integer / device pointer table entry (8 B/elem).
    U64,
    /// Signed 32-bit integer (4 B/elem).
    I32,
}

impl DType {
    /// Storage size in bytes for `elems` logical elements, including block scales for
    /// sub-byte / microscaling formats.
    #[must_use]
    pub const fn bytes_for(self, elems: usize) -> usize {
        match self {
            Self::U64 => elems.saturating_mul(8),
            Self::F32 | Self::U32 | Self::I32 => elems.saturating_mul(4),
            Self::Bf16 | Self::F16 => elems.saturating_mul(2),
            Self::Fp8E4m3 | Self::Int8 => elems,
            Self::Mxfp8 => elems.saturating_add(elems.div_ceil(32)),
            Self::Nvfp4 => elems.div_ceil(2).saturating_add(elems.div_ceil(16)),
            Self::Int4 => elems
                .div_ceil(2)
                .saturating_add(elems.div_ceil(32).saturating_mul(2)),
        }
    }

    /// Whether this dtype is a quantized low-precision format (`<= 8` bits/element).
    #[must_use]
    pub const fn is_quantized(self) -> bool {
        matches!(
            self,
            Self::Fp8E4m3 | Self::Int8 | Self::Mxfp8 | Self::Nvfp4 | Self::Int4
        )
    }

    /// Converts a runtime [`WeightFormat`] into the corresponding graph [`DType`].
    #[must_use]
    pub const fn from_weight_format(fmt: WeightFormat) -> Self {
        match fmt {
            WeightFormat::Bf16 => Self::Bf16,
            WeightFormat::Fp8 => Self::Fp8E4m3,
        }
    }

    /// Converts a runtime [`KvFormat`] into the corresponding graph [`DType`].
    #[must_use]
    pub const fn from_kv_format(fmt: KvFormat) -> Self {
        match fmt {
            KvFormat::Bf16 => Self::Bf16,
            KvFormat::Fp8 => Self::Fp8E4m3,
            KvFormat::Nvfp4
            | KvFormat::Nvfp4All
            | KvFormat::Nvfp4G32
            | KvFormat::Nvfp4G32All
            | KvFormat::Mixed => Self::Nvfp4,
        }
    }

    /// Converts a runtime [`LmHeadFormat`] into the corresponding graph [`DType`].
    #[must_use]
    pub const fn from_lm_head_format(fmt: LmHeadFormat) -> Self {
        match fmt {
            LmHeadFormat::Bf16 => Self::Bf16,
            LmHeadFormat::Fp8 => Self::Fp8E4m3,
            LmHeadFormat::Nvfp4 => Self::Nvfp4,
        }
    }

    /// Short lowercase identifier for display and reporting.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::Bf16 => "bf16",
            Self::F16 => "f16",
            Self::Fp8E4m3 => "fp8_e4m3",
            Self::Int8 => "int8",
            Self::Mxfp8 => "mxfp8",
            Self::Nvfp4 => "nvfp4",
            Self::Int4 => "int4",
            Self::U32 => "u32",
            Self::U64 => "u64",
            Self::I32 => "i32",
        }
    }
}

impl fmt::Display for DType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

/// Memory lifetime class of a tensor buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BufferKind {
    /// Transient intermediate activation eligible for static arena reuse.
    Activation,
    /// Immutable model parameter loaded from a checkpoint (or updated by an optimizer step).
    Weight,
    /// Persistent per-stream attention key/value cache.
    KvCache,
    /// Persistent per-stream recurrent or causal-convolution state.
    RecurrentState,
    /// Caller-supplied graph input (e.g. token IDs, positions, training targets).
    Input,
    /// Graph output retained past the final node.
    Output,
    /// Forward activation retained for reverse-mode backward pass (packed in arena with extended liveness).
    SavedActivation,
    /// Parameter or activation gradient tensor produced during reverse-mode autodiff.
    Gradient,
    /// Persistent optimizer state buffer (e.g. AdamW `m`/`v` moments, SGD velocity, FP32 master weights).
    OptimizerState,
}

/// Physical memory tier where a tensor buffer resides.
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[serde(rename_all = "kebab-case")]
pub enum MemoryTier {
    /// Dedicated accelerator VRAM / HBM / GDDR (default).
    #[default]
    Vram,
    /// Page-locked (pinned) host RAM accessible via PCIe DMA / UVA and host CPU.
    HostPinned,
    /// Memory-mapped host RAM / file-backed pages (e.g. `--ple mmap` without mlock).
    HostMmap,
    /// NVMe / block-storage tier requiring asynchronous staging to host or VRAM.
    Nvme,
    /// Coherent unified memory shared by CPU and GPU (e.g. Apple Silicon).
    Unified,
}

impl MemoryTier {
    /// Short lowercase identifier for display and JSON diagnostics.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Vram => "vram",
            Self::HostPinned => "host-pinned",
            Self::HostMmap => "host-mmap",
            Self::Nvme => "nvme",
            Self::Unified => "unified",
        }
    }

    /// Returns `true` if this tier occupies device-visible VRAM / unified working set.
    #[must_use]
    pub const fn is_device_resident(self) -> bool {
        matches!(self, Self::Vram | Self::Unified)
    }

    /// Returns `true` if this tier consumes pinned host RAM.
    #[must_use]
    pub const fn is_host_pinned(self) -> bool {
        matches!(self, Self::HostPinned)
    }
}

impl fmt::Display for MemoryTier {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

/// Logical execution or DMA stream identifier for asynchronous overlap scheduling.
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub struct StreamId(pub u8);

impl StreamId {
    /// Default primary compute stream (`s0`).
    pub const MAIN: Self = Self(0);
    /// Asynchronous DMA / prefetch stream (`s1`).
    pub const DMA: Self = Self(1);
    /// Host CPU-SIMD overlap execution stream (`s2`).
    pub const CPU_OVERLAP: Self = Self(2);
    /// Secondary concurrent device compute stream (`s3`) for independent DAG branches
    /// (e.g. `shared_expert` overlapped with `routed_moe` via Metal concurrent encoder / CUDA dual-stream).
    pub const CONCURRENT: Self = Self(3);
    /// Asynchronous collective communication stream (`s4`) for overlapped NCCL / ring collectives
    /// (DDP `AllReduce`, FSDP `AllGather` / `ReduceScatter`, EP `AllToAll`).
    pub const COMM: Self = Self(4);
}

impl fmt::Display for StreamId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "s{}", self.0)
    }
}

/// Reduction operator for [`OpKind::WarpReduce`] and [`OpKind::AxisReduce`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ReduceOp {
    /// Sum across lanes/elements.
    Sum,
    /// Arithmetic mean across lanes/elements.
    Mean,
    /// Maximum value across lanes/elements.
    Max,
    /// Minimum value across lanes/elements.
    Min,
    /// Index of the maximum value across lanes/elements.
    ArgMax,
}

impl ReduceOp {
    /// Short lowercase identifier.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Sum => "sum",
            Self::Mean => "mean",
            Self::Max => "max",
            Self::Min => "min",
            Self::ArgMax => "argmax",
        }
    }
}

/// Scalar/elementwise micro-op used inside [`OpKind::Unary`], [`OpKind::Binary`], and
/// backend-fused [`OpKind::FusedPointwise`] DAGs.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", content = "arg", rename_all = "snake_case")]
pub enum PointwiseOp {
    /// Unary negation `-x`.
    Neg,
    /// Unary absolute value `|x|`.
    Abs,
    /// Natural exponential `exp(x)`.
    Exp,
    /// Natural logarithm `ln(x)`.
    Log,
    /// Square root `sqrt(x)`.
    Sqrt,
    /// Reciprocal square root `1 / sqrt(x)`.
    Rsqrt,
    /// Sine `sin(x)`.
    Sin,
    /// Cosine `cos(x)`.
    Cos,
    /// Hyperbolic tangent `tanh(x)`.
    Tanh,
    /// Logistic sigmoid `1 / (1 + exp(-x))`.
    Sigmoid,
    /// Rectified linear unit `max(0, x)`.
    Relu,
    /// Squared ReLU `max(0, x)^2`.
    Relu2,
    /// SiLU / Swish activation `x * sigmoid(x)`.
    Silu,
    /// Approximate GELU activation.
    Gelu,
    /// Square `x * x`.
    Square,
    /// Reciprocal `1 / x`.
    Recip,
    /// Multiply by constant `x * c`.
    Scale(f32),
    /// Add constant `x + c`.
    AddScalar(f32),
    /// Clamp to `[min, max]`.
    Clamp { min: f32, max: f32 },
    /// Leaky ReLU `x >= 0 ? x : alpha * x`.
    LeakyRelu(f32),
    /// Elementwise cast to `dtype` (compute remains in FP32 inside fused DAGs).
    Cast(DType),
    /// Binary addition `a + b`.
    Add,
    /// Binary subtraction `a - b`.
    Sub,
    /// Binary multiplication `a * b`.
    Mul,
    /// Binary division `a / b`.
    Div,
    /// Binary maximum `max(a, b)`.
    Max,
    /// Binary minimum `min(a, b)`.
    Min,
    /// Binary power `pow(a, b)`.
    Pow,
    /// Ternary select `cond != 0 ? a : b`.
    Where,
}

impl PointwiseOp {
    /// Expected number of operands for this micro-op.
    #[must_use]
    pub const fn arity(self) -> usize {
        match self {
            Self::Add | Self::Sub | Self::Mul | Self::Div | Self::Max | Self::Min | Self::Pow => 2,
            Self::Where => 3,
            _ => 1,
        }
    }

    /// Short canonical identifier.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Neg => "neg",
            Self::Abs => "abs",
            Self::Exp => "exp",
            Self::Log => "log",
            Self::Sqrt => "sqrt",
            Self::Rsqrt => "rsqrt",
            Self::Sin => "sin",
            Self::Cos => "cos",
            Self::Tanh => "tanh",
            Self::Sigmoid => "sigmoid",
            Self::Relu => "relu",
            Self::Relu2 => "relu2",
            Self::Silu => "silu",
            Self::Gelu => "gelu",
            Self::Square => "square",
            Self::Recip => "recip",
            Self::Scale(_) => "scale",
            Self::AddScalar(_) => "add_scalar",
            Self::Clamp { .. } => "clamp",
            Self::LeakyRelu(_) => "leaky_relu",
            Self::Cast(_) => "cast",
            Self::Add => "add",
            Self::Sub => "sub",
            Self::Mul => "mul",
            Self::Div => "div",
            Self::Max => "max",
            Self::Min => "min",
            Self::Pow => "pow",
            Self::Where => "where",
        }
    }
}

/// One SSA micro-operation inside a fused [`OpKind::FusedPointwise`] kernel.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PointwiseStep {
    /// Elementwise operator to execute.
    pub op: PointwiseOp,
    /// Operand value indices into `[input_0, ..., input_{K-1}, step_0, ..., step_{i-1}]`.
    pub args: Vec<usize>,
}

/// Typed static attribute value attached to [`OpKind::Custom`] nodes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", content = "value", rename_all = "snake_case")]
pub enum CustomAttr {
    /// Signed 64-bit integer attribute.
    Int(i64),
    /// 64-bit floating-point attribute.
    Float(f64),
    /// Boolean flag attribute.
    Bool(bool),
    /// String attribute.
    Str(String),
    /// Integer list attribute.
    IntList(Vec<i64>),
    /// Float list attribute.
    FloatList(Vec<f64>),
}

impl fmt::Display for ReduceOp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

/// Execution device target for an operator, supporting hybrid GPU + CPU-SIMD + PCIe UVA offload.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ExecTarget {
    /// Let the lowering pass assign placement based on backend capabilities.
    #[default]
    Auto,
    /// Execute on the primary accelerator (CUDA / Metal / Vulkan) with device-resident weights.
    Device,
    /// Execute on host CPU using SIMD (e.g. AVX-512 BF16 / AVX2+FMA offloaded MoE experts).
    CpuSimd,
    /// Execute on GPU reading host-pinned tensors over PCIe Unified Virtual Addressing (UVA).
    GpuUva,
    /// Split execution simultaneously across CPU-SIMD (DDR) and GPU-UVA (PCIe) buses.
    HybridDualBus,
    /// Execute on an asynchronous copy / prefetch DMA engine.
    DmaEngine,
}

impl ExecTarget {
    /// Human-readable label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Device => "device",
            Self::CpuSimd => "cpu-simd",
            Self::GpuUva => "gpu-uva",
            Self::HybridDualBus => "dual-bus",
            Self::DmaEngine => "dma",
        }
    }

    /// Returns `true` if this target executes with host-offloaded parameter weights.
    #[must_use]
    pub const fn is_host_offload(self) -> bool {
        matches!(self, Self::CpuSimd | Self::GpuUva | Self::HybridDualBus)
    }
}

impl fmt::Display for ExecTarget {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

/// Symbolic tensor dimension resolved at memory-planning time for a concrete `(batch, seq_len)`.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Dim {
    /// Compile-time constant extent.
    Const(usize),
    /// Concurrent stream / batch size `B`.
    Batch,
    /// Sequence tokens per stream `S` (1 during plain decode, `> 1` during prefill/verify).
    SeqLen,
    /// Flattened token rows `B * S`.
    BatchSeq,
    /// Scaled symbolic dimension `dim * factor`.
    Mul(Box<Self>, usize),
    /// Ceiling-divided symbolic dimension `ceil(dim / divisor)`.
    DivCeil(Box<Self>, usize),
}

impl Dim {
    /// Resolves this symbolic dimension for concrete `(batch, seq_len)`.
    #[must_use]
    pub fn resolve(&self, batch: usize, seq_len: usize) -> usize {
        match self {
            Self::Const(n) => *n,
            Self::Batch => batch,
            Self::SeqLen => seq_len,
            Self::BatchSeq => batch.saturating_mul(seq_len),
            Self::Mul(inner, factor) => inner.resolve(batch, seq_len).saturating_mul(*factor),
            Self::DivCeil(inner, divisor) => {
                let d = (*divisor).max(1);
                inner.resolve(batch, seq_len).div_ceil(d)
            }
        }
    }
}

impl fmt::Display for Dim {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Const(n) => write!(f, "{n}"),
            Self::Batch => f.write_str("B"),
            Self::SeqLen => f.write_str("S"),
            Self::BatchSeq => f.write_str("B*S"),
            Self::Mul(inner, factor) => write!(f, "({inner}*{factor})"),
            Self::DivCeil(inner, divisor) => write!(f, "ceil({inner}/{divisor})"),
        }
    }
}

/// Symbolic tensor shape composed of [`Dim`] extents.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Shape(pub Vec<Dim>);

impl Shape {
    /// Creates a shape from a vector of symbolic dimensions.
    #[must_use]
    pub fn new(dims: impl Into<Vec<Dim>>) -> Self {
        Self(dims.into())
    }

    /// 2D flattened token activation shape `[B*S, cols]`.
    #[must_use]
    pub fn tokens(cols: usize) -> Self {
        Self(vec![Dim::BatchSeq, Dim::Const(cols)])
    }

    /// 2D constant matrix shape `[rows, cols]`.
    #[must_use]
    pub fn matrix(rows: usize, cols: usize) -> Self {
        Self(vec![Dim::Const(rows), Dim::Const(cols)])
    }

    /// 1D constant vector shape `[len]`.
    #[must_use]
    pub fn vector(len: usize) -> Self {
        Self(vec![Dim::Const(len)])
    }

    /// Tensor rank (number of dimensions).
    #[must_use]
    pub fn rank(&self) -> usize {
        self.0.len()
    }

    /// Slice of symbolic dimensions.
    #[must_use]
    pub fn dims(&self) -> &[Dim] {
        &self.0
    }

    /// Resolves every dimension for concrete `(batch, seq_len)`.
    #[must_use]
    pub fn resolve(&self, batch: usize, seq_len: usize) -> Vec<usize> {
        self.0.iter().map(|d| d.resolve(batch, seq_len)).collect()
    }

    /// Total number of logical elements for concrete `(batch, seq_len)`.
    #[must_use]
    pub fn numel(&self, batch: usize, seq_len: usize) -> usize {
        self.0.iter().fold(1usize, |acc, d| {
            acc.saturating_mul(d.resolve(batch, seq_len))
        })
    }

    /// Total storage size in bytes for `dtype` at concrete `(batch, seq_len)`.
    #[must_use]
    pub fn byte_size(&self, dtype: DType, batch: usize, seq_len: usize) -> usize {
        dtype.bytes_for(self.numel(batch, seq_len))
    }
}

impl fmt::Display for Shape {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("[")?;
        for (i, dim) in self.0.iter().enumerate() {
            if i > 0 {
                f.write_str(", ")?;
            }
            write!(f, "{dim}")?;
        }
        f.write_str("]")
    }
}

/// Metadata describing a single tensor buffer in a [`ModelGraph`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TensorDesc {
    /// Unique identifier matching its index in [`ModelGraph::tensors`].
    pub id: TensorId,
    /// Human-readable tensor name.
    pub name: String,
    /// Element or block-quantized storage dtype.
    pub dtype: DType,
    /// Symbolic tensor dimensions.
    pub shape: Shape,
    /// Buffer lifetime classification.
    pub kind: BufferKind,
    /// Optional checkpoint safetensors key for [`BufferKind::Weight`] tensors.
    pub weight_key: Option<String>,
    /// Required byte alignment (power of two, typically [`DEFAULT_BUFFER_ALIGN`]).
    pub align: usize,
    /// Physical memory tier placement for VRAM vs. host/NVMe planning.
    #[serde(default)]
    pub placement: MemoryTier,
    /// Whether reverse-mode autodiff should compute gradients with respect to this tensor.
    #[serde(default)]
    pub requires_grad: bool,
}

/// Direction of a distributed KV-cache transfer for disaggregated prefill/decode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum KvTransferDirection {
    /// Send KV cache pages to a peer rank/node.
    Send,
    /// Receive KV cache pages from a peer rank/node.
    Recv,
}

/// Canonical and backend-fused operators in the `siphon-graph` IR.
///
/// The first 21 variants form the canonical architecture-agnostic operator set covering
/// dense transformers, Mixture-of-Experts, hybrid GDN/QSA, looped transformers, vision,
/// and distributed collective/KV-transfer hooks. The final 4 `Fused*` variants are produced
/// exclusively by [`crate::graph::lowering::optimize_graph`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum OpKind {
    // -- Canonical Operators (~20) --
    /// Token embedding lookup: `inputs = [token_ids, embed_weight]`, `outputs = [hidden]`.
    Embed {
        vocab_size: usize,
        hidden_size: usize,
    },
    /// Root-mean-square layer normalization: `inputs = [x, weight]`, `outputs = [normed]`.
    RmsNorm { eps: f32, one_plus_weight: bool },
    /// Dense linear projection `x @ W^T (+ b)`: `inputs = [x, weight(, bias)]`, `outputs = [y]`.
    Linear {
        in_features: usize,
        out_features: usize,
        weight_dtype: DType,
        has_bias: bool,
    },
    /// Rotary position embedding (standard, partial, or 3D M-RoPE): `inputs = [q, k]`, `outputs = [q_rot, k_rot]`.
    Rope {
        head_dim: usize,
        rope_theta: f64,
        partial_rotary_dim: Option<usize>,
        mrope: bool,
    },
    /// Scaled dot-product attention (MHA/GQA, full or sliding-window, padded or packed varlen):
    /// `inputs = [q, k, v, kv_cache(, cu_seqlens)]`, `outputs = [attn_out]`.
    Sdpa {
        num_q_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        causal: bool,
        sliding_window: Option<usize>,
        kv_dtype: DType,
        /// Packed variable-length sequences indexed by `cu_seqlens` (`U32 [B + 1]`).
        #[serde(default)]
        varlen: bool,
    },
    /// Qwen Sparse Attention (compressed indexer + top-k sparse attention): `inputs = [q, k, v, kv_cache]`, `outputs = [attn_out]`.
    Qsa {
        num_q_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        topk: usize,
        compress_ratio: usize,
        kv_dtype: DType,
    },
    /// Gated DeltaNet recurrent linear attention update: `inputs = [qkv, recurrent_state]`, `outputs = [out]`.
    GdnRecurrent {
        num_key_heads: usize,
        num_value_heads: usize,
        head_dim: usize,
        state_dtype: DType,
    },
    /// Causal depthwise 1D convolution with rolling state: `inputs = [x, weight, conv_state]`, `outputs = [out]`.
    Conv1d {
        channels: usize,
        kernel_size: usize,
        dilation: usize,
    },
    /// SwiGLU elementwise gate activation `silu(gate) * up`: `inputs = [gate, up]`, `outputs = [out]`.
    SiluMul,
    /// Elementwise Gaussian Error Linear Unit: `inputs = [x]`, `outputs = [out]`.
    Gelu,
    /// Elementwise addition `lhs + rhs`: `inputs = [lhs, rhs]`, `outputs = [out]`.
    Add,
    /// Elementwise multiplication `lhs * rhs`: `inputs = [lhs, rhs]`, `outputs = [out]`.
    Mul,
    /// Hyper-Connections multi-stream residual mix/inject: `inputs = [streams, ...mix]`, `outputs = [out]`.
    ResidualMix { width: usize },
    /// Mixture-of-Experts top-k router: `inputs = [x, router_weight]`, `outputs = [indices, weights]`.
    MoeRoute {
        num_experts: usize,
        top_k: usize,
        norm_topk_prob: bool,
    },
    /// Mixture-of-Experts routed SwiGLU expert FFN: `inputs = [x, indices, weights, experts_weight]`, `outputs = [out]`.
    MoeExpertFfn {
        num_experts: usize,
        top_k: usize,
        hidden_size: usize,
        intermediate_size: usize,
        weight_dtype: DType,
        target: ExecTarget,
    },
    /// Per-Layer N-gram Embedding (PLE) gated residual injection: `inputs = [x, ple_conv, ple_weight]`, `outputs = [out]`.
    PleGate { ple_dim: usize },
    /// Cast / block-quantize activations to `dst_dtype`: `inputs = [x]`, `outputs = [out]`.
    CastQuant { dst_dtype: DType },
    /// Output vocabulary projection `x @ lm_head^T`: `inputs = [x, lm_head_weight]`, `outputs = [logits]`.
    LmHead {
        vocab_size: usize,
        hidden_size: usize,
        weight_dtype: DType,
    },
    /// Token sampling (greedy argmax or temperature/top-p/top-k): `inputs = [logits]`, `outputs = [token_ids]`.
    Sample,
    /// Tensor-parallel collective all-reduce hook (Phase 4 `siphon-comm`): `inputs = [x]`, `outputs = [out]`.
    AllReduce { world_size: usize },
    /// Disaggregated KV-cache RDMA transfer hook (Phase 4 `siphon-comm`): `inputs = [kv_cache]`, `outputs = [out]`.
    KvTransfer { direction: KvTransferDirection },

    // -- Placement, Async DMA & Irregular-Op Primitives --
    /// Asynchronous memory tier copy (e.g. `HostPinned -> Vram` or `Vram -> HostPinned`):
    /// `inputs = [src]`, `outputs = [dst]`.
    AsyncCopy {
        src_tier: MemoryTier,
        dst_tier: MemoryTier,
    },
    /// Non-blocking prefetch hint moving a tensor toward `target_tier`:
    /// `inputs = [src]`, `outputs = []` (or `[hint_out]`).
    Prefetch { target_tier: MemoryTier },
    /// Irregular grouped GEMM over `num_groups` expert/batch tiles with `top_k` active selections:
    /// `inputs = [x, indices, weights]`, `outputs = [out]`.
    GroupedGemm { num_groups: usize, top_k: usize },
    /// Quantized or indexed scatter/gather lookup (e.g. LUT / sparse KV / PLE n-gram gather):
    /// `inputs = [table, indices]`, `outputs = [out]`.
    IndexedGather { index_bits: u8 },
    /// Generic linear/recurrent state step (GDN / Mamba / RWKV / state-space update):
    /// `inputs = [qkv, state]`, `outputs = [out]`.
    RecurrentStateStep { head_dim: usize, num_heads: usize },
    /// Subgroup / warp-level reduction along the inner dimension:
    /// `inputs = [x]`, `outputs = [reduced]`.
    WarpReduce { op: ReduceOp },

    // -- Backend-Fused Operators --
    /// Fused `Add -> RmsNorm`: `inputs = [lhs, rhs, norm_weight]`,
    /// `outputs = [normed]` (single-use) or `[normed, sum]` (dual-output residual-carrying).
    FusedAddRmsNorm { eps: f32, one_plus_weight: bool },
    /// Fused `RmsNorm -> CastQuant`: `inputs = [x, norm_weight]`, `outputs = [quantized]`.
    FusedRmsNormQuant {
        eps: f32,
        one_plus_weight: bool,
        dst_dtype: DType,
    },
    /// Fused parallel `Linear(gate) + Linear(up) -> SiluMul`: `inputs = [x, gate_weight, up_weight]`, `outputs = [out]`.
    FusedGateUpSilu {
        in_features: usize,
        intermediate_size: usize,
        weight_dtype: DType,
    },
    /// Fused `Linear -> Add`: `inputs = [x, weight, residual]`, `outputs = [out]`.
    FusedLinearAdd {
        in_features: usize,
        out_features: usize,
        weight_dtype: DType,
    },
    /// Horizontally packed sibling `Linear` projections sharing one input activation
    /// (e.g. `Q+K+V`, `in_proj_qkvz+in_proj_ab`, unpacked `gate+up`):
    /// `inputs = [x, w_0, w_1, ...]`, `outputs = [out_0, out_1, ...]`.
    FusedHorizontalLinear {
        in_features: usize,
        out_splits: Vec<usize>,
        weight_dtype: DType,
    },
    /// Fused causal depthwise `Conv1d(+SiLU) -> GdnRecurrent`:
    /// `inputs = [qkvz, conv_weight, conv_state, rec_state, ab]`, `outputs = [gdn_out]`.
    FusedConv1dGdn {
        channels: usize,
        kernel_size: usize,
        num_key_heads: usize,
        num_value_heads: usize,
        head_dim: usize,
        state_dtype: DType,
    },
    /// Fused MoE router projection + register/SMEM top-K softmax selection:
    /// `inputs = [x, router_weight]`, `outputs = [indices, weights]`.
    FusedRouterTopK {
        num_experts: usize,
        top_k: usize,
        norm_topk_prob: bool,
    },

    // -- Training, Loss, Backward & Optimizer Operators --
    /// Elementwise constant scaling `x * factor` (e.g. LoRA `alpha / rank`, loss scaling):
    /// `inputs = [x]`, `outputs = [out]`.
    Scale { factor: f32 },
    /// Fused online log-sum-exp cross-entropy loss:
    /// `inputs = [logits, targets]`, `outputs = [loss]` (scalar `[1]` mean loss).
    CrossEntropyLoss {
        vocab_size: usize,
        ignore_index: Option<u32>,
    },
    /// Backward pass wrt input of `Linear`: `dX = dY @ W`:
    /// `inputs = [d_y, weight]`, `outputs = [d_x]`.
    LinearBwdInput {
        in_features: usize,
        out_features: usize,
        weight_dtype: DType,
    },
    /// Backward pass wrt weight of `Linear`: `dW (+)= dY^T @ X`:
    /// `inputs = [d_y, x]`, `outputs = [d_w]`.
    LinearBwdWeight {
        in_features: usize,
        out_features: usize,
        accumulate: bool,
    },
    /// Backward pass of `RmsNorm`:
    /// `inputs = [d_y, x, weight]`, `outputs = [d_x, d_w]`.
    RmsNormBwd { eps: f32, one_plus_weight: bool },
    /// Backward pass of `SiluMul`:
    /// `inputs = [d_y, gate, up]`, `outputs = [d_gate, d_up]`.
    SiluMulBwd,
    /// Backward pass of `Gelu`:
    /// `inputs = [d_y, x]`, `outputs = [d_x]`.
    GeluBwd,
    /// Backward pass of `Rope`:
    /// `inputs = [d_q, d_k]`, `outputs = [d_q_in, d_k_in]`.
    RopeBwd {
        head_dim: usize,
        rope_theta: f64,
        partial_rotary_dim: Option<usize>,
        mrope: bool,
    },
    /// FlashAttention-style recompute backward pass of `Sdpa`:
    /// `inputs = [d_out, q, k, v, out(, cu_seqlens)]`, `outputs = [d_q, d_k, d_v]`.
    SdpaBwd {
        num_q_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        causal: bool,
        sliding_window: Option<usize>,
        /// Packed variable-length sequences indexed by `cu_seqlens` (`U32 [B + 1]`).
        #[serde(default)]
        varlen: bool,
    },
    /// Backward pass of `Embed` (scatter-add into vocabulary gradient table):
    /// `inputs = [d_hidden, token_ids]`, `outputs = [d_embed]`.
    EmbedBwd {
        vocab_size: usize,
        hidden_size: usize,
    },
    /// Backward pass of `CrossEntropyLoss`:
    /// `inputs = [logits, targets, d_loss]`, `outputs = [d_logits]`.
    CrossEntropyBwd {
        vocab_size: usize,
        ignore_index: Option<u32>,
    },
    /// Global L2 gradient clipping `g * min(1.0, max_norm / ||g||_2)`:
    /// `inputs = [grad]`, `outputs = [clipped_grad]`.
    GradClipNorm { max_norm: f32 },
    /// Decoupled AdamW parameter update step:
    /// `inputs = [param, grad, exp_avg, exp_avg_sq]`, `outputs = [param_out, exp_avg_out, exp_avg_sq_out]`.
    AdamWStep {
        lr: f32,
        beta1: f32,
        beta2: f32,
        eps: f32,
        weight_decay: f32,
        step: u32,
    },
    /// SGD (with optional momentum & weight decay) parameter update step:
    /// `inputs = [param, grad(, velocity)]`, `outputs = [param_out(, velocity_out)]`.
    SgdStep {
        lr: f32,
        momentum: f32,
        weight_decay: f32,
    },
    /// Row-sum bias gradient reduction for `Linear` with `has_bias = true`:
    /// `inputs = [d_y]`, `outputs = [d_bias]`.
    BiasBwd { features: usize },

    // -- General Tensor Algebra, Norms, Losses, Layout & Fusable Pointwise IR --
    /// Constant scalar fill producing a tensor filled with `value`: `inputs = []`, `outputs = [out]`.
    Fill { value: f32 },
    /// Generic unary elementwise op: `inputs = [x]`, `outputs = [out]`.
    Unary { op: PointwiseOp },
    /// Generic binary elementwise op (supports last-dim broadcasting): `inputs = [lhs, rhs]`, `outputs = [out]`.
    Binary { op: PointwiseOp },
    /// Elementwise ternary select `cond != 0 ? a : b`: `inputs = [cond, a, b]`, `outputs = [out]`.
    Where,
    /// Backend-fused arbitrary elementwise micro-DAG ("Inductor-lite"):
    /// `inputs = [in_0, ..., in_{num_inputs-1}]`, `outputs = [out_0, ...]`.
    FusedPointwise {
        num_inputs: usize,
        steps: Vec<PointwiseStep>,
        output_steps: Vec<usize>,
    },
    /// General axis reduction (`Sum`, `Mean`, `Max`, `Min`):
    /// `inputs = [x]`, `outputs = [reduced]`.
    AxisReduce {
        op: ReduceOp,
        axis: i32,
        keep_dim: bool,
    },
    /// Backward pass of [`OpKind::AxisReduce`]:
    /// `inputs = [d_out, x(, out)]`, `outputs = [d_x]`.
    AxisReduceBwd {
        op: ReduceOp,
        axis: i32,
        reduce_len: usize,
    },
    /// Standard LayerNorm `(x - mean) / sqrt(var + eps) * weight (+ bias)`:
    /// `inputs = [x, weight(, bias)]`, `outputs = [out]`.
    LayerNorm { eps: f32, has_bias: bool },
    /// Backward pass of [`OpKind::LayerNorm`]:
    /// `inputs = [d_y, x, weight]`, `outputs = [d_x(, d_w)(, d_b)]`.
    LayerNormBwd { eps: f32, has_bias: bool },
    /// Numerically stable softmax along `axis` (default `-1`):
    /// `inputs = [x]`, `outputs = [probs]`.
    Softmax { axis: i32 },
    /// Backward pass of [`OpKind::Softmax`]:
    /// `inputs = [d_y, probs]`, `outputs = [d_x]`.
    SoftmaxBwd { axis: i32 },
    /// Deterministic Philox-seeded dropout `mask(seed, idx) ? x / (1 - p) : 0`:
    /// `inputs = [x]`, `outputs = [out]`.
    Dropout { p: f32, seed: u64 },
    /// Backward pass of [`OpKind::Dropout`] (re-generates identical Philox mask):
    /// `inputs = [d_y]`, `outputs = [d_x]`.
    DropoutBwd { p: f32, seed: u64 },
    /// Mean-squared error loss `mean((pred - target)^2)`:
    /// `inputs = [pred, target]`, `outputs = [loss]` (scalar `[1]`).
    MseLoss,
    /// Backward pass of [`OpKind::MseLoss`]:
    /// `inputs = [pred, target, d_loss]`, `outputs = [d_pred]`.
    MseLossBwd,
    /// Batched matrix multiplication `op(A) @ op(B)` over leading batch dimensions:
    /// `inputs = [a, b]`, `outputs = [c]`.
    Bmm { trans_a: bool, trans_b: bool },
    /// Zero-copy/logical reshape preserving element count: `inputs = [x]`, `outputs = [out]`.
    Reshape { target_shape: Shape },
    /// Axis transpose swapping `dim0` and `dim1`: `inputs = [x]`, `outputs = [out]`.
    Transpose { dim0: usize, dim1: usize },
    /// Contiguous slice along `axis` for `[start .. start + len)`: `inputs = [x]`, `outputs = [out]`.
    Slice {
        axis: usize,
        start: usize,
        len: usize,
    },
    /// Concatenation of multiple tensors along `axis`: `inputs = [x0, x1, ...]`, `outputs = [out]`.
    Concat { axis: usize },

    // -- Distributed Collectives (SPMD: DDP / FSDP / ZeRO / TP / EP) --
    /// Collective all-gather across `world_size` ranks concatenating along `axis`:
    /// `inputs = [local_shard]`, `outputs = [gathered]`.
    AllGather { world_size: usize, axis: usize },
    /// Collective reduce-scatter across `world_size` ranks summing and sharding along `axis`:
    /// `inputs = [full_tensor]`, `outputs = [local_shard]`.
    ReduceScatter { world_size: usize, axis: usize },
    /// Collective all-to-all exchange across `world_size` ranks (Expert / Context Parallelism):
    /// `inputs = [x]`, `outputs = [out]`.
    AllToAll {
        world_size: usize,
        split_axis: usize,
        concat_axis: usize,
    },

    // -- Open Extensibility --
    /// User-registered custom operator with typed static attributes and optional reverse-mode
    /// VJP operator name (backed by `CustomKernelOp` / `.lam` inline lowering).
    Custom {
        name: String,
        #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
        attrs: BTreeMap<String, CustomAttr>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        vjp_op: Option<String>,
    },
}

impl OpKind {
    /// Canonical static name of this operator for statistics and reporting.
    #[must_use]
    pub const fn canonical_name(&self) -> &'static str {
        match self {
            Self::Embed { .. } => "Embed",
            Self::RmsNorm { .. } => "RmsNorm",
            Self::Linear { .. } => "Linear",
            Self::Rope { .. } => "Rope",
            Self::Sdpa { .. } => "Sdpa",
            Self::Qsa { .. } => "Qsa",
            Self::GdnRecurrent { .. } => "GdnRecurrent",
            Self::Conv1d { .. } => "Conv1d",
            Self::SiluMul => "SiluMul",
            Self::Gelu => "Gelu",
            Self::Add => "Add",
            Self::Mul => "Mul",
            Self::ResidualMix { .. } => "ResidualMix",
            Self::MoeRoute { .. } => "MoeRoute",
            Self::MoeExpertFfn { .. } => "MoeExpertFfn",
            Self::PleGate { .. } => "PleGate",
            Self::CastQuant { .. } => "CastQuant",
            Self::LmHead { .. } => "LmHead",
            Self::Sample => "Sample",
            Self::AllReduce { .. } => "AllReduce",
            Self::KvTransfer { .. } => "KvTransfer",
            Self::AsyncCopy { .. } => "AsyncCopy",
            Self::Prefetch { .. } => "Prefetch",
            Self::GroupedGemm { .. } => "GroupedGemm",
            Self::IndexedGather { .. } => "IndexedGather",
            Self::RecurrentStateStep { .. } => "RecurrentStateStep",
            Self::WarpReduce { .. } => "WarpReduce",
            Self::FusedAddRmsNorm { .. } => "FusedAddRmsNorm",
            Self::FusedRmsNormQuant { .. } => "FusedRmsNormQuant",
            Self::FusedGateUpSilu { .. } => "FusedGateUpSilu",
            Self::FusedLinearAdd { .. } => "FusedLinearAdd",
            Self::FusedHorizontalLinear { .. } => "FusedHorizontalLinear",
            Self::FusedConv1dGdn { .. } => "FusedConv1dGdn",
            Self::FusedRouterTopK { .. } => "FusedRouterTopK",
            Self::Scale { .. } => "Scale",
            Self::CrossEntropyLoss { .. } => "CrossEntropyLoss",
            Self::LinearBwdInput { .. } => "LinearBwdInput",
            Self::LinearBwdWeight { .. } => "LinearBwdWeight",
            Self::RmsNormBwd { .. } => "RmsNormBwd",
            Self::SiluMulBwd => "SiluMulBwd",
            Self::GeluBwd => "GeluBwd",
            Self::RopeBwd { .. } => "RopeBwd",
            Self::SdpaBwd { .. } => "SdpaBwd",
            Self::EmbedBwd { .. } => "EmbedBwd",
            Self::CrossEntropyBwd { .. } => "CrossEntropyBwd",
            Self::GradClipNorm { .. } => "GradClipNorm",
            Self::AdamWStep { .. } => "AdamWStep",
            Self::SgdStep { .. } => "SgdStep",
            Self::BiasBwd { .. } => "BiasBwd",
            Self::Fill { .. } => "Fill",
            Self::Unary { .. } => "Unary",
            Self::Binary { .. } => "Binary",
            Self::Where => "Where",
            Self::FusedPointwise { .. } => "FusedPointwise",
            Self::AxisReduce { .. } => "AxisReduce",
            Self::AxisReduceBwd { .. } => "AxisReduceBwd",
            Self::LayerNorm { .. } => "LayerNorm",
            Self::LayerNormBwd { .. } => "LayerNormBwd",
            Self::Softmax { .. } => "Softmax",
            Self::SoftmaxBwd { .. } => "SoftmaxBwd",
            Self::Dropout { .. } => "Dropout",
            Self::DropoutBwd { .. } => "DropoutBwd",
            Self::MseLoss => "MseLoss",
            Self::MseLossBwd => "MseLossBwd",
            Self::Bmm { .. } => "Bmm",
            Self::Reshape { .. } => "Reshape",
            Self::Transpose { .. } => "Transpose",
            Self::Slice { .. } => "Slice",
            Self::Concat { .. } => "Concat",
            Self::AllGather { .. } => "AllGather",
            Self::ReduceScatter { .. } => "ReduceScatter",
            Self::AllToAll { .. } => "AllToAll",
            Self::Custom { .. } => "Custom",
        }
    }

    /// Whether this operator is a backend-fused composite op.
    #[must_use]
    pub const fn is_fused(&self) -> bool {
        matches!(
            self,
            Self::FusedAddRmsNorm { .. }
                | Self::FusedRmsNormQuant { .. }
                | Self::FusedGateUpSilu { .. }
                | Self::FusedLinearAdd { .. }
                | Self::FusedHorizontalLinear { .. }
                | Self::FusedConv1dGdn { .. }
                | Self::FusedRouterTopK { .. }
                | Self::FusedPointwise { .. }
        )
    }

    /// Execution target of this operator (`CpuSimd`/`GpuUva`/`HybridDualBus` for offloaded MoE,
    /// `DmaEngine` for async transfers/prefetches, otherwise `Device`).
    #[must_use]
    pub const fn exec_target(&self) -> ExecTarget {
        match self {
            Self::MoeExpertFfn { target, .. } => *target,
            Self::AsyncCopy { .. } | Self::Prefetch { .. } => ExecTarget::DmaEngine,
            _ => ExecTarget::Device,
        }
    }
}

/// A single operation node in a [`ModelGraph`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Node {
    /// Unique identifier matching its index in [`ModelGraph::nodes`].
    pub id: NodeId,
    /// Operator kind and static attributes.
    pub op: OpKind,
    /// Ordered input tensor identifiers.
    pub inputs: Vec<TensorId>,
    /// Ordered output tensor identifiers.
    pub outputs: Vec<TensorId>,
    /// Optional physical decoder layer index (shared across visits in looped models).
    pub layer: Option<usize>,
    /// Human-readable label for diagnostics and profiling.
    pub label: String,
    /// Logical execution / DMA stream for asynchronous overlap scheduling.
    #[serde(default)]
    pub stream: StreamId,
}

/// Declarative, topologically ordered SSA computation graph for an inference model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelGraph {
    /// Human-readable model/graph name.
    pub name: String,
    /// Dense table of tensor descriptors indexed by [`TensorId`].
    pub tensors: Vec<TensorDesc>,
    /// Topologically ordered nodes indexed by [`NodeId`].
    pub nodes: Vec<Node>,
    /// Graph-level input tensors.
    pub inputs: Vec<TensorId>,
    /// Graph-level output tensors.
    pub outputs: Vec<TensorId>,
}

impl ModelGraph {
    /// Creates a new empty [`ModelGraph`].
    #[must_use]
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            tensors: Vec::new(),
            nodes: Vec::new(),
            inputs: Vec::new(),
            outputs: Vec::new(),
        }
    }

    /// Adds a tensor descriptor with explicit kind, optional weight key, and alignment.
    pub fn add_tensor(
        &mut self,
        name: impl Into<String>,
        dtype: DType,
        shape: Shape,
        kind: BufferKind,
        weight_key: Option<String>,
        align: usize,
    ) -> TensorId {
        let id = TensorId(
            u32::try_from(self.tensors.len()).expect("graph tensor count exceeds u32::MAX"),
        );
        self.tensors.push(TensorDesc {
            id,
            name: name.into(),
            dtype,
            shape,
            kind,
            weight_key,
            align: align.max(1),
            placement: MemoryTier::Vram,
            requires_grad: false,
        });
        id
    }

    /// Updates whether reverse-mode autodiff should differentiate with respect to `id`.
    pub fn set_requires_grad(&mut self, id: TensorId, requires_grad: bool) {
        self.tensors[id.index()].requires_grad = requires_grad;
    }

    /// Declares a trainable parameter weight (`requires_grad = true`) with an optional checkpoint key.
    pub fn add_trainable_weight(
        &mut self,
        name: impl Into<String>,
        dtype: DType,
        shape: Shape,
        weight_key: Option<String>,
    ) -> TensorId {
        let id = self.add_weight(name, dtype, shape, weight_key);
        self.set_requires_grad(id, true);
        id
    }

    /// Declares a gradient tensor produced by reverse-mode autodiff.
    pub fn add_gradient(
        &mut self,
        name: impl Into<String>,
        dtype: DType,
        shape: Shape,
    ) -> TensorId {
        self.add_tensor(
            name,
            dtype,
            shape,
            BufferKind::Gradient,
            None,
            DEFAULT_BUFFER_ALIGN,
        )
    }

    /// Declares a persistent optimizer state tensor (e.g. AdamW `m` or `v`, SGD velocity).
    pub fn add_optimizer_state(
        &mut self,
        name: impl Into<String>,
        dtype: DType,
        shape: Shape,
        placement: MemoryTier,
    ) -> TensorId {
        let id = self.add_tensor(
            name,
            dtype,
            shape,
            BufferKind::OptimizerState,
            None,
            DEFAULT_BUFFER_ALIGN,
        );
        self.set_tensor_placement(id, placement);
        id
    }

    /// Updates the [`MemoryTier`] placement of an existing tensor.
    pub fn set_tensor_placement(&mut self, id: TensorId, placement: MemoryTier) {
        self.tensors[id.index()].placement = placement;
    }

    /// Declares an immutable weight tensor placed in a specific [`MemoryTier`].
    pub fn add_weight_in_tier(
        &mut self,
        name: impl Into<String>,
        dtype: DType,
        shape: Shape,
        weight_key: Option<String>,
        placement: MemoryTier,
    ) -> TensorId {
        let id = self.add_weight(name, dtype, shape, weight_key);
        self.set_tensor_placement(id, placement);
        id
    }

    /// Declares a graph input tensor and registers it in [`Self::inputs`].
    pub fn add_input(&mut self, name: impl Into<String>, dtype: DType, shape: Shape) -> TensorId {
        let id = self.add_tensor(
            name,
            dtype,
            shape,
            BufferKind::Input,
            None,
            DEFAULT_BUFFER_ALIGN,
        );
        self.inputs.push(id);
        id
    }

    /// Declares an immutable weight tensor with an optional checkpoint key.
    pub fn add_weight(
        &mut self,
        name: impl Into<String>,
        dtype: DType,
        shape: Shape,
        weight_key: Option<String>,
    ) -> TensorId {
        self.add_tensor(
            name,
            dtype,
            shape,
            BufferKind::Weight,
            weight_key,
            DEFAULT_BUFFER_ALIGN,
        )
    }

    /// Declares a persistent per-stream KV cache buffer.
    pub fn add_kv_cache(
        &mut self,
        name: impl Into<String>,
        dtype: DType,
        shape: Shape,
    ) -> TensorId {
        self.add_tensor(
            name,
            dtype,
            shape,
            BufferKind::KvCache,
            None,
            DEFAULT_BUFFER_ALIGN,
        )
    }

    /// Declares a persistent per-stream recurrent or causal-convolution state buffer.
    pub fn add_state(&mut self, name: impl Into<String>, dtype: DType, shape: Shape) -> TensorId {
        self.add_tensor(
            name,
            dtype,
            shape,
            BufferKind::RecurrentState,
            None,
            DEFAULT_BUFFER_ALIGN,
        )
    }

    /// Declares a transient activation buffer eligible for static arena reuse.
    pub fn add_activation(
        &mut self,
        name: impl Into<String>,
        dtype: DType,
        shape: Shape,
    ) -> TensorId {
        self.add_tensor(
            name,
            dtype,
            shape,
            BufferKind::Activation,
            None,
            DEFAULT_BUFFER_ALIGN,
        )
    }

    /// Appends a computation node in topological order on [`StreamId::MAIN`].
    pub fn add_node(
        &mut self,
        op: OpKind,
        inputs: Vec<TensorId>,
        outputs: Vec<TensorId>,
        layer: Option<usize>,
        label: impl Into<String>,
    ) -> NodeId {
        self.add_node_on_stream(op, inputs, outputs, layer, StreamId::MAIN, label)
    }

    /// Appends a computation node in topological order on an explicit [`StreamId`].
    pub fn add_node_on_stream(
        &mut self,
        op: OpKind,
        inputs: Vec<TensorId>,
        outputs: Vec<TensorId>,
        layer: Option<usize>,
        stream: StreamId,
        label: impl Into<String>,
    ) -> NodeId {
        let id =
            NodeId(u32::try_from(self.nodes.len()).expect("graph node count exceeds u32::MAX"));
        self.nodes.push(Node {
            id,
            op,
            inputs,
            outputs,
            layer,
            label: label.into(),
            stream,
        });
        id
    }

    /// Marks a tensor as a graph-level output.
    pub fn mark_output(&mut self, id: TensorId) {
        if !self.outputs.contains(&id) {
            self.outputs.push(id);
        }
    }

    /// Looks up a tensor descriptor by [`TensorId`].
    #[must_use]
    pub fn tensor(&self, id: TensorId) -> &TensorDesc {
        &self.tensors[id.index()]
    }

    /// Looks up a node by [`NodeId`].
    #[must_use]
    pub fn node(&self, id: NodeId) -> &Node {
        &self.nodes[id.index()]
    }

    /// Validates structural, topological, and SSA invariants of the graph.
    ///
    /// Specifically checks:
    /// - Tensor and node IDs match their dense storage indices.
    /// - All referenced tensor IDs are in bounds.
    /// - Every tensor alignment is a non-zero power of two.
    /// - Every node input is already defined before the node executes (topological order).
    /// - Every activation/output tensor has at most one producing node (SSA single assignment).
    /// - Weights and graph inputs are never overwritten by nodes.
    /// - Every marked graph output is defined.
    #[expect(
        clippy::too_many_lines,
        reason = "comprehensive structural, alignment, topological, and SSA validation"
    )]
    pub fn validate(&self) -> anyhow::Result<()> {
        let num_tensors = self.tensors.len();

        for (i, desc) in self.tensors.iter().enumerate() {
            ensure!(
                desc.id.index() == i,
                "tensor index mismatch: tensors[{i}] has id {}",
                desc.id
            );
            ensure!(
                desc.align > 0 && desc.align.is_power_of_two(),
                "tensor {} ({}) has invalid alignment {} (must be power of two)",
                desc.id,
                desc.name,
                desc.align
            );
        }

        for &id in &self.inputs {
            ensure!(
                id.index() < num_tensors,
                "graph input {id} out of bounds (tensors={num_tensors})"
            );
        }
        for &id in &self.outputs {
            ensure!(
                id.index() < num_tensors,
                "graph output {id} out of bounds (tensors={num_tensors})"
            );
        }

        let mut defined = vec![false; num_tensors];
        for desc in &self.tensors {
            if matches!(
                desc.kind,
                BufferKind::Input
                    | BufferKind::Weight
                    | BufferKind::KvCache
                    | BufferKind::RecurrentState
                    | BufferKind::OptimizerState
            ) {
                defined[desc.id.index()] = true;
            }
        }
        for &id in &self.inputs {
            defined[id.index()] = true;
        }

        let mut producer: Vec<Option<NodeId>> = vec![None; num_tensors];

        for (i, node) in self.nodes.iter().enumerate() {
            ensure!(
                node.id.index() == i,
                "node index mismatch: nodes[{i}] has id {}",
                node.id
            );

            for &in_id in &node.inputs {
                ensure!(
                    in_id.index() < num_tensors,
                    "node {} ({}) input {in_id} out of bounds",
                    node.id,
                    node.label
                );
                if !defined[in_id.index()] {
                    bail!(
                        "topological violation: node {} ({}) reads undefined tensor {in_id} ({})",
                        node.id,
                        node.label,
                        self.tensors[in_id.index()].name
                    );
                }
            }

            for &out_id in &node.outputs {
                ensure!(
                    out_id.index() < num_tensors,
                    "node {} ({}) output {out_id} out of bounds",
                    node.id,
                    node.label
                );
                let desc = &self.tensors[out_id.index()];
                match desc.kind {
                    BufferKind::Weight | BufferKind::Input => {
                        bail!(
                            "SSA violation: node {} ({}) writes immutable {:?} tensor {out_id} ({})",
                            node.id,
                            node.label,
                            desc.kind,
                            desc.name
                        );
                    }
                    BufferKind::Activation
                    | BufferKind::Output
                    | BufferKind::SavedActivation
                    | BufferKind::Gradient => {
                        if let Some(prev) = producer[out_id.index()] {
                            bail!(
                                "SSA violation: tensor {out_id} ({}) defined twice by {prev} and {}",
                                desc.name,
                                node.id
                            );
                        }
                        producer[out_id.index()] = Some(node.id);
                        defined[out_id.index()] = true;
                    }
                    BufferKind::KvCache
                    | BufferKind::RecurrentState
                    | BufferKind::OptimizerState => {
                        defined[out_id.index()] = true;
                    }
                }
            }
        }

        for &out_id in &self.outputs {
            ensure!(
                defined[out_id.index()],
                "graph output {out_id} ({}) is never defined",
                self.tensors[out_id.index()].name
            );
        }

        Ok(())
    }

    /// Counts occurrences of each operator name across all nodes.
    #[must_use]
    pub fn op_counts(&self) -> BTreeMap<&'static str, usize> {
        let mut counts = BTreeMap::new();
        for node in &self.nodes {
            *counts.entry(node.op.canonical_name()).or_insert(0) += 1;
        }
        counts
    }

    /// Number of fused operator nodes currently in the graph.
    #[must_use]
    pub fn fused_node_count(&self) -> usize {
        self.nodes.iter().filter(|n| n.op.is_fused()).count()
    }

    /// Total storage size in bytes of all [`BufferKind::Weight`] tensors in the graph.
    #[must_use]
    pub fn total_weight_bytes(&self) -> usize {
        self.tensors
            .iter()
            .filter(|t| t.kind == BufferKind::Weight)
            .map(|t| t.shape.byte_size(t.dtype, 1, 1))
            .sum()
    }

    /// Serializes the graph to pretty-printed JSON.
    pub fn to_json_pretty(&self) -> anyhow::Result<String> {
        Ok(serde_json::to_string_pretty(self)?)
    }

    /// Formats a concise multi-line human-readable summary of the graph.
    #[must_use]
    pub fn format_summary(&self) -> String {
        let mut out = String::new();
        let weight_gib = self.total_weight_bytes() as f64 / (1024.0 * 1024.0 * 1024.0);
        let _ = writeln!(
            out,
            "graph {}: {} nodes ({} fused), {} tensors, weights {:.2} GiB",
            self.name,
            self.nodes.len(),
            self.fused_node_count(),
            self.tensors.len(),
            weight_gib
        );
        for (op, count) in self.op_counts() {
            let _ = writeln!(out, "  {op:<22} {count:>5}");
        }
        out
    }
}
