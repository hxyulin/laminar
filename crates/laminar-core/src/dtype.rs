//! Core tensor element data types ([`DType`]) and fused elementwise micro-ops
//! ([`PointwiseOp`], [`PointwiseStep`]) shared across Laminar's Kernel DSL, format algebra,
//! and Graph IR.
//!
//! Always compiled into `laminar-core` (even when the `graph` feature is disabled) and
//! re-exported from `crate::graph` for full backwards compatibility.

use std::fmt;

use serde::{Deserialize, Serialize};

use crate::format::{NumberFormat, TensorFormat};

/// Element / block-quantized storage format for tensors.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DType {
    /// IEEE 754 64-bit float (8 B/elem).
    F64,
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
    /// Unsigned 8-bit integer / raw byte (1 B/elem).
    U8,
    /// Unsigned 16-bit integer (2 B/elem).
    U16,
    /// Unsigned 32-bit integer (4 B/elem).
    U32,
    /// Signed 64-bit integer (8 B/elem).
    I64,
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
            Self::F64 | Self::I64 | Self::U64 => elems.saturating_mul(8),
            Self::F32 | Self::U32 | Self::I32 => elems.saturating_mul(4),
            Self::Bf16 | Self::F16 | Self::U16 => elems.saturating_mul(2),
            Self::Fp8E4m3 | Self::Int8 | Self::U8 => elems,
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

    /// Converts this [`DType`] into its canonical unified [`TensorFormat`].
    #[must_use]
    pub const fn to_tensor_format(self) -> TensorFormat {
        TensorFormat::from_dtype(self)
    }

    /// Converts this [`DType`] into its scalar payload [`NumberFormat`].
    #[must_use]
    pub const fn to_number_format(self) -> NumberFormat {
        NumberFormat::from_dtype(self)
    }

    /// Short lowercase identifier for display and reporting.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::F64 => "f64",
            Self::F32 => "f32",
            Self::Bf16 => "bf16",
            Self::F16 => "f16",
            Self::Fp8E4m3 => "fp8_e4m3",
            Self::Int8 => "int8",
            Self::Mxfp8 => "mxfp8",
            Self::Nvfp4 => "nvfp4",
            Self::Int4 => "int4",
            Self::U8 => "u8",
            Self::U16 => "u16",
            Self::U32 => "u32",
            Self::I64 => "i64",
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

/// Scalar/elementwise micro-op used inside fused pointwise DAGs.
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

/// One SSA micro-operation inside a fused pointwise kernel.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PointwiseStep {
    /// Elementwise operator to execute.
    pub op: PointwiseOp,
    /// Operand value indices into `[input_0, ..., input_{K-1}, step_0, ..., step_{i-1}]`.
    pub args: Vec<usize>,
}
