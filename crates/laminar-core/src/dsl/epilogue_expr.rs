//! Lightweight shared epilogue, parameter, and index expression AST.
//!
//! Shared by `scalar_ir`, `contract_ir`, `scan_ir`, `tiled_gemm_ir`, `abi`,
//! `lower_contract_*`, `lower_scan_*`, `lower_cpu`, and `reference_eval`.

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

use crate::{
    dsl::spec::{ArgRole, MemLayout, QuantEncoding},
    lang::types::DimExpr,
};

/// Unified ordered kernel parameter preserving exact C/CUDA/Metal ABI ordering.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum TileParam {
    /// Device/host pointer argument with semantic [`ArgRole`] metadata driving PDL `__restrict__` hygiene.
    Buffer {
        /// Parameter identifier in emitted code.
        name: String,
        /// Semantic role (`ReadOnlyWeight`, `ActivationIn`, `Output`, `State`, `Scratch`, `Metadata`).
        role: ArgRole,
        /// Storage element encoding.
        encoding: QuantEncoding,
        /// Whether the pointer is `const` in C++/CUDA/MSL.
        read_only: bool,
        /// Memory layout descriptor.
        #[serde(default = "default_mem_layout")]
        layout: MemLayout,
        /// Optional symbolic tensor shape (`Tensor<[B, H], bf16>`).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        shape: Option<Vec<DimExpr>>,
    },
    /// By-value scalar kernel argument (`i32`, `u32`, `f32`, `i64`, `u64`, etc.).
    Scalar {
        /// Parameter identifier in emitted code.
        name: String,
        /// Scalar numeric encoding.
        encoding: QuantEncoding,
    },
}

const fn default_mem_layout() -> MemLayout {
    MemLayout::RowMajor
}

impl TileParam {
    /// Parameter name.
    #[must_use]
    pub fn name(&self) -> &str {
        match self {
            Self::Buffer { name, .. } | Self::Scalar { name, .. } => name,
        }
    }

    /// Storage/value encoding.
    #[must_use]
    pub const fn encoding(&self) -> QuantEncoding {
        match self {
            Self::Buffer { encoding, .. } | Self::Scalar { encoding, .. } => *encoding,
        }
    }

    /// Returns `true` if this parameter is a [`Self::Buffer`].
    #[must_use]
    pub const fn is_buffer(&self) -> bool {
        matches!(self, Self::Buffer { .. })
    }

    /// Returns `true` if this parameter is a [`Self::Scalar`].
    #[must_use]
    pub const fn is_scalar(&self) -> bool {
        matches!(self, Self::Scalar { .. })
    }
}

/// Integer comparison operator for [`IndexCond`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IndexCmpOp {
    /// Equality (`==`).
    Eq,
    /// Inequality (`!=`).
    Ne,
    /// Less than (`<`).
    Lt,
    /// Less than or equal (`<=`).
    Le,
    /// Greater than (`>`).
    Gt,
    /// Greater than or equal (`>=`).
    Ge,
}

impl IndexCmpOp {
    /// Canonical `.lam` / C / MSL / GLSL infix token.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Eq => "==",
            Self::Ne => "!=",
            Self::Lt => "<",
            Self::Le => "<=",
            Self::Gt => ">",
            Self::Ge => ">=",
        }
    }
}

/// Exact integer/pointer boolean condition for [`IndexExpr::Select`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IndexCond {
    /// Integer comparison (`lhs <op> rhs`).
    Cmp {
        /// Comparison operator.
        op: IndexCmpOp,
        /// Left integer operand.
        lhs: Box<IndexExpr>,
        /// Right integer operand.
        rhs: Box<IndexExpr>,
    },
    /// Runtime non-null buffer check (`buf != nullptr` on CUDA/CPU; always `true` on Metal/Vulkan).
    NonNull(String),
    /// Short-circuit logical AND (`lhs && rhs`).
    And(Box<IndexCond>, Box<IndexCond>),
    /// Short-circuit logical OR (`lhs || rhs`).
    Or(Box<IndexCond>, Box<IndexCond>),
}

impl IndexCond {
    /// Shorthand for `Cmp`.
    #[must_use]
    pub fn cmp(op: IndexCmpOp, lhs: IndexExpr, rhs: IndexExpr) -> Self {
        Self::Cmp {
            op,
            lhs: Box::new(lhs),
            rhs: Box::new(rhs),
        }
    }

    /// Shorthand for `And`.
    #[must_use]
    pub fn and_expr(lhs: Self, rhs: Self) -> Self {
        Self::And(Box::new(lhs), Box::new(rhs))
    }

    /// Shorthand for `Or`.
    #[must_use]
    pub fn or_expr(lhs: Self, rhs: Self) -> Self {
        Self::Or(Box::new(lhs), Box::new(rhs))
    }

    /// Returns `true` if this condition mentions [`IndexExpr::Elem`].
    #[must_use]
    pub fn uses_elem(&self) -> bool {
        match self {
            Self::Cmp { lhs, rhs, .. } => lhs.uses_elem() || rhs.uses_elem(),
            Self::NonNull(_) => false,
            Self::And(a, b) | Self::Or(a, b) => a.uses_elem() || b.uses_elem(),
        }
    }

    /// Returns `true` if this condition mentions any [`IndexExpr::LoopVar`].
    #[must_use]
    pub fn uses_loop_var(&self) -> bool {
        match self {
            Self::Cmp { lhs, rhs, .. } => lhs.uses_loop_var() || rhs.uses_loop_var(),
            Self::NonNull(_) => false,
            Self::And(a, b) | Self::Or(a, b) => a.uses_loop_var() || b.uses_loop_var(),
        }
    }
}

/// Pure integer index expression for tile base offsets, scalar indices, and loop bounds.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IndexExpr {
    /// Compile-time integer constant.
    Const(i64),
    /// Reference to a declared scalar parameter.
    Param(String),
    /// Implicit row count equal to launch `gridDim.x` (for kernels without a `rows` scalar arg).
    GridRows,
    /// Implicit group count equal to launch `gridDim.y` (for `GroupRowParallel` without a `groups` scalar arg).
    GridGroups,
    /// Current CTA row index (`blockIdx.x` in `RowParallel` / `GroupRowParallel`).
    Row,
    /// Current CTA group index (`blockIdx.y` in `GroupRowParallel`).
    Group,
    /// Current logical element index within the lane's slice (`0..width` or `0..count`).
    Elem,
    /// Enclosing unrolled loop induction variable or integer local.
    LoopVar(String),
    /// Integer addition (`a + b`).
    Add(Box<IndexExpr>, Box<IndexExpr>),
    /// Integer subtraction (`a - b`).
    Sub(Box<IndexExpr>, Box<IndexExpr>),
    /// Integer multiplication (`a * b`).
    Mul(Box<IndexExpr>, Box<IndexExpr>),
    /// Integer division (`a / b`).
    Div(Box<IndexExpr>, Box<IndexExpr>),
    /// Integer remainder (`a % b`).
    Mod(Box<IndexExpr>, Box<IndexExpr>),
    /// Indirect integer lookup from an integer buffer parameter (`load_idx(buf, idx)`).
    LoadInt {
        /// Integer buffer parameter name (`i32`, `u32`, `i64`, `u64`).
        buf: String,
        /// Element index expression into `buf`.
        index: Box<IndexExpr>,
    },
    /// Indirect integer lookup through a device pointer value (`load_ptr_idx(enc, ptr, idx)`).
    LoadPtrInt {
        /// Device pointer expression (`u64` address).
        ptr: Box<IndexExpr>,
        /// Pointee integer encoding (`i32`, `u32`, `i64`, `u64`).
        encoding: QuantEncoding,
        /// Element index expression relative to `ptr`.
        index: Box<IndexExpr>,
    },
    /// Exact integer conditional expression (`select_idx(cond, then_val, else_val)`).
    Select {
        /// Condition expression.
        cond: Box<IndexCond>,
        /// Value when `cond` holds.
        then_val: Box<IndexExpr>,
        /// Value when `cond` is false.
        else_val: Box<IndexExpr>,
    },
}

/// A name in an index expression or in its conditions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum IndexName<'a> {
    /// A scalar parameter.
    Param(&'a str),
    /// A loop variable.
    LoopVar(&'a str),
    /// The buffer of `load_idx`.
    Load(&'a str),
    /// The buffer of `non_null`.
    NonNull(&'a str),
}

impl IndexCond {
    fn try_for_each_name<E>(
        &self,
        visit: &mut impl FnMut(IndexName<'_>) -> Result<(), E>,
    ) -> Result<(), E> {
        match self {
            Self::Cmp { lhs, rhs, .. } => {
                lhs.try_for_each_name(visit)?;
                rhs.try_for_each_name(visit)
            }
            Self::NonNull(buf) => visit(IndexName::NonNull(buf)),
            Self::And(a, b) | Self::Or(a, b) => {
                a.try_for_each_name(visit)?;
                b.try_for_each_name(visit)
            }
        }
    }
}

impl IndexExpr {
    /// Visits every name from left to right and stops at the first error.
    pub(crate) fn try_for_each_name<E>(
        &self,
        visit: &mut impl FnMut(IndexName<'_>) -> Result<(), E>,
    ) -> Result<(), E> {
        match self {
            Self::Const(_)
            | Self::Row
            | Self::Group
            | Self::Elem
            | Self::GridRows
            | Self::GridGroups => Ok(()),
            Self::Param(name) => visit(IndexName::Param(name)),
            Self::LoopVar(name) => visit(IndexName::LoopVar(name)),
            Self::LoadInt { buf, index } => {
                visit(IndexName::Load(buf))?;
                index.try_for_each_name(visit)
            }
            Self::LoadPtrInt { ptr, index, .. } => {
                ptr.try_for_each_name(visit)?;
                index.try_for_each_name(visit)
            }
            Self::Select {
                cond,
                then_val,
                else_val,
            } => {
                cond.try_for_each_name(visit)?;
                then_val.try_for_each_name(visit)?;
                else_val.try_for_each_name(visit)
            }
            Self::Add(a, b)
            | Self::Sub(a, b)
            | Self::Mul(a, b)
            | Self::Div(a, b)
            | Self::Mod(a, b) => {
                a.try_for_each_name(visit)?;
                b.try_for_each_name(visit)
            }
        }
    }

    /// Shorthand for `Add`.
    #[must_use]
    pub fn add_expr(lhs: Self, rhs: Self) -> Self {
        Self::Add(Box::new(lhs), Box::new(rhs))
    }

    /// Shorthand for `Sub`.
    #[must_use]
    pub fn sub_expr(lhs: Self, rhs: Self) -> Self {
        Self::Sub(Box::new(lhs), Box::new(rhs))
    }

    /// Shorthand for `Mul`.
    #[must_use]
    pub fn mul_expr(lhs: Self, rhs: Self) -> Self {
        Self::Mul(Box::new(lhs), Box::new(rhs))
    }

    /// Shorthand for `Div`.
    #[must_use]
    pub fn div_expr(lhs: Self, rhs: Self) -> Self {
        Self::Div(Box::new(lhs), Box::new(rhs))
    }

    /// Shorthand for `Mod`.
    #[must_use]
    pub fn modulo(lhs: Self, rhs: Self) -> Self {
        Self::Mod(Box::new(lhs), Box::new(rhs))
    }

    /// Shorthand for `LoadInt`.
    #[must_use]
    pub fn load_int(buf: impl Into<String>, index: Self) -> Self {
        Self::LoadInt {
            buf: buf.into(),
            index: Box::new(index),
        }
    }

    /// Shorthand for `LoadPtrInt`.
    #[must_use]
    pub fn load_ptr_int(encoding: QuantEncoding, ptr: Self, index: Self) -> Self {
        Self::LoadPtrInt {
            ptr: Box::new(ptr),
            encoding,
            index: Box::new(index),
        }
    }

    /// Shorthand for `Select`.
    #[must_use]
    pub fn select(cond: IndexCond, then_val: Self, else_val: Self) -> Self {
        Self::Select {
            cond: Box::new(cond),
            then_val: Box::new(then_val),
            else_val: Box::new(else_val),
        }
    }

    /// Evaluates this expression if it is purely compile-time constant.
    #[must_use]
    pub fn eval_const(&self) -> Option<i64> {
        match self {
            Self::Const(v) => Some(*v),
            Self::Add(a, b) => a.eval_const()?.checked_add(b.eval_const()?),
            Self::Sub(a, b) => a.eval_const()?.checked_sub(b.eval_const()?),
            Self::Mul(a, b) => a.eval_const()?.checked_mul(b.eval_const()?),
            Self::Div(a, b) => {
                let r = b.eval_const()?;
                if r == 0 {
                    None
                } else {
                    a.eval_const()?.checked_div(r)
                }
            }
            Self::Mod(a, b) => {
                let r = b.eval_const()?;
                if r == 0 {
                    None
                } else {
                    a.eval_const()?.checked_rem(r)
                }
            }
            Self::Param(_)
            | Self::GridRows
            | Self::GridGroups
            | Self::Row
            | Self::Group
            | Self::Elem
            | Self::LoopVar(_)
            | Self::LoadInt { .. }
            | Self::LoadPtrInt { .. }
            | Self::Select { .. } => None,
        }
    }

    /// Returns `true` if this expression mentions [`Self::Elem`].
    #[must_use]
    pub fn uses_elem(&self) -> bool {
        match self {
            Self::Elem => true,
            Self::Add(a, b)
            | Self::Sub(a, b)
            | Self::Mul(a, b)
            | Self::Div(a, b)
            | Self::Mod(a, b) => a.uses_elem() || b.uses_elem(),
            Self::LoadInt { index, .. } => index.uses_elem(),
            Self::LoadPtrInt { ptr, index, .. } => ptr.uses_elem() || index.uses_elem(),
            Self::Select {
                cond,
                then_val,
                else_val,
            } => cond.uses_elem() || then_val.uses_elem() || else_val.uses_elem(),
            Self::Const(_)
            | Self::Param(_)
            | Self::GridRows
            | Self::GridGroups
            | Self::Row
            | Self::Group
            | Self::LoopVar(_) => false,
        }
    }

    /// Returns `true` if this expression mentions any [`Self::LoopVar`].
    #[must_use]
    pub fn uses_loop_var(&self) -> bool {
        match self {
            Self::LoopVar(_) => true,
            Self::Add(a, b)
            | Self::Sub(a, b)
            | Self::Mul(a, b)
            | Self::Div(a, b)
            | Self::Mod(a, b) => a.uses_loop_var() || b.uses_loop_var(),
            Self::LoadInt { index, .. } => index.uses_loop_var(),
            Self::LoadPtrInt { ptr, index, .. } => ptr.uses_loop_var() || index.uses_loop_var(),
            Self::Select {
                cond,
                then_val,
                else_val,
            } => cond.uses_loop_var() || then_val.uses_loop_var() || else_val.uses_loop_var(),
            Self::Const(_)
            | Self::Param(_)
            | Self::GridRows
            | Self::GridGroups
            | Self::Row
            | Self::Group
            | Self::Elem => false,
        }
    }

    /// Returns `true` if this expression is provably a multiple of `align` (power of 2) for all
    /// inputs (e.g. `Const(0)` or `Mul(..., Const(k))` where `k % align == 0`).
    #[must_use]
    pub fn is_statically_aligned(&self, align: i64) -> bool {
        if align <= 1 {
            return true;
        }
        match self {
            Self::Const(v) => v % align == 0,
            Self::Add(a, b) | Self::Sub(a, b) => {
                a.is_statically_aligned(align) && b.is_statically_aligned(align)
            }
            Self::Mul(a, b) => a.is_statically_aligned(align) || b.is_statically_aligned(align),
            Self::Mod(a, b) => a.is_statically_aligned(align) && b.is_statically_aligned(align),
            _ => false,
        }
    }
}

/// Unary `f32` tile/scalar operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TileUnaryOp {
    /// Arithmetic negation (`-x`).
    Neg,
    /// Absolute value (`|x|`).
    Abs,
    /// Square root (`sqrt(x)`).
    Sqrt,
    /// Reciprocal square root (`rsqrt(x)`).
    Rsqrt,
    /// Natural exponential (`exp(x)`).
    Exp,
    /// Logistic sigmoid (`1 / (1 + exp(-x))`).
    Sigmoid,
    /// SiLU / Swish (`x * sigmoid(x)`).
    Silu,
    /// Hyperbolic tangent (`tanh(x)`).
    Tanh,
    /// Tanh-approximate GELU (`0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))`).
    GeluTanh,
    /// Exact erf GELU (`0.5 * x * (1 + erf(x / sqrt(2)))`).
    GeluErf,
    /// Natural logarithm (`log(x)`).
    Log,
    /// Squared ReLU (`max(x, 0)^2`).
    Relu2,
    /// Signum (`+1` if `x > 0`, `-1` if `x < 0`, `0` otherwise).
    Sign,
    /// Round `f32` value through `encoding` and widen back to `f32` (for exact BF16/FP16 parity).
    RoundTo(QuantEncoding),
}

/// Normalization weight scaling mode for declarative RMSNorm / centered-norm macros.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NormWeightMode {
    /// Standard RMSNorm scaling: `x * rsqrt(mean(x^2) + eps) * w`.
    #[default]
    Standard,
    /// Gemma / Qwen / Muse Glimmer `(1 + w)` RMSNorm scaling: `x * rsqrt(mean(x^2) + eps) * (1 + w)`.
    OnePlusW,
    /// Mean-centered RMSNorm (weight-only LayerNorm): `(x - mean(x)) * rsqrt(mean((x - mean(x))^2) + eps) * w`.
    Centered,
    /// Weightless RMSNorm: `x * rsqrt(mean(x^2) + eps)`.
    Weightless,
}

impl NormWeightMode {
    /// Canonical lowercase `.lam` keyword.
    #[must_use]
    pub const fn keyword(self) -> &'static str {
        match self {
            Self::Standard => "standard",
            Self::OnePlusW => "one_plus_w",
            Self::Centered => "centered",
            Self::Weightless => "weightless",
        }
    }

    /// Builds a declarative [`TileExpr`] RMSNorm macro for this weight mode.
    #[must_use]
    pub fn build_expr(self, x: TileExpr, w: Option<TileExpr>, eps: TileExpr) -> TileExpr {
        match self {
            Self::Standard => TileExpr::rms_norm(x, w.unwrap_or(TileExpr::ConstF32(1.0)), eps),
            Self::OnePlusW => TileExpr::rms_norm_1p(x, w.unwrap_or(TileExpr::ConstF32(0.0)), eps),
            Self::Centered => {
                TileExpr::rms_norm_centered(x, w.unwrap_or(TileExpr::ConstF32(1.0)), eps)
            }
            Self::Weightless => TileExpr::rms_norm_weightless(x, eps),
        }
    }
}

/// High-level expression macro alias preserved for lossless `.lam` round-trip formatting and
/// expanded via [`TileExpr::desugar`] prior to backend lowering.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TileMacroOp {
    /// `rms_norm(x, w, eps)` -> `x * rsqrt(mean(x * x) + eps) * w`.
    RmsNorm,
    /// `rms_norm_1p(x, w, eps)` -> `x * rsqrt(mean(x * x) + eps) * (1.0 + w)`.
    RmsNorm1p,
    /// `rms_norm_centered(x, w, eps)` -> `(x - mean(x)) * rsqrt(mean((x - mean(x))^2) + eps) * w`.
    RmsNormCentered,
    /// `rms_norm_weightless(x, eps)` -> `x * rsqrt(mean(x * x) + eps)`.
    RmsNormWeightless,
    /// `rms_norm_mode(x, w, eps, plus_one)` -> `x * rsqrt(mean(x * x) + eps) * (select(plus_one, 1.0, 0.0) + w)`.
    RmsNormMode,
    /// `silu_mul(gate, up)` -> `silu(gate) * up`.
    SiluMul,
    /// `gated_add(gate, val, acc)` -> `fma(sigmoid(gate), val, acc)`.
    GatedAdd,
    /// `unit_norm(x, eps)` -> `x * rsqrt(reduce_sum(x * x) + eps)`.
    UnitNorm,
    /// `softcap(x, cap)` -> `cap * tanh(x / cap)`.
    Softcap,
    /// `relu(x)` -> `max(x, 0.0)`.
    Relu,
    /// `requant_u8(x, inv_scale)` -> `min(max(x * inv_scale, 0.0), 255.0)`.
    RequantU8,
    /// `upsample_add(lo, lat, s_lo, s_lat)` -> `fma(lo, s_lo, lat * s_lat)`.
    UpsampleAdd,
    /// `softmax_norm(x)` -> `exp(x - max(x)) / sum(exp(x - max(x)))`.
    SoftmaxNorm,
}

impl TileMacroOp {
    /// Canonical `.lam` syntax identifier.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::RmsNorm => "rms_norm",
            Self::RmsNorm1p => "rms_norm_1p",
            Self::RmsNormCentered => "rms_norm_centered",
            Self::RmsNormWeightless => "rms_norm_weightless",
            Self::RmsNormMode => "rms_norm_mode",
            Self::SiluMul => "silu_mul",
            Self::GatedAdd => "gated_add",
            Self::UnitNorm => "unit_norm",
            Self::Softcap => "softcap",
            Self::Relu => "relu",
            Self::RequantU8 => "requant_u8",
            Self::UpsampleAdd => "upsample_add",
            Self::SoftmaxNorm => "softmax_norm",
        }
    }

    /// Required argument count.
    #[must_use]
    pub const fn arity(self) -> usize {
        match self {
            Self::UpsampleAdd | Self::RmsNormMode => 4,
            Self::RmsNorm | Self::RmsNorm1p | Self::RmsNormCentered | Self::GatedAdd => 3,
            Self::RmsNormWeightless
            | Self::SiluMul
            | Self::UnitNorm
            | Self::Softcap
            | Self::RequantU8 => 2,
            Self::Relu | Self::SoftmaxNorm => 1,
        }
    }

    /// Returns `true` if expanding this macro introduces a CTA-wide reduction collective.
    #[must_use]
    pub const fn introduces_reduction(self) -> bool {
        matches!(
            self,
            Self::RmsNorm
                | Self::RmsNorm1p
                | Self::RmsNormCentered
                | Self::RmsNormWeightless
                | Self::RmsNormMode
                | Self::UnitNorm
                | Self::SoftmaxNorm
        )
    }
}

/// Binary `f32` tile/scalar operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TileBinaryOp {
    /// Addition (`a + b`).
    Add,
    /// Subtraction (`a - b`).
    Sub,
    /// Multiplication (`a * b`).
    Mul,
    /// Division (`a / b`).
    Div,
    /// Element-wise maximum (`max(a, b)`).
    Max,
    /// Element-wise minimum (`min(a, b)`).
    Min,
}

/// CTA-wide reduction operator across a row or group slice.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TileReduceKind {
    /// Arithmetic sum (`+`).
    Sum,
    /// Maximum (`max`).
    Max,
    /// Minimum (`min`).
    Min,
}

/// Structured SSA expression evaluated in `f32` registers.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TileExpr {
    /// Load the current lane's tile elements at `buf[base + elem_idx]` into `f32` registers.
    LoadTile {
        /// Source buffer parameter name.
        buf: String,
        /// Base offset in elements (added to `elem_idx`).
        base: IndexExpr,
    },
    /// Load the current lane's tile elements through a device pointer `ptr[base + elem_idx]`.
    LoadPtrTile {
        /// Device pointer expression (`u64` address).
        ptr: IndexExpr,
        /// Element storage encoding at `ptr`.
        encoding: QuantEncoding,
        /// Base offset in elements (added to `elem_idx`).
        base: IndexExpr,
    },
    /// Load scalar element `buf[index]` as `f32` (broadcast across lane elements unless `index` uses `Elem`).
    LoadScalar {
        /// Source buffer parameter name.
        buf: String,
        /// Element index expression.
        index: IndexExpr,
    },
    /// Null-safe optional scalar load: `(buf != nullptr) ? buf[index] : default`.
    LoadScalarOpt {
        /// Source buffer parameter name (may be null at runtime on CUDA/CPU).
        buf: String,
        /// Element index expression.
        index: IndexExpr,
        /// Fallback expression when `buf == nullptr`.
        default: Box<TileExpr>,
    },
    /// Branchless conditional selection: `(cond != 0.0) ? then_val : else_val`.
    Select {
        /// Condition expression (non-zero selects `then_val`).
        cond: Box<TileExpr>,
        /// Value when `cond != 0.0`.
        then_val: Box<TileExpr>,
        /// Value when `cond == 0.0`.
        else_val: Box<TileExpr>,
    },
    /// Reference to a scalar kernel parameter (converted to `f32`).
    Param(String),
    /// Reference to a local variable.
    Var(String),
    /// Floating-point constant.
    ConstF32(f32),
    /// Integer constant (evaluated as `f32`).
    ConstI32(i32),
    /// Unary operation.
    Unary {
        /// Operator kind.
        op: TileUnaryOp,
        /// Input expression.
        operand: Box<TileExpr>,
    },
    /// Binary operation.
    Binary {
        /// Operator kind.
        op: TileBinaryOp,
        /// Left operand.
        lhs: Box<TileExpr>,
        /// Right operand.
        rhs: Box<TileExpr>,
    },
    /// Fused multiply-add (`fma(a, b, c) = a * b + c`).
    Fma {
        /// First multiplicand.
        a: Box<TileExpr>,
        /// Second multiplicand.
        b: Box<TileExpr>,
        /// Addend.
        c: Box<TileExpr>,
    },
    /// CTA-wide reduction across the row/group width in `f32`.
    Reduce {
        /// Reduction kind (`Sum`, `Max`, `Min`).
        kind: TileReduceKind,
        /// Per-element expression being reduced.
        expr: Box<TileExpr>,
    },
    /// CTA-wide arithmetic mean across the row/group width in `f32` (`reduce_sum(expr) / width`).
    Mean(Box<TileExpr>),
    /// Warp/simdgroup 256-point orthonormal Fast Walsh-Hadamard Transform (`1/16 * H_256 * x`)
    /// across a 32-lane x 8-element tile slice.
    Fwht256(Box<TileExpr>),
    /// Integer index expression converted to `f32` (e.g. `float_idx(elem % W)` for spatial grids,
    /// positional encodings, and DSNT soft-argmax without precomputed lookup buffers).
    IndexAsF32(IndexExpr),
    /// High-level expression macro alias (e.g. `rms_norm`, `rms_norm_1p`, `silu_mul`, `gated_add`,
    /// `unit_norm`, `softcap`), preserved for canonical `.lam` formatting and desugared before lowering.
    Macro {
        /// Macro operator kind.
        op: TileMacroOp,
        /// Positional argument expressions.
        args: Vec<TileExpr>,
    },
}

impl TileExpr {
    /// Helper for `LoadTile`.
    #[must_use]
    pub fn load_tile(buf: impl Into<String>, base: IndexExpr) -> Self {
        Self::LoadTile {
            buf: buf.into(),
            base,
        }
    }

    /// Helper for `LoadPtrTile`.
    #[must_use]
    pub fn load_ptr_tile(encoding: QuantEncoding, ptr: IndexExpr, base: IndexExpr) -> Self {
        Self::LoadPtrTile {
            ptr,
            encoding,
            base,
        }
    }

    /// Helper for `LoadScalar`.
    #[must_use]
    pub fn load_scalar(buf: impl Into<String>, index: IndexExpr) -> Self {
        Self::LoadScalar {
            buf: buf.into(),
            index,
        }
    }

    /// Helper for `LoadScalarOpt`.
    #[must_use]
    pub fn load_scalar_opt(buf: impl Into<String>, index: IndexExpr, default: Self) -> Self {
        Self::LoadScalarOpt {
            buf: buf.into(),
            index,
            default: Box::new(default),
        }
    }

    /// Helper for `Select`.
    #[must_use]
    pub fn select(cond: Self, then_val: Self, else_val: Self) -> Self {
        Self::Select {
            cond: Box::new(cond),
            then_val: Box::new(then_val),
            else_val: Box::new(else_val),
        }
    }

    /// Helper for `Unary`.
    #[must_use]
    pub fn unary(op: TileUnaryOp, operand: Self) -> Self {
        Self::Unary {
            op,
            operand: Box::new(operand),
        }
    }

    /// Helper for `Binary`.
    #[must_use]
    pub fn binary(op: TileBinaryOp, lhs: Self, rhs: Self) -> Self {
        Self::Binary {
            op,
            lhs: Box::new(lhs),
            rhs: Box::new(rhs),
        }
    }

    /// Helper for `Fma`.
    #[must_use]
    pub fn fma(a: Self, b: Self, c: Self) -> Self {
        Self::Fma {
            a: Box::new(a),
            b: Box::new(b),
            c: Box::new(c),
        }
    }

    /// Helper for `Reduce`.
    #[must_use]
    pub fn reduce(kind: TileReduceKind, expr: Self) -> Self {
        Self::Reduce {
            kind,
            expr: Box::new(expr),
        }
    }

    /// Helper for `Mean`.
    #[must_use]
    pub fn mean(expr: Self) -> Self {
        Self::Mean(Box::new(expr))
    }

    /// Helper for `Fwht256`.
    #[must_use]
    pub fn fwht256(expr: Self) -> Self {
        Self::Fwht256(Box::new(expr))
    }

    /// Helper for `rms_norm(x, w, eps)`.
    #[must_use]
    pub fn rms_norm(x: Self, w: Self, eps: Self) -> Self {
        Self::Macro {
            op: TileMacroOp::RmsNorm,
            args: vec![x, w, eps],
        }
    }

    /// Helper for `rms_norm_1p(x, w, eps)`.
    #[must_use]
    pub fn rms_norm_1p(x: Self, w: Self, eps: Self) -> Self {
        Self::Macro {
            op: TileMacroOp::RmsNorm1p,
            args: vec![x, w, eps],
        }
    }

    /// Helper for `rms_norm_centered(x, w, eps)`.
    #[must_use]
    pub fn rms_norm_centered(x: Self, w: Self, eps: Self) -> Self {
        Self::Macro {
            op: TileMacroOp::RmsNormCentered,
            args: vec![x, w, eps],
        }
    }

    /// Helper for `rms_norm_weightless(x, eps)`.
    #[must_use]
    pub fn rms_norm_weightless(x: Self, eps: Self) -> Self {
        Self::Macro {
            op: TileMacroOp::RmsNormWeightless,
            args: vec![x, eps],
        }
    }

    /// Helper for `rms_norm_mode(x, w, eps, plus_one)` (runtime `Standard` vs `OnePlusW`).
    #[must_use]
    pub fn rms_norm_mode(x: Self, w: Self, eps: Self, plus_one: Self) -> Self {
        Self::Macro {
            op: TileMacroOp::RmsNormMode,
            args: vec![x, w, eps, plus_one],
        }
    }

    /// Helper for `silu_mul(gate, up)`.
    #[must_use]
    pub fn silu_mul(gate: Self, up: Self) -> Self {
        Self::Macro {
            op: TileMacroOp::SiluMul,
            args: vec![gate, up],
        }
    }

    /// Helper for `gated_add(gate, val, acc)`.
    #[must_use]
    pub fn gated_add(gate: Self, val: Self, acc: Self) -> Self {
        Self::Macro {
            op: TileMacroOp::GatedAdd,
            args: vec![gate, val, acc],
        }
    }

    /// Helper for `unit_norm(x, eps)`.
    #[must_use]
    pub fn unit_norm(x: Self, eps: Self) -> Self {
        Self::Macro {
            op: TileMacroOp::UnitNorm,
            args: vec![x, eps],
        }
    }

    /// Helper for `softcap(x, cap)`.
    #[must_use]
    pub fn softcap(x: Self, cap: Self) -> Self {
        Self::Macro {
            op: TileMacroOp::Softcap,
            args: vec![x, cap],
        }
    }

    /// Helper for `relu(x)`.
    #[must_use]
    pub fn relu(x: Self) -> Self {
        Self::Macro {
            op: TileMacroOp::Relu,
            args: vec![x],
        }
    }

    /// Helper for `requant_u8(x, inv_scale)`.
    #[must_use]
    pub fn requant_u8(x: Self, inv_scale: Self) -> Self {
        Self::Macro {
            op: TileMacroOp::RequantU8,
            args: vec![x, inv_scale],
        }
    }

    /// Helper for `upsample_add(lo, lat, s_lo, s_lat)`.
    #[must_use]
    pub fn upsample_add(lo: Self, lat: Self, s_lo: Self, s_lat: Self) -> Self {
        Self::Macro {
            op: TileMacroOp::UpsampleAdd,
            args: vec![lo, lat, s_lo, s_lat],
        }
    }

    /// Helper for `softmax_norm(x)`.
    #[must_use]
    pub fn softmax_norm(x: Self) -> Self {
        Self::Macro {
            op: TileMacroOp::SoftmaxNorm,
            args: vec![x],
        }
    }

    /// Recursively desugars all [`Self::Macro`] nodes into primitive [`TileExpr`] operations.
    #[expect(
        clippy::too_many_lines,
        reason = "Desugars all TileExpr and TileMacroOp variants into primitive SSA nodes."
    )]
    #[must_use]
    pub fn desugar(&self) -> Self {
        match self {
            Self::LoadTile { .. }
            | Self::LoadPtrTile { .. }
            | Self::LoadScalar { .. }
            | Self::Param(_)
            | Self::Var(_)
            | Self::ConstF32(_)
            | Self::ConstI32(_)
            | Self::IndexAsF32(_) => self.clone(),
            Self::LoadScalarOpt {
                buf,
                index,
                default,
            } => Self::LoadScalarOpt {
                buf: buf.clone(),
                index: index.clone(),
                default: Box::new(default.desugar()),
            },
            Self::Select {
                cond,
                then_val,
                else_val,
            } => Self::Select {
                cond: Box::new(cond.desugar()),
                then_val: Box::new(then_val.desugar()),
                else_val: Box::new(else_val.desugar()),
            },
            Self::Unary { op, operand } => Self::unary(*op, operand.desugar()),
            Self::Binary { op, lhs, rhs } => Self::binary(*op, lhs.desugar(), rhs.desugar()),
            Self::Fma { a, b, c } => Self::fma(a.desugar(), b.desugar(), c.desugar()),
            Self::Reduce { kind, expr } => Self::reduce(*kind, expr.desugar()),
            Self::Mean(expr) => Self::mean(expr.desugar()),
            Self::Fwht256(expr) => Self::fwht256(expr.desugar()),
            Self::Macro { op, args } => {
                let d: Vec<Self> = args.iter().map(Self::desugar).collect();
                match (*op, d.as_slice()) {
                    (TileMacroOp::RmsNorm, [x, w, eps]) => {
                        let inv_rms = Self::unary(
                            TileUnaryOp::Rsqrt,
                            Self::binary(
                                TileBinaryOp::Add,
                                Self::mean(Self::binary(TileBinaryOp::Mul, x.clone(), x.clone())),
                                eps.clone(),
                            ),
                        );
                        Self::binary(
                            TileBinaryOp::Mul,
                            Self::binary(TileBinaryOp::Mul, x.clone(), inv_rms),
                            w.clone(),
                        )
                    }
                    (TileMacroOp::RmsNorm1p, [x, w, eps]) => {
                        let inv_rms = Self::unary(
                            TileUnaryOp::Rsqrt,
                            Self::binary(
                                TileBinaryOp::Add,
                                Self::mean(Self::binary(TileBinaryOp::Mul, x.clone(), x.clone())),
                                eps.clone(),
                            ),
                        );
                        Self::binary(
                            TileBinaryOp::Mul,
                            Self::binary(TileBinaryOp::Mul, x.clone(), inv_rms),
                            Self::binary(TileBinaryOp::Add, Self::ConstF32(1.0), w.clone()),
                        )
                    }
                    (TileMacroOp::RmsNormCentered, [x, w, eps]) => {
                        let centered =
                            Self::binary(TileBinaryOp::Sub, x.clone(), Self::mean(x.clone()));
                        let inv_std = Self::unary(
                            TileUnaryOp::Rsqrt,
                            Self::binary(
                                TileBinaryOp::Add,
                                Self::mean(Self::binary(
                                    TileBinaryOp::Mul,
                                    centered.clone(),
                                    centered.clone(),
                                )),
                                eps.clone(),
                            ),
                        );
                        Self::binary(
                            TileBinaryOp::Mul,
                            Self::binary(TileBinaryOp::Mul, centered, inv_std),
                            w.clone(),
                        )
                    }
                    (TileMacroOp::RmsNormWeightless, [x, eps]) => {
                        let inv_rms = Self::unary(
                            TileUnaryOp::Rsqrt,
                            Self::binary(
                                TileBinaryOp::Add,
                                Self::mean(Self::binary(TileBinaryOp::Mul, x.clone(), x.clone())),
                                eps.clone(),
                            ),
                        );
                        Self::binary(TileBinaryOp::Mul, x.clone(), inv_rms)
                    }
                    (TileMacroOp::RmsNormMode, [x, w, eps, plus_one]) => {
                        let inv_rms = Self::unary(
                            TileUnaryOp::Rsqrt,
                            Self::binary(
                                TileBinaryOp::Add,
                                Self::mean(Self::binary(TileBinaryOp::Mul, x.clone(), x.clone())),
                                eps.clone(),
                            ),
                        );
                        let bias = Self::select(
                            plus_one.clone(),
                            Self::ConstF32(1.0),
                            Self::ConstF32(0.0),
                        );
                        Self::binary(
                            TileBinaryOp::Mul,
                            Self::binary(TileBinaryOp::Mul, x.clone(), inv_rms),
                            Self::binary(TileBinaryOp::Add, bias, w.clone()),
                        )
                    }
                    (TileMacroOp::SiluMul, [gate, up]) => Self::binary(
                        TileBinaryOp::Mul,
                        Self::unary(TileUnaryOp::Silu, gate.clone()),
                        up.clone(),
                    ),
                    (TileMacroOp::GatedAdd, [gate, val, acc]) => Self::fma(
                        Self::unary(TileUnaryOp::Sigmoid, gate.clone()),
                        val.clone(),
                        acc.clone(),
                    ),
                    (TileMacroOp::UnitNorm, [x, eps]) => {
                        let inv_norm = Self::unary(
                            TileUnaryOp::Rsqrt,
                            Self::binary(
                                TileBinaryOp::Add,
                                Self::reduce(
                                    TileReduceKind::Sum,
                                    Self::binary(TileBinaryOp::Mul, x.clone(), x.clone()),
                                ),
                                eps.clone(),
                            ),
                        );
                        Self::binary(TileBinaryOp::Mul, x.clone(), inv_norm)
                    }
                    (TileMacroOp::Softcap, [x, cap]) => Self::binary(
                        TileBinaryOp::Mul,
                        cap.clone(),
                        Self::unary(
                            TileUnaryOp::Tanh,
                            Self::binary(TileBinaryOp::Div, x.clone(), cap.clone()),
                        ),
                    ),
                    (TileMacroOp::Relu, [x]) => {
                        Self::binary(TileBinaryOp::Max, x.clone(), Self::ConstF32(0.0))
                    }
                    (TileMacroOp::RequantU8, [x, inv_scale]) => Self::binary(
                        TileBinaryOp::Min,
                        Self::binary(
                            TileBinaryOp::Max,
                            Self::binary(TileBinaryOp::Mul, x.clone(), inv_scale.clone()),
                            Self::ConstF32(0.0),
                        ),
                        Self::ConstF32(255.0),
                    ),
                    (TileMacroOp::UpsampleAdd, [lo, lat, s_lo, s_lat]) => Self::fma(
                        lo.clone(),
                        s_lo.clone(),
                        Self::binary(TileBinaryOp::Mul, lat.clone(), s_lat.clone()),
                    ),
                    (TileMacroOp::SoftmaxNorm, [x]) => {
                        let shifted = Self::binary(
                            TileBinaryOp::Sub,
                            x.clone(),
                            Self::reduce(TileReduceKind::Max, x.clone()),
                        );
                        let ex = Self::unary(TileUnaryOp::Exp, shifted);
                        Self::binary(
                            TileBinaryOp::Div,
                            ex.clone(),
                            Self::reduce(TileReduceKind::Sum, ex),
                        )
                    }
                    _ => Self::ConstF32(0.0),
                }
            }
        }
    }

    /// Returns `true` if this expression contains a `Reduce` or `Mean` collective (directly or via macro).
    #[must_use]
    pub fn contains_reduction(&self) -> bool {
        match self {
            Self::Reduce { .. } | Self::Mean(_) => true,
            Self::Macro { op, args } => {
                op.introduces_reduction() || args.iter().any(Self::contains_reduction)
            }
            Self::Unary { operand, .. } | Self::Fwht256(operand) => operand.contains_reduction(),
            Self::Binary { lhs, rhs, .. } => lhs.contains_reduction() || rhs.contains_reduction(),
            Self::Fma { a, b, c } => {
                a.contains_reduction() || b.contains_reduction() || c.contains_reduction()
            }
            Self::LoadScalarOpt { default, .. } => default.contains_reduction(),
            Self::Select {
                cond,
                then_val,
                else_val,
            } => {
                cond.contains_reduction()
                    || then_val.contains_reduction()
                    || else_val.contains_reduction()
            }
            Self::LoadTile { .. }
            | Self::LoadPtrTile { .. }
            | Self::LoadScalar { .. }
            | Self::Param(_)
            | Self::Var(_)
            | Self::ConstF32(_)
            | Self::ConstI32(_)
            | Self::IndexAsF32(_) => false,
        }
    }

    /// Collects all buffer parameter names read by this expression.
    pub fn collect_read_buffers(&self, out: &mut BTreeSet<String>) {
        match self {
            Self::LoadTile { buf, .. } | Self::LoadScalar { buf, .. } => {
                out.insert(buf.clone());
            }
            Self::LoadScalarOpt { buf, default, .. } => {
                out.insert(buf.clone());
                default.collect_read_buffers(out);
            }
            Self::Select {
                cond,
                then_val,
                else_val,
            } => {
                cond.collect_read_buffers(out);
                then_val.collect_read_buffers(out);
                else_val.collect_read_buffers(out);
            }
            Self::Unary { operand, .. }
            | Self::Mean(operand)
            | Self::Fwht256(operand)
            | Self::Reduce { expr: operand, .. } => {
                operand.collect_read_buffers(out);
            }
            Self::Binary { lhs, rhs, .. } => {
                lhs.collect_read_buffers(out);
                rhs.collect_read_buffers(out);
            }
            Self::Fma { a, b, c } => {
                a.collect_read_buffers(out);
                b.collect_read_buffers(out);
                c.collect_read_buffers(out);
            }
            Self::Macro { args, .. } => {
                for a in args {
                    a.collect_read_buffers(out);
                }
            }
            Self::LoadPtrTile { .. }
            | Self::Param(_)
            | Self::Var(_)
            | Self::ConstF32(_)
            | Self::ConstI32(_)
            | Self::IndexAsF32(_) => {}
        }
    }

    /// Collects all local variable names referenced by this expression.
    pub fn collect_vars(&self, out: &mut BTreeSet<String>) {
        match self {
            Self::Var(name) => {
                out.insert(name.clone());
            }
            Self::Unary { operand, .. }
            | Self::Mean(operand)
            | Self::Fwht256(operand)
            | Self::Reduce { expr: operand, .. } => {
                operand.collect_vars(out);
            }
            Self::Binary { lhs, rhs, .. } => {
                lhs.collect_vars(out);
                rhs.collect_vars(out);
            }
            Self::Fma { a, b, c } => {
                a.collect_vars(out);
                b.collect_vars(out);
                c.collect_vars(out);
            }
            Self::LoadScalarOpt { default, .. } => default.collect_vars(out),
            Self::Select {
                cond,
                then_val,
                else_val,
            } => {
                cond.collect_vars(out);
                then_val.collect_vars(out);
                else_val.collect_vars(out);
            }
            Self::Macro { args, .. } => {
                for a in args {
                    a.collect_vars(out);
                }
            }
            Self::LoadTile { .. }
            | Self::LoadPtrTile { .. }
            | Self::LoadScalar { .. }
            | Self::Param(_)
            | Self::ConstF32(_)
            | Self::ConstI32(_)
            | Self::IndexAsF32(_) => {}
        }
    }

    /// Collects all `LoadTile` base expressions appearing in this expression.
    pub fn collect_tile_bases<'a>(&'a self, out: &mut Vec<(&'a str, &'a IndexExpr)>) {
        match self {
            Self::LoadTile { buf, base } => out.push((buf.as_str(), base)),
            Self::LoadPtrTile { base, .. } => out.push(("", base)),
            Self::Unary { operand, .. }
            | Self::Mean(operand)
            | Self::Fwht256(operand)
            | Self::Reduce { expr: operand, .. } => {
                operand.collect_tile_bases(out);
            }
            Self::Binary { lhs, rhs, .. } => {
                lhs.collect_tile_bases(out);
                rhs.collect_tile_bases(out);
            }
            Self::Fma { a, b, c } => {
                a.collect_tile_bases(out);
                b.collect_tile_bases(out);
                c.collect_tile_bases(out);
            }
            Self::LoadScalarOpt { default, .. } => default.collect_tile_bases(out),
            Self::Select {
                cond,
                then_val,
                else_val,
            } => {
                cond.collect_tile_bases(out);
                then_val.collect_tile_bases(out);
                else_val.collect_tile_bases(out);
            }
            Self::Macro { args, .. } => {
                for a in args {
                    a.collect_tile_bases(out);
                }
            }
            Self::LoadScalar { .. }
            | Self::Param(_)
            | Self::Var(_)
            | Self::ConstF32(_)
            | Self::ConstI32(_)
            | Self::IndexAsF32(_) => {}
        }
    }
}
