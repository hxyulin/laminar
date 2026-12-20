//! Structured Row/Tile Descriptor IR (`TileProgram`) for composable zero-overhead GPU kernels.
//!
//! [`TileProgramSpec`] captures arbitrary fused row-parallel, group-row-parallel, and
//! element-parallel kernels (e.g. grouped `(1+w)` RMSNorm, 4-stream Hyper-Connections inject,
//! fused HC inject + RMSNorm with PDL preload, BF16-rounded RMSNorm, and 4-stream HC up-mix)
//! in a compact SSA-like descriptor that lowers to zero-spill, PDL-safe, race-free CUDA,
//! Apple Silicon Metal, Vulkan GLSL, and C++20 CPU code while preserving exact C ABI parameter
//! ordering.

use std::collections::{BTreeMap, BTreeSet};

use anyhow::{bail, ensure};
use serde::{Deserialize, Serialize};

use crate::{
    dsl::{
        schedule::{
            KReductionOrder, L2Swizzle, LoadPolicy, MmaInst, OccupancyContract, PdlPolicy,
            ReduceScope, StagingMode, TileSchedule, WarpSpecialize,
        },
        spec::{ArgRole, KernelArgSpec, MemLayout, QuantEncoding},
    },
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

/// Parallel CTA/thread execution domain for a [`TileProgramSpec`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum TileDomain {
    /// One CTA/threadgroup per row (`blockIdx.x = row`), covering `width` elements per row.
    RowParallel {
        /// Number of rows (`gridDim.x`), or [`IndexExpr::GridRows`] when unbounded by a param.
        rows: IndexExpr,
        /// Logical width of each row in elements.
        width: IndexExpr,
    },
    /// One CTA/threadgroup per `(row, group)` pair (`blockIdx.x = row`, `blockIdx.y = group`),
    /// covering `group_width` elements per group (matching Qwen 4 `(rows, hc_count, 1)` ABI).
    GroupRowParallel {
        /// Number of rows (`blockIdx.x`).
        rows: IndexExpr,
        /// Number of groups per row (`blockIdx.y`).
        groups: IndexExpr,
        /// Logical width of each `(row, group)` slice in elements.
        group_width: IndexExpr,
    },
    /// One warp (32 lanes) per row (`row = blockIdx.x * (blockDim.x / 32) + warp`), zero SMEM.
    WarpRowParallel {
        /// Number of logical rows/heads.
        rows: IndexExpr,
        /// Logical width of each row/head in elements (e.g. `128`).
        width: IndexExpr,
    },
    /// Flat vectorized grid-stride element-parallel domain covering `count` elements.
    ElementParallel {
        /// Total logical element count.
        count: IndexExpr,
    },
}

impl TileDomain {
    /// Logical width expression for row/group-parallel domains, or `count` for element-parallel.
    #[must_use]
    pub const fn extent(&self) -> &IndexExpr {
        match self {
            Self::RowParallel { width, .. } | Self::WarpRowParallel { width, .. } => width,
            Self::GroupRowParallel { group_width, .. } => group_width,
            Self::ElementParallel { count } => count,
        }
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

/// Exact integer/pointer boolean condition for [`IndexExpr::Select`] and [`TileStmt::If`].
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
    /// Enclosing [`TileStmt::ForUnroll`] induction variable or [`TileStmt::LetInt`] integer local.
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

impl IndexExpr {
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

/// Store / local-variable mutation operator.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TileStoreOp {
    /// Overwrite destination (`dst = value`).
    #[default]
    Assign,
    /// Accumulate into destination (`dst += value`).
    AddAssign,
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

/// Normalization weight scaling mode for declarative RMSNorm / centered-norm macros in [`TileProgramSpec`].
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
/// expanded via [`TileExpr::desugar`] / [`TileProgramSpec::lowered_form`] prior to backend lowering.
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
    /// Reference to a local variable bound by [`TileStmt::Let`].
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
    /// across a 32-lane × 8-element tile slice.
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

/// Structured statement inside a [`TileProgramSpec`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "stmt", rename_all = "snake_case")]
pub enum TileStmt {
    /// Bind a new lane-local scalar or tile variable (`let x = ...;` or `let mut x = ...;`).
    Let {
        /// Local variable name.
        name: String,
        /// Whether subsequent [`Self::Assign`] statements may update this binding.
        #[serde(default)]
        mutable: bool,
        /// Initializer expression.
        expr: TileExpr,
    },
    /// Update an existing `mutable` local binding (`x = expr;` or `x += expr;`).
    Assign {
        /// Existing local variable name.
        name: String,
        /// Value expression.
        expr: TileExpr,
        /// `Assign` (`=`) or `AddAssign` (`+=`).
        #[serde(default)]
        op: TileStoreOp,
    },
    /// Store a tile expression to a mutable buffer at `buf[base + elem_idx]`.
    Store {
        /// Destination buffer parameter name (must be mutable and not `ReadOnlyWeight`).
        buf: String,
        /// Base offset in elements.
        base: IndexExpr,
        /// Value expression to convert and store.
        value: TileExpr,
        /// `Assign` (`=`) or `AddAssign` (`+=`).
        #[serde(default)]
        op: TileStoreOp,
    },
    /// Store a scalar expression to a mutable buffer at `buf[index]` (executed by lane 0 in
    /// row/group/warp domains, or per element in element-parallel domains).
    StoreScalar {
        /// Destination buffer parameter name.
        buf: String,
        /// Element index expression.
        index: IndexExpr,
        /// Scalar value expression to convert and store.
        value: TileExpr,
        /// `Assign` (`=`) or `AddAssign` (`+=`).
        #[serde(default)]
        op: TileStoreOp,
    },
    /// Bind an exact 64-bit integer local variable (`let_int x = ...;` or `let_int mut x = ...;`).
    LetInt {
        /// Local integer variable name (referenced via [`IndexExpr::LoopVar`]).
        name: String,
        /// Whether subsequent [`Self::AssignInt`] statements may update this binding.
        #[serde(default)]
        mutable: bool,
        /// Integer initializer expression.
        expr: IndexExpr,
    },
    /// Update an existing mutable integer local (`set_int x = ...;`).
    AssignInt {
        /// Existing mutable integer variable name.
        name: String,
        /// New integer value expression.
        expr: IndexExpr,
    },
    /// Store an exact integer expression into an integer buffer parameter (`store_int(buf, idx, val);`).
    StoreInt {
        /// Destination buffer parameter name.
        buf: String,
        /// Element index expression.
        index: IndexExpr,
        /// Exact integer value expression.
        value: IndexExpr,
    },
    /// Store an exact integer expression through a device pointer (`store_ptr_int(enc, ptr, idx, val);`).
    StorePtrInt {
        /// Device pointer expression (`u64` address).
        ptr: IndexExpr,
        /// Pointee integer encoding.
        encoding: QuantEncoding,
        /// Element index expression relative to `ptr`.
        index: IndexExpr,
        /// Exact integer value expression.
        value: IndexExpr,
    },
    /// Store a tile expression through a device pointer (`store_ptr_tile(enc, ptr, base, val);`).
    StorePtrTile {
        /// Device pointer expression (`u64` address).
        ptr: IndexExpr,
        /// Element storage encoding at `ptr`.
        encoding: QuantEncoding,
        /// Base offset in elements.
        base: IndexExpr,
        /// Value expression to convert and store.
        value: TileExpr,
        /// `Assign` (`=`) or `AddAssign` (`+=`).
        #[serde(default)]
        op: TileStoreOp,
    },
    /// Structured conditional (`if cond { ... } else { ... }`).
    If {
        /// Integer/null-check condition.
        cond: IndexCond,
        /// Statements executed when `cond` holds.
        then_body: Vec<TileStmt>,
        /// Optional statements executed when `cond` is false.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        else_body: Vec<TileStmt>,
    },
    /// Single-lane side-effect block executed once per row/CTA (or once per launch in `ElementParallel`).
    Once {
        /// Statements executed by lane 0.
        body: Vec<TileStmt>,
    },
    /// Compile-time/runtime range loop (`for var in start..bound { ... }`).
    ForUnroll {
        /// Induction variable name (available via [`IndexExpr::LoopVar`]).
        var: String,
        /// Optional inclusive lower bound (defaults to `0` when omitted).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        start: Option<IndexExpr>,
        /// Exclusive upper bound (`start..bound`).
        bound: IndexExpr,
        /// Loop body statements.
        body: Vec<TileStmt>,
    },
}

/// Inferred lane shape of a [`TileExpr`] or local variable.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ValueKind {
    /// Uniform scalar `f32` per thread (same value across all `VEC` lane elements).
    Scalar,
    /// Per-element `f32[VEC]` tile value varying across the lane's vector elements.
    Tile,
}

/// Composable Row/Tile Descriptor IR program.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TileProgramSpec {
    /// Ordered kernel parameter signature (preserving exact C/CUDA/Metal ABI order).
    pub params: Vec<TileParam>,
    /// Parallel execution domain (row, group-row, or flat element-parallel).
    pub domain: TileDomain,
    /// Ordered structured statements forming the kernel body.
    pub stmts: Vec<TileStmt>,
}

impl TileProgramSpec {
    /// Looks up a buffer parameter by name, returning `(role, encoding, read_only, layout)`.
    #[must_use]
    pub fn buffer_param(&self, name: &str) -> Option<(ArgRole, QuantEncoding, bool, MemLayout)> {
        self.params.iter().find_map(|p| match p {
            TileParam::Buffer {
                name: n,
                role,
                encoding,
                read_only,
                layout,
                ..
            } if n == name => Some((*role, *encoding, *read_only, *layout)),
            _ => None,
        })
    }

    /// Looks up a scalar parameter by name, returning its encoding.
    #[must_use]
    pub fn scalar_param(&self, name: &str) -> Option<QuantEncoding> {
        self.params.iter().find_map(|p| match p {
            TileParam::Scalar { name: n, encoding } if n == name => Some(*encoding),
            _ => None,
        })
    }

    /// Primary encoding inferred from the first `ReadOnlyWeight` buffer (or first buffer overall).
    #[must_use]
    pub fn primary_encoding(&self) -> QuantEncoding {
        self.params
            .iter()
            .find_map(|p| match p {
                TileParam::Buffer {
                    role: ArgRole::ReadOnlyWeight,
                    encoding,
                    ..
                } => Some(*encoding),
                _ => None,
            })
            .or_else(|| {
                self.params.iter().find_map(|p| match p {
                    TileParam::Buffer { encoding, .. } => Some(*encoding),
                    TileParam::Scalar { .. } => None,
                })
            })
            .unwrap_or(QuantEncoding::F32)
    }

    /// Returns the statically known row/group width if the domain extent is a positive constant.
    #[must_use]
    pub fn static_width(&self) -> Option<usize> {
        match &self.domain {
            TileDomain::RowParallel { width, .. }
            | TileDomain::WarpRowParallel { width, .. }
            | TileDomain::GroupRowParallel {
                group_width: width, ..
            } => width
                .eval_const()
                .and_then(|v| usize::try_from(v).ok())
                .filter(|&w| w > 0),
            TileDomain::ElementParallel { .. } => None,
        }
    }

    /// Returns `true` if any statement contains a `Reduce` or `Mean` collective.
    #[must_use]
    pub fn has_reduction(&self) -> bool {
        self.count_reductions() > 0
    }

    /// Returns `true` if any statement contains a `Fwht256` warp/simd collective.
    #[must_use]
    pub fn has_fwht256(&self) -> bool {
        fn expr_has_fwht(e: &TileExpr) -> bool {
            match e {
                TileExpr::Fwht256(_) => true,
                TileExpr::Unary { operand, .. }
                | TileExpr::Mean(operand)
                | TileExpr::Reduce { expr: operand, .. } => expr_has_fwht(operand),
                TileExpr::Binary { lhs, rhs, .. } => expr_has_fwht(lhs) || expr_has_fwht(rhs),
                TileExpr::Fma { a, b, c } => {
                    expr_has_fwht(a) || expr_has_fwht(b) || expr_has_fwht(c)
                }
                TileExpr::LoadScalarOpt { default, .. } => expr_has_fwht(default),
                TileExpr::Select {
                    cond,
                    then_val,
                    else_val,
                } => expr_has_fwht(cond) || expr_has_fwht(then_val) || expr_has_fwht(else_val),
                TileExpr::Macro { args, .. } => args.iter().any(expr_has_fwht),
                TileExpr::LoadTile { .. }
                | TileExpr::LoadPtrTile { .. }
                | TileExpr::LoadScalar { .. }
                | TileExpr::Param(_)
                | TileExpr::Var(_)
                | TileExpr::ConstF32(_)
                | TileExpr::ConstI32(_)
                | TileExpr::IndexAsF32(_) => false,
            }
        }
        fn stmts_have_fwht(stmts: &[TileStmt]) -> bool {
            stmts.iter().any(|s| match s {
                TileStmt::Let { expr, .. } | TileStmt::Assign { expr, .. } => expr_has_fwht(expr),
                TileStmt::Store { value, .. }
                | TileStmt::StoreScalar { value, .. }
                | TileStmt::StorePtrTile { value, .. } => expr_has_fwht(value),
                TileStmt::If {
                    then_body,
                    else_body,
                    ..
                } => stmts_have_fwht(then_body) || stmts_have_fwht(else_body),
                TileStmt::Once { body } | TileStmt::ForUnroll { body, .. } => stmts_have_fwht(body),
                TileStmt::LetInt { .. }
                | TileStmt::AssignInt { .. }
                | TileStmt::StoreInt { .. }
                | TileStmt::StorePtrInt { .. } => false,
            })
        }
        stmts_have_fwht(&self.stmts)
    }

    /// Counts the total number of `Reduce` / `Mean` collective nodes in `stmts`.
    #[must_use]
    pub fn count_reductions(&self) -> usize {
        count_stmt_reductions(&self.stmts)
    }

    /// Returns `true` if any `Reduce` / `Mean` appears inside a [`TileStmt::ForUnroll`] loop.
    #[must_use]
    pub fn has_reduction_in_loop(&self) -> bool {
        stmts_have_reduction_in_loop(&self.stmts, false)
    }

    /// Returns all buffer parameter names guaranteed read-only (`ArgRole::ReadOnlyWeight`)
    /// for PDL pre-`ACQBULK` and `.CONSTANT` safety auditing.
    #[must_use]
    pub fn read_only_param_names(&self) -> BTreeSet<String> {
        self.params
            .iter()
            .filter_map(|p| match p {
                TileParam::Buffer { name, role, .. } if role.safe_before_pdl_wait() => {
                    Some(name.clone())
                }
                _ => None,
            })
            .collect()
    }

    /// Collects all `(buffer_name, base_expr)` pairs accessed via `LoadTile` or `Store`.
    #[must_use]
    pub fn all_tile_accesses(&self) -> Vec<(&str, &IndexExpr)> {
        let mut out = Vec::new();
        collect_stmt_tile_bases(&self.stmts, &mut out);
        out
    }

    /// Collects all buffer encodings accessed via `LoadTile`, `Store`, `LoadPtrTile`, or `StorePtrTile`.
    #[must_use]
    pub fn tile_buffer_encodings(&self) -> Vec<QuantEncoding> {
        let mut seen = BTreeSet::new();
        let mut encs = Vec::new();
        for (buf, _) in self.all_tile_accesses() {
            if !buf.is_empty()
                && seen.insert(buf.to_owned())
                && let Some((_, enc, _, _)) = self.buffer_param(buf)
            {
                encs.push(enc);
            }
        }
        collect_stmt_ptr_tile_encodings(&self.stmts, &mut encs);
        encs
    }

    /// Returns `true` if any statement uses element-dependent scalar/integer operations that
    /// require scalar per-element iteration in `ElementParallel` (instead of 8-wide tile vectorization).
    #[must_use]
    pub fn has_elem_dependent_scalar_ops(&self) -> bool {
        stmts_have_elem_scalar_ops(&self.stmts)
    }

    /// Returns `true` if any statement contains a `LoadTile`, `Store`, `LoadPtrTile`, or `StorePtrTile`.
    #[must_use]
    pub fn has_tile_ops(&self) -> bool {
        !self.all_tile_accesses().is_empty()
    }

    /// Constructs the exact 4-arg Inkling 2 `round_normed_bf16` RMSNorm [`TileProgramSpec`].
    #[must_use]
    pub fn rms_norm_round_bf16(hidden: usize, one_plus_weight: bool) -> Self {
        let hidden_i64 = i64::try_from(hidden).unwrap_or(i64::MAX);
        let scale = if one_plus_weight {
            TileExpr::binary(
                TileBinaryOp::Add,
                TileExpr::ConstF32(1.0),
                TileExpr::Var("w".to_owned()),
            )
        } else {
            TileExpr::Var("w".to_owned())
        };
        let normed_bf16 = TileExpr::unary(
            TileUnaryOp::RoundTo(QuantEncoding::Bf16),
            TileExpr::binary(
                TileBinaryOp::Mul,
                TileExpr::Var("xv".to_owned()),
                TileExpr::Var("inv_rms".to_owned()),
            ),
        );
        Self {
            params: vec![
                TileParam::Buffer {
                    name: "x".to_owned(),
                    role: ArgRole::ActivationIn,
                    encoding: QuantEncoding::Bf16,
                    read_only: true,
                    layout: MemLayout::RowMajor,
                    shape: None,
                },
                TileParam::Buffer {
                    name: "weight".to_owned(),
                    role: ArgRole::ReadOnlyWeight,
                    encoding: QuantEncoding::Bf16,
                    read_only: true,
                    layout: MemLayout::RowMajor,
                    shape: None,
                },
                TileParam::Buffer {
                    name: "out".to_owned(),
                    role: ArgRole::Output,
                    encoding: QuantEncoding::Bf16,
                    read_only: false,
                    layout: MemLayout::RowMajor,
                    shape: None,
                },
                TileParam::Scalar {
                    name: "eps".to_owned(),
                    encoding: QuantEncoding::F32,
                },
            ],
            domain: TileDomain::RowParallel {
                rows: IndexExpr::GridRows,
                width: IndexExpr::Const(hidden_i64),
            },
            stmts: vec![
                TileStmt::Let {
                    name: "xv".to_owned(),
                    mutable: false,
                    expr: TileExpr::load_tile(
                        "x",
                        IndexExpr::mul_expr(IndexExpr::Row, IndexExpr::Const(hidden_i64)),
                    ),
                },
                TileStmt::Let {
                    name: "inv_rms".to_owned(),
                    mutable: false,
                    expr: TileExpr::unary(
                        TileUnaryOp::Rsqrt,
                        TileExpr::binary(
                            TileBinaryOp::Add,
                            TileExpr::mean(TileExpr::binary(
                                TileBinaryOp::Mul,
                                TileExpr::Var("xv".to_owned()),
                                TileExpr::Var("xv".to_owned()),
                            )),
                            TileExpr::Param("eps".to_owned()),
                        ),
                    ),
                },
                TileStmt::Let {
                    name: "w".to_owned(),
                    mutable: false,
                    expr: TileExpr::load_tile("weight", IndexExpr::Const(0)),
                },
                TileStmt::Store {
                    buf: "out".to_owned(),
                    base: IndexExpr::mul_expr(IndexExpr::Row, IndexExpr::Const(hidden_i64)),
                    value: TileExpr::binary(TileBinaryOp::Mul, normed_bf16, scale),
                    op: TileStoreOp::Assign,
                },
            ],
        }
    }

    /// Constructs the exact 7-arg Qwen 4 grouped RMSNorm [`TileProgramSpec`].
    #[expect(
        clippy::too_many_lines,
        reason = "Constructs exact 7-arg Qwen 4 grouped RMSNorm TileProgramSpec."
    )]
    #[must_use]
    pub fn rms_norm_grouped(one_plus_weight: bool) -> Self {
        let scale = if one_plus_weight {
            TileExpr::binary(
                TileBinaryOp::Add,
                TileExpr::ConstF32(1.0),
                TileExpr::Var("wt".to_owned()),
            )
        } else {
            TileExpr::Var("wt".to_owned())
        };
        let row_base =
            IndexExpr::mul_expr(IndexExpr::Row, IndexExpr::Param("group_size".to_owned()));
        let w_base = IndexExpr::modulo(row_base.clone(), IndexExpr::Param("weight_len".to_owned()));
        Self {
            params: vec![
                TileParam::Buffer {
                    name: "x".to_owned(),
                    role: ArgRole::ActivationIn,
                    encoding: QuantEncoding::Bf16,
                    read_only: true,
                    layout: MemLayout::RowMajor,
                    shape: None,
                },
                TileParam::Buffer {
                    name: "w".to_owned(),
                    role: ArgRole::ReadOnlyWeight,
                    encoding: QuantEncoding::Bf16,
                    read_only: true,
                    layout: MemLayout::RowMajor,
                    shape: None,
                },
                TileParam::Buffer {
                    name: "out".to_owned(),
                    role: ArgRole::Output,
                    encoding: QuantEncoding::Bf16,
                    read_only: false,
                    layout: MemLayout::RowMajor,
                    shape: None,
                },
                TileParam::Scalar {
                    name: "total_groups".to_owned(),
                    encoding: QuantEncoding::I32,
                },
                TileParam::Scalar {
                    name: "group_size".to_owned(),
                    encoding: QuantEncoding::I32,
                },
                TileParam::Scalar {
                    name: "weight_len".to_owned(),
                    encoding: QuantEncoding::I32,
                },
                TileParam::Scalar {
                    name: "eps".to_owned(),
                    encoding: QuantEncoding::F32,
                },
            ],
            domain: TileDomain::RowParallel {
                rows: IndexExpr::Param("total_groups".to_owned()),
                width: IndexExpr::Param("group_size".to_owned()),
            },
            stmts: vec![
                TileStmt::Let {
                    name: "wt".to_owned(),
                    mutable: false,
                    expr: TileExpr::load_tile("w", w_base),
                },
                TileStmt::Let {
                    name: "xv".to_owned(),
                    mutable: false,
                    expr: TileExpr::load_tile("x", row_base.clone()),
                },
                TileStmt::Let {
                    name: "inv_rms".to_owned(),
                    mutable: false,
                    expr: TileExpr::unary(
                        TileUnaryOp::Rsqrt,
                        TileExpr::binary(
                            TileBinaryOp::Add,
                            TileExpr::mean(TileExpr::binary(
                                TileBinaryOp::Mul,
                                TileExpr::Var("xv".to_owned()),
                                TileExpr::Var("xv".to_owned()),
                            )),
                            TileExpr::Param("eps".to_owned()),
                        ),
                    ),
                },
                TileStmt::Store {
                    buf: "out".to_owned(),
                    base: row_base,
                    value: TileExpr::binary(
                        TileBinaryOp::Mul,
                        TileExpr::binary(
                            TileBinaryOp::Mul,
                            TileExpr::Var("xv".to_owned()),
                            TileExpr::Var("inv_rms".to_owned()),
                        ),
                        scale,
                    ),
                    op: TileStoreOp::Assign,
                },
            ],
        }
    }

    /// Constructs the exact 6-arg Qwen 4 Hyper-Connections broadcast-inject [`TileProgramSpec`].
    #[must_use]
    pub fn hc_inject(act_enc: QuantEncoding) -> Self {
        let pair_idx = IndexExpr::add_expr(
            IndexExpr::mul_expr(IndexExpr::Row, IndexExpr::Param("hc_count".to_owned())),
            IndexExpr::Group,
        );
        let h_base = IndexExpr::mul_expr(pair_idx.clone(), IndexExpr::Param("hidden".to_owned()));
        let b_base = IndexExpr::mul_expr(IndexExpr::Row, IndexExpr::Param("hidden".to_owned()));
        Self {
            params: vec![
                TileParam::Buffer {
                    name: "hyper".to_owned(),
                    role: ArgRole::State,
                    encoding: act_enc,
                    read_only: false,
                    layout: MemLayout::RowMajor,
                    shape: None,
                },
                TileParam::Buffer {
                    name: "block_out".to_owned(),
                    role: ArgRole::ActivationIn,
                    encoding: act_enc,
                    read_only: true,
                    layout: MemLayout::RowMajor,
                    shape: None,
                },
                TileParam::Buffer {
                    name: "inj_w".to_owned(),
                    role: ArgRole::ActivationIn,
                    encoding: QuantEncoding::F32,
                    read_only: true,
                    layout: MemLayout::RowMajor,
                    shape: None,
                },
                TileParam::Scalar {
                    name: "rows".to_owned(),
                    encoding: QuantEncoding::I32,
                },
                TileParam::Scalar {
                    name: "hidden".to_owned(),
                    encoding: QuantEncoding::I32,
                },
                TileParam::Scalar {
                    name: "hc_count".to_owned(),
                    encoding: QuantEncoding::I32,
                },
            ],
            domain: TileDomain::GroupRowParallel {
                rows: IndexExpr::Param("rows".to_owned()),
                groups: IndexExpr::Param("hc_count".to_owned()),
                group_width: IndexExpr::Param("hidden".to_owned()),
            },
            stmts: vec![
                TileStmt::Let {
                    name: "iw".to_owned(),
                    mutable: false,
                    expr: TileExpr::load_scalar("inj_w", pair_idx),
                },
                TileStmt::Let {
                    name: "b".to_owned(),
                    mutable: false,
                    expr: TileExpr::load_tile("block_out", b_base),
                },
                TileStmt::Store {
                    buf: "hyper".to_owned(),
                    base: h_base,
                    value: TileExpr::binary(
                        TileBinaryOp::Mul,
                        TileExpr::Var("b".to_owned()),
                        TileExpr::Var("iw".to_owned()),
                    ),
                    op: TileStoreOp::AddAssign,
                },
            ],
        }
    }

    /// Constructs the exact 10-arg Qwen 4 fused HC inject + `(1+w)` RMSNorm [`TileProgramSpec`]
    /// with automatic `norm_w` preload ahead of `pdl_wait()`.
    #[expect(
        clippy::too_many_lines,
        reason = "Constructs exact 10-arg Qwen 4 fused HC inject + RMSNorm TileProgramSpec."
    )]
    #[must_use]
    pub fn hc_inject_rms_norm_1p(act_enc: QuantEncoding) -> Self {
        let pair_idx = IndexExpr::add_expr(
            IndexExpr::mul_expr(IndexExpr::Row, IndexExpr::Param("hc_count".to_owned())),
            IndexExpr::Group,
        );
        let h_base = IndexExpr::mul_expr(pair_idx.clone(), IndexExpr::Param("hidden".to_owned()));
        let b_base = IndexExpr::mul_expr(IndexExpr::Row, IndexExpr::Param("hidden".to_owned()));
        let w_base = IndexExpr::modulo(
            IndexExpr::mul_expr(IndexExpr::Group, IndexExpr::Param("hidden".to_owned())),
            IndexExpr::Param("weight_len".to_owned()),
        );
        Self {
            params: vec![
                TileParam::Buffer {
                    name: "hyper".to_owned(),
                    role: ArgRole::State,
                    encoding: act_enc,
                    read_only: false,
                    layout: MemLayout::RowMajor,
                    shape: None,
                },
                TileParam::Buffer {
                    name: "block_out".to_owned(),
                    role: ArgRole::ActivationIn,
                    encoding: act_enc,
                    read_only: true,
                    layout: MemLayout::RowMajor,
                    shape: None,
                },
                TileParam::Buffer {
                    name: "inj_w".to_owned(),
                    role: ArgRole::ActivationIn,
                    encoding: QuantEncoding::F32,
                    read_only: true,
                    layout: MemLayout::RowMajor,
                    shape: None,
                },
                TileParam::Buffer {
                    name: "norm_w".to_owned(),
                    role: ArgRole::ReadOnlyWeight,
                    encoding: act_enc,
                    read_only: true,
                    layout: MemLayout::RowMajor,
                    shape: None,
                },
                TileParam::Buffer {
                    name: "hyper_normed".to_owned(),
                    role: ArgRole::Output,
                    encoding: act_enc,
                    read_only: false,
                    layout: MemLayout::RowMajor,
                    shape: None,
                },
                TileParam::Scalar {
                    name: "rows".to_owned(),
                    encoding: QuantEncoding::I32,
                },
                TileParam::Scalar {
                    name: "hidden".to_owned(),
                    encoding: QuantEncoding::I32,
                },
                TileParam::Scalar {
                    name: "hc_count".to_owned(),
                    encoding: QuantEncoding::I32,
                },
                TileParam::Scalar {
                    name: "weight_len".to_owned(),
                    encoding: QuantEncoding::I32,
                },
                TileParam::Scalar {
                    name: "eps".to_owned(),
                    encoding: QuantEncoding::F32,
                },
            ],
            domain: TileDomain::GroupRowParallel {
                rows: IndexExpr::Param("rows".to_owned()),
                groups: IndexExpr::Param("hc_count".to_owned()),
                group_width: IndexExpr::Param("hidden".to_owned()),
            },
            stmts: vec![
                TileStmt::Let {
                    name: "w".to_owned(),
                    mutable: false,
                    expr: TileExpr::load_tile("norm_w", w_base),
                },
                TileStmt::Let {
                    name: "iw".to_owned(),
                    mutable: false,
                    expr: TileExpr::load_scalar("inj_w", pair_idx),
                },
                TileStmt::Let {
                    name: "h".to_owned(),
                    mutable: false,
                    expr: TileExpr::load_tile("hyper", h_base.clone()),
                },
                TileStmt::Let {
                    name: "b".to_owned(),
                    mutable: false,
                    expr: TileExpr::load_tile("block_out", b_base),
                },
                TileStmt::Let {
                    name: "nh".to_owned(),
                    mutable: false,
                    expr: TileExpr::unary(
                        TileUnaryOp::RoundTo(act_enc),
                        TileExpr::fma(
                            TileExpr::Var("b".to_owned()),
                            TileExpr::Var("iw".to_owned()),
                            TileExpr::Var("h".to_owned()),
                        ),
                    ),
                },
                TileStmt::Store {
                    buf: "hyper".to_owned(),
                    base: h_base.clone(),
                    value: TileExpr::Var("nh".to_owned()),
                    op: TileStoreOp::Assign,
                },
                TileStmt::Let {
                    name: "inv_rms".to_owned(),
                    mutable: false,
                    expr: TileExpr::unary(
                        TileUnaryOp::Rsqrt,
                        TileExpr::binary(
                            TileBinaryOp::Add,
                            TileExpr::mean(TileExpr::binary(
                                TileBinaryOp::Mul,
                                TileExpr::Var("nh".to_owned()),
                                TileExpr::Var("nh".to_owned()),
                            )),
                            TileExpr::Param("eps".to_owned()),
                        ),
                    ),
                },
                TileStmt::Store {
                    buf: "hyper_normed".to_owned(),
                    base: h_base,
                    value: TileExpr::binary(
                        TileBinaryOp::Mul,
                        TileExpr::binary(
                            TileBinaryOp::Mul,
                            TileExpr::Var("nh".to_owned()),
                            TileExpr::Var("inv_rms".to_owned()),
                        ),
                        TileExpr::binary(
                            TileBinaryOp::Add,
                            TileExpr::ConstF32(1.0),
                            TileExpr::Var("w".to_owned()),
                        ),
                    ),
                    op: TileStoreOp::Assign,
                },
            ],
        }
    }

    /// Constructs the exact 7-arg Hyper-Connections up-mix + fused `(1+w)` RMSNorm [`TileProgramSpec`].
    #[expect(
        clippy::too_many_lines,
        reason = "Constructs exact 7-arg Hyper-Connections up-mix + RMSNorm TileProgramSpec."
    )]
    #[must_use]
    pub fn hc_up_mix(streams: usize, act_enc: QuantEncoding) -> Self {
        let streams_i64 = i64::try_from(streams).unwrap_or(i64::MAX);
        let pair_idx = IndexExpr::add_expr(
            IndexExpr::mul_expr(IndexExpr::Row, IndexExpr::Const(streams_i64)),
            IndexExpr::LoopVar("s".to_owned()),
        );
        let h_base = IndexExpr::mul_expr(pair_idx.clone(), IndexExpr::Param("hidden".to_owned()));
        let out_base = IndexExpr::mul_expr(IndexExpr::Row, IndexExpr::Param("hidden".to_owned()));
        Self {
            params: vec![
                TileParam::Buffer {
                    name: "hyper".to_owned(),
                    role: ArgRole::ActivationIn,
                    encoding: act_enc,
                    read_only: true,
                    layout: MemLayout::RowMajor,
                    shape: None,
                },
                TileParam::Buffer {
                    name: "h_pre".to_owned(),
                    role: ArgRole::ActivationIn,
                    encoding: QuantEncoding::F32,
                    read_only: true,
                    layout: MemLayout::RowMajor,
                    shape: None,
                },
                TileParam::Buffer {
                    name: "norm_w".to_owned(),
                    role: ArgRole::ReadOnlyWeight,
                    encoding: act_enc,
                    read_only: true,
                    layout: MemLayout::RowMajor,
                    shape: None,
                },
                TileParam::Buffer {
                    name: "out_norm".to_owned(),
                    role: ArgRole::Output,
                    encoding: act_enc,
                    read_only: false,
                    layout: MemLayout::RowMajor,
                    shape: None,
                },
                TileParam::Scalar {
                    name: "rows".to_owned(),
                    encoding: QuantEncoding::I32,
                },
                TileParam::Scalar {
                    name: "hidden".to_owned(),
                    encoding: QuantEncoding::I32,
                },
                TileParam::Scalar {
                    name: "eps".to_owned(),
                    encoding: QuantEncoding::F32,
                },
            ],
            domain: TileDomain::RowParallel {
                rows: IndexExpr::Param("rows".to_owned()),
                width: IndexExpr::Param("hidden".to_owned()),
            },
            stmts: vec![
                TileStmt::Let {
                    name: "w".to_owned(),
                    mutable: false,
                    expr: TileExpr::load_tile("norm_w", IndexExpr::Const(0)),
                },
                TileStmt::Let {
                    name: "m".to_owned(),
                    mutable: true,
                    expr: TileExpr::ConstF32(0.0),
                },
                TileStmt::ForUnroll {
                    var: "s".to_owned(),
                    start: None,
                    bound: IndexExpr::Const(streams_i64),
                    body: vec![
                        TileStmt::Let {
                            name: "hs".to_owned(),
                            mutable: false,
                            expr: TileExpr::load_tile("hyper", h_base),
                        },
                        TileStmt::Let {
                            name: "hp".to_owned(),
                            mutable: false,
                            expr: TileExpr::load_scalar("h_pre", pair_idx),
                        },
                        TileStmt::Assign {
                            name: "m".to_owned(),
                            expr: TileExpr::fma(
                                TileExpr::Var("hs".to_owned()),
                                TileExpr::Var("hp".to_owned()),
                                TileExpr::Var("m".to_owned()),
                            ),
                            op: TileStoreOp::Assign,
                        },
                    ],
                },
                TileStmt::Let {
                    name: "inv_rms".to_owned(),
                    mutable: false,
                    expr: TileExpr::unary(
                        TileUnaryOp::Rsqrt,
                        TileExpr::binary(
                            TileBinaryOp::Add,
                            TileExpr::mean(TileExpr::binary(
                                TileBinaryOp::Mul,
                                TileExpr::Var("m".to_owned()),
                                TileExpr::Var("m".to_owned()),
                            )),
                            TileExpr::Param("eps".to_owned()),
                        ),
                    ),
                },
                TileStmt::Store {
                    buf: "out_norm".to_owned(),
                    base: out_base,
                    value: TileExpr::binary(
                        TileBinaryOp::Mul,
                        TileExpr::binary(
                            TileBinaryOp::Mul,
                            TileExpr::Var("m".to_owned()),
                            TileExpr::Var("inv_rms".to_owned()),
                        ),
                        TileExpr::binary(
                            TileBinaryOp::Add,
                            TileExpr::ConstF32(1.0),
                            TileExpr::Var("w".to_owned()),
                        ),
                    ),
                    op: TileStoreOp::Assign,
                },
            ],
        }
    }

    /// Constructs the exact-ABI LayerNorm [`TileProgramSpec`] (`x, weight, [bias], out, num_rows, hidden, eps`).
    #[expect(
        clippy::too_many_lines,
        reason = "Constructs exact-ABI LayerNorm TileProgramSpec with optional bias."
    )]
    #[must_use]
    pub fn layer_norm(has_bias: bool, act_enc: QuantEncoding) -> Self {
        let mut params = vec![
            TileParam::Buffer {
                name: "x".to_owned(),
                role: ArgRole::ActivationIn,
                encoding: act_enc,
                read_only: true,
                layout: MemLayout::RowMajor,
                shape: None,
            },
            TileParam::Buffer {
                name: "weight".to_owned(),
                role: ArgRole::ReadOnlyWeight,
                encoding: act_enc,
                read_only: true,
                layout: MemLayout::RowMajor,
                shape: None,
            },
        ];
        if has_bias {
            params.push(TileParam::Buffer {
                name: "bias".to_owned(),
                role: ArgRole::ReadOnlyWeight,
                encoding: act_enc,
                read_only: true,
                layout: MemLayout::RowMajor,
                shape: None,
            });
        }
        params.extend([
            TileParam::Buffer {
                name: "out".to_owned(),
                role: ArgRole::Output,
                encoding: act_enc,
                read_only: false,
                layout: MemLayout::RowMajor,
                shape: None,
            },
            TileParam::Scalar {
                name: "num_rows".to_owned(),
                encoding: QuantEncoding::I32,
            },
            TileParam::Scalar {
                name: "hidden".to_owned(),
                encoding: QuantEncoding::I32,
            },
            TileParam::Scalar {
                name: "eps".to_owned(),
                encoding: QuantEncoding::F32,
            },
        ]);
        let row_base = IndexExpr::mul_expr(IndexExpr::Row, IndexExpr::Param("hidden".to_owned()));
        let normed = TileExpr::binary(
            TileBinaryOp::Mul,
            TileExpr::binary(
                TileBinaryOp::Mul,
                TileExpr::binary(
                    TileBinaryOp::Sub,
                    TileExpr::Var("xv".to_owned()),
                    TileExpr::Var("mu".to_owned()),
                ),
                TileExpr::Var("inv".to_owned()),
            ),
            TileExpr::Var("wt".to_owned()),
        );
        let out_expr = if has_bias {
            TileExpr::binary(TileBinaryOp::Add, normed, TileExpr::Var("bv".to_owned()))
        } else {
            normed
        };
        let mut stmts = vec![
            TileStmt::Let {
                name: "wt".to_owned(),
                mutable: false,
                expr: TileExpr::load_tile("weight", IndexExpr::Const(0)),
            },
            TileStmt::Let {
                name: "xv".to_owned(),
                mutable: false,
                expr: TileExpr::load_tile("x", row_base.clone()),
            },
            TileStmt::Let {
                name: "mu".to_owned(),
                mutable: false,
                expr: TileExpr::mean(TileExpr::Var("xv".to_owned())),
            },
            TileStmt::Let {
                name: "m2".to_owned(),
                mutable: false,
                expr: TileExpr::mean(TileExpr::binary(
                    TileBinaryOp::Mul,
                    TileExpr::Var("xv".to_owned()),
                    TileExpr::Var("xv".to_owned()),
                )),
            },
            TileStmt::Let {
                name: "inv".to_owned(),
                mutable: false,
                expr: TileExpr::unary(
                    TileUnaryOp::Rsqrt,
                    TileExpr::binary(
                        TileBinaryOp::Add,
                        TileExpr::binary(
                            TileBinaryOp::Max,
                            TileExpr::binary(
                                TileBinaryOp::Sub,
                                TileExpr::Var("m2".to_owned()),
                                TileExpr::binary(
                                    TileBinaryOp::Mul,
                                    TileExpr::Var("mu".to_owned()),
                                    TileExpr::Var("mu".to_owned()),
                                ),
                            ),
                            TileExpr::ConstF32(0.0),
                        ),
                        TileExpr::Param("eps".to_owned()),
                    ),
                ),
            },
        ];
        if has_bias {
            stmts.push(TileStmt::Let {
                name: "bv".to_owned(),
                mutable: false,
                expr: TileExpr::load_tile("bias", IndexExpr::Const(0)),
            });
        }
        stmts.push(TileStmt::Store {
            buf: "out".to_owned(),
            base: row_base,
            value: out_expr,
            op: TileStoreOp::Assign,
        });
        Self {
            params,
            domain: TileDomain::RowParallel {
                rows: IndexExpr::Param("num_rows".to_owned()),
                width: IndexExpr::Param("hidden".to_owned()),
            },
            stmts,
        }
    }

    /// Constructs the exact-ABI Softmax forward (`x, out, num_rows, cols`) or backward
    /// (`d_y, y, d_x, num_rows, cols`) [`TileProgramSpec`].
    #[expect(
        clippy::too_many_lines,
        reason = "Constructs exact-ABI Softmax forward and backward TileProgramSpec descriptors."
    )]
    #[must_use]
    pub fn softmax(backward: bool, act_enc: QuantEncoding) -> Self {
        let row_base = IndexExpr::mul_expr(IndexExpr::Row, IndexExpr::Param("cols".to_owned()));
        if backward {
            Self {
                params: vec![
                    TileParam::Buffer {
                        name: "d_y".to_owned(),
                        role: ArgRole::ActivationIn,
                        encoding: act_enc,
                        read_only: true,
                        layout: MemLayout::RowMajor,
                        shape: None,
                    },
                    TileParam::Buffer {
                        name: "y".to_owned(),
                        role: ArgRole::ActivationIn,
                        encoding: act_enc,
                        read_only: true,
                        layout: MemLayout::RowMajor,
                        shape: None,
                    },
                    TileParam::Buffer {
                        name: "d_x".to_owned(),
                        role: ArgRole::Output,
                        encoding: act_enc,
                        read_only: false,
                        layout: MemLayout::RowMajor,
                        shape: None,
                    },
                    TileParam::Scalar {
                        name: "num_rows".to_owned(),
                        encoding: QuantEncoding::I32,
                    },
                    TileParam::Scalar {
                        name: "cols".to_owned(),
                        encoding: QuantEncoding::I32,
                    },
                ],
                domain: TileDomain::RowParallel {
                    rows: IndexExpr::Param("num_rows".to_owned()),
                    width: IndexExpr::Param("cols".to_owned()),
                },
                stmts: vec![
                    TileStmt::Let {
                        name: "dy".to_owned(),
                        mutable: false,
                        expr: TileExpr::load_tile("d_y", row_base.clone()),
                    },
                    TileStmt::Let {
                        name: "yv".to_owned(),
                        mutable: false,
                        expr: TileExpr::load_tile("y", row_base.clone()),
                    },
                    TileStmt::Let {
                        name: "row_dot".to_owned(),
                        mutable: false,
                        expr: TileExpr::reduce(
                            TileReduceKind::Sum,
                            TileExpr::binary(
                                TileBinaryOp::Mul,
                                TileExpr::Var("dy".to_owned()),
                                TileExpr::Var("yv".to_owned()),
                            ),
                        ),
                    },
                    TileStmt::Store {
                        buf: "d_x".to_owned(),
                        base: row_base,
                        value: TileExpr::binary(
                            TileBinaryOp::Mul,
                            TileExpr::Var("yv".to_owned()),
                            TileExpr::binary(
                                TileBinaryOp::Sub,
                                TileExpr::Var("dy".to_owned()),
                                TileExpr::Var("row_dot".to_owned()),
                            ),
                        ),
                        op: TileStoreOp::Assign,
                    },
                ],
            }
        } else {
            Self {
                params: vec![
                    TileParam::Buffer {
                        name: "x".to_owned(),
                        role: ArgRole::ActivationIn,
                        encoding: act_enc,
                        read_only: true,
                        layout: MemLayout::RowMajor,
                        shape: None,
                    },
                    TileParam::Buffer {
                        name: "out".to_owned(),
                        role: ArgRole::Output,
                        encoding: act_enc,
                        read_only: false,
                        layout: MemLayout::RowMajor,
                        shape: None,
                    },
                    TileParam::Scalar {
                        name: "num_rows".to_owned(),
                        encoding: QuantEncoding::I32,
                    },
                    TileParam::Scalar {
                        name: "cols".to_owned(),
                        encoding: QuantEncoding::I32,
                    },
                ],
                domain: TileDomain::RowParallel {
                    rows: IndexExpr::Param("num_rows".to_owned()),
                    width: IndexExpr::Param("cols".to_owned()),
                },
                stmts: vec![
                    TileStmt::Let {
                        name: "xv".to_owned(),
                        mutable: false,
                        expr: TileExpr::load_tile("x", row_base.clone()),
                    },
                    TileStmt::Let {
                        name: "row_max".to_owned(),
                        mutable: false,
                        expr: TileExpr::reduce(TileReduceKind::Max, TileExpr::Var("xv".to_owned())),
                    },
                    TileStmt::Let {
                        name: "ex".to_owned(),
                        mutable: false,
                        expr: TileExpr::unary(
                            TileUnaryOp::Exp,
                            TileExpr::binary(
                                TileBinaryOp::Sub,
                                TileExpr::Var("xv".to_owned()),
                                TileExpr::Var("row_max".to_owned()),
                            ),
                        ),
                    },
                    TileStmt::Let {
                        name: "inv".to_owned(),
                        mutable: false,
                        expr: TileExpr::binary(
                            TileBinaryOp::Div,
                            TileExpr::ConstF32(1.0),
                            TileExpr::binary(
                                TileBinaryOp::Max,
                                TileExpr::reduce(
                                    TileReduceKind::Sum,
                                    TileExpr::Var("ex".to_owned()),
                                ),
                                TileExpr::ConstF32(1e-30),
                            ),
                        ),
                    },
                    TileStmt::Store {
                        buf: "out".to_owned(),
                        base: row_base,
                        value: TileExpr::binary(
                            TileBinaryOp::Mul,
                            TileExpr::Var("ex".to_owned()),
                            TileExpr::Var("inv".to_owned()),
                        ),
                        op: TileStoreOp::Assign,
                    },
                ],
            }
        }
    }

    /// Converts a [`crate::dsl::spec::PointwiseStep`] DAG into an exact-ABI `ElementParallel`
    /// [`TileProgramSpec`] (`in_0..in_{N-1}, out_0..out_{M-1}, num_elems`) whenever all micro-ops
    /// map cleanly onto [`TileExpr`].
    #[expect(
        clippy::too_many_lines,
        reason = "Maps all TileExpr-expressible PointwiseOp micro-ops to an ElementParallel TileProgramSpec."
    )]
    #[must_use]
    pub fn try_from_pointwise(
        num_inputs: usize,
        steps: &[crate::dtype::PointwiseStep],
        output_steps: &[usize],
        act_enc: QuantEncoding,
    ) -> Option<Self> {
        use crate::dtype::PointwiseOp;
        let mut params = Vec::with_capacity(num_inputs + output_steps.len() + 1);
        let mut stmts = Vec::with_capacity(num_inputs + steps.len() + output_steps.len());
        for i in 0..num_inputs {
            let name = format!("in_{i}");
            params.push(TileParam::Buffer {
                name: name.clone(),
                role: ArgRole::ActivationIn,
                encoding: act_enc,
                read_only: true,
                layout: MemLayout::RowMajor,
                shape: None,
            });
            stmts.push(TileStmt::Let {
                name: format!("v{i}"),
                mutable: false,
                expr: TileExpr::load_tile(name, IndexExpr::Const(0)),
            });
        }
        for o in 0..output_steps.len() {
            params.push(TileParam::Buffer {
                name: format!("out_{o}"),
                role: ArgRole::Output,
                encoding: act_enc,
                read_only: false,
                layout: MemLayout::RowMajor,
                shape: None,
            });
        }
        params.push(TileParam::Scalar {
            name: "num_elems".to_owned(),
            encoding: QuantEncoding::I32,
        });
        for (si, step) in steps.iter().enumerate() {
            let vid = num_inputs + si;
            let arg = |idx: usize| TileExpr::Var(format!("v{}", step.args[idx]));
            let expr = match step.op {
                PointwiseOp::Neg => TileExpr::unary(TileUnaryOp::Neg, arg(0)),
                PointwiseOp::Abs => TileExpr::unary(TileUnaryOp::Abs, arg(0)),
                PointwiseOp::Exp => TileExpr::unary(TileUnaryOp::Exp, arg(0)),
                PointwiseOp::Sqrt => TileExpr::unary(TileUnaryOp::Sqrt, arg(0)),
                PointwiseOp::Rsqrt => TileExpr::unary(TileUnaryOp::Rsqrt, arg(0)),
                PointwiseOp::Tanh => TileExpr::unary(TileUnaryOp::Tanh, arg(0)),
                PointwiseOp::Sigmoid => TileExpr::unary(TileUnaryOp::Sigmoid, arg(0)),
                PointwiseOp::Relu => {
                    TileExpr::binary(TileBinaryOp::Max, arg(0), TileExpr::ConstF32(0.0))
                }
                PointwiseOp::Relu2 => TileExpr::unary(TileUnaryOp::Relu2, arg(0)),
                PointwiseOp::Silu => TileExpr::unary(TileUnaryOp::Silu, arg(0)),
                PointwiseOp::Gelu => TileExpr::unary(TileUnaryOp::GeluTanh, arg(0)),
                PointwiseOp::Square => TileExpr::binary(TileBinaryOp::Mul, arg(0), arg(0)),
                PointwiseOp::Recip => {
                    TileExpr::binary(TileBinaryOp::Div, TileExpr::ConstF32(1.0), arg(0))
                }
                PointwiseOp::Scale(c) => {
                    TileExpr::binary(TileBinaryOp::Mul, arg(0), TileExpr::ConstF32(c))
                }
                PointwiseOp::AddScalar(c) => {
                    TileExpr::binary(TileBinaryOp::Add, arg(0), TileExpr::ConstF32(c))
                }
                PointwiseOp::Clamp { min, max } => TileExpr::binary(
                    TileBinaryOp::Min,
                    TileExpr::binary(TileBinaryOp::Max, arg(0), TileExpr::ConstF32(min)),
                    TileExpr::ConstF32(max),
                ),
                PointwiseOp::Cast(_) => arg(0),
                PointwiseOp::Add => TileExpr::binary(TileBinaryOp::Add, arg(0), arg(1)),
                PointwiseOp::Sub => TileExpr::binary(TileBinaryOp::Sub, arg(0), arg(1)),
                PointwiseOp::Mul => TileExpr::binary(TileBinaryOp::Mul, arg(0), arg(1)),
                PointwiseOp::Div => TileExpr::binary(TileBinaryOp::Div, arg(0), arg(1)),
                PointwiseOp::Max => TileExpr::binary(TileBinaryOp::Max, arg(0), arg(1)),
                PointwiseOp::Min => TileExpr::binary(TileBinaryOp::Min, arg(0), arg(1)),
                PointwiseOp::Log
                | PointwiseOp::Sin
                | PointwiseOp::Cos
                | PointwiseOp::LeakyRelu(_)
                | PointwiseOp::Pow
                | PointwiseOp::Where => return None,
            };
            stmts.push(TileStmt::Let {
                name: format!("v{vid}"),
                mutable: false,
                expr,
            });
        }
        for (oi, &ostep) in output_steps.iter().enumerate() {
            let vid = num_inputs + ostep;
            stmts.push(TileStmt::Store {
                buf: format!("out_{oi}"),
                base: IndexExpr::Const(0),
                value: TileExpr::Var(format!("v{vid}")),
                op: TileStoreOp::Assign,
            });
        }
        Some(Self {
            params,
            domain: TileDomain::ElementParallel {
                count: IndexExpr::Param("num_elems".to_owned()),
            },
            stmts,
        })
    }

    /// Synthesizes a smart default [`TileSchedule`] when a `.lam` `tile_program` omits `schedule { ... }`.
    #[must_use]
    pub fn default_schedule(&self, pdl: PdlPolicy, occupancy: OccupancyContract) -> TileSchedule {
        let tile_encs = self.tile_buffer_encodings();
        let all_16bit = !tile_encs.is_empty()
            && tile_encs
                .iter()
                .all(|e| matches!(e, QuantEncoding::Bf16 | QuantEncoding::F16));
        let default_vec_elems: usize = if all_16bit { 8 } else { 4 };

        let (threads, tile_k, vec_bytes) = if let Some(w) = self.static_width() {
            // Choose a clean thread count dividing `w` with 4 or 8 elements per thread (multiple of 32).
            let candidate_8 = w / 8;
            let candidate_4 = w / 4;
            if all_16bit
                && w.is_multiple_of(8)
                && (32..=1024).contains(&candidate_8)
                && candidate_8.is_multiple_of(32)
            {
                (candidate_8 as u32, w as u32, 16u32)
            } else if w.is_multiple_of(4)
                && (32..=1024).contains(&candidate_4)
                && candidate_4.is_multiple_of(32)
            {
                let vb = if all_16bit { 8u32 } else { 16u32 };
                (candidate_4 as u32, w as u32, vb)
            } else {
                (256u32, w as u32, 16u32)
            }
        } else {
            match &self.domain {
                TileDomain::RowParallel { .. }
                | TileDomain::GroupRowParallel { .. }
                | TileDomain::WarpRowParallel { .. } => {
                    (256u32, (256 * default_vec_elems) as u32, 16u32)
                }
                TileDomain::ElementParallel { .. } => (256u32, 256u32, 16u32),
            }
        };

        let reduce_scope = if self.has_reduction() {
            if threads <= 32 {
                ReduceScope::Warp
            } else {
                ReduceScope::Block
            }
        } else {
            ReduceScope::Warp
        };

        TileSchedule {
            block_threads: threads,
            rows_per_warp: 1,
            tile_m: 1,
            tile_n: 1,
            tile_k,
            split_k: 1,
            vec_bytes,
            unroll: 4,
            load_policy: LoadPolicy::CachedCa,
            stages: 1,
            preload_stages: u32::from(pdl.enabled && pdl.wait_after_preload),
            pdl,
            reduce_scope,
            mma: MmaInst::None,
            staging: StagingMode::Smem,
            k_reduce: KReductionOrder::Default,
            l2_swizzle: L2Swizzle::None,
            warp_spec: WarpSpecialize::None,
            occupancy,
            transforms: Vec::new(),
        }
    }

    /// Computes a concrete default launch grid `[gx, gy, gz]` for host bindings and manifests.
    #[must_use]
    pub fn default_grid(&self, threads: u32) -> [u32; 3] {
        match &self.domain {
            TileDomain::RowParallel { rows, .. } => {
                let gx = rows
                    .eval_const()
                    .and_then(|v| u32::try_from(v).ok())
                    .filter(|&v| v > 0)
                    .unwrap_or(1);
                [gx, 1, 1]
            }
            TileDomain::WarpRowParallel { rows, .. } => {
                let warps = (threads / 32).max(1);
                let gx = rows
                    .eval_const()
                    .and_then(|v| u32::try_from(v).ok())
                    .filter(|&v| v > 0)
                    .map_or(1, |r| r.div_ceil(warps).max(1));
                [gx, 1, 1]
            }
            TileDomain::GroupRowParallel { rows, groups, .. } => {
                let gx = rows
                    .eval_const()
                    .and_then(|v| u32::try_from(v).ok())
                    .filter(|&v| v > 0)
                    .unwrap_or(1);
                let gy = groups
                    .eval_const()
                    .and_then(|v| u32::try_from(v).ok())
                    .filter(|&v| v > 0)
                    .unwrap_or(4);
                [gx, gy, 1]
            }
            TileDomain::ElementParallel { count } => {
                let gx = count
                    .eval_const()
                    .and_then(|v| u32::try_from(v).ok())
                    .filter(|&v| v > 0)
                    .map_or(1, |c| c.div_ceil(threads.max(1) * 8).max(1));
                [gx, 1, 1]
            }
        }
    }

    /// Converts ordered [`TileParam`] entries into `(args, scalar_params, param_order)` for
    /// Rust CUDA/Metal host binding generation.
    #[must_use]
    pub fn to_cuda_abi(&self) -> (Vec<KernelArgSpec>, Vec<(String, String)>, Vec<bool>) {
        crate::dsl::abi::KernelAbi::from_tile_params(&self.params).to_cuda_abi_legacy()
    }

    /// Infers [`ValueKind`] (`Scalar` vs `Tile`) for every local `Let` variable using a
    /// fixed-point pass (promoting mutable accumulators assigned tile values inside loops).
    #[must_use]
    pub fn infer_value_kinds(&self) -> BTreeMap<String, ValueKind> {
        let mut kinds: BTreeMap<String, ValueKind> = BTreeMap::new();
        for _ in 0..8 {
            let mut changed = false;
            infer_stmts_kinds(&self.stmts, &mut kinds, &mut changed);
            if !changed {
                break;
            }
        }
        kinds
    }

    /// Infers the [`ValueKind`] of an expression given already-inferred variable kinds.
    #[must_use]
    pub fn expr_value_kind(expr: &TileExpr, vars: &BTreeMap<String, ValueKind>) -> ValueKind {
        match expr {
            TileExpr::LoadTile { .. } | TileExpr::LoadPtrTile { .. } | TileExpr::Fwht256(_) => {
                ValueKind::Tile
            }
            TileExpr::LoadScalar { index, .. } => {
                if index.uses_elem() {
                    ValueKind::Tile
                } else {
                    ValueKind::Scalar
                }
            }
            TileExpr::LoadScalarOpt { index, default, .. } => {
                if index.uses_elem() || Self::expr_value_kind(default, vars) == ValueKind::Tile {
                    ValueKind::Tile
                } else {
                    ValueKind::Scalar
                }
            }
            TileExpr::Select {
                cond,
                then_val,
                else_val,
            } => {
                if Self::expr_value_kind(cond, vars) == ValueKind::Tile
                    || Self::expr_value_kind(then_val, vars) == ValueKind::Tile
                    || Self::expr_value_kind(else_val, vars) == ValueKind::Tile
                {
                    ValueKind::Tile
                } else {
                    ValueKind::Scalar
                }
            }
            TileExpr::IndexAsF32(idx) => {
                if idx.uses_elem() {
                    ValueKind::Tile
                } else {
                    ValueKind::Scalar
                }
            }
            TileExpr::Param(_)
            | TileExpr::ConstF32(_)
            | TileExpr::ConstI32(_)
            | TileExpr::Reduce { .. }
            | TileExpr::Mean(_) => ValueKind::Scalar,
            TileExpr::Var(name) => vars.get(name).copied().unwrap_or(ValueKind::Scalar),
            TileExpr::Unary { operand, .. } => Self::expr_value_kind(operand, vars),
            TileExpr::Binary { lhs, rhs, .. } => {
                if Self::expr_value_kind(lhs, vars) == ValueKind::Tile
                    || Self::expr_value_kind(rhs, vars) == ValueKind::Tile
                {
                    ValueKind::Tile
                } else {
                    ValueKind::Scalar
                }
            }
            TileExpr::Fma { a, b, c } => {
                if Self::expr_value_kind(a, vars) == ValueKind::Tile
                    || Self::expr_value_kind(b, vars) == ValueKind::Tile
                    || Self::expr_value_kind(c, vars) == ValueKind::Tile
                {
                    ValueKind::Tile
                } else {
                    ValueKind::Scalar
                }
            }
            TileExpr::Macro { args, .. } => {
                if args
                    .iter()
                    .any(|a| Self::expr_value_kind(a, vars) == ValueKind::Tile)
                {
                    ValueKind::Tile
                } else {
                    ValueKind::Scalar
                }
            }
        }
    }

    /// Returns a macro-expanded, reduction-hoisted canonical form ready for backend lowering.
    ///
    /// 1. Expands every [`TileExpr::Macro`] (`rms_norm`, `rms_norm_1p`, `unit_norm`, `silu_mul`,
    ///    `gated_add`, `softcap`) without duplicating non-trivial arguments.
    /// 2. Hoists any CTA-wide reduction embedded inside a tile-valued `Store`, `Let`, or `Assign`
    ///    into a preceding scalar `let __tile_red_N = ...;` binding so both single-pass and
    ///    multi-pass lowerers across CUDA, Metal, Vulkan, and CPU emit optimal single-evaluation
    ///    reduction code.
    #[must_use]
    pub fn lowered_form(&self) -> Self {
        let mut next_tmp = 0usize;
        let mut stmts = Vec::with_capacity(self.stmts.len());
        lower_stmts_list(&self.stmts, &mut stmts, &mut next_tmp);
        Self {
            params: self.params.clone(),
            domain: self.domain.clone(),
            stmts,
        }
    }

    /// Validates parameter uniqueness, role/mutability soundness, scope resolution, and domain rules.
    #[expect(
        clippy::too_many_lines,
        reason = "Validates parameters, domain extents, mutability roles, and statement scopes together."
    )]
    pub fn validate(&self) -> anyhow::Result<()> {
        ensure!(
            !self.params.is_empty(),
            "TileProgram must declare at least one parameter"
        );
        ensure!(
            !self.stmts.is_empty(),
            "TileProgram body must contain at least one statement"
        );

        let mut buffers: BTreeMap<&str, (ArgRole, QuantEncoding, bool)> = BTreeMap::new();
        let mut scalars: BTreeMap<&str, QuantEncoding> = BTreeMap::new();
        let mut seen_names: BTreeSet<&str> = BTreeSet::new();

        for param in &self.params {
            let name = param.name();
            ensure!(
                !name.trim().is_empty(),
                "TileProgram parameter name cannot be empty"
            );
            ensure!(
                seen_names.insert(name),
                "duplicate TileProgram parameter `{name}`"
            );
            match param {
                TileParam::Buffer {
                    name,
                    role,
                    encoding,
                    read_only,
                    ..
                } => {
                    if *role == ArgRole::ReadOnlyWeight && !*read_only {
                        bail!(
                            "TileProgram buffer `{name}` has role `weight` (`ReadOnlyWeight`) and must be read-only"
                        );
                    }
                    buffers.insert(name.as_str(), (*role, *encoding, *read_only));
                }
                TileParam::Scalar { name, encoding } => {
                    ensure!(
                        matches!(
                            encoding,
                            QuantEncoding::I32
                                | QuantEncoding::U32
                                | QuantEncoding::I64
                                | QuantEncoding::U64
                                | QuantEncoding::F32
                                | QuantEncoding::F64
                                | QuantEncoding::U8
                                | QuantEncoding::Int8
                                | QuantEncoding::U16
                        ),
                        "TileProgram scalar parameter `{name}` has unsupported scalar encoding `{encoding:?}`"
                    );
                    scalars.insert(name.as_str(), *encoding);
                }
            }
        }

        let empty_loops = BTreeSet::new();
        match &self.domain {
            TileDomain::RowParallel { rows, width }
            | TileDomain::WarpRowParallel { rows, width } => {
                validate_index_expr(
                    rows,
                    &buffers,
                    &scalars,
                    &empty_loops,
                    &self.domain,
                    false,
                    true,
                    false,
                )?;
                validate_index_expr(
                    width,
                    &buffers,
                    &scalars,
                    &empty_loops,
                    &self.domain,
                    false,
                    false,
                    false,
                )?;
                if let Some(w) = width.eval_const() {
                    ensure!(
                        w > 0,
                        "RowParallel/WarpRowParallel width must be > 0, got {w}"
                    );
                }
            }
            TileDomain::GroupRowParallel {
                rows,
                groups,
                group_width,
            } => {
                validate_index_expr(
                    rows,
                    &buffers,
                    &scalars,
                    &empty_loops,
                    &self.domain,
                    false,
                    true,
                    false,
                )?;
                validate_index_expr(
                    groups,
                    &buffers,
                    &scalars,
                    &empty_loops,
                    &self.domain,
                    false,
                    false,
                    true,
                )?;
                validate_index_expr(
                    group_width,
                    &buffers,
                    &scalars,
                    &empty_loops,
                    &self.domain,
                    false,
                    false,
                    false,
                )?;
                if let Some(w) = group_width.eval_const() {
                    ensure!(w > 0, "GroupRowParallel group_width must be > 0, got {w}");
                }
            }
            TileDomain::ElementParallel { count } => {
                validate_index_expr(
                    count,
                    &buffers,
                    &scalars,
                    &empty_loops,
                    &self.domain,
                    false,
                    false,
                    false,
                )?;
                if let Some(c) = count.eval_const() {
                    ensure!(c > 0, "ElementParallel count must be > 0, got {c}");
                }
            }
        }

        let mut env: BTreeMap<String, bool> = BTreeMap::new(); // var_name -> mutable
        let mut loop_vars: BTreeSet<String> = BTreeSet::new();
        let mut has_store = false;
        validate_stmts(
            &self.stmts,
            &buffers,
            &scalars,
            &self.domain,
            &mut env,
            &mut loop_vars,
            &mut has_store,
        )?;
        ensure!(
            has_store,
            "TileProgram must contain at least one `store_tile` statement"
        );
        Ok(())
    }
}

fn validate_index_cond(
    cond: &IndexCond,
    buffers: &BTreeMap<&str, (ArgRole, QuantEncoding, bool)>,
    scalars: &BTreeMap<&str, QuantEncoding>,
    loop_vars: &BTreeSet<String>,
    domain: &TileDomain,
    in_body: bool,
) -> anyhow::Result<()> {
    match cond {
        IndexCond::Cmp { lhs, rhs, .. } => {
            validate_index_expr(
                lhs, buffers, scalars, loop_vars, domain, in_body, false, false,
            )?;
            validate_index_expr(
                rhs, buffers, scalars, loop_vars, domain, in_body, false, false,
            )
        }
        IndexCond::NonNull(buf) => {
            ensure!(
                buffers.contains_key(buf.as_str()),
                "`non_null` references unknown buffer parameter `{buf}`"
            );
            Ok(())
        }
        IndexCond::And(a, b) | IndexCond::Or(a, b) => {
            validate_index_cond(a, buffers, scalars, loop_vars, domain, in_body)?;
            validate_index_cond(b, buffers, scalars, loop_vars, domain, in_body)
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Tracks buffer/scalar/loop scopes and validates all IndexExpr variants including LoadPtrInt and Select."
)]
fn validate_index_expr(
    expr: &IndexExpr,
    buffers: &BTreeMap<&str, (ArgRole, QuantEncoding, bool)>,
    scalars: &BTreeMap<&str, QuantEncoding>,
    loop_vars: &BTreeSet<String>,
    domain: &TileDomain,
    in_body: bool,
    allow_grid_rows: bool,
    allow_grid_groups: bool,
) -> anyhow::Result<()> {
    match expr {
        IndexExpr::Const(_) => Ok(()),
        IndexExpr::Param(name) => {
            ensure!(
                scalars.contains_key(name.as_str()),
                "index expression references unknown scalar parameter `{name}`"
            );
            Ok(())
        }
        IndexExpr::GridRows => {
            ensure!(
                allow_grid_rows,
                "`grid_rows` is only valid as the `rows` extent of `RowParallel` or `GroupRowParallel`"
            );
            Ok(())
        }
        IndexExpr::GridGroups => {
            ensure!(
                allow_grid_groups,
                "`grid_groups` is only valid as the `groups` extent of `GroupRowParallel`"
            );
            Ok(())
        }
        IndexExpr::Row => {
            ensure!(
                in_body
                    && matches!(
                        domain,
                        TileDomain::RowParallel { .. }
                            | TileDomain::WarpRowParallel { .. }
                            | TileDomain::GroupRowParallel { .. }
                    ),
                "`row` index is only valid inside `RowParallel`, `WarpRowParallel`, or `GroupRowParallel` statements"
            );
            Ok(())
        }
        IndexExpr::Group => {
            ensure!(
                in_body && matches!(domain, TileDomain::GroupRowParallel { .. }),
                "`group` index is only valid inside `GroupRowParallel` statements"
            );
            Ok(())
        }
        IndexExpr::Elem => {
            ensure!(in_body, "`elem` index is only valid inside statements");
            Ok(())
        }
        IndexExpr::LoopVar(name) => {
            ensure!(
                loop_vars.contains(name),
                "index expression references undeclared loop or integer variable `{name}`"
            );
            Ok(())
        }
        IndexExpr::Add(a, b)
        | IndexExpr::Sub(a, b)
        | IndexExpr::Mul(a, b)
        | IndexExpr::Div(a, b)
        | IndexExpr::Mod(a, b) => {
            validate_index_expr(
                a, buffers, scalars, loop_vars, domain, in_body, false, false,
            )?;
            validate_index_expr(
                b, buffers, scalars, loop_vars, domain, in_body, false, false,
            )?;
            Ok(())
        }
        IndexExpr::LoadInt { buf, index } => {
            ensure!(
                in_body,
                "`load_idx` is only valid inside TileProgram statements"
            );
            ensure!(
                buffers.contains_key(buf.as_str()),
                "`load_idx` references unknown buffer parameter `{buf}`"
            );
            validate_index_expr(
                index, buffers, scalars, loop_vars, domain, in_body, false, false,
            )
        }
        IndexExpr::LoadPtrInt { ptr, index, .. } => {
            ensure!(
                in_body,
                "`load_ptr_idx` is only valid inside TileProgram statements"
            );
            validate_index_expr(
                ptr, buffers, scalars, loop_vars, domain, in_body, false, false,
            )?;
            validate_index_expr(
                index, buffers, scalars, loop_vars, domain, in_body, false, false,
            )
        }
        IndexExpr::Select {
            cond,
            then_val,
            else_val,
        } => {
            validate_index_cond(cond, buffers, scalars, loop_vars, domain, in_body)?;
            validate_index_expr(
                then_val, buffers, scalars, loop_vars, domain, in_body, false, false,
            )?;
            validate_index_expr(
                else_val, buffers, scalars, loop_vars, domain, in_body, false, false,
            )
        }
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "Validates all TileExpr variants including reductions and high-level macro arities."
)]
fn validate_expr(
    expr: &TileExpr,
    buffers: &BTreeMap<&str, (ArgRole, QuantEncoding, bool)>,
    scalars: &BTreeMap<&str, QuantEncoding>,
    domain: &TileDomain,
    env: &BTreeMap<String, bool>,
    loop_vars: &BTreeSet<String>,
    inside_reduction: bool,
) -> anyhow::Result<()> {
    match expr {
        TileExpr::LoadTile { buf, base } => {
            ensure!(
                buffers.contains_key(buf.as_str()),
                "`load_tile` references unknown buffer parameter `{buf}`"
            );
            validate_index_expr(
                base, buffers, scalars, loop_vars, domain, true, false, false,
            )
        }
        TileExpr::LoadPtrTile { ptr, base, .. } => {
            validate_index_expr(ptr, buffers, scalars, loop_vars, domain, true, false, false)?;
            validate_index_expr(
                base, buffers, scalars, loop_vars, domain, true, false, false,
            )
        }
        TileExpr::LoadScalar { buf, index } => {
            ensure!(
                buffers.contains_key(buf.as_str()),
                "`load_scalar` references unknown buffer parameter `{buf}`"
            );
            validate_index_expr(
                index, buffers, scalars, loop_vars, domain, true, false, false,
            )
        }
        TileExpr::LoadScalarOpt {
            buf,
            index,
            default,
        } => {
            ensure!(
                buffers.contains_key(buf.as_str()),
                "`load_scalar_or` references unknown buffer parameter `{buf}`"
            );
            validate_index_expr(
                index, buffers, scalars, loop_vars, domain, true, false, false,
            )?;
            validate_expr(
                default,
                buffers,
                scalars,
                domain,
                env,
                loop_vars,
                inside_reduction,
            )
        }
        TileExpr::Select {
            cond,
            then_val,
            else_val,
        } => {
            validate_expr(
                cond,
                buffers,
                scalars,
                domain,
                env,
                loop_vars,
                inside_reduction,
            )?;
            validate_expr(
                then_val,
                buffers,
                scalars,
                domain,
                env,
                loop_vars,
                inside_reduction,
            )?;
            validate_expr(
                else_val,
                buffers,
                scalars,
                domain,
                env,
                loop_vars,
                inside_reduction,
            )
        }
        TileExpr::Param(name) => {
            let is_domain_coord = (name == "row"
                && !matches!(domain, TileDomain::ElementParallel { .. }))
                || (name == "group" && matches!(domain, TileDomain::GroupRowParallel { .. }));
            ensure!(
                is_domain_coord || scalars.contains_key(name.as_str()),
                "expression references unknown scalar parameter `{name}`"
            );
            Ok(())
        }
        TileExpr::Var(name) => {
            ensure!(
                env.contains_key(name),
                "expression references undeclared local variable `{name}`"
            );
            Ok(())
        }
        TileExpr::ConstF32(_) | TileExpr::ConstI32(_) => Ok(()),
        TileExpr::IndexAsF32(idx) => {
            validate_index_expr(idx, buffers, scalars, loop_vars, domain, true, false, false)
        }
        TileExpr::Unary { operand, .. } => validate_expr(
            operand,
            buffers,
            scalars,
            domain,
            env,
            loop_vars,
            inside_reduction,
        ),
        TileExpr::Binary { lhs, rhs, .. } => {
            validate_expr(
                lhs,
                buffers,
                scalars,
                domain,
                env,
                loop_vars,
                inside_reduction,
            )?;
            validate_expr(
                rhs,
                buffers,
                scalars,
                domain,
                env,
                loop_vars,
                inside_reduction,
            )
        }
        TileExpr::Fma { a, b, c } => {
            validate_expr(
                a,
                buffers,
                scalars,
                domain,
                env,
                loop_vars,
                inside_reduction,
            )?;
            validate_expr(
                b,
                buffers,
                scalars,
                domain,
                env,
                loop_vars,
                inside_reduction,
            )?;
            validate_expr(
                c,
                buffers,
                scalars,
                domain,
                env,
                loop_vars,
                inside_reduction,
            )
        }
        TileExpr::Reduce { expr: inner, .. } | TileExpr::Mean(inner) => {
            ensure!(
                !inside_reduction,
                "nested `reduce_*` / `mean` collectives are not permitted"
            );
            ensure!(
                !matches!(domain, TileDomain::ElementParallel { .. }),
                "`reduce_*` / `mean` collectives require a `RowParallel` or `GroupRowParallel` domain"
            );
            validate_expr(inner, buffers, scalars, domain, env, loop_vars, true)
        }
        TileExpr::Fwht256(inner) => {
            ensure!(
                !inside_reduction,
                "`fwht256` is not permitted inside a reduction expression"
            );
            ensure!(
                !matches!(domain, TileDomain::ElementParallel { .. }),
                "`fwht256` requires a `RowParallel`, `GroupRowParallel`, or `WarpRowParallel` domain with width 256"
            );
            validate_expr(inner, buffers, scalars, domain, env, loop_vars, false)
        }
        TileExpr::Macro { op, args } => {
            ensure!(
                args.len() == op.arity(),
                "`{}` expects {} argument(s), got {}",
                op.name(),
                op.arity(),
                args.len()
            );
            if op.introduces_reduction() {
                ensure!(
                    !inside_reduction,
                    "nested `{}` inside a reduction collective is not permitted",
                    op.name()
                );
                ensure!(
                    !matches!(domain, TileDomain::ElementParallel { .. }),
                    "`{}` requires a `RowParallel` or `GroupRowParallel` domain",
                    op.name()
                );
            }
            for arg in args {
                validate_expr(
                    arg,
                    buffers,
                    scalars,
                    domain,
                    env,
                    loop_vars,
                    inside_reduction,
                )?;
            }
            Ok(())
        }
    }
}

fn is_trivial_tile_expr(expr: &TileExpr) -> bool {
    matches!(
        expr,
        TileExpr::Var(_) | TileExpr::Param(_) | TileExpr::ConstF32(_) | TileExpr::ConstI32(_)
    )
}

#[expect(
    clippy::too_many_lines,
    reason = "Desugars macros and hoists embedded reductions across all TileStmt variants."
)]
fn lower_stmts_list(stmts: &[TileStmt], out: &mut Vec<TileStmt>, next_tmp: &mut usize) {
    for stmt in stmts {
        match stmt {
            TileStmt::Let {
                name,
                mutable,
                expr,
            } => {
                let expanded = expand_macros_in_expr(expr, out, next_tmp);
                let final_expr = if expanded.contains_reduction() && expr_uses_tile_value(&expanded)
                {
                    hoist_embedded_reductions(&expanded, out, next_tmp)
                } else {
                    expanded
                };
                out.push(TileStmt::Let {
                    name: name.clone(),
                    mutable: *mutable,
                    expr: final_expr,
                });
            }
            TileStmt::Assign { name, expr, op } => {
                let expanded = expand_macros_in_expr(expr, out, next_tmp);
                let final_expr = if expanded.contains_reduction() && expr_uses_tile_value(&expanded)
                {
                    hoist_embedded_reductions(&expanded, out, next_tmp)
                } else {
                    expanded
                };
                out.push(TileStmt::Assign {
                    name: name.clone(),
                    expr: final_expr,
                    op: *op,
                });
            }
            TileStmt::Store {
                buf,
                base,
                value,
                op,
            } => {
                let expanded = expand_macros_in_expr(value, out, next_tmp);
                let final_val = if expanded.contains_reduction() {
                    hoist_embedded_reductions(&expanded, out, next_tmp)
                } else {
                    expanded
                };
                out.push(TileStmt::Store {
                    buf: buf.clone(),
                    base: base.clone(),
                    value: final_val,
                    op: *op,
                });
            }
            TileStmt::StoreScalar {
                buf,
                index,
                value,
                op,
            } => {
                let expanded = expand_macros_in_expr(value, out, next_tmp);
                let final_val = if expanded.contains_reduction() {
                    hoist_embedded_reductions(&expanded, out, next_tmp)
                } else {
                    expanded
                };
                out.push(TileStmt::StoreScalar {
                    buf: buf.clone(),
                    index: index.clone(),
                    value: final_val,
                    op: *op,
                });
            }
            TileStmt::LetInt { .. }
            | TileStmt::AssignInt { .. }
            | TileStmt::StoreInt { .. }
            | TileStmt::StorePtrInt { .. } => {
                out.push(stmt.clone());
            }
            TileStmt::StorePtrTile {
                ptr,
                encoding,
                base,
                value,
                op,
            } => {
                let expanded = expand_macros_in_expr(value, out, next_tmp);
                let final_val = if expanded.contains_reduction() {
                    hoist_embedded_reductions(&expanded, out, next_tmp)
                } else {
                    expanded
                };
                out.push(TileStmt::StorePtrTile {
                    ptr: ptr.clone(),
                    encoding: *encoding,
                    base: base.clone(),
                    value: final_val,
                    op: *op,
                });
            }
            TileStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                let mut then_out = Vec::with_capacity(then_body.len());
                lower_stmts_list(then_body, &mut then_out, next_tmp);
                let mut else_out = Vec::with_capacity(else_body.len());
                lower_stmts_list(else_body, &mut else_out, next_tmp);
                out.push(TileStmt::If {
                    cond: cond.clone(),
                    then_body: then_out,
                    else_body: else_out,
                });
            }
            TileStmt::Once { body } => {
                let mut inner_out = Vec::with_capacity(body.len());
                lower_stmts_list(body, &mut inner_out, next_tmp);
                out.push(TileStmt::Once { body: inner_out });
            }
            TileStmt::ForUnroll {
                var,
                start,
                bound,
                body,
            } => {
                let mut inner_out = Vec::with_capacity(body.len());
                lower_stmts_list(body, &mut inner_out, next_tmp);
                out.push(TileStmt::ForUnroll {
                    var: var.clone(),
                    start: start.clone(),
                    bound: bound.clone(),
                    body: inner_out,
                });
            }
        }
    }
}

fn expr_uses_tile_value(expr: &TileExpr) -> bool {
    match expr {
        TileExpr::LoadTile { .. }
        | TileExpr::LoadPtrTile { .. }
        | TileExpr::Var(_)
        | TileExpr::Fwht256(_) => true,
        TileExpr::LoadScalar { index, .. } => index.uses_elem(),
        TileExpr::LoadScalarOpt { index, default, .. } => {
            index.uses_elem() || expr_uses_tile_value(default)
        }
        TileExpr::Select {
            cond,
            then_val,
            else_val,
        } => {
            expr_uses_tile_value(cond)
                || expr_uses_tile_value(then_val)
                || expr_uses_tile_value(else_val)
        }
        TileExpr::IndexAsF32(idx) => idx.uses_elem(),
        TileExpr::Param(_)
        | TileExpr::ConstF32(_)
        | TileExpr::ConstI32(_)
        | TileExpr::Reduce { .. }
        | TileExpr::Mean(_) => false,
        TileExpr::Unary { operand, .. } => expr_uses_tile_value(operand),
        TileExpr::Binary { lhs, rhs, .. } => expr_uses_tile_value(lhs) || expr_uses_tile_value(rhs),
        TileExpr::Fma { a, b, c } => {
            expr_uses_tile_value(a) || expr_uses_tile_value(b) || expr_uses_tile_value(c)
        }
        TileExpr::Macro { args, .. } => args.iter().any(expr_uses_tile_value),
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "Expands all TileMacroOp variants into primitive SSA expressions with temp hoisting."
)]
fn expand_macros_in_expr(
    expr: &TileExpr,
    hoisted: &mut Vec<TileStmt>,
    next_tmp: &mut usize,
) -> TileExpr {
    match expr {
        TileExpr::LoadTile { .. }
        | TileExpr::LoadPtrTile { .. }
        | TileExpr::LoadScalar { .. }
        | TileExpr::Param(_)
        | TileExpr::Var(_)
        | TileExpr::ConstF32(_)
        | TileExpr::ConstI32(_)
        | TileExpr::IndexAsF32(_) => expr.clone(),
        TileExpr::Unary { op, operand } => {
            TileExpr::unary(*op, expand_macros_in_expr(operand, hoisted, next_tmp))
        }
        TileExpr::Binary { op, lhs, rhs } => TileExpr::binary(
            *op,
            expand_macros_in_expr(lhs, hoisted, next_tmp),
            expand_macros_in_expr(rhs, hoisted, next_tmp),
        ),
        TileExpr::Fma { a, b, c } => TileExpr::fma(
            expand_macros_in_expr(a, hoisted, next_tmp),
            expand_macros_in_expr(b, hoisted, next_tmp),
            expand_macros_in_expr(c, hoisted, next_tmp),
        ),
        TileExpr::LoadScalarOpt {
            buf,
            index,
            default,
        } => TileExpr::LoadScalarOpt {
            buf: buf.clone(),
            index: index.clone(),
            default: Box::new(expand_macros_in_expr(default, hoisted, next_tmp)),
        },
        TileExpr::Select {
            cond,
            then_val,
            else_val,
        } => TileExpr::Select {
            cond: Box::new(expand_macros_in_expr(cond, hoisted, next_tmp)),
            then_val: Box::new(expand_macros_in_expr(then_val, hoisted, next_tmp)),
            else_val: Box::new(expand_macros_in_expr(else_val, hoisted, next_tmp)),
        },
        TileExpr::Reduce { kind, expr: inner } => {
            TileExpr::reduce(*kind, expand_macros_in_expr(inner, hoisted, next_tmp))
        }
        TileExpr::Mean(inner) => TileExpr::mean(expand_macros_in_expr(inner, hoisted, next_tmp)),
        TileExpr::Fwht256(inner) => {
            TileExpr::fwht256(expand_macros_in_expr(inner, hoisted, next_tmp))
        }
        TileExpr::Macro { op, args } => {
            let d: Vec<TileExpr> = args
                .iter()
                .map(|a| expand_macros_in_expr(a, hoisted, next_tmp))
                .collect();
            match (*op, d.as_slice()) {
                (TileMacroOp::RmsNorm | TileMacroOp::RmsNorm1p, [x, w, eps]) => {
                    let x_ref = if is_trivial_tile_expr(x) {
                        x.clone()
                    } else {
                        let tmp = format!("__tile_arg_{}", *next_tmp);
                        *next_tmp += 1;
                        hoisted.push(TileStmt::Let {
                            name: tmp.clone(),
                            mutable: false,
                            expr: x.clone(),
                        });
                        TileExpr::Var(tmp)
                    };
                    let inv_name = format!("__tile_inv_rms_{}", *next_tmp);
                    *next_tmp += 1;
                    hoisted.push(TileStmt::Let {
                        name: inv_name.clone(),
                        mutable: false,
                        expr: TileExpr::unary(
                            TileUnaryOp::Rsqrt,
                            TileExpr::binary(
                                TileBinaryOp::Add,
                                TileExpr::mean(TileExpr::binary(
                                    TileBinaryOp::Mul,
                                    x_ref.clone(),
                                    x_ref.clone(),
                                )),
                                eps.clone(),
                            ),
                        ),
                    });
                    let scale = if *op == TileMacroOp::RmsNorm1p {
                        TileExpr::binary(TileBinaryOp::Add, TileExpr::ConstF32(1.0), w.clone())
                    } else {
                        w.clone()
                    };
                    TileExpr::binary(
                        TileBinaryOp::Mul,
                        TileExpr::binary(TileBinaryOp::Mul, x_ref, TileExpr::Var(inv_name)),
                        scale,
                    )
                }
                (TileMacroOp::RmsNormCentered, [x, w, eps]) => {
                    let x_ref = if is_trivial_tile_expr(x) {
                        x.clone()
                    } else {
                        let tmp = format!("__tile_arg_{}", *next_tmp);
                        *next_tmp += 1;
                        hoisted.push(TileStmt::Let {
                            name: tmp.clone(),
                            mutable: false,
                            expr: x.clone(),
                        });
                        TileExpr::Var(tmp)
                    };
                    let mean_name = format!("__tile_mean_{}", *next_tmp);
                    *next_tmp += 1;
                    hoisted.push(TileStmt::Let {
                        name: mean_name.clone(),
                        mutable: false,
                        expr: TileExpr::mean(x_ref.clone()),
                    });
                    let diff_name = format!("__tile_diff_{}", *next_tmp);
                    *next_tmp += 1;
                    hoisted.push(TileStmt::Let {
                        name: diff_name.clone(),
                        mutable: false,
                        expr: TileExpr::binary(TileBinaryOp::Sub, x_ref, TileExpr::Var(mean_name)),
                    });
                    let inv_name = format!("__tile_inv_std_{}", *next_tmp);
                    *next_tmp += 1;
                    hoisted.push(TileStmt::Let {
                        name: inv_name.clone(),
                        mutable: false,
                        expr: TileExpr::unary(
                            TileUnaryOp::Rsqrt,
                            TileExpr::binary(
                                TileBinaryOp::Add,
                                TileExpr::mean(TileExpr::binary(
                                    TileBinaryOp::Mul,
                                    TileExpr::Var(diff_name.clone()),
                                    TileExpr::Var(diff_name.clone()),
                                )),
                                eps.clone(),
                            ),
                        ),
                    });
                    TileExpr::binary(
                        TileBinaryOp::Mul,
                        TileExpr::binary(
                            TileBinaryOp::Mul,
                            TileExpr::Var(diff_name),
                            TileExpr::Var(inv_name),
                        ),
                        w.clone(),
                    )
                }
                (TileMacroOp::RmsNormWeightless, [x, eps]) => {
                    let x_ref = if is_trivial_tile_expr(x) {
                        x.clone()
                    } else {
                        let tmp = format!("__tile_arg_{}", *next_tmp);
                        *next_tmp += 1;
                        hoisted.push(TileStmt::Let {
                            name: tmp.clone(),
                            mutable: false,
                            expr: x.clone(),
                        });
                        TileExpr::Var(tmp)
                    };
                    let inv_name = format!("__tile_inv_rms_{}", *next_tmp);
                    *next_tmp += 1;
                    hoisted.push(TileStmt::Let {
                        name: inv_name.clone(),
                        mutable: false,
                        expr: TileExpr::unary(
                            TileUnaryOp::Rsqrt,
                            TileExpr::binary(
                                TileBinaryOp::Add,
                                TileExpr::mean(TileExpr::binary(
                                    TileBinaryOp::Mul,
                                    x_ref.clone(),
                                    x_ref.clone(),
                                )),
                                eps.clone(),
                            ),
                        ),
                    });
                    TileExpr::binary(TileBinaryOp::Mul, x_ref, TileExpr::Var(inv_name))
                }
                (TileMacroOp::RmsNormMode, [x, w, eps, plus_one]) => {
                    let x_ref = if is_trivial_tile_expr(x) {
                        x.clone()
                    } else {
                        let tmp = format!("__tile_arg_{}", *next_tmp);
                        *next_tmp += 1;
                        hoisted.push(TileStmt::Let {
                            name: tmp.clone(),
                            mutable: false,
                            expr: x.clone(),
                        });
                        TileExpr::Var(tmp)
                    };
                    let inv_name = format!("__tile_inv_rms_{}", *next_tmp);
                    *next_tmp += 1;
                    hoisted.push(TileStmt::Let {
                        name: inv_name.clone(),
                        mutable: false,
                        expr: TileExpr::unary(
                            TileUnaryOp::Rsqrt,
                            TileExpr::binary(
                                TileBinaryOp::Add,
                                TileExpr::mean(TileExpr::binary(
                                    TileBinaryOp::Mul,
                                    x_ref.clone(),
                                    x_ref.clone(),
                                )),
                                eps.clone(),
                            ),
                        ),
                    });
                    let bias_name = format!("__tile_norm_bias_{}", *next_tmp);
                    *next_tmp += 1;
                    hoisted.push(TileStmt::Let {
                        name: bias_name.clone(),
                        mutable: false,
                        expr: TileExpr::select(
                            plus_one.clone(),
                            TileExpr::ConstF32(1.0),
                            TileExpr::ConstF32(0.0),
                        ),
                    });
                    TileExpr::binary(
                        TileBinaryOp::Mul,
                        TileExpr::binary(TileBinaryOp::Mul, x_ref, TileExpr::Var(inv_name)),
                        TileExpr::binary(TileBinaryOp::Add, TileExpr::Var(bias_name), w.clone()),
                    )
                }
                (TileMacroOp::UnitNorm, [x, eps]) => {
                    let x_ref = if is_trivial_tile_expr(x) {
                        x.clone()
                    } else {
                        let tmp = format!("__tile_arg_{}", *next_tmp);
                        *next_tmp += 1;
                        hoisted.push(TileStmt::Let {
                            name: tmp.clone(),
                            mutable: false,
                            expr: x.clone(),
                        });
                        TileExpr::Var(tmp)
                    };
                    let inv_name = format!("__tile_inv_norm_{}", *next_tmp);
                    *next_tmp += 1;
                    hoisted.push(TileStmt::Let {
                        name: inv_name.clone(),
                        mutable: false,
                        expr: TileExpr::unary(
                            TileUnaryOp::Rsqrt,
                            TileExpr::binary(
                                TileBinaryOp::Add,
                                TileExpr::reduce(
                                    TileReduceKind::Sum,
                                    TileExpr::binary(
                                        TileBinaryOp::Mul,
                                        x_ref.clone(),
                                        x_ref.clone(),
                                    ),
                                ),
                                eps.clone(),
                            ),
                        ),
                    });
                    TileExpr::binary(TileBinaryOp::Mul, x_ref, TileExpr::Var(inv_name))
                }
                (TileMacroOp::SiluMul, [gate, up]) => TileExpr::binary(
                    TileBinaryOp::Mul,
                    TileExpr::unary(TileUnaryOp::Silu, gate.clone()),
                    up.clone(),
                ),
                (TileMacroOp::GatedAdd, [gate, val, acc]) => TileExpr::fma(
                    TileExpr::unary(TileUnaryOp::Sigmoid, gate.clone()),
                    val.clone(),
                    acc.clone(),
                ),
                (TileMacroOp::Softcap, [x, cap]) => {
                    let cap_ref = if is_trivial_tile_expr(cap) {
                        cap.clone()
                    } else {
                        let tmp = format!("__tile_cap_{}", *next_tmp);
                        *next_tmp += 1;
                        hoisted.push(TileStmt::Let {
                            name: tmp.clone(),
                            mutable: false,
                            expr: cap.clone(),
                        });
                        TileExpr::Var(tmp)
                    };
                    TileExpr::binary(
                        TileBinaryOp::Mul,
                        cap_ref.clone(),
                        TileExpr::unary(
                            TileUnaryOp::Tanh,
                            TileExpr::binary(TileBinaryOp::Div, x.clone(), cap_ref),
                        ),
                    )
                }
                (TileMacroOp::Relu, [x]) => {
                    TileExpr::binary(TileBinaryOp::Max, x.clone(), TileExpr::ConstF32(0.0))
                }
                (TileMacroOp::RequantU8, [x, inv_scale]) => TileExpr::binary(
                    TileBinaryOp::Min,
                    TileExpr::binary(
                        TileBinaryOp::Max,
                        TileExpr::binary(TileBinaryOp::Mul, x.clone(), inv_scale.clone()),
                        TileExpr::ConstF32(0.0),
                    ),
                    TileExpr::ConstF32(255.0),
                ),
                (TileMacroOp::UpsampleAdd, [lo, lat, s_lo, s_lat]) => TileExpr::fma(
                    lo.clone(),
                    s_lo.clone(),
                    TileExpr::binary(TileBinaryOp::Mul, lat.clone(), s_lat.clone()),
                ),
                (TileMacroOp::SoftmaxNorm, [x]) => {
                    let x_ref = if is_trivial_tile_expr(x) {
                        x.clone()
                    } else {
                        let tmp = format!("__tile_sm_x_{}", *next_tmp);
                        *next_tmp += 1;
                        hoisted.push(TileStmt::Let {
                            name: tmp.clone(),
                            mutable: false,
                            expr: x.clone(),
                        });
                        TileExpr::Var(tmp)
                    };
                    let max_name = format!("__tile_sm_max_{}", *next_tmp);
                    *next_tmp += 1;
                    hoisted.push(TileStmt::Let {
                        name: max_name.clone(),
                        mutable: false,
                        expr: TileExpr::reduce(TileReduceKind::Max, x_ref.clone()),
                    });
                    let exp_name = format!("__tile_sm_exp_{}", *next_tmp);
                    *next_tmp += 1;
                    hoisted.push(TileStmt::Let {
                        name: exp_name.clone(),
                        mutable: false,
                        expr: TileExpr::unary(
                            TileUnaryOp::Exp,
                            TileExpr::binary(TileBinaryOp::Sub, x_ref, TileExpr::Var(max_name)),
                        ),
                    });
                    let inv_sum_name = format!("__tile_sm_inv_{}", *next_tmp);
                    *next_tmp += 1;
                    hoisted.push(TileStmt::Let {
                        name: inv_sum_name.clone(),
                        mutable: false,
                        expr: TileExpr::binary(
                            TileBinaryOp::Div,
                            TileExpr::ConstF32(1.0),
                            TileExpr::reduce(TileReduceKind::Sum, TileExpr::Var(exp_name.clone())),
                        ),
                    });
                    TileExpr::binary(
                        TileBinaryOp::Mul,
                        TileExpr::Var(exp_name),
                        TileExpr::Var(inv_sum_name),
                    )
                }
                _ => TileExpr::ConstF32(0.0),
            }
        }
    }
}

fn hoist_embedded_reductions(
    expr: &TileExpr,
    hoisted: &mut Vec<TileStmt>,
    next_tmp: &mut usize,
) -> TileExpr {
    if !expr.contains_reduction() {
        return expr.clone();
    }
    if !expr_uses_tile_value(expr) {
        let tmp = format!("__tile_red_{}", *next_tmp);
        *next_tmp += 1;
        hoisted.push(TileStmt::Let {
            name: tmp.clone(),
            mutable: false,
            expr: expr.clone(),
        });
        return TileExpr::Var(tmp);
    }
    match expr {
        TileExpr::Reduce { .. } | TileExpr::Mean(_) => {
            let tmp = format!("__tile_red_{}", *next_tmp);
            *next_tmp += 1;
            hoisted.push(TileStmt::Let {
                name: tmp.clone(),
                mutable: false,
                expr: expr.clone(),
            });
            TileExpr::Var(tmp)
        }
        TileExpr::Fwht256(inner) => {
            let lowered_inner = hoist_embedded_reductions(inner, hoisted, next_tmp);
            let tmp = format!("__tile_fwht_{}", *next_tmp);
            *next_tmp += 1;
            hoisted.push(TileStmt::Let {
                name: tmp.clone(),
                mutable: false,
                expr: TileExpr::fwht256(lowered_inner),
            });
            TileExpr::Var(tmp)
        }
        TileExpr::Unary { op, operand } => {
            TileExpr::unary(*op, hoist_embedded_reductions(operand, hoisted, next_tmp))
        }
        TileExpr::Binary { op, lhs, rhs } => TileExpr::binary(
            *op,
            hoist_embedded_reductions(lhs, hoisted, next_tmp),
            hoist_embedded_reductions(rhs, hoisted, next_tmp),
        ),
        TileExpr::Fma { a, b, c } => TileExpr::fma(
            hoist_embedded_reductions(a, hoisted, next_tmp),
            hoist_embedded_reductions(b, hoisted, next_tmp),
            hoist_embedded_reductions(c, hoisted, next_tmp),
        ),
        _ => expr.clone(),
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "Validates all TileStmt variants including StoreScalar, ForUnroll, and mutable variable scoping."
)]
fn validate_stmts(
    stmts: &[TileStmt],
    buffers: &BTreeMap<&str, (ArgRole, QuantEncoding, bool)>,
    scalars: &BTreeMap<&str, QuantEncoding>,
    domain: &TileDomain,
    env: &mut BTreeMap<String, bool>,
    loop_vars: &mut BTreeSet<String>,
    has_store: &mut bool,
) -> anyhow::Result<()> {
    for stmt in stmts {
        match stmt {
            TileStmt::Let {
                name,
                mutable,
                expr,
            } => {
                ensure!(
                    !name.trim().is_empty(),
                    "`let` binding name cannot be empty"
                );
                ensure!(
                    !buffers.contains_key(name.as_str()) && !scalars.contains_key(name.as_str()),
                    "`let` binding `{name}` cannot shadow kernel parameter `{name}`"
                );
                ensure!(
                    !env.contains_key(name),
                    "duplicate `let` binding `{name}` in TileProgram scope"
                );
                validate_expr(expr, buffers, scalars, domain, env, loop_vars, false)?;
                env.insert(name.clone(), *mutable);
            }
            TileStmt::Assign { name, expr, .. } => {
                let Some(&is_mut) = env.get(name) else {
                    bail!("assignment targets undeclared local variable `{name}`");
                };
                ensure!(
                    is_mut,
                    "cannot assign to immutable local variable `{name}`; declare with `let mut {name} = ...`"
                );
                validate_expr(expr, buffers, scalars, domain, env, loop_vars, false)?;
            }
            TileStmt::Store {
                buf, base, value, ..
            } => {
                let Some(&(role, _, read_only)) = buffers.get(buf.as_str()) else {
                    bail!("`store_tile` references unknown buffer parameter `{buf}`");
                };
                ensure!(
                    role != ArgRole::ReadOnlyWeight,
                    "cannot store into read-only weight buffer `{buf}`"
                );
                ensure!(
                    !read_only,
                    "cannot store into read-only (`const`) buffer `{buf}`; declare as `out` or `state` (or `(mut)`)"
                );
                validate_index_expr(
                    base, buffers, scalars, loop_vars, domain, true, false, false,
                )?;
                validate_expr(value, buffers, scalars, domain, env, loop_vars, false)?;
                *has_store = true;
            }
            TileStmt::StoreScalar {
                buf, index, value, ..
            } => {
                let Some(&(role, _, read_only)) = buffers.get(buf.as_str()) else {
                    bail!("`store_scalar` references unknown buffer parameter `{buf}`");
                };
                ensure!(
                    role != ArgRole::ReadOnlyWeight,
                    "cannot store into read-only weight buffer `{buf}`"
                );
                ensure!(
                    !read_only,
                    "cannot store into read-only (`const`) buffer `{buf}`; declare as `out` or `state` (or `(mut)`)"
                );
                validate_index_expr(
                    index, buffers, scalars, loop_vars, domain, true, false, false,
                )?;
                validate_expr(value, buffers, scalars, domain, env, loop_vars, false)?;
                *has_store = true;
            }
            TileStmt::LetInt { name, expr, .. } => {
                ensure!(
                    !name.trim().is_empty(),
                    "`let_int` binding name cannot be empty"
                );
                ensure!(
                    !buffers.contains_key(name.as_str()) && !scalars.contains_key(name.as_str()),
                    "`let_int` binding `{name}` cannot shadow kernel parameter `{name}`"
                );
                validate_index_expr(
                    expr, buffers, scalars, loop_vars, domain, true, false, false,
                )?;
                loop_vars.insert(name.clone());
            }
            TileStmt::AssignInt { name, expr } => {
                ensure!(
                    loop_vars.contains(name),
                    "`set_int` targets undeclared integer variable `{name}`"
                );
                validate_index_expr(
                    expr, buffers, scalars, loop_vars, domain, true, false, false,
                )?;
            }
            TileStmt::StoreInt { buf, index, value } => {
                let Some(&(role, _, read_only)) = buffers.get(buf.as_str()) else {
                    bail!("`store_int` references unknown buffer parameter `{buf}`");
                };
                ensure!(
                    role != ArgRole::ReadOnlyWeight,
                    "cannot store into read-only weight buffer `{buf}`"
                );
                ensure!(
                    !read_only,
                    "cannot store into read-only (`const`) buffer `{buf}`; declare as `out` or `state` (or `(mut)`)"
                );
                validate_index_expr(
                    index, buffers, scalars, loop_vars, domain, true, false, false,
                )?;
                validate_index_expr(
                    value, buffers, scalars, loop_vars, domain, true, false, false,
                )?;
                *has_store = true;
            }
            TileStmt::StorePtrInt {
                ptr, index, value, ..
            } => {
                validate_index_expr(ptr, buffers, scalars, loop_vars, domain, true, false, false)?;
                validate_index_expr(
                    index, buffers, scalars, loop_vars, domain, true, false, false,
                )?;
                validate_index_expr(
                    value, buffers, scalars, loop_vars, domain, true, false, false,
                )?;
                *has_store = true;
            }
            TileStmt::StorePtrTile {
                ptr, base, value, ..
            } => {
                validate_index_expr(ptr, buffers, scalars, loop_vars, domain, true, false, false)?;
                validate_index_expr(
                    base, buffers, scalars, loop_vars, domain, true, false, false,
                )?;
                validate_expr(value, buffers, scalars, domain, env, loop_vars, false)?;
                *has_store = true;
            }
            TileStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                validate_index_cond(cond, buffers, scalars, loop_vars, domain, true)?;
                let mut then_env = env.clone();
                let mut then_loops = loop_vars.clone();
                validate_stmts(
                    then_body,
                    buffers,
                    scalars,
                    domain,
                    &mut then_env,
                    &mut then_loops,
                    has_store,
                )?;
                if !else_body.is_empty() {
                    let mut else_env = env.clone();
                    let mut else_loops = loop_vars.clone();
                    validate_stmts(
                        else_body,
                        buffers,
                        scalars,
                        domain,
                        &mut else_env,
                        &mut else_loops,
                        has_store,
                    )?;
                }
            }
            TileStmt::Once { body } => {
                let mut once_env = env.clone();
                let mut once_loops = loop_vars.clone();
                validate_stmts(
                    body,
                    buffers,
                    scalars,
                    domain,
                    &mut once_env,
                    &mut once_loops,
                    has_store,
                )?;
            }
            TileStmt::ForUnroll {
                var,
                start,
                bound,
                body,
            } => {
                ensure!(
                    !var.trim().is_empty(),
                    "`for` loop variable cannot be empty"
                );
                ensure!(
                    !loop_vars.contains(var)
                        && !buffers.contains_key(var.as_str())
                        && !scalars.contains_key(var.as_str()),
                    "`for` loop variable `{var}` shadows an existing binding or parameter"
                );
                if let Some(s) = start {
                    validate_index_expr(
                        s, buffers, scalars, loop_vars, domain, true, false, false,
                    )?;
                }
                validate_index_expr(
                    bound, buffers, scalars, loop_vars, domain, true, false, false,
                )?;
                if start.is_none()
                    && let Some(n) = bound.eval_const()
                {
                    ensure!(n > 0, "`for {var} in 0..{n}` bound must be > 0");
                }
                ensure!(
                    !body.is_empty(),
                    "`for {var}` loop body must contain at least one statement"
                );
                let mut inner_loops = loop_vars.clone();
                inner_loops.insert(var.clone());
                let mut inner_env = env.clone();
                validate_stmts(
                    body,
                    buffers,
                    scalars,
                    domain,
                    &mut inner_env,
                    &mut inner_loops,
                    has_store,
                )?;
            }
        }
    }
    Ok(())
}

fn infer_stmts_kinds(
    stmts: &[TileStmt],
    kinds: &mut BTreeMap<String, ValueKind>,
    changed: &mut bool,
) {
    for stmt in stmts {
        match stmt {
            TileStmt::Let { name, expr, .. } => {
                let k = TileProgramSpec::expr_value_kind(expr, kinds);
                let prev = kinds.get(name).copied();
                let next = match (prev, k) {
                    (Some(ValueKind::Tile), _) | (_, ValueKind::Tile) => ValueKind::Tile,
                    _ => ValueKind::Scalar,
                };
                if prev != Some(next) {
                    kinds.insert(name.clone(), next);
                    *changed = true;
                }
            }
            TileStmt::Assign { name, expr, .. } => {
                let k = TileProgramSpec::expr_value_kind(expr, kinds);
                if k == ValueKind::Tile && kinds.get(name).copied() != Some(ValueKind::Tile) {
                    kinds.insert(name.clone(), ValueKind::Tile);
                    *changed = true;
                }
            }
            TileStmt::Store { .. }
            | TileStmt::StoreScalar { .. }
            | TileStmt::LetInt { .. }
            | TileStmt::AssignInt { .. }
            | TileStmt::StoreInt { .. }
            | TileStmt::StorePtrInt { .. }
            | TileStmt::StorePtrTile { .. } => {}
            TileStmt::If {
                then_body,
                else_body,
                ..
            } => {
                infer_stmts_kinds(then_body, kinds, changed);
                infer_stmts_kinds(else_body, kinds, changed);
            }
            TileStmt::Once { body } | TileStmt::ForUnroll { body, .. } => {
                infer_stmts_kinds(body, kinds, changed);
            }
        }
    }
}

fn count_expr_reductions(expr: &TileExpr) -> usize {
    match expr {
        TileExpr::Reduce { expr: inner, .. } | TileExpr::Mean(inner) => {
            1 + count_expr_reductions(inner)
        }
        TileExpr::Unary { operand, .. } | TileExpr::Fwht256(operand) => {
            count_expr_reductions(operand)
        }
        TileExpr::Binary { lhs, rhs, .. } => {
            count_expr_reductions(lhs) + count_expr_reductions(rhs)
        }
        TileExpr::Fma { a, b, c } => {
            count_expr_reductions(a) + count_expr_reductions(b) + count_expr_reductions(c)
        }
        TileExpr::LoadScalarOpt { default, .. } => count_expr_reductions(default),
        TileExpr::Select {
            cond,
            then_val,
            else_val,
        } => {
            count_expr_reductions(cond)
                + count_expr_reductions(then_val)
                + count_expr_reductions(else_val)
        }
        TileExpr::Macro { op, args } => {
            usize::from(op.introduces_reduction())
                + args.iter().map(count_expr_reductions).sum::<usize>()
        }
        TileExpr::LoadTile { .. }
        | TileExpr::LoadPtrTile { .. }
        | TileExpr::LoadScalar { .. }
        | TileExpr::Param(_)
        | TileExpr::Var(_)
        | TileExpr::ConstF32(_)
        | TileExpr::ConstI32(_)
        | TileExpr::IndexAsF32(_) => 0,
    }
}

fn count_stmt_reductions(stmts: &[TileStmt]) -> usize {
    stmts
        .iter()
        .map(|s| match s {
            TileStmt::Let { expr, .. } | TileStmt::Assign { expr, .. } => {
                count_expr_reductions(expr)
            }
            TileStmt::Store { value, .. }
            | TileStmt::StoreScalar { value, .. }
            | TileStmt::StorePtrTile { value, .. } => count_expr_reductions(value),
            TileStmt::LetInt { .. }
            | TileStmt::AssignInt { .. }
            | TileStmt::StoreInt { .. }
            | TileStmt::StorePtrInt { .. } => 0,
            TileStmt::If {
                then_body,
                else_body,
                ..
            } => count_stmt_reductions(then_body) + count_stmt_reductions(else_body),
            TileStmt::Once { body } | TileStmt::ForUnroll { body, .. } => {
                count_stmt_reductions(body)
            }
        })
        .sum()
}

fn stmts_have_reduction_in_loop(stmts: &[TileStmt], in_loop: bool) -> bool {
    for stmt in stmts {
        match stmt {
            TileStmt::Let { expr, .. } | TileStmt::Assign { expr, .. } => {
                if in_loop && expr.contains_reduction() {
                    return true;
                }
            }
            TileStmt::Store { value, .. }
            | TileStmt::StoreScalar { value, .. }
            | TileStmt::StorePtrTile { value, .. } => {
                if in_loop && value.contains_reduction() {
                    return true;
                }
            }
            TileStmt::LetInt { .. }
            | TileStmt::AssignInt { .. }
            | TileStmt::StoreInt { .. }
            | TileStmt::StorePtrInt { .. } => {}
            TileStmt::If {
                then_body,
                else_body,
                ..
            } => {
                if stmts_have_reduction_in_loop(then_body, in_loop)
                    || stmts_have_reduction_in_loop(else_body, in_loop)
                {
                    return true;
                }
            }
            TileStmt::Once { body } => {
                if stmts_have_reduction_in_loop(body, in_loop) {
                    return true;
                }
            }
            TileStmt::ForUnroll { body, .. } => {
                if stmts_have_reduction_in_loop(body, true) {
                    return true;
                }
            }
        }
    }
    false
}

fn collect_stmt_tile_bases<'a>(stmts: &'a [TileStmt], out: &mut Vec<(&'a str, &'a IndexExpr)>) {
    for stmt in stmts {
        match stmt {
            TileStmt::Let { expr, .. } | TileStmt::Assign { expr, .. } => {
                expr.collect_tile_bases(out);
            }
            TileStmt::Store {
                buf, base, value, ..
            } => {
                out.push((buf.as_str(), base));
                value.collect_tile_bases(out);
            }
            TileStmt::StorePtrTile { base, value, .. } => {
                out.push(("", base));
                value.collect_tile_bases(out);
            }
            TileStmt::StoreScalar { value, .. } => {
                value.collect_tile_bases(out);
            }
            TileStmt::LetInt { .. }
            | TileStmt::AssignInt { .. }
            | TileStmt::StoreInt { .. }
            | TileStmt::StorePtrInt { .. } => {}
            TileStmt::If {
                then_body,
                else_body,
                ..
            } => {
                collect_stmt_tile_bases(then_body, out);
                collect_stmt_tile_bases(else_body, out);
            }
            TileStmt::Once { body } | TileStmt::ForUnroll { body, .. } => {
                collect_stmt_tile_bases(body, out);
            }
        }
    }
}

fn collect_expr_ptr_tile_encodings(expr: &TileExpr, out: &mut Vec<QuantEncoding>) {
    match expr {
        TileExpr::LoadPtrTile { encoding, .. } => {
            if !out.contains(encoding) {
                out.push(*encoding);
            }
        }
        TileExpr::Unary { operand, .. }
        | TileExpr::Mean(operand)
        | TileExpr::Fwht256(operand)
        | TileExpr::Reduce { expr: operand, .. } => collect_expr_ptr_tile_encodings(operand, out),
        TileExpr::Binary { lhs, rhs, .. } => {
            collect_expr_ptr_tile_encodings(lhs, out);
            collect_expr_ptr_tile_encodings(rhs, out);
        }
        TileExpr::Fma { a, b, c } => {
            collect_expr_ptr_tile_encodings(a, out);
            collect_expr_ptr_tile_encodings(b, out);
            collect_expr_ptr_tile_encodings(c, out);
        }
        TileExpr::LoadScalarOpt { default, .. } => collect_expr_ptr_tile_encodings(default, out),
        TileExpr::Select {
            cond,
            then_val,
            else_val,
        } => {
            collect_expr_ptr_tile_encodings(cond, out);
            collect_expr_ptr_tile_encodings(then_val, out);
            collect_expr_ptr_tile_encodings(else_val, out);
        }
        TileExpr::Macro { args, .. } => {
            for a in args {
                collect_expr_ptr_tile_encodings(a, out);
            }
        }
        _ => {}
    }
}

fn collect_stmt_ptr_tile_encodings(stmts: &[TileStmt], out: &mut Vec<QuantEncoding>) {
    for stmt in stmts {
        match stmt {
            TileStmt::Let { expr, .. } | TileStmt::Assign { expr, .. } => {
                collect_expr_ptr_tile_encodings(expr, out);
            }
            TileStmt::Store { value, .. } | TileStmt::StoreScalar { value, .. } => {
                collect_expr_ptr_tile_encodings(value, out);
            }
            TileStmt::StorePtrTile {
                encoding, value, ..
            } => {
                if !out.contains(encoding) {
                    out.push(*encoding);
                }
                collect_expr_ptr_tile_encodings(value, out);
            }
            TileStmt::If {
                then_body,
                else_body,
                ..
            } => {
                collect_stmt_ptr_tile_encodings(then_body, out);
                collect_stmt_ptr_tile_encodings(else_body, out);
            }
            TileStmt::Once { body } | TileStmt::ForUnroll { body, .. } => {
                collect_stmt_ptr_tile_encodings(body, out);
            }
            TileStmt::LetInt { .. }
            | TileStmt::AssignInt { .. }
            | TileStmt::StoreInt { .. }
            | TileStmt::StorePtrInt { .. } => {}
        }
    }
}

fn stmts_have_elem_scalar_ops(stmts: &[TileStmt]) -> bool {
    stmts.iter().any(|s| match s {
        TileStmt::LetInt { expr, .. } | TileStmt::AssignInt { expr, .. } => expr.uses_elem(),
        TileStmt::StoreInt { .. } | TileStmt::StorePtrInt { .. } | TileStmt::StoreScalar { .. } => {
            true
        }
        TileStmt::If {
            cond,
            then_body,
            else_body,
        } => {
            cond.uses_elem()
                || stmts_have_elem_scalar_ops(then_body)
                || stmts_have_elem_scalar_ops(else_body)
        }
        TileStmt::ForUnroll {
            start, bound, body, ..
        } => {
            start.as_ref().is_some_and(IndexExpr::uses_elem)
                || bound.uses_elem()
                || stmts_have_elem_scalar_ops(body)
        }
        TileStmt::Once { .. }
        | TileStmt::Let { .. }
        | TileStmt::Assign { .. }
        | TileStmt::Store { .. }
        | TileStmt::StorePtrTile { .. } => false,
    })
}

/// An extracted `Reduce` or `Mean` subexpression hoisted out of a `TileExpr`.
#[cfg(any(feature = "backend-cuda", feature = "backend-metal"))]
pub(crate) struct ExtractedReduce {
    pub(crate) id: usize,
    pub(crate) kind: TileReduceKind,
    pub(crate) is_mean: bool,
    pub(crate) inner: TileExpr,
}

/// Hoists `Reduce`/`Mean` nodes out of `expr` into `out`, substituting `_red_<id>` vars.
#[cfg(any(feature = "backend-cuda", feature = "backend-metal"))]
pub(crate) fn extract_reductions(
    expr: &TileExpr,
    out: &mut Vec<ExtractedReduce>,
    next_id: &mut usize,
) -> TileExpr {
    match expr {
        TileExpr::Reduce { kind, expr: inner } => {
            let id = *next_id;
            *next_id += 1;
            out.push(ExtractedReduce {
                id,
                kind: *kind,
                is_mean: false,
                inner: (**inner).clone(),
            });
            TileExpr::Var(format!("_red_{id}"))
        }
        TileExpr::Mean(inner) => {
            let id = *next_id;
            *next_id += 1;
            out.push(ExtractedReduce {
                id,
                kind: TileReduceKind::Sum,
                is_mean: true,
                inner: (**inner).clone(),
            });
            TileExpr::Var(format!("_red_{id}"))
        }
        TileExpr::Fwht256(inner) => TileExpr::fwht256(extract_reductions(inner, out, next_id)),
        TileExpr::Unary { op, operand } => TileExpr::Unary {
            op: *op,
            operand: Box::new(extract_reductions(operand, out, next_id)),
        },
        TileExpr::Binary { op, lhs, rhs } => TileExpr::Binary {
            op: *op,
            lhs: Box::new(extract_reductions(lhs, out, next_id)),
            rhs: Box::new(extract_reductions(rhs, out, next_id)),
        },
        TileExpr::Fma { a, b, c } => TileExpr::Fma {
            a: Box::new(extract_reductions(a, out, next_id)),
            b: Box::new(extract_reductions(b, out, next_id)),
            c: Box::new(extract_reductions(c, out, next_id)),
        },
        TileExpr::LoadScalarOpt {
            buf,
            index,
            default,
        } => TileExpr::LoadScalarOpt {
            buf: buf.clone(),
            index: index.clone(),
            default: Box::new(extract_reductions(default, out, next_id)),
        },
        TileExpr::Select {
            cond,
            then_val,
            else_val,
        } => TileExpr::Select {
            cond: Box::new(extract_reductions(cond, out, next_id)),
            then_val: Box::new(extract_reductions(then_val, out, next_id)),
            else_val: Box::new(extract_reductions(else_val, out, next_id)),
        },
        other => other.clone(),
    }
}

/// C/MSL identity literal for a [`TileReduceKind`].
#[cfg(any(feature = "backend-cuda", feature = "backend-metal"))]
pub(crate) const fn reduce_identity(kind: TileReduceKind) -> &'static str {
    match kind {
        TileReduceKind::Sum => "0.0f",
        TileReduceKind::Max => "-3.402823466e+38f",
        TileReduceKind::Min => "3.402823466e+38f",
    }
}

/// Returns true if `stmt` contains any nested `Reduce` or `Mean` expression.
#[cfg(any(feature = "backend-cuda", feature = "backend-metal"))]
pub(crate) fn stmt_contains_reduction(stmt: &TileStmt) -> bool {
    match stmt {
        TileStmt::Let { expr, .. } | TileStmt::Assign { expr, .. } => expr.contains_reduction(),
        TileStmt::Store { value, .. }
        | TileStmt::StoreScalar { value, .. }
        | TileStmt::StorePtrTile { value, .. } => value.contains_reduction(),
        TileStmt::LetInt { .. }
        | TileStmt::AssignInt { .. }
        | TileStmt::StoreInt { .. }
        | TileStmt::StorePtrInt { .. } => false,
        TileStmt::If {
            then_body,
            else_body,
            ..
        } => {
            then_body.iter().any(stmt_contains_reduction)
                || else_body.iter().any(stmt_contains_reduction)
        }
        TileStmt::Once { body } | TileStmt::ForUnroll { body, .. } => {
            body.iter().any(stmt_contains_reduction)
        }
    }
}

/// Collects all variable names referenced by `stmt` into `out`.
#[cfg(any(feature = "backend-cuda", feature = "backend-metal"))]
pub(crate) fn collect_stmt_vars(stmt: &TileStmt, out: &mut BTreeSet<String>) {
    match stmt {
        TileStmt::Let { expr, .. } => expr.collect_vars(out),
        TileStmt::Assign { name, expr, .. } => {
            out.insert(name.clone());
            expr.collect_vars(out);
        }
        TileStmt::Store { value, .. }
        | TileStmt::StoreScalar { value, .. }
        | TileStmt::StorePtrTile { value, .. } => {
            value.collect_vars(out);
        }
        TileStmt::LetInt { .. }
        | TileStmt::AssignInt { .. }
        | TileStmt::StoreInt { .. }
        | TileStmt::StorePtrInt { .. } => {}
        TileStmt::If {
            then_body,
            else_body,
            ..
        } => {
            for s in then_body {
                collect_stmt_vars(s, out);
            }
            for s in else_body {
                collect_stmt_vars(s, out);
            }
        }
        TileStmt::Once { body } | TileStmt::ForUnroll { body, .. } => {
            for s in body {
                collect_stmt_vars(s, out);
            }
        }
    }
}

/// Returns the variable name defined or assigned by a top-level `Let`/`Assign` statement.
#[cfg(any(feature = "backend-cuda", feature = "backend-metal"))]
pub(crate) fn stmt_defined_or_mutated_var(stmt: &TileStmt) -> Option<&str> {
    match stmt {
        TileStmt::Let { name, .. } | TileStmt::Assign { name, .. } => Some(name.as_str()),
        TileStmt::Store { .. }
        | TileStmt::StoreScalar { .. }
        | TileStmt::LetInt { .. }
        | TileStmt::AssignInt { .. }
        | TileStmt::StoreInt { .. }
        | TileStmt::StorePtrInt { .. }
        | TileStmt::StorePtrTile { .. }
        | TileStmt::If { .. }
        | TileStmt::Once { .. }
        | TileStmt::ForUnroll { .. } => None,
    }
}

/// Returns true if any statement in `body` performs a buffer store.
#[cfg(any(feature = "backend-cuda", feature = "backend-metal"))]
pub(crate) fn body_has_store(body: &[TileStmt]) -> bool {
    body.iter().any(|s| match s {
        TileStmt::Store { .. }
        | TileStmt::StoreScalar { .. }
        | TileStmt::StoreInt { .. }
        | TileStmt::StorePtrInt { .. }
        | TileStmt::StorePtrTile { .. } => true,
        TileStmt::If {
            then_body,
            else_body,
            ..
        } => body_has_store(then_body) || body_has_store(else_body),
        TileStmt::Once { body: inner } | TileStmt::ForUnroll { body: inner, .. } => {
            body_has_store(inner)
        }
        _ => false,
    })
}

/// Returns true if any statement in `body` defines or mutates a variable in `vars`.
#[cfg(any(feature = "backend-cuda", feature = "backend-metal"))]
pub(crate) fn body_mutates_any(body: &[TileStmt], vars: &BTreeSet<String>) -> bool {
    body.iter().any(|s| match s {
        TileStmt::Assign { name, .. } | TileStmt::Let { name, .. } => vars.contains(name),
        TileStmt::If {
            then_body,
            else_body,
            ..
        } => body_mutates_any(then_body, vars) || body_mutates_any(else_body, vars),
        TileStmt::Once { body: inner } | TileStmt::ForUnroll { body: inner, .. } => {
            body_mutates_any(inner, vars)
        }
        TileStmt::Store { .. }
        | TileStmt::StoreScalar { .. }
        | TileStmt::LetInt { .. }
        | TileStmt::AssignInt { .. }
        | TileStmt::StoreInt { .. }
        | TileStmt::StorePtrInt { .. }
        | TileStmt::StorePtrTile { .. } => false,
    })
}

#[cfg(test)]
mod tests {
    use crate::{
        codegen_rust::{HostCodegenTarget, emit_rust_bindings},
        dsl::{
            KernelBody, TargetArch,
            memory_model::{synthesize_tile_program_memory_model, verify_program_memory_model},
        },
        lang::{format_lam, parse_lam, parse_lam_module, parse_lam_single},
    };

    #[test]
    fn tile_descriptors_stdlib_parse_roundtrip_and_emit_all_backends() {
        let src = include_str!("../../../../stdlib/tile_descriptors.lam");
        let programs = parse_lam(src).expect("parse stdlib/tile_descriptors.lam");
        assert_eq!(programs.len(), 5);

        for prog in &programs {
            assert_eq!(prog.body.kind_name(), "tile_program");
            let formatted = format_lam(prog);
            let reparsed = parse_lam_single(&formatted).unwrap_or_else(|e| {
                panic!(
                    "round-trip parse failed for {}: {e}\n{formatted}",
                    prog.name
                )
            });
            assert_eq!(
                prog, &reparsed,
                "round-trip mismatch for {}:\n{formatted}",
                prog.name
            );

            // Static CTA shared-memory race verification must pass with 0 races.
            verify_program_memory_model(prog)
                .unwrap_or_else(|r| panic!("memory model race in {}: {r:?}", prog.name));

            for arch in [
                TargetArch::CudaSm120a,
                TargetArch::CudaSm89,
                TargetArch::Metal,
                TargetArch::VulkanCoopMat,
                TargetArch::CpuNeon,
            ] {
                let adapted = prog.adapted_for(arch);
                let emitted = adapted
                    .emit(arch)
                    .unwrap_or_else(|e| panic!("emit {} for {arch} failed: {e}", prog.name));
                assert!(emitted.pdl_safe);
                assert_ne!(emitted.source, "");
            }
        }

        // Verify Rust CUDA & Metal typed bindings generate cleanly for all 5 kernels.
        let module = parse_lam_module(src).expect("parse module");
        let rust_cuda = emit_rust_bindings(
            &module,
            HostCodegenTarget::CudaRust,
            TargetArch::CudaSm120a,
            "TileCuda",
        )
        .expect("rust cuda");
        assert!(rust_cuda.contains("pub fn launch_tile_qwen4_hc_inject_rms_norm_1p"));
        assert!(rust_cuda.contains("pub fn launch_tile_qwen4_rms_norm_1p"));
        assert!(rust_cuda.contains("pub fn launch_tile_qwen4_hc_inject"));
        assert!(rust_cuda.contains("pub fn launch_tile_inkling2_rms_norm_bf16_2304"));
        assert!(rust_cuda.contains("pub fn launch_tile_qwen4_hc_up_mix_bf16"));

        let rust_metal = emit_rust_bindings(
            &module,
            HostCodegenTarget::MetalRust,
            TargetArch::Metal,
            "TileMetal",
        )
        .expect("rust metal");
        assert!(rust_metal.contains("pub fn tile_qwen4_hc_up_mix_bf16_buffers"));
    }

    #[test]
    fn tile_program_pdl_hygiene_and_preload_hoisting() {
        let src = include_str!("../../../../stdlib/tile_descriptors.lam");
        let programs = parse_lam(src).expect("parse");
        let hc_norm = programs
            .iter()
            .find(|p| p.name == "tile_qwen4_hc_inject_rms_norm_1p")
            .expect("find hc_inject_rms_norm_1p");

        // Only `norm_w` (`weight`) is read-only safe before pdl_wait().
        let ro = hc_norm.read_only_param_names();
        assert_eq!(ro.len(), 1);
        assert!(ro.contains("norm_w"));

        let emitted = hc_norm.emit(TargetArch::CudaSm120a).expect("emit sm_120a");
        // Strictly only `norm_w` gets `__restrict__` when PDL is enabled.
        assert!(
            emitted
                .source
                .contains("const __nv_bfloat16* __restrict__ norm_w")
        );
        assert!(emitted.source.contains("__nv_bfloat16* hyper,"));
        assert!(emitted.source.contains("const __nv_bfloat16* block_out,"));
        assert!(emitted.source.contains("const float* inj_w,"));
        assert!(emitted.source.contains("__nv_bfloat16* hyper_normed,"));
        // Verify norm_w preload is hoisted ahead of pdl_wait() and anchored with read-write "+r".
        let preload_pos = emitted
            .source
            .find("uint4 w_raw = siphon_dsl::load_weight_ca(reinterpret_cast<const uint4*>(norm_w")
            .expect("hoisted norm_w preload");
        let anchor_pos = emitted
            .source
            .find("\"+r\"(w_raw.x)")
            .expect("read-write +r register-tie anchor");
        let wait_pos = emitted
            .source
            .find("siphon_dsl::pdl_wait();")
            .expect("pdl_wait");
        assert!(
            preload_pos < anchor_pos && anchor_pos < wait_pos,
            "norm_w preload and +r anchor must be hoisted before pdl_wait()"
        );
    }

    #[test]
    fn tile_program_validation_catches_errors() {
        // 1. Storing into read-only weight buffer must fail.
        let bad_weight_store = r"
kernel bad_store(weight w: bf16, param n: i32) {
    tile_program elements(count = n) {
        let x = load_tile(w, 0);
        store_tile(w, 0, x);
    }
}
";
        let p = parse_lam_single(bad_weight_store).expect("parse");
        let err = p.validate_structural().unwrap_err().to_string();
        assert!(err.contains("read-only weight"), "unexpected error: {err}");

        // 2. Reduction inside ElementParallel must fail.
        let bad_elem_reduce = r"
kernel bad_red(act x: bf16, out y: bf16, param n: i32) {
    tile_program elements(count = n) {
        let xv = load_tile(x, 0);
        let m = mean(xv);
        store_tile(y, 0, xv - m);
    }
}
";
        let p2 = parse_lam_single(bad_elem_reduce).expect("parse");
        let err2 = p2.validate_structural().unwrap_err().to_string();
        assert!(
            err2.contains("RowParallel") || err2.contains("GroupRowParallel"),
            "unexpected error: {err2}"
        );

        // 3. Mutating immutable let binding must fail.
        let bad_mut = r"
kernel bad_mut(act x: bf16, out y: bf16, param n: i32) {
    tile_program elements(count = n) {
        let v = load_tile(x, 0);
        v += 1.0;
        store_tile(y, 0, v);
    }
}
";
        let p3 = parse_lam_single(bad_mut).expect("parse");
        let err3 = p3.validate_structural().unwrap_err().to_string();
        assert!(err3.contains("immutable"), "unexpected error: {err3}");
    }

    #[test]
    fn tile_program_element_parallel_and_loop_reduction_memory_model() {
        let elem_src = r"
#[occupancy(min_blocks = 4, max_spills = 0)]
kernel vec_silu_scale(
    act x: bf16,
    out y: bf16,
    param count: i32,
    param alpha: f32,
) {
    tile_program elements(count = count) {
        let xv = load_tile(x, 0);
        store_tile(y, 0, silu(xv) * alpha);
    }
}
";
        let p = parse_lam_single(elem_src).expect("parse elem");
        assert_eq!(p, parse_lam_single(&format_lam(&p)).expect("reparse"));
        let cu = p.emit(TargetArch::CudaSm120a).expect("cuda");
        assert!(cu.source.contains("siphon_dsl::siluf"));
        let msl = p.emit(TargetArch::Metal).expect("metal");
        assert!(msl.source.contains("kernel void vec_silu_scale"));

        // Verify loop-carried reduction emits trailing barrier and passes CtaMemoryModel with 0 races.
        let loop_red_src = r"
kernel loop_red(act x: f32, out y: f32, param rows: i32, param width: i32) {
    tile_program rows(rows = rows, width = width) {
        let mut acc = load_tile(x, row * width);
        for k in 0..2 {
            let m = mean(acc);
            acc = acc - m;
        }
        store_tile(y, row * width, acc);
    }
}
";
        let p_lr = parse_lam_single(loop_red_src).expect("parse loop_red");
        let KernelBody::TileProgram(tp) = &p_lr.body else {
            panic!("expected TileProgram");
        };
        let (model, ops) = synthesize_tile_program_memory_model(tp, p_lr.schedule.block_threads);
        assert_eq!(model.regions.len(), 1);
        model
            .verify(&ops)
            .expect("loop-carried reduction must have 0 SMEM races");
    }

    #[test]
    fn tile_program_high_level_aliases_roundtrip_desugar_and_emit() {
        let src = r"
kernel alias_showcase(
    act x: bf16,
    act gate: bf16,
    weight w: bf16,
    out out: bf16,
    param rows: i32,
    param width: i32,
    param eps: f32,
    param cap: f32,
) {
    tile_program rows(rows = rows, width = width) {
        let xv = load_tile(x, row * width);
        let gv = load_tile(gate, row * width);
        let wt = load_tile(w, 0);
        let a = rms_norm(xv, wt, eps);
        let b = rms_norm_1p(a, wt, eps);
        let c = unit_norm(b, eps);
        let d = silu_mul(gv, c);
        let e = gated_add(gv, gelu_tanh(d) + relu2(d), softcap(xv, cap));
        store_tile(out, row * width, sign(e) * abs(e));
    }
}
";
        let p = parse_lam_single(src).expect("parse alias_showcase");
        let printed = format_lam(&p);
        for alias in [
            "rms_norm(",
            "rms_norm_1p(",
            "unit_norm(",
            "silu_mul(",
            "gated_add(",
            "gelu_tanh(",
            "relu2(",
            "softcap(",
            "sign(",
        ] {
            assert!(
                printed.contains(alias),
                "formatted .lam must preserve alias `{alias}`:\n{printed}"
            );
        }
        assert_eq!(
            p,
            parse_lam_single(&printed).expect("reparse printed"),
            "alias roundtrip must be lossless"
        );
        for arch in [
            TargetArch::CudaSm120a,
            TargetArch::CudaSm89,
            TargetArch::Metal,
            TargetArch::VulkanCoopMat,
            TargetArch::CpuNeon,
        ] {
            let emitted = p.emit(arch).expect("emit alias_showcase");
            assert_ne!(emitted.source, "");
        }
    }

    #[test]
    fn norm_weight_mode_macros_roundtrip_and_emit() {
        use super::{NormWeightMode, TileExpr};

        let x = TileExpr::Var("x".to_owned());
        let w = TileExpr::Var("w".to_owned());
        let eps = TileExpr::Param("eps".to_owned());
        assert_eq!(NormWeightMode::Standard.keyword(), "standard");
        assert_eq!(NormWeightMode::OnePlusW.keyword(), "one_plus_w");
        assert_eq!(NormWeightMode::Centered.keyword(), "centered");
        assert_eq!(NormWeightMode::Weightless.keyword(), "weightless");
        for mode in [
            NormWeightMode::Standard,
            NormWeightMode::OnePlusW,
            NormWeightMode::Centered,
            NormWeightMode::Weightless,
        ] {
            let expr = mode.build_expr(x.clone(), Some(w.clone()), eps.clone());
            assert!(expr.contains_reduction());
        }

        let src = r"
kernel norm_modes_test(
    act x: bf16,
    weight w: bf16,
    out out: bf16,
    param rows: u32,
    param width: u32,
    param eps: f32,
    param plus_one: u32,
) {
    tile_program rows(rows = rows, width = width) {
        let xv = load_tile(x, row * width);
        let wt = load_tile(w, 0);
        let a = rms_norm_centered(xv, wt, eps);
        let b = rms_norm_weightless(a, eps);
        let c = rms_norm_mode(b, wt, eps, plus_one);
        store_tile(out, row * width, c);
    }
}
";
        let p = parse_lam_single(src).expect("parse norm_modes_test");
        let printed = format_lam(&p);
        for macro_name in [
            "rms_norm_centered(",
            "rms_norm_weightless(",
            "rms_norm_mode(",
        ] {
            assert!(
                printed.contains(macro_name),
                "formatted .lam must preserve `{macro_name}`:\n{printed}"
            );
        }
        assert_eq!(
            p,
            parse_lam_single(&printed).expect("reparse norm_modes_test"),
            "norm_modes_test roundtrip must be lossless"
        );
        for arch in [
            TargetArch::CudaSm120a,
            TargetArch::CudaSm89,
            TargetArch::Metal,
        ] {
            let emitted = p
                .adapted_for(arch)
                .emit(arch)
                .expect("emit norm_modes_test");
            assert_ne!(emitted.source, "");
        }
    }
}
