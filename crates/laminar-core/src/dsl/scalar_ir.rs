//! First-Class Inline Scalar Kernel IR (`KernelBody::ScalarKernel`) & `BlockIr` Lowering.
//!
//! Allows `.lam` kernels to express pure 1D elementwise (`map`) and 2D row-reduction
//! (`reduce_rows`) scalar math directly in `.lam` files and compile automatically via Laminar's
//! 4-pass-verified [`BlockIr`](super::block_ir) to:
//! - NVIDIA CUDA (`emit_block_cuda`)
//! - Apple Metal (`emit_block_metal`)
//! - Vulkan GLSL 4.60 / SPIR-V (`emit_block_vulkan`)
//! - Keel SSA JIT (`emit_block_keel`)
//! - Unified pure-Rust CPU (`f32`) & automatic `FP64` reference oracle (`eval_block_ir`)
//!
//! Zero Rust builder functions required for new elementwise or row-reduction kernels.

use std::collections::{BTreeSet, HashMap, HashSet};

use anyhow::{Context as _, bail, ensure};
use serde::{Deserialize, Serialize};

use crate::dsl::{
    abi::KernelAbi,
    block_dsl::{
        bdim_x, bid_x, bid_y, block_reduce, bool_lit, early_return_if, f32_lit, fma, gdim_x,
        gdim_y, grid_stride_for, i32_lit, l_add_assign, l_assign, l_fma_assign, l_for_u32, l_if,
        l_let, l_store_bf16, l_store_f16, l_store_global, lane_id, lane_pred, let_bool, let_u32,
        let_u64, load_bf16, load_e4m3, load_f16, load_global, mk_kernel, row_reduce_1d, select,
        tid_x, u32_lit, u64_lit, uniform_if, var, warp_id, warp_reduce,
    },
    block_ir::{
        AtomicOp, BlockBinaryOp, BlockExpr, BlockKernel, BlockReduceOp, BlockStmt, BlockType,
        LaneStmt, LaunchGeometry, MemSpace, PdlOp, ScalarType, SharedAlloc,
    },
    epilogue_expr::TileParam,
    eval_block_ir::EvalScalar,
    schedule::{
        KReductionOrder, L2Swizzle, LoadPolicy, MmaInst, OccupancyContract, PdlPolicy, PdlTrigger,
        ReduceScope, StagingMode, TileSchedule, WarpSpecialize,
    },
    spec::QuantEncoding,
};

/// Upper bound of a `0..bound` range in a [`ScalarDomain`] or `for` loop.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScalarBound {
    /// Named scalar kernel parameter (e.g., `n_elems`, `rows`, `dim`).
    Param(String),
    /// Static unsigned 32-bit integer literal bound (e.g., `1024`).
    Lit(u32),
    /// Arbitrary integer expression bound (e.g., `m * n`, `k + 2`, `batch * (k_draft + 1)`).
    Expr(Box<ScalarExpr>),
    /// Launch grid X dimension (`grid_rows` -> `gridDim.x` / `grid_size.x` / `gl_NumWorkGroups.x`).
    GridX,
    /// Launch grid Y dimension (`grid_groups` -> `gridDim.y` / `grid_size.y` / `gl_NumWorkGroups.y`).
    GridY,
}

impl ScalarBound {
    /// Returns the static constant value if this bound is a literal.
    #[must_use]
    pub const fn as_const(&self) -> Option<u32> {
        match self {
            Self::Lit(n) => Some(*n),
            Self::Param(_) | Self::Expr(_) | Self::GridX | Self::GridY => None,
        }
    }

    fn to_scalar_expr(&self) -> ScalarExpr {
        match self {
            Self::Param(name) => ScalarExpr::Var(name.clone()),
            Self::Lit(n) => ScalarExpr::Int(u64::from(*n)),
            Self::Expr(e) => (**e).clone(),
            Self::GridX => ScalarExpr::Var("grid_rows".to_owned()),
            Self::GridY => ScalarExpr::Var("grid_groups".to_owned()),
        }
    }

    fn eval_u32(&self, scalar_map: &HashMap<&str, u32>) -> anyhow::Result<u32> {
        match self {
            Self::Lit(n) => Ok(*n),
            Self::Param(p) => scalar_map.get(p.as_str()).copied().with_context(|| {
                format!("missing runtime scalar argument `{p}` for ScalarKernel bound")
            }),
            Self::GridX | Self::GridY => Ok(1),
            Self::Expr(expr) => eval_bound_expr_i64(expr, scalar_map)
                .map(|v| u32::try_from(v.max(0)).unwrap_or(u32::MAX)),
        }
    }
}

fn eval_bound_expr_i64(expr: &ScalarExpr, scalar_map: &HashMap<&str, u32>) -> anyhow::Result<i64> {
    match expr {
        ScalarExpr::Int(n) => Ok((*n).cast_signed()),
        ScalarExpr::Bool(b) => Ok(i64::from(*b)),
        ScalarExpr::Var(name) => {
            if name == "grid_rows" || name == "grid_groups" {
                return Ok(1);
            }
            scalar_map
                .get(name.as_str())
                .map(|&v| i64::from(v))
                .with_context(|| {
                    format!("missing runtime scalar argument `{name}` for ScalarKernel bound")
                })
        }
        ScalarExpr::Unary { op, expr: inner } => {
            let v = eval_bound_expr_i64(inner, scalar_map)?;
            match op {
                ScalarUnaryOp::Neg => Ok(-v),
                ScalarUnaryOp::Not => Ok(i64::from(v == 0)),
                ScalarUnaryOp::CastU32
                | ScalarUnaryOp::CastI32
                | ScalarUnaryOp::CastU64
                | ScalarUnaryOp::CastI64 => Ok(v),
                _ => bail!("unsupported unary op `{op:?}` in launch bound expression"),
            }
        }
        ScalarExpr::Binary { op, lhs, rhs } => {
            let l = eval_bound_expr_i64(lhs, scalar_map)?;
            let r = eval_bound_expr_i64(rhs, scalar_map)?;
            Ok(match op {
                ScalarBinaryOp::Add => l.wrapping_add(r),
                ScalarBinaryOp::Sub => l.wrapping_sub(r),
                ScalarBinaryOp::Mul => l.wrapping_mul(r),
                ScalarBinaryOp::Div => {
                    ensure!(r != 0, "division by zero in launch bound expression");
                    l / r
                }
                ScalarBinaryOp::Rem => {
                    ensure!(r != 0, "remainder by zero in launch bound expression");
                    l % r
                }
                ScalarBinaryOp::Max => l.max(r),
                ScalarBinaryOp::Min => l.min(r),
                ScalarBinaryOp::BitAnd => l & r,
                ScalarBinaryOp::BitOr => l | r,
                ScalarBinaryOp::BitXor => l ^ r,
                ScalarBinaryOp::Shl => l.wrapping_shl(u32::try_from(r.max(0)).unwrap_or(0)),
                ScalarBinaryOp::Shr => l.wrapping_shr(u32::try_from(r.max(0)).unwrap_or(0)),
                ScalarBinaryOp::Eq => i64::from(l == r),
                ScalarBinaryOp::Ne => i64::from(l != r),
                ScalarBinaryOp::Lt => i64::from(l < r),
                ScalarBinaryOp::Le => i64::from(l <= r),
                ScalarBinaryOp::Gt => i64::from(l > r),
                ScalarBinaryOp::Ge => i64::from(l >= r),
                ScalarBinaryOp::And => i64::from(l != 0 && r != 0),
                ScalarBinaryOp::Or => i64::from(l != 0 || r != 0),
                ScalarBinaryOp::Pow => bail!("unsupported `pow` in launch bound expression"),
            })
        }
        ScalarExpr::Clamp { x, lo, hi } => {
            let xv = eval_bound_expr_i64(x, scalar_map)?;
            let lov = eval_bound_expr_i64(lo, scalar_map)?;
            let hiv = eval_bound_expr_i64(hi, scalar_map)?;
            Ok(xv.clamp(lov, hiv))
        }
        ScalarExpr::Select {
            cond,
            then_val,
            else_val,
        } => {
            if eval_bound_expr_i64(cond, scalar_map)? != 0 {
                eval_bound_expr_i64(then_val, scalar_map)
            } else {
                eval_bound_expr_i64(else_val, scalar_map)
            }
        }
        _ => bail!("non-integer expression `{expr:?}` in ScalarKernel launch bound"),
    }
}

/// Execution domain of an inline `.lam` scalar kernel.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScalarDomain {
    /// 1D elementwise parallel map: `map idx in 0..n_elems { ... }`.
    Map {
        /// Loop index variable name (e.g. `idx`).
        var: String,
        /// Exclusive upper bound (`0..bound`).
        bound: ScalarBound,
    },
    /// 2D/3D row-parallel CTA or warp map / reduction:
    /// `reduce_rows [g in 0..groups,] r in 0..rows, c in 0..cols { ... }`.
    ReduceRows {
        /// Optional 2D group axis variable name (`bid_y()`).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        group_var: Option<String>,
        /// Optional exclusive group upper bound (`0..groups`).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        groups_bound: Option<ScalarBound>,
        /// Row index variable name (e.g. `r`).
        row_var: String,
        /// Exclusive row upper bound (`0..rows`).
        rows_bound: ScalarBound,
        /// Column index variable name (e.g. `c`).
        col_var: String,
        /// Exclusive column upper bound (`0..cols`).
        cols_bound: ScalarBound,
    },
}

/// Buffer indexing expression (`buf[i]` or `buf[r, c]`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScalarIndex {
    /// Flat 1D element index: `buf[idx]` or `bias[idx % d]`.
    Idx1(Box<ScalarExpr>),
    /// 2D row-major index `(row, col)` using the `reduce_rows` column stride: `x[r, c]`.
    Idx2(Box<ScalarExpr>, Box<ScalarExpr>),
}

/// Unary scalar math, logical, and cast operators.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScalarUnaryOp {
    /// Arithmetic negation (`-x`).
    Neg,
    /// Logical negation (`!x`).
    Not,
    /// SiLU / Swish activation (`x * sigmoid(x)`).
    Silu,
    /// Logistic sigmoid (`1 / (1 + exp(-x))`).
    Sigmoid,
    /// Tanh-approximated GELU (`0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))`).
    Gelu,
    /// Gauss error function (`erf(x)` via Abramowitz-Stegun 7.1.26, `|err| < 1.5e-7`).
    Erf,
    /// ReLU (`max(0.0, x)`).
    Relu,
    /// Squared ReLU (`max(0.0, x)^2`).
    Relu2,
    /// Signum (`+1.0` if `x > 0`, `-1.0` if `x < 0`, `0.0` otherwise).
    Sign,
    /// Natural exponential (`exp(x)`).
    Exp,
    /// Natural logarithm (`log(x)`).
    Log,
    /// Square root (`sqrt(x)`).
    Sqrt,
    /// Reciprocal square root (`rsqrt(x)`).
    Rsqrt,
    /// Absolute value (`abs(x)`).
    Abs,
    /// Hyperbolic tangent (`tanh(x)`).
    Tanh,
    /// Floor (`floor(x)`).
    Floor,
    /// Ceiling (`ceil(x)`).
    Ceil,
    /// Sine (`sin(x)`).
    Sin,
    /// Cosine (`cos(x)`).
    Cos,
    /// Explicit cast to `f32`.
    CastF32,
    /// Explicit cast to `u32`.
    CastU32,
    /// Explicit cast to `i32`.
    CastI32,
    /// Explicit cast to `u64`.
    CastU64,
    /// Explicit cast to `i64`.
    CastI64,
    /// Explicit round-trip quantization `f32 -> bf16 -> f32` (`round_to(bf16, x)`).
    RoundToBf16,
    /// Explicit round-trip quantization `f32 -> f16 -> f32` (`round_to(f16, x)`).
    RoundToF16,
}

impl ScalarUnaryOp {
    /// Canonical `.lam` function name for function-style unary ops (`None` for prefix `-`/`!` and `round_to`).
    #[must_use]
    pub const fn fn_name(self) -> Option<&'static str> {
        match self {
            Self::Neg | Self::Not | Self::RoundToBf16 | Self::RoundToF16 => None,
            Self::Silu => Some("silu"),
            Self::Sigmoid => Some("sigmoid"),
            Self::Gelu => Some("gelu"),
            Self::Erf => Some("erf"),
            Self::Relu => Some("relu"),
            Self::Relu2 => Some("relu2"),
            Self::Sign => Some("sign"),
            Self::Exp => Some("exp"),
            Self::Log => Some("log"),
            Self::Sqrt => Some("sqrt"),
            Self::Rsqrt => Some("rsqrt"),
            Self::Abs => Some("abs"),
            Self::Tanh => Some("tanh"),
            Self::Floor => Some("floor"),
            Self::Ceil => Some("ceil"),
            Self::Sin => Some("sin"),
            Self::Cos => Some("cos"),
            Self::CastF32 => Some("f32"),
            Self::CastU32 => Some("u32"),
            Self::CastI32 => Some("i32"),
            Self::CastU64 => Some("u64"),
            Self::CastI64 => Some("i64"),
        }
    }
}

/// Binary scalar arithmetic, comparison, logical, and math operators.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScalarBinaryOp {
    /// Addition (`+`).
    Add,
    /// Subtraction (`-`).
    Sub,
    /// Multiplication (`*`).
    Mul,
    /// Division (`/`).
    Div,
    /// Remainder (`%`).
    Rem,
    /// Elementwise maximum (`max(a, b)`).
    Max,
    /// Elementwise minimum (`min(a, b)`).
    Min,
    /// Power (`pow(a, b)`).
    Pow,
    /// Equality (`==`).
    Eq,
    /// Inequality (`!=`).
    Ne,
    /// Less-than (`<`).
    Lt,
    /// Less-than-or-equal (`<=`).
    Le,
    /// Greater-than (`>`).
    Gt,
    /// Greater-than-or-equal (`>=`).
    Ge,
    /// Logical AND (`&&`).
    And,
    /// Logical OR (`||`).
    Or,
    /// Bitwise AND (`&`).
    BitAnd,
    /// Bitwise OR (`|`).
    BitOr,
    /// Bitwise XOR (`^`).
    BitXor,
    /// Bitwise left shift (`<<`).
    Shl,
    /// Bitwise right shift (`>>`, logical on unsigned, arithmetic on signed).
    Shr,
}

impl ScalarBinaryOp {
    /// Infix operator token (`None` for function-call binary ops `max`/`min`/`pow`).
    #[must_use]
    pub const fn infix_token(self) -> Option<&'static str> {
        match self {
            Self::Add => Some("+"),
            Self::Sub => Some("-"),
            Self::Mul => Some("*"),
            Self::Div => Some("/"),
            Self::Rem => Some("%"),
            Self::Eq => Some("=="),
            Self::Ne => Some("!="),
            Self::Lt => Some("<"),
            Self::Le => Some("<="),
            Self::Gt => Some(">"),
            Self::Ge => Some(">="),
            Self::And => Some("&&"),
            Self::Or => Some("||"),
            Self::BitAnd => Some("&"),
            Self::BitOr => Some("|"),
            Self::BitXor => Some("^"),
            Self::Shl => Some("<<"),
            Self::Shr => Some(">>"),
            Self::Max | Self::Min | Self::Pow => None,
        }
    }

    /// Operator precedence level for canonical formatting (higher binds tighter).
    #[must_use]
    pub const fn precedence(self) -> u8 {
        match self {
            Self::Or => 1,
            Self::And => 2,
            Self::Eq | Self::Ne | Self::Lt | Self::Le | Self::Gt | Self::Ge => 3,
            Self::BitOr => 4,
            Self::BitXor => 5,
            Self::BitAnd => 6,
            Self::Shl | Self::Shr => 7,
            Self::Add | Self::Sub => 8,
            Self::Mul | Self::Div | Self::Rem => 9,
            Self::Max | Self::Min | Self::Pow => 12,
        }
    }
}

/// CTA-wide row reduction operators available inside `reduce_rows`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScalarReduceOp {
    /// Sum across columns `0..cols`: `sum(expr)`.
    Sum,
    /// Maximum across columns `0..cols`: `max(expr)`.
    Max,
    /// Minimum across columns `0..cols`: `min(expr)`.
    Min,
    /// Arithmetic mean across columns `0..cols`: `mean(expr)` (`sum(expr) / cols`).
    Mean,
}

impl ScalarReduceOp {
    /// Canonical `.lam` keyword for this reduction.
    #[must_use]
    pub const fn fn_name(self) -> &'static str {
        match self {
            Self::Sum => "sum",
            Self::Max => "max",
            Self::Min => "min",
            Self::Mean => "mean",
        }
    }
}

/// Pure scalar expression tree inside a [`ScalarKernelSpec`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScalarExpr {
    /// Floating-point literal.
    Float(f64),
    /// Unsigned integer literal.
    Int(u64),
    /// Boolean literal.
    Bool(bool),
    /// Scalar parameter, loop index, or `let`-bound local variable.
    Var(String),
    /// Buffer element load with automatic `bf16`/`f16` -> `f32` promotion.
    Load {
        /// Declared buffer parameter name.
        buf: String,
        /// 1D or 2D element index.
        index: ScalarIndex,
    },
    /// Unary math/logical/cast operation.
    Unary {
        /// Operator kind.
        op: ScalarUnaryOp,
        /// Operand expression.
        expr: Box<Self>,
    },
    /// Binary arithmetic/comparison/logical/math operation.
    Binary {
        /// Operator kind.
        op: ScalarBinaryOp,
        /// Left operand.
        lhs: Box<Self>,
        /// Right operand.
        rhs: Box<Self>,
    },
    /// Clamps `x` to `[lo, hi]`: `clamp(x, lo, hi)`.
    Clamp {
        /// Value to clamp.
        x: Box<Self>,
        /// Lower bound.
        lo: Box<Self>,
        /// Upper bound.
        hi: Box<Self>,
    },
    /// Fused multiply-add: `fma(a, b, c)` = `a * b + c`.
    Fma {
        /// First multiplicand.
        a: Box<Self>,
        /// Second multiplicand.
        b: Box<Self>,
        /// Addend.
        c: Box<Self>,
    },
    /// Branchless conditional selection: `select(cond, then_val, else_val)`.
    Select {
        /// Boolean condition.
        cond: Box<Self>,
        /// Value chosen when `cond` is true.
        then_val: Box<Self>,
        /// Value chosen when `cond` is false.
        else_val: Box<Self>,
    },
    /// CTA-wide row reduction across columns (valid only inside `reduce_rows`).
    Reduce {
        /// Reduction operator (`sum`, `max`, `min`, `mean`).
        op: ScalarReduceOp,
        /// Per-column expression being reduced.
        expr: Box<Self>,
    },
}

/// Statement inside a [`ScalarKernelSpec`] body.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScalarStmt {
    /// Immutable local binding: `let name = expr;`.
    Let {
        /// Local variable name.
        name: String,
        /// Right-hand side expression.
        expr: ScalarExpr,
    },
    /// Mutable local accumulator binding: `let mut name = expr;`.
    LetMut {
        /// Mutable local variable name.
        name: String,
        /// Initial value expression.
        expr: ScalarExpr,
    },
    /// Reassignment to a `let mut` local variable: `name = expr;`.
    Assign {
        /// Target mutable local variable name.
        name: String,
        /// New value expression.
        expr: ScalarExpr,
    },
    /// Buffer element store with automatic `f32` -> `bf16`/`f16` encoding: `buf[idx] = val;`.
    Store {
        /// Target writable buffer parameter name.
        buf: String,
        /// 1D or 2D element index.
        index: ScalarIndex,
        /// Value expression to store.
        value: ScalarExpr,
    },
    /// Global atomic fetch-add on an `f32`/`u32`/`i32` buffer: `atomic_add(buf[idx], val);`.
    AtomicAdd {
        /// Target writable buffer parameter name.
        buf: String,
        /// 1D or 2D element index.
        index: ScalarIndex,
        /// Value expression to add atomically.
        value: ScalarExpr,
    },
    /// Conditional block: `if cond { ... } [else { ... }]`.
    If {
        /// Boolean condition.
        cond: ScalarExpr,
        /// Statements executed when `cond` is true.
        then_stmts: Vec<Self>,
        /// Optional `else` statements.
        else_stmts: Vec<Self>,
    },
    /// Single-leader block inside `reduce_rows` (`tid_x() == 0` in block mode, `lane == 0` in warp mode).
    Once {
        /// Statements executed once per row.
        body: Vec<Self>,
    },
    /// Bounded inner loop: `for var in 0..bound { ... }`.
    For {
        /// Loop induction variable name (`u32`).
        var: String,
        /// Exclusive upper bound (`0..bound`).
        bound: ScalarBound,
        /// Loop body statements.
        body: Vec<Self>,
    },
}

/// Complete specification of a first-class inline `.lam` scalar kernel (`map` or `reduce_rows`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ScalarKernelSpec {
    /// Ordered buffer and scalar parameters declared in the `.lam` kernel header.
    pub params: Vec<TileParam>,
    /// Parallel execution domain (`map` or `reduce_rows`).
    pub domain: ScalarDomain,
    /// Ordered body statements.
    pub stmts: Vec<ScalarStmt>,
}

impl ScalarKernelSpec {
    /// Returns all buffer parameter names marked read-only (`ArgRole::ReadOnlyWeight` / safe before PDL wait).
    #[must_use]
    pub fn read_only_param_names(&self) -> BTreeSet<String> {
        let mut out = BTreeSet::new();
        for p in &self.params {
            if let TileParam::Buffer { name, role, .. } = p
                && role.safe_before_pdl_wait()
            {
                out.insert(name.clone());
            }
        }
        out
    }

    /// Returns `true` if the body contains at least one CTA-wide reduction (`sum`/`max`/`min`/`mean`).
    #[must_use]
    pub fn has_reduction(&self) -> bool {
        count_reductions_stmts(&self.stmts) > 0
    }

    /// Returns a static column/element width hint if the domain uses a literal bound.
    #[must_use]
    pub const fn static_width(&self) -> Option<usize> {
        match &self.domain {
            ScalarDomain::Map { bound, .. } => match bound.as_const() {
                Some(n) => Some(n as usize),
                None => None,
            },
            ScalarDomain::ReduceRows { cols_bound, .. } => match cols_bound.as_const() {
                Some(n) => Some(n as usize),
                None => None,
            },
        }
    }

    /// Returns a conservative default launch grid `[gx, gy, gz]` for cost estimation.
    #[must_use]
    pub fn default_grid(&self, block_threads: u32) -> [u32; 3] {
        self.default_grid_with_reduce(block_threads, ReduceScope::Block)
    }

    /// Returns a conservative default launch grid `[gx, gy, gz]` honoring `reduce_scope`.
    #[must_use]
    pub fn default_grid_with_reduce(
        &self,
        block_threads: u32,
        reduce_scope: ReduceScope,
    ) -> [u32; 3] {
        match &self.domain {
            ScalarDomain::Map { bound, .. } => {
                let n = bound.as_const().unwrap_or(4096);
                [n.div_ceil(block_threads.max(1)).max(1), 1, 1]
            }
            ScalarDomain::ReduceRows {
                groups_bound,
                rows_bound,
                ..
            } => {
                let rows = rows_bound.as_const().unwrap_or(16).max(1);
                let groups = groups_bound
                    .as_ref()
                    .map_or(1, |b| b.as_const().unwrap_or(1).max(1));
                let gx = if reduce_scope == ReduceScope::Warp {
                    let warps = (block_threads / 32).max(1);
                    rows.div_ceil(warps).max(1)
                } else {
                    rows
                };
                [gx, groups, 1]
            }
        }
    }

    /// Resolves the exact `(grid, block)` launch geometry from runtime scalar arguments.
    ///
    /// Allows any user-written `.lam` `ScalarKernel` to execute immediately on CPU (`f32`),
    /// automatic `FP64` oracle, Metal, CUDA, or Vulkan without manually computing grid dimensions.
    ///
    /// # Errors
    /// Returns an error if a bound parameter name is missing from `scalars`.
    pub fn resolve_launch(
        &self,
        scalars: &[EvalScalar],
        block_threads: u32,
    ) -> anyhow::Result<([u32; 3], [u32; 3])> {
        self.resolve_launch_with_reduce(scalars, block_threads, ReduceScope::Block)
    }

    /// Resolves the exact `(grid, block)` launch geometry from runtime scalar arguments and
    /// [`ReduceScope`] (1 CTA per row for `Block`, 1 warp per row for `Warp`).
    ///
    /// # Errors
    /// Returns an error if a bound parameter name is missing from `scalars`.
    pub fn resolve_launch_with_reduce(
        &self,
        scalars: &[EvalScalar],
        block_threads: u32,
        reduce_scope: ReduceScope,
    ) -> anyhow::Result<([u32; 3], [u32; 3])> {
        let min_threads = if reduce_scope == ReduceScope::Warp {
            32
        } else {
            16
        };
        let threads = block_threads.max(min_threads);
        let scalar_map: HashMap<&str, u32> = self
            .params
            .iter()
            .filter_map(|p| match p {
                TileParam::Scalar { name, .. } => Some(name.as_str()),
                TileParam::Buffer { .. } => None,
            })
            .zip(scalars.iter())
            .map(|(name, val)| (name, val.as_u32()))
            .collect();

        match &self.domain {
            ScalarDomain::Map { bound, .. } => {
                let n = bound.eval_u32(&scalar_map)?;
                Ok(([n.div_ceil(threads).max(1), 1, 1], [threads, 1, 1]))
            }
            ScalarDomain::ReduceRows {
                groups_bound,
                rows_bound,
                ..
            } => {
                let rows = rows_bound.eval_u32(&scalar_map)?;
                let groups = match groups_bound {
                    Some(gb) => gb.eval_u32(&scalar_map)?.max(1),
                    None => 1,
                };
                let gx = if reduce_scope == ReduceScope::Warp {
                    let warps = (threads / 32).max(1);
                    rows.div_ceil(warps).max(1)
                } else {
                    rows.max(1)
                };
                Ok(([gx, groups, 1], [threads, 1, 1]))
            }
        }
    }

    /// Primary buffer encoding for summary tables and cost modeling.
    #[must_use]
    pub fn primary_encoding(&self) -> QuantEncoding {
        self.params
            .iter()
            .find_map(|p| match p {
                TileParam::Buffer { encoding, .. } => Some(*encoding),
                TileParam::Scalar { .. } => None,
            })
            .unwrap_or(QuantEncoding::Bf16)
    }

    /// Default [`TileSchedule`] when a `.lam` `ScalarKernel` omits an explicit `schedule { ... }`.
    #[must_use]
    pub fn default_schedule(&self, pdl: PdlPolicy, occupancy: OccupancyContract) -> TileSchedule {
        let is_rows = matches!(self.domain, ScalarDomain::ReduceRows { .. });
        TileSchedule {
            block_threads: 256,
            rows_per_warp: 1,
            tile_m: 1,
            tile_n: 1,
            tile_k: 256,
            split_k: 1,
            vec_bytes: 16,
            unroll: if is_rows { 4 } else { 1 },
            load_policy: LoadPolicy::CachedCa,
            stages: 1,
            preload_stages: u32::from(pdl.enabled && pdl.wait_after_preload),
            pdl,
            reduce_scope: if is_rows {
                ReduceScope::Block
            } else {
                ReduceScope::Warp
            },
            mma: MmaInst::None,
            staging: StagingMode::Smem,
            k_reduce: KReductionOrder::Default,
            l2_swizzle: L2Swizzle::None,
            warp_spec: WarpSpecialize::None,
            occupancy,
            transforms: Vec::new(),
        }
    }

    /// Validates parameter bindings, buffer writability, index dimensionality, and reduction legality.
    ///
    /// # Errors
    /// Returns an error if the scalar kernel references an undeclared buffer/variable, writes to a
    /// read-only buffer, uses 2D indexing or reductions inside `map`, or nests reductions inside `if`.
    pub fn validate(&self) -> anyhow::Result<()> {
        let mut buffers: HashMap<&str, (QuantEncoding, bool)> = HashMap::new();
        let mut scalars: HashSet<&str> = HashSet::new();
        let mut seen_names: HashSet<&str> = HashSet::new();

        for p in &self.params {
            match p {
                TileParam::Buffer {
                    name,
                    encoding,
                    read_only,
                    ..
                } => {
                    ensure!(
                        seen_names.insert(name.as_str()),
                        "duplicate parameter `{name}` in scalar kernel"
                    );
                    buffers.insert(name.as_str(), (*encoding, *read_only));
                }
                TileParam::Scalar { name, .. } => {
                    ensure!(
                        seen_names.insert(name.as_str()),
                        "duplicate parameter `{name}` in scalar kernel"
                    );
                    scalars.insert(name.as_str());
                }
            }
        }

        let mut env: HashSet<String> = scalars.iter().map(|&s| s.to_owned()).collect();
        let is_reduce_rows = match &self.domain {
            ScalarDomain::Map { var, bound } => {
                validate_bound(bound, "map upper bound", &buffers, &env)?;
                env.insert(var.clone());
                false
            }
            ScalarDomain::ReduceRows {
                group_var,
                groups_bound,
                row_var,
                rows_bound,
                col_var,
                cols_bound,
            } => {
                ensure!(
                    row_var != col_var,
                    "reduce_rows row variable `{row_var}` and column variable `{col_var}` must be distinct"
                );
                if let Some(gv) = group_var {
                    ensure!(
                        gv != row_var && gv != col_var,
                        "reduce_rows group variable `{gv}` must be distinct from `{row_var}` and `{col_var}`"
                    );
                }
                if let Some(gb) = groups_bound {
                    validate_bound(gb, "reduce_rows groups bound", &buffers, &env)?;
                }
                validate_bound(rows_bound, "reduce_rows rows bound", &buffers, &env)?;
                validate_bound(cols_bound, "reduce_rows cols bound", &buffers, &env)?;
                if let Some(gv) = group_var {
                    env.insert(gv.clone());
                }
                env.insert(row_var.clone());
                env.insert(col_var.clone());
                true
            }
        };

        let mut mut_vars: HashSet<String> = HashSet::new();
        validate_stmts(
            &self.stmts,
            &buffers,
            &mut env,
            &mut mut_vars,
            is_reduce_rows,
            false,
        )?;
        Ok(())
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "Validates all ScalarStmt variants including Store, AtomicAdd, If, Once, and For."
)]
fn validate_stmts(
    stmts: &[ScalarStmt],
    buffers: &HashMap<&str, (QuantEncoding, bool)>,
    env: &mut HashSet<String>,
    mut_vars: &mut HashSet<String>,
    is_reduce_rows: bool,
    inside_control: bool,
) -> anyhow::Result<()> {
    for stmt in stmts {
        match stmt {
            ScalarStmt::Let { name, expr } => {
                validate_expr(expr, buffers, env, is_reduce_rows, inside_control)?;
                env.insert(name.clone());
                mut_vars.remove(name);
            }
            ScalarStmt::LetMut { name, expr } => {
                validate_expr(expr, buffers, env, is_reduce_rows, inside_control)?;
                env.insert(name.clone());
                mut_vars.insert(name.clone());
            }
            ScalarStmt::Assign { name, expr } => {
                ensure!(
                    mut_vars.contains(name),
                    "cannot assign to immutable or undeclared variable `{name}` (declare with `let mut {name} = ...;`)"
                );
                validate_expr(expr, buffers, env, is_reduce_rows, inside_control)?;
            }
            ScalarStmt::Store { buf, index, value } => {
                let Some(&(_, read_only)) = buffers.get(buf.as_str()) else {
                    bail!("store target `{buf}` is not a declared buffer parameter");
                };
                ensure!(
                    !read_only,
                    "cannot store into read-only buffer parameter `{buf}` (declare as `out` or `state`)"
                );
                validate_index(index, buffers, env, is_reduce_rows, inside_control)?;
                validate_expr(value, buffers, env, is_reduce_rows, inside_control)?;
            }
            ScalarStmt::AtomicAdd { buf, index, value } => {
                let Some(&(enc, read_only)) = buffers.get(buf.as_str()) else {
                    bail!("atomic_add target `{buf}` is not a declared buffer parameter");
                };
                ensure!(
                    !read_only,
                    "cannot atomic_add into read-only buffer parameter `{buf}` (declare as `out` or `state`)"
                );
                ensure!(
                    matches!(
                        enc,
                        QuantEncoding::F32 | QuantEncoding::U32 | QuantEncoding::I32
                    ),
                    "atomic_add buffer `{buf}` must have f32/u32/i32 encoding, got {enc:?}"
                );
                validate_index(index, buffers, env, is_reduce_rows, inside_control)?;
                validate_expr(value, buffers, env, is_reduce_rows, inside_control)?;
            }
            ScalarStmt::If {
                cond,
                then_stmts,
                else_stmts,
            } => {
                validate_expr(cond, buffers, env, is_reduce_rows, inside_control)?;
                let mut then_env = env.clone();
                let mut then_mut = mut_vars.clone();
                validate_stmts(
                    then_stmts,
                    buffers,
                    &mut then_env,
                    &mut then_mut,
                    is_reduce_rows,
                    true,
                )?;
                let mut else_env = env.clone();
                let mut else_mut = mut_vars.clone();
                validate_stmts(
                    else_stmts,
                    buffers,
                    &mut else_env,
                    &mut else_mut,
                    is_reduce_rows,
                    true,
                )?;
            }
            ScalarStmt::Once { body } => {
                ensure!(
                    is_reduce_rows,
                    "`once {{ ... }}` is only valid inside `reduce_rows` kernels"
                );
                ensure!(
                    !inside_control,
                    "`once {{ ... }}` cannot appear nested inside `if`, `for`, or another `once`"
                );
                let mut body_env = env.clone();
                let mut body_mut = mut_vars.clone();
                validate_stmts(
                    body,
                    buffers,
                    &mut body_env,
                    &mut body_mut,
                    is_reduce_rows,
                    true,
                )?;
            }
            ScalarStmt::For { var, bound, body } => {
                validate_bound(bound, "for loop upper bound", buffers, env)?;
                let mut body_env = env.clone();
                let mut body_mut = mut_vars.clone();
                body_env.insert(var.clone());
                body_mut.remove(var);
                validate_stmts(
                    body,
                    buffers,
                    &mut body_env,
                    &mut body_mut,
                    is_reduce_rows,
                    true,
                )?;
            }
        }
    }
    Ok(())
}

fn validate_bound(
    bound: &ScalarBound,
    label: &str,
    buffers: &HashMap<&str, (QuantEncoding, bool)>,
    env: &HashSet<String>,
) -> anyhow::Result<()> {
    match bound {
        ScalarBound::Lit(_) | ScalarBound::GridX | ScalarBound::GridY => Ok(()),
        ScalarBound::Param(p) => {
            ensure!(
                env.contains(p),
                "{label} `{p}` is not a declared scalar parameter or local variable"
            );
            Ok(())
        }
        ScalarBound::Expr(expr) => {
            let mut bound_env = env.clone();
            bound_env.insert("grid_rows".to_owned());
            bound_env.insert("grid_groups".to_owned());
            validate_expr(expr, buffers, &bound_env, false, true)
        }
    }
}

fn validate_index(
    index: &ScalarIndex,
    buffers: &HashMap<&str, (QuantEncoding, bool)>,
    env: &HashSet<String>,
    is_reduce_rows: bool,
    inside_if: bool,
) -> anyhow::Result<()> {
    match index {
        ScalarIndex::Idx1(i) => validate_expr(i, buffers, env, is_reduce_rows, inside_if),
        ScalarIndex::Idx2(r, c) => {
            ensure!(
                is_reduce_rows,
                "2D indexing `buf[r, c]` is only valid inside `reduce_rows` kernels"
            );
            validate_expr(r, buffers, env, is_reduce_rows, inside_if)?;
            validate_expr(c, buffers, env, is_reduce_rows, inside_if)
        }
    }
}

fn validate_expr(
    expr: &ScalarExpr,
    buffers: &HashMap<&str, (QuantEncoding, bool)>,
    env: &HashSet<String>,
    is_reduce_rows: bool,
    inside_if: bool,
) -> anyhow::Result<()> {
    match expr {
        ScalarExpr::Float(_) | ScalarExpr::Int(_) | ScalarExpr::Bool(_) => Ok(()),
        ScalarExpr::Var(name) => {
            ensure!(
                env.contains(name),
                "undefined variable `{name}` in scalar kernel expression"
            );
            Ok(())
        }
        ScalarExpr::Load { buf, index } => {
            ensure!(
                buffers.contains_key(buf.as_str()),
                "load source `{buf}` is not a declared buffer parameter"
            );
            validate_index(index, buffers, env, is_reduce_rows, inside_if)
        }
        ScalarExpr::Unary { expr, .. } => {
            validate_expr(expr, buffers, env, is_reduce_rows, inside_if)
        }
        ScalarExpr::Binary { lhs, rhs, .. } => {
            validate_expr(lhs, buffers, env, is_reduce_rows, inside_if)?;
            validate_expr(rhs, buffers, env, is_reduce_rows, inside_if)
        }
        ScalarExpr::Clamp { x, lo, hi } => {
            validate_expr(x, buffers, env, is_reduce_rows, inside_if)?;
            validate_expr(lo, buffers, env, is_reduce_rows, inside_if)?;
            validate_expr(hi, buffers, env, is_reduce_rows, inside_if)
        }
        ScalarExpr::Fma { a, b, c } => {
            validate_expr(a, buffers, env, is_reduce_rows, inside_if)?;
            validate_expr(b, buffers, env, is_reduce_rows, inside_if)?;
            validate_expr(c, buffers, env, is_reduce_rows, inside_if)
        }
        ScalarExpr::Select {
            cond,
            then_val,
            else_val,
        } => {
            validate_expr(cond, buffers, env, is_reduce_rows, inside_if)?;
            validate_expr(then_val, buffers, env, is_reduce_rows, inside_if)?;
            validate_expr(else_val, buffers, env, is_reduce_rows, inside_if)
        }
        ScalarExpr::Reduce { op, expr } => {
            ensure!(
                is_reduce_rows,
                "CTA reduction `{}(...)` is only valid inside `reduce_rows` kernels",
                op.fn_name()
            );
            ensure!(
                !inside_if,
                "CTA reduction `{}(...)` cannot appear inside a conditional `if` block",
                op.fn_name()
            );
            validate_expr(expr, buffers, env, is_reduce_rows, inside_if)
        }
    }
}

// ============================================================================
// Direct Lowering: ScalarKernelSpec -> Verified BlockKernel
// ============================================================================

/// Lowers a validated [`ScalarKernelSpec`] directly into a [`BlockKernel`] using
/// [`block_dsl`](super::block_dsl) combinators with default schedule settings.
///
/// # Errors
/// Returns an error if validation fails or an expression has an incompatible type.
pub fn lower_scalar_kernel_to_block_ir(
    name: &str,
    abi: KernelAbi,
    launch: LaunchGeometry,
    spec: &ScalarKernelSpec,
) -> anyhow::Result<BlockKernel> {
    let default_sched = spec.default_schedule(PdlPolicy::disabled(), OccupancyContract::default());
    lower_scalar_kernel_to_block_ir_with_schedule(name, abi, launch, spec, &default_sched)
}

/// Lowers a validated [`ScalarKernelSpec`] directly into a [`BlockKernel`], honoring
/// `schedule.reduce_scope` (`Block` vs `Warp`), `schedule.pdl` (`wait_after_preload` / `trigger`),
/// 2D group axes, expression/grid bounds, `fp8_e4m3`, `erf`/`relu2`/`sign`, and `once`.
///
/// # Errors
/// Returns an error if validation fails or an expression has an incompatible type.
pub fn lower_scalar_kernel_to_block_ir_with_schedule(
    name: &str,
    abi: KernelAbi,
    launch: LaunchGeometry,
    spec: &ScalarKernelSpec,
    schedule: &TileSchedule,
) -> anyhow::Result<BlockKernel> {
    spec.validate()?;

    let mut ctx = LowerCtx::new(&spec.params, &spec.domain);
    let mut kernel = match &spec.domain {
        ScalarDomain::Map {
            var: idx_var,
            bound,
        } => {
            let threads = launch.block_dim[0];
            ctx.var_types.insert(idx_var.clone(), ScalarType::U32);
            let mut body = Vec::new();
            if schedule.pdl.enabled {
                body.push(BlockStmt::Pdl(PdlOp::Wait));
            }
            if schedule.pdl.enabled && matches!(schedule.pdl.trigger, PdlTrigger::EarlyStage(_)) {
                body.push(BlockStmt::Pdl(PdlOp::Trigger));
            }
            let bound_u32 = ctx.lower_bound_u32_cta(bound, &mut body)?;
            let mut lane_body = Vec::new();
            for stmt in &spec.stmts {
                ctx.lower_lane_stmt(stmt, &mut lane_body)?;
            }
            body.push(grid_stride_for(
                idx_var,
                bid_x() * u32_lit(threads) + tid_x(),
                bound_u32,
                gdim_x() * u32_lit(threads),
                lane_body,
            ));
            if schedule.pdl.enabled
                && matches!(
                    schedule.pdl.trigger,
                    PdlTrigger::BeforeEpilogue | PdlTrigger::AfterStore
                )
            {
                body.push(BlockStmt::Pdl(PdlOp::Trigger));
            }
            mk_kernel(name, abi, launch, Vec::new(), body)
        }
        ScalarDomain::ReduceRows {
            group_var,
            groups_bound,
            row_var,
            rows_bound,
            col_var,
            cols_bound,
        } => lower_reduce_rows(
            name,
            abi,
            launch,
            spec,
            schedule,
            &mut ctx,
            group_var.as_deref(),
            groups_bound.as_ref(),
            row_var,
            rows_bound,
            col_var,
            cols_bound,
        )?,
    };

    if schedule.pdl.enabled {
        kernel.pdl = schedule.pdl;
        kernel.populate_pdl_readonly_from_abi();
    }
    Ok(kernel)
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Unpacks ReduceRows domain bounds (optional 2D group axis, block/warp reduce modes, PDL, once) and lowers multi-pass reductions."
)]
fn lower_reduce_rows(
    name: &str,
    abi: KernelAbi,
    launch: LaunchGeometry,
    spec: &ScalarKernelSpec,
    schedule: &TileSchedule,
    ctx: &mut LowerCtx,
    group_var: Option<&str>,
    groups_bound: Option<&ScalarBound>,
    row_var: &str,
    rows_bound: &ScalarBound,
    col_var: &str,
    cols_bound: &ScalarBound,
) -> anyhow::Result<BlockKernel> {
    let threads = launch.block_dim[0];
    let warp_mode = schedule.reduce_scope == ReduceScope::Warp;
    // `grid_rows` is the number of blocks, so one row per warp would run `threads / 32` times
    // too many rows, and no argument bounds them.
    ensure!(
        !(warp_mode && matches!(rows_bound, ScalarBound::GridX)),
        "kernel `{name}`: `grid_rows` runs one row per block, add `reduce: block` to its schedule"
    );
    let total_reductions = count_reductions_stmts(&spec.stmts);
    let shared_allocs = if !warp_mode && total_reductions > 0 {
        vec![SharedAlloc::new(
            "s_red",
            ScalarType::F32,
            threads as usize,
            0,
        )]
    } else {
        Vec::new()
    };

    if let Some(gv) = group_var {
        ctx.var_types.insert(gv.to_owned(), ScalarType::U32);
    }
    ctx.var_types.insert(row_var.to_owned(), ScalarType::U32);
    ctx.var_types.insert(col_var.to_owned(), ScalarType::U32);

    let use_row_reduce_combinator = !warp_mode
        && group_var.is_none()
        && !schedule.pdl.enabled
        && matches!(
            (rows_bound, cols_bound),
            (ScalarBound::Param(_), ScalarBound::Param(_))
        )
        && !ctx.has_param("row")
        && !ctx.has_param("row_base");

    let row_base_name = if use_row_reduce_combinator {
        "row_base"
    } else {
        "l_row_base"
    };

    let mut prologue: Vec<BlockStmt> = Vec::new();
    let cols_u32_expr = match cols_bound {
        ScalarBound::Param(p) => {
            let ty = ctx.var_types.get(p).copied().unwrap_or(ScalarType::U32);
            coerce_expr(var(p), ty, ScalarType::U32)?
        }
        ScalarBound::Lit(n) => u32_lit(*n),
        other => {
            let e = ctx.lower_bound_u32_cta(other, &mut prologue)?;
            prologue.push(let_u32("l_cols_bound", e));
            ctx.var_types
                .insert("l_cols_bound".to_owned(), ScalarType::U32);
            var("l_cols_bound")
        }
    };

    ctx.row_context = Some(RowContext {
        row_var: row_var.to_owned(),
        cols_expr_u32: cols_u32_expr.clone(),
        row_base_name: row_base_name.to_owned(),
    });

    let mut cta_body: Vec<BlockStmt> = Vec::new();
    let mut col_defs: Vec<ColDefEntry> = Vec::new();
    let mut col_def_names: HashSet<String> = HashSet::new();
    let mut stale_col_defs: HashSet<String> = HashSet::new();
    let mut pending_col_stmts: Vec<ScalarStmt> = Vec::new();
    let mut pending_written_bufs: HashSet<String> = HashSet::new();
    let mut next_red_id = 0usize;
    let mut remaining_reductions = total_reductions;

    let emit_col_loop = |cta_body: &mut Vec<BlockStmt>, lane_body: Vec<LaneStmt>| {
        if warp_mode {
            cta_body.push(lane_pred(
                var("l_r_valid"),
                vec![l_for_u32(
                    col_var,
                    lane_id(),
                    cols_u32_expr.clone(),
                    u32_lit(32),
                    lane_body,
                )],
            ));
        } else {
            cta_body.push(grid_stride_for(
                col_var,
                tid_x(),
                cols_u32_expr.clone(),
                u32_lit(threads),
                lane_body,
            ));
        }
    };

    let flush_pending_col = |pending: &mut Vec<ScalarStmt>,
                             pending_written: &mut HashSet<String>,
                             stale: &mut HashSet<String>,
                             cta_body: &mut Vec<BlockStmt>,
                             col_defs: &[ColDefEntry],
                             ctx: &mut LowerCtx|
     -> anyhow::Result<()> {
        if pending.is_empty() {
            return Ok(());
        }
        let stmts = std::mem::take(pending);
        let written = std::mem::take(pending_written);
        let needed = collect_needed_col_defs_stmts(&stmts, col_defs);
        check_not_stale(&needed, stale)?;
        let saved_types = ctx.var_types.clone();
        let mut lane_body = Vec::new();
        for entry in &needed {
            ctx.lower_lane_stmt(&entry.stmt, &mut lane_body)?;
        }
        for s in &stmts {
            ctx.lower_lane_stmt(s, &mut lane_body)?;
        }
        ctx.var_types = saved_types;
        emit_col_loop(cta_body, lane_body);
        mark_stale_col_defs_for_writes(col_defs, &written, stale);
        Ok(())
    };

    for orig_stmt in &spec.stmts {
        let mut stmt = orig_stmt.clone();

        // Hoist any CTA/warp reductions inside this statement in post-order.
        if count_reductions_stmt(&stmt) > 0 {
            flush_pending_col(
                &mut pending_col_stmts,
                &mut pending_written_bufs,
                &mut stale_col_defs,
                &mut cta_body,
                &col_defs,
                ctx,
            )?;
            let mut extracted: Vec<(ScalarReduceOp, ScalarExpr, String)> = Vec::new();
            hoist_reductions_in_stmt(&mut stmt, cols_bound, &mut next_red_id, &mut extracted);

            for (red_op, arg_expr, red_name) in extracted {
                remaining_reductions = remaining_reductions.saturating_sub(1);
                let acc_name = format!("l_acc_{red_name}");
                let (init_val, block_op) = match red_op {
                    ScalarReduceOp::Sum | ScalarReduceOp::Mean => (0.0_f32, BlockReduceOp::Sum),
                    ScalarReduceOp::Max => (-3.402_823_5e38_f32, BlockReduceOp::Max),
                    ScalarReduceOp::Min => (3.402_823_5e38_f32, BlockReduceOp::Min),
                };

                cta_body.push(BlockStmt::Let {
                    name: acc_name.clone(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: f32_lit(init_val),
                });

                let needed = collect_needed_col_defs_expr(&arg_expr, &col_defs);
                check_not_stale(&needed, &stale_col_defs)?;
                let saved_types = ctx.var_types.clone();
                let mut lane_body = Vec::new();
                for entry in &needed {
                    ctx.lower_lane_stmt(&entry.stmt, &mut lane_body)?;
                }

                // Use FMA accumulation when summing a product (`sum(a * b)`), matching hand-tuned
                // RMSNorm / LayerNorm builders.
                if let (
                    ScalarReduceOp::Sum | ScalarReduceOp::Mean,
                    ScalarExpr::Binary {
                        op: ScalarBinaryOp::Mul,
                        lhs,
                        rhs,
                    },
                ) = (&red_op, &arg_expr)
                {
                    let (a_e, a_t) = ctx.lower_expr_lane(lhs, &mut lane_body)?;
                    let (b_e, b_t) = ctx.lower_expr_lane(rhs, &mut lane_body)?;
                    let a_f = coerce_expr(a_e, a_t, ScalarType::F32)?;
                    let b_f = coerce_expr(b_e, b_t, ScalarType::F32)?;
                    lane_body.push(l_fma_assign(&acc_name, a_f, b_f));
                } else {
                    let (v_e, v_t) = ctx.lower_expr_lane(&arg_expr, &mut lane_body)?;
                    let v_f = coerce_expr(v_e, v_t, ScalarType::F32)?;
                    match red_op {
                        ScalarReduceOp::Sum | ScalarReduceOp::Mean => {
                            lane_body.push(l_add_assign(&acc_name, v_f));
                        }
                        ScalarReduceOp::Max => {
                            lane_body.push(l_assign(&acc_name, var(&acc_name).max(v_f)));
                        }
                        ScalarReduceOp::Min => {
                            lane_body.push(l_assign(&acc_name, var(&acc_name).min(v_f)));
                        }
                    }
                }
                ctx.var_types = saved_types;

                emit_col_loop(&mut cta_body, lane_body);
                if warp_mode {
                    cta_body.push(BlockStmt::Let {
                        name: red_name.clone(),
                        ty: BlockType::scalar(ScalarType::F32),
                        expr: warp_reduce(block_op, var(&acc_name)),
                    });
                } else {
                    cta_body.push(block_reduce(
                        &red_name,
                        block_op,
                        var(&acc_name),
                        "s_red",
                        threads,
                        remaining_reductions > 0,
                    ));
                }
                ctx.var_types.insert(red_name, ScalarType::F32);
            }
        }

        // Now `stmt` has zero `Reduce` nodes.
        match stmt {
            ScalarStmt::Let {
                name: var_name,
                expr,
            } => {
                if expr_depends_on_col(&expr, col_var, &col_def_names) {
                    if !pending_written_bufs.is_empty() {
                        let mut loaded = HashSet::new();
                        collect_loaded_bufs_expr(&expr, &mut loaded);
                        if loaded.iter().any(|b| pending_written_bufs.contains(b)) {
                            flush_pending_col(
                                &mut pending_col_stmts,
                                &mut pending_written_bufs,
                                &mut stale_col_defs,
                                &mut cta_body,
                                &col_defs,
                                ctx,
                            )?;
                        }
                    }
                    let ty = ctx.infer_expr_type(&expr)?;
                    ctx.var_types.insert(var_name.clone(), ty);
                    col_def_names.insert(var_name.clone());
                    stale_col_defs.remove(&var_name);
                    col_defs.push(ColDefEntry {
                        targets: vec![var_name.clone()],
                        stmt: ScalarStmt::Let {
                            name: var_name,
                            expr,
                        },
                    });
                } else {
                    flush_pending_col(
                        &mut pending_col_stmts,
                        &mut pending_written_bufs,
                        &mut stale_col_defs,
                        &mut cta_body,
                        &col_defs,
                        ctx,
                    )?;
                    let mut loaded = HashSet::new();
                    collect_loaded_bufs_expr(&expr, &mut loaded);
                    if warp_mode && !loaded.is_empty() {
                        let ty = ctx.infer_expr_type(&expr)?;
                        cta_body.push(BlockStmt::Let {
                            name: var_name.clone(),
                            ty: BlockType::scalar(ty),
                            expr: zero_lit_for_scalar_type(ty),
                        });
                        let mut lane_body = Vec::new();
                        let (be, ety) = ctx.lower_expr_lane(&expr, &mut lane_body)?;
                        let coerced = coerce_expr(be, ety, ty)?;
                        lane_body.push(l_assign(&var_name, coerced));
                        cta_body.push(lane_pred(var("l_r_valid"), lane_body));
                        ctx.var_types.insert(var_name, ty);
                    } else {
                        let (be, ty) = ctx.lower_expr_cta(&expr, &mut cta_body)?;
                        cta_body.push(BlockStmt::Let {
                            name: var_name.clone(),
                            ty: BlockType::scalar(ty),
                            expr: be,
                        });
                        ctx.var_types.insert(var_name, ty);
                    }
                }
            }
            ScalarStmt::LetMut {
                name: var_name,
                expr,
            } => {
                if !pending_written_bufs.is_empty() {
                    let mut loaded = HashSet::new();
                    collect_loaded_bufs_expr(&expr, &mut loaded);
                    if loaded.iter().any(|b| pending_written_bufs.contains(b)) {
                        flush_pending_col(
                            &mut pending_col_stmts,
                            &mut pending_written_bufs,
                            &mut stale_col_defs,
                            &mut cta_body,
                            &col_defs,
                            ctx,
                        )?;
                    }
                }
                let ty = ctx.infer_expr_type(&expr)?;
                ctx.var_types.insert(var_name.clone(), ty);
                col_def_names.insert(var_name.clone());
                stale_col_defs.remove(&var_name);
                col_defs.push(ColDefEntry {
                    targets: vec![var_name.clone()],
                    stmt: ScalarStmt::LetMut {
                        name: var_name,
                        expr,
                    },
                });
            }
            ref pure_stmt
                if matches!(
                    pure_stmt,
                    ScalarStmt::Assign { .. } | ScalarStmt::For { .. } | ScalarStmt::If { .. }
                ) && is_pure_col_mutating_stmt(pure_stmt, &col_def_names) =>
            {
                if !pending_written_bufs.is_empty() {
                    let mut loaded = HashSet::new();
                    collect_loaded_bufs_stmt(pure_stmt, &mut loaded);
                    if loaded.iter().any(|b| pending_written_bufs.contains(b)) {
                        flush_pending_col(
                            &mut pending_col_stmts,
                            &mut pending_written_bufs,
                            &mut stale_col_defs,
                            &mut cta_body,
                            &col_defs,
                            ctx,
                        )?;
                    }
                }
                let mut mutated = Vec::new();
                collect_mutated_vars_stmt(pure_stmt, &mut mutated);
                col_defs.push(ColDefEntry {
                    targets: mutated,
                    stmt: stmt.clone(),
                });
            }
            ScalarStmt::Once { body } => {
                flush_pending_col(
                    &mut pending_col_stmts,
                    &mut pending_written_bufs,
                    &mut stale_col_defs,
                    &mut cta_body,
                    &col_defs,
                    ctx,
                )?;
                let mut written = HashSet::new();
                for s in &body {
                    collect_written_bufs_stmt(s, &mut written);
                }
                let saved_types = ctx.var_types.clone();
                let mut lane_body = Vec::new();
                for s in &body {
                    ctx.lower_lane_stmt(s, &mut lane_body)?;
                }
                ctx.var_types = saved_types;
                let leader_cond = if warp_mode {
                    var("l_r_valid").and(lane_id().eq_val(u32_lit(0)))
                } else {
                    tid_x().eq_val(u32_lit(0))
                };
                cta_body.push(lane_pred(leader_cond, lane_body));
                mark_stale_col_defs_for_writes(&col_defs, &written, &mut stale_col_defs);
            }
            ScalarStmt::Store {
                ref buf,
                ref index,
                ref value,
            } if !index_depends_on_col(index, col_var, &col_def_names)
                && !expr_depends_on_col(value, col_var, &col_def_names) =>
            {
                // Row-uniform scalar store (e.g. `row_out[r] = sum(x[r, c]);`): emit once on leader lane.
                flush_pending_col(
                    &mut pending_col_stmts,
                    &mut pending_written_bufs,
                    &mut stale_col_defs,
                    &mut cta_body,
                    &col_defs,
                    ctx,
                )?;
                let mut lane_body = Vec::new();
                ctx.lower_store_lane(buf, index, value, &mut lane_body)?;
                let leader_cond = if warp_mode {
                    var("l_r_valid").and(lane_id().eq_val(u32_lit(0)))
                } else {
                    tid_x().eq_val(u32_lit(0))
                };
                cta_body.push(lane_pred(leader_cond, lane_body));
                let mut written = HashSet::new();
                written.insert(buf.clone());
                mark_stale_col_defs_for_writes(&col_defs, &written, &mut stale_col_defs);
            }
            ScalarStmt::AtomicAdd {
                ref buf,
                ref index,
                ref value,
            } if !index_depends_on_col(index, col_var, &col_def_names)
                && !expr_depends_on_col(value, col_var, &col_def_names) =>
            {
                flush_pending_col(
                    &mut pending_col_stmts,
                    &mut pending_written_bufs,
                    &mut stale_col_defs,
                    &mut cta_body,
                    &col_defs,
                    ctx,
                )?;
                let mut lane_body = Vec::new();
                ctx.lower_atomic_add_lane(buf, index, value, &mut lane_body)?;
                let leader_cond = if warp_mode {
                    var("l_r_valid").and(lane_id().eq_val(u32_lit(0)))
                } else {
                    tid_x().eq_val(u32_lit(0))
                };
                cta_body.push(lane_pred(leader_cond, lane_body));
                let mut written = HashSet::new();
                written.insert(buf.clone());
                mark_stale_col_defs_for_writes(&col_defs, &written, &mut stale_col_defs);
            }
            ScalarStmt::If {
                cond,
                then_stmts,
                else_stmts,
            } if !expr_depends_on_col(&cond, col_var, &col_def_names) => {
                // Row/CTA-uniform branch (e.g. `if do_next != 0 { out_normed[r, c] = ...; }`):
                // hoist outside the column grid-stride loop so disabled branches skip the loop.
                flush_pending_col(
                    &mut pending_col_stmts,
                    &mut pending_written_bufs,
                    &mut stale_col_defs,
                    &mut cta_body,
                    &col_defs,
                    ctx,
                )?;
                let mut branch_written = HashSet::new();
                if warp_mode {
                    let mut outer_lane = Vec::new();
                    let (cond_e, cond_t) = ctx.lower_expr_lane(&cond, &mut outer_lane)?;
                    ensure!(
                        cond_t == ScalarType::Bool,
                        "`if` condition must be boolean, got {cond_t:?}"
                    );
                    let mut lower_warp_branch =
                        |bstmts: &[ScalarStmt]| -> anyhow::Result<Vec<LaneStmt>> {
                            if bstmts.is_empty() {
                                return Ok(Vec::new());
                            }
                            for s in bstmts {
                                collect_written_bufs_stmt(s, &mut branch_written);
                            }
                            let needed = collect_needed_col_defs_stmts(bstmts, &col_defs);
                            check_not_stale(&needed, &stale_col_defs)?;
                            let saved_types = ctx.var_types.clone();
                            let mut lane_body = Vec::new();
                            for entry in &needed {
                                ctx.lower_lane_stmt(&entry.stmt, &mut lane_body)?;
                            }
                            for s in bstmts {
                                ctx.lower_lane_stmt(s, &mut lane_body)?;
                            }
                            ctx.var_types = saved_types;
                            Ok(vec![l_for_u32(
                                col_var,
                                lane_id(),
                                cols_u32_expr.clone(),
                                u32_lit(32),
                                lane_body,
                            )])
                        };
                    let then_lane = lower_warp_branch(&then_stmts)?;
                    let else_lane = lower_warp_branch(&else_stmts)?;
                    outer_lane.push(l_if(cond_e, then_lane, else_lane));
                    cta_body.push(lane_pred(var("l_r_valid"), outer_lane));
                } else {
                    let (cond_e, cond_t) = ctx.lower_expr_cta(&cond, &mut cta_body)?;
                    ensure!(
                        cond_t == ScalarType::Bool,
                        "`if` condition must be boolean, got {cond_t:?}"
                    );
                    let mut lower_branch =
                        |bstmts: &[ScalarStmt]| -> anyhow::Result<Vec<BlockStmt>> {
                            if bstmts.is_empty() {
                                return Ok(Vec::new());
                            }
                            for s in bstmts {
                                collect_written_bufs_stmt(s, &mut branch_written);
                            }
                            let needed = collect_needed_col_defs_stmts(bstmts, &col_defs);
                            check_not_stale(&needed, &stale_col_defs)?;
                            let saved_types = ctx.var_types.clone();
                            let mut lane_body = Vec::new();
                            for entry in &needed {
                                ctx.lower_lane_stmt(&entry.stmt, &mut lane_body)?;
                            }
                            for s in bstmts {
                                ctx.lower_lane_stmt(s, &mut lane_body)?;
                            }
                            ctx.var_types = saved_types;
                            Ok(vec![grid_stride_for(
                                col_var,
                                tid_x(),
                                cols_u32_expr.clone(),
                                u32_lit(threads),
                                lane_body,
                            )])
                        };
                    let then_cta = lower_branch(&then_stmts)?;
                    let else_cta = lower_branch(&else_stmts)?;
                    cta_body.push(uniform_if(cond_e, then_cta, else_cta));
                }
                mark_stale_col_defs_for_writes(&col_defs, &branch_written, &mut stale_col_defs);
            }
            other => {
                collect_written_bufs_stmt(&other, &mut pending_written_bufs);
                pending_col_stmts.push(other);
            }
        }
    }

    flush_pending_col(
        &mut pending_col_stmts,
        &mut pending_written_bufs,
        &mut stale_col_defs,
        &mut cta_body,
        &col_defs,
        ctx,
    )?;

    if schedule.pdl.enabled
        && matches!(
            schedule.pdl.trigger,
            PdlTrigger::BeforeEpilogue | PdlTrigger::AfterStore
        )
    {
        cta_body.push(BlockStmt::Pdl(PdlOp::Trigger));
    }

    if use_row_reduce_combinator
        && let (ScalarBound::Param(rows_p), ScalarBound::Param(cols_p)) = (rows_bound, cols_bound)
    {
        return Ok(row_reduce_1d(
            name,
            abi,
            launch,
            rows_p,
            cols_p,
            shared_allocs,
            |row, _row_base| {
                let mut body = Vec::with_capacity(cta_body.len() + 1);
                if row_var != "row" {
                    body.push(let_u32(row_var, row));
                }
                body.extend(cta_body);
                body
            },
        ));
    }

    let mut full_body: Vec<BlockStmt> = Vec::new();
    if let (Some(gv), Some(gb)) = (group_var, groups_bound) {
        full_body.push(let_u32(gv, bid_y()));
        if !matches!(gb, ScalarBound::GridY) {
            let gb_u32 = ctx.lower_bound_u32_cta(gb, &mut full_body)?;
            full_body.push(early_return_if(var(gv).ge(gb_u32)));
        }
    }
    if warp_mode {
        full_body.push(let_u32(
            row_var,
            bid_x() * (bdim_x() >> u32_lit(5)) + warp_id(),
        ));
        let r_valid_expr = if matches!(rows_bound, ScalarBound::GridX) {
            bool_lit(true)
        } else {
            let rb_u32 = ctx.lower_bound_u32_cta(rows_bound, &mut full_body)?;
            var(row_var).lt(rb_u32)
        };
        full_body.push(let_bool("l_r_valid", r_valid_expr));
        full_body.extend(prologue);
        full_body.push(let_u64(
            row_base_name,
            select(
                var("l_r_valid"),
                var(row_var).to_u64() * cols_u32_expr.to_u64(),
                u64_lit(0),
            ),
        ));
    } else {
        full_body.push(let_u32(row_var, bid_x()));
        if !matches!(rows_bound, ScalarBound::GridX) {
            let rb_u32 = ctx.lower_bound_u32_cta(rows_bound, &mut full_body)?;
            full_body.push(early_return_if(var(row_var).ge(rb_u32)));
        }
        full_body.extend(prologue);
        full_body.push(let_u64(
            row_base_name,
            var(row_var).to_u64() * cols_u32_expr.to_u64(),
        ));
    }
    if schedule.pdl.enabled {
        full_body.push(BlockStmt::Pdl(PdlOp::Wait));
    }
    if schedule.pdl.enabled && matches!(schedule.pdl.trigger, PdlTrigger::EarlyStage(_)) {
        full_body.push(BlockStmt::Pdl(PdlOp::Trigger));
    }
    full_body.extend(cta_body);
    Ok(mk_kernel(name, abi, launch, shared_allocs, full_body))
}

fn zero_lit_for_scalar_type(ty: ScalarType) -> BlockExpr {
    match ty {
        ScalarType::Bool => bool_lit(false),
        ScalarType::F32 => f32_lit(0.0),
        ScalarType::F64 => BlockExpr::FloatLit(0.0, ScalarType::F64),
        ScalarType::F16 => BlockExpr::FloatLit(0.0, ScalarType::F16),
        ScalarType::Bf16 => BlockExpr::FloatLit(0.0, ScalarType::Bf16),
        ScalarType::I64 => BlockExpr::IntLit(0, ScalarType::I64),
        ScalarType::U64 => u64_lit(0),
        ScalarType::I8 | ScalarType::I16 | ScalarType::I32 => i32_lit(0).cast(ty),
        ScalarType::U8 | ScalarType::Fp8E4m3 | ScalarType::U16 | ScalarType::U32 => {
            u32_lit(0).cast(ty)
        }
    }
}

struct RowContext {
    row_var: String,
    cols_expr_u32: BlockExpr,
    row_base_name: String,
}

struct LowerCtx {
    buffers: HashMap<String, QuantEncoding>,
    var_types: HashMap<String, ScalarType>,
    param_names: HashSet<String>,
    row_context: Option<RowContext>,
    temp_counter: usize,
}

impl LowerCtx {
    fn new(params: &[TileParam], _domain: &ScalarDomain) -> Self {
        let mut buffers = HashMap::new();
        let mut var_types = HashMap::new();
        let mut param_names = HashSet::new();
        for p in params {
            match p {
                TileParam::Buffer { name, encoding, .. } => {
                    param_names.insert(name.clone());
                    buffers.insert(name.clone(), *encoding);
                }
                TileParam::Scalar { name, encoding } => {
                    param_names.insert(name.clone());
                    var_types.insert(name.clone(), ScalarType::from_quant_encoding(*encoding));
                }
            }
        }
        Self {
            buffers,
            var_types,
            param_names,
            row_context: None,
            temp_counter: 0,
        }
    }

    fn has_param(&self, name: &str) -> bool {
        self.param_names.contains(name)
    }

    fn fresh_temp(&mut self, prefix: &str) -> String {
        let id = self.temp_counter;
        self.temp_counter += 1;
        format!("l_{prefix}_{id}")
    }

    fn lower_bound_u32_cta(
        &mut self,
        bound: &ScalarBound,
        out: &mut Vec<BlockStmt>,
    ) -> anyhow::Result<BlockExpr> {
        match bound {
            ScalarBound::Lit(n) => Ok(u32_lit(*n)),
            ScalarBound::GridX => Ok(gdim_x()),
            ScalarBound::GridY => Ok(gdim_y()),
            ScalarBound::Param(p) => {
                let ty = *self
                    .var_types
                    .get(p)
                    .with_context(|| format!("unknown bound parameter `{p}`"))?;
                ensure!(ty.is_int(), "bound `{p}` must be an integer, got {ty:?}");
                coerce_expr(var(p), ty, ScalarType::U32)
            }
            ScalarBound::Expr(expr) => {
                let (e, ty) = self.lower_expr_cta(expr, out)?;
                ensure!(
                    ty.is_int(),
                    "bound expression must be an integer, got {ty:?}"
                );
                coerce_expr(e, ty, ScalarType::U32)
            }
        }
    }

    fn lower_bound_u32_lane(
        &mut self,
        bound: &ScalarBound,
        out: &mut Vec<LaneStmt>,
    ) -> anyhow::Result<BlockExpr> {
        match bound {
            ScalarBound::Lit(n) => Ok(u32_lit(*n)),
            ScalarBound::GridX => Ok(gdim_x()),
            ScalarBound::GridY => Ok(gdim_y()),
            ScalarBound::Param(p) => {
                let ty = *self
                    .var_types
                    .get(p)
                    .with_context(|| format!("unknown loop bound `{p}`"))?;
                ensure!(
                    ty.is_int(),
                    "for loop bound `{p}` must be an integer, got {ty:?}"
                );
                coerce_expr(var(p), ty, ScalarType::U32)
            }
            ScalarBound::Expr(expr) => {
                let (e, ty) = self.lower_expr_lane(expr, out)?;
                ensure!(
                    ty.is_int(),
                    "for loop bound expression must be an integer, got {ty:?}"
                );
                coerce_expr(e, ty, ScalarType::U32)
            }
        }
    }

    fn loaded_scalar_type(&self, buf: &str) -> anyhow::Result<ScalarType> {
        let enc = *self
            .buffers
            .get(buf)
            .with_context(|| format!("unknown buffer `{buf}`"))?;
        Ok(match enc {
            QuantEncoding::Bf16
            | QuantEncoding::F16
            | QuantEncoding::F32
            | QuantEncoding::Fp8E4m3 => ScalarType::F32,
            other => ScalarType::from_quant_encoding(other),
        })
    }

    fn infer_expr_type(&self, expr: &ScalarExpr) -> anyhow::Result<ScalarType> {
        match expr {
            ScalarExpr::Float(_) | ScalarExpr::Fma { .. } | ScalarExpr::Reduce { .. } => {
                Ok(ScalarType::F32)
            }
            ScalarExpr::Int(v) => Ok(if *v > u64::from(u32::MAX) {
                ScalarType::U64
            } else {
                ScalarType::U32
            }),
            ScalarExpr::Bool(_) => Ok(ScalarType::Bool),
            ScalarExpr::Var(name) => {
                if let Some(&ty) = self.var_types.get(name) {
                    Ok(ty)
                } else if name == "grid_rows" || name == "grid_groups" {
                    Ok(ScalarType::U32)
                } else {
                    bail!("unknown variable `{name}`")
                }
            }
            ScalarExpr::Load { buf, .. } => self.loaded_scalar_type(buf),
            ScalarExpr::Unary { op, expr } => {
                let inner = self.infer_expr_type(expr)?;
                Ok(match op {
                    ScalarUnaryOp::Neg => {
                        if inner.is_float() || inner.is_signed_int() {
                            inner
                        } else if inner == ScalarType::U64 {
                            ScalarType::I64
                        } else {
                            ScalarType::I32
                        }
                    }
                    ScalarUnaryOp::Not => ScalarType::Bool,
                    ScalarUnaryOp::CastU32 => ScalarType::U32,
                    ScalarUnaryOp::CastI32 => ScalarType::I32,
                    ScalarUnaryOp::CastU64 => ScalarType::U64,
                    ScalarUnaryOp::CastI64 => ScalarType::I64,
                    _ => ScalarType::F32,
                })
            }
            ScalarExpr::Binary { op, lhs, rhs } => {
                let lt = self.infer_expr_type(lhs)?;
                let rt = self.infer_expr_type(rhs)?;
                Ok(match op {
                    ScalarBinaryOp::Eq
                    | ScalarBinaryOp::Ne
                    | ScalarBinaryOp::Lt
                    | ScalarBinaryOp::Le
                    | ScalarBinaryOp::Gt
                    | ScalarBinaryOp::Ge
                    | ScalarBinaryOp::And
                    | ScalarBinaryOp::Or => ScalarType::Bool,
                    ScalarBinaryOp::Pow => ScalarType::F32,
                    ScalarBinaryOp::BitAnd | ScalarBinaryOp::BitOr | ScalarBinaryOp::BitXor => {
                        ensure!(
                            lt.is_int() && rt.is_int(),
                            "bitwise operator requires integer operands, got {lt:?} and {rt:?}"
                        );
                        common_numeric_type(lt, rt)
                    }
                    ScalarBinaryOp::Shl | ScalarBinaryOp::Shr => {
                        ensure!(
                            lt.is_int() && rt.is_int(),
                            "shift operator requires integer operands, got {lt:?} and {rt:?}"
                        );
                        shift_lhs_type(lt)
                    }
                    _ => common_numeric_type(lt, rt),
                })
            }
            ScalarExpr::Clamp { x, lo, hi } => {
                let xt = self.infer_expr_type(x)?;
                let lt = self.infer_expr_type(lo)?;
                let ht = self.infer_expr_type(hi)?;
                Ok(common_numeric_type(common_numeric_type(xt, lt), ht))
            }
            ScalarExpr::Select {
                then_val, else_val, ..
            } => {
                let tt = self.infer_expr_type(then_val)?;
                let et = self.infer_expr_type(else_val)?;
                Ok(common_numeric_type(tt, et))
            }
        }
    }

    fn lower_lane_stmt(
        &mut self,
        stmt: &ScalarStmt,
        out: &mut Vec<LaneStmt>,
    ) -> anyhow::Result<()> {
        match stmt {
            ScalarStmt::Let { name, expr } | ScalarStmt::LetMut { name, expr } => {
                let (be, ty) = self.lower_expr_lane(expr, out)?;
                out.push(l_let(name, ty, be));
                self.var_types.insert(name.clone(), ty);
            }
            ScalarStmt::Assign { name, expr } => {
                let target_ty = *self
                    .var_types
                    .get(name)
                    .with_context(|| format!("assignment to unknown variable `{name}`"))?;
                let (be, ty) = self.lower_expr_lane(expr, out)?;
                let coerced = coerce_expr(be, ty, target_ty)?;
                out.push(l_assign(name, coerced));
            }
            ScalarStmt::Store { buf, index, value } => {
                self.lower_store_lane(buf, index, value, out)?;
            }
            ScalarStmt::AtomicAdd { buf, index, value } => {
                self.lower_atomic_add_lane(buf, index, value, out)?;
            }
            ScalarStmt::If {
                cond,
                then_stmts,
                else_stmts,
            } => {
                let (cond_e, cond_t) = self.lower_expr_lane(cond, out)?;
                ensure!(
                    cond_t == ScalarType::Bool,
                    "`if` condition must be boolean, got {cond_t:?}"
                );
                let saved = self.var_types.clone();
                let mut then_body = Vec::new();
                for s in then_stmts {
                    self.lower_lane_stmt(s, &mut then_body)?;
                }
                self.var_types = saved.clone();
                let mut else_body = Vec::new();
                for s in else_stmts {
                    self.lower_lane_stmt(s, &mut else_body)?;
                }
                self.var_types = saved;
                out.push(l_if(cond_e, then_body, else_body));
            }
            ScalarStmt::Once { .. } => {
                bail!(
                    "internal error: `once` block cannot be nested inside lane-level control flow"
                )
            }
            ScalarStmt::For {
                var: loop_var,
                bound,
                body,
            } => {
                let end_expr = self.lower_bound_u32_lane(bound, out)?;
                let saved = self.var_types.clone();
                self.var_types.insert(loop_var.clone(), ScalarType::U32);
                let mut loop_body = Vec::new();
                for s in body {
                    self.lower_lane_stmt(s, &mut loop_body)?;
                }
                self.var_types = saved;
                out.push(l_for_u32(
                    loop_var,
                    u32_lit(0),
                    end_expr,
                    u32_lit(1),
                    loop_body,
                ));
            }
        }
        Ok(())
    }

    fn lower_store_lane(
        &mut self,
        buf: &str,
        index: &ScalarIndex,
        value: &ScalarExpr,
        out: &mut Vec<LaneStmt>,
    ) -> anyhow::Result<()> {
        let idx_u64 = self.lower_index_lane(index, out)?;
        let (rhs_e, rhs_t) = self.lower_expr_lane(value, out)?;
        let enc = *self
            .buffers
            .get(buf)
            .with_context(|| format!("unknown store buffer `{buf}`"))?;
        let stmt = match enc {
            QuantEncoding::Bf16 => {
                let f32_v = coerce_expr(rhs_e, rhs_t, ScalarType::F32)?;
                l_store_bf16(buf, idx_u64, f32_v)
            }
            QuantEncoding::F16 => {
                let f32_v = coerce_expr(rhs_e, rhs_t, ScalarType::F32)?;
                l_store_f16(buf, idx_u64, f32_v)
            }
            QuantEncoding::Fp8E4m3 => {
                let f32_v = coerce_expr(rhs_e, rhs_t, ScalarType::F32)?;
                l_store_global(buf, ScalarType::U8, idx_u64, f32_v.f32_to_e4m3())
            }
            other => {
                let elem_ty = ScalarType::from_quant_encoding(other);
                let coerced = coerce_expr(rhs_e, rhs_t, elem_ty)?;
                l_store_global(buf, elem_ty, idx_u64, coerced)
            }
        };
        out.push(stmt);
        Ok(())
    }

    fn lower_atomic_add_lane(
        &mut self,
        buf: &str,
        index: &ScalarIndex,
        value: &ScalarExpr,
        out: &mut Vec<LaneStmt>,
    ) -> anyhow::Result<()> {
        let idx_u64 = self.lower_index_lane(index, out)?;
        let (rhs_e, rhs_t) = self.lower_expr_lane(value, out)?;
        let enc = *self
            .buffers
            .get(buf)
            .with_context(|| format!("unknown atomic_add buffer `{buf}`"))?;
        let elem_ty = ScalarType::from_quant_encoding(enc);
        let coerced = coerce_expr(rhs_e, rhs_t, elem_ty)?;
        out.push(LaneStmt::AtomicRmw {
            space: MemSpace::Global,
            buf: buf.to_owned(),
            elem_ty,
            index: idx_u64,
            op: AtomicOp::Add,
            value: coerced,
            dst: None,
        });
        Ok(())
    }

    fn lower_index_lane(
        &mut self,
        index: &ScalarIndex,
        out: &mut Vec<LaneStmt>,
    ) -> anyhow::Result<BlockExpr> {
        match index {
            ScalarIndex::Idx1(e) => {
                let (be, ty) = self.lower_expr_lane(e, out)?;
                coerce_to_u64_index(be, ty)
            }
            ScalarIndex::Idx2(r_expr, c_expr) => {
                if let Some(rc) = &self.row_context
                    && matches!(r_expr.as_ref(), ScalarExpr::Var(v) if v == &rc.row_var)
                {
                    let row_base = var(&rc.row_base_name);
                    let (ce, ct) = self.lower_expr_lane(c_expr, out)?;
                    let c_u64 = coerce_to_u64_index(ce, ct)?;
                    return Ok(row_base + c_u64);
                }
                let cols_u64 = self
                    .row_context
                    .as_ref()
                    .context("2D index requires reduce_rows context")?
                    .cols_expr_u32
                    .clone()
                    .to_u64();
                let (re, rt) = self.lower_expr_lane(r_expr, out)?;
                let (ce, ct) = self.lower_expr_lane(c_expr, out)?;
                Ok(coerce_to_u64_index(re, rt)? * cols_u64 + coerce_to_u64_index(ce, ct)?)
            }
        }
    }

    fn lower_index_cta(
        &mut self,
        index: &ScalarIndex,
        out: &mut Vec<BlockStmt>,
    ) -> anyhow::Result<BlockExpr> {
        match index {
            ScalarIndex::Idx1(e) => {
                let (be, ty) = self.lower_expr_cta(e, out)?;
                coerce_to_u64_index(be, ty)
            }
            ScalarIndex::Idx2(r_expr, c_expr) => {
                let cols_u64 = self
                    .row_context
                    .as_ref()
                    .context("2D index requires reduce_rows context")?
                    .cols_expr_u32
                    .clone()
                    .to_u64();
                let (re, rt) = self.lower_expr_cta(r_expr, out)?;
                let (ce, ct) = self.lower_expr_cta(c_expr, out)?;
                Ok(coerce_to_u64_index(re, rt)? * cols_u64 + coerce_to_u64_index(ce, ct)?)
            }
        }
    }

    fn lower_load(&self, buf: &str, idx_u64: BlockExpr) -> anyhow::Result<(BlockExpr, ScalarType)> {
        let enc = *self
            .buffers
            .get(buf)
            .with_context(|| format!("unknown load buffer `{buf}`"))?;
        Ok(match enc {
            QuantEncoding::Bf16 => (load_bf16(buf, idx_u64), ScalarType::F32),
            QuantEncoding::F16 => (load_f16(buf, idx_u64), ScalarType::F32),
            QuantEncoding::Fp8E4m3 => (load_e4m3(buf, idx_u64), ScalarType::F32),
            QuantEncoding::F32 => (load_global(buf, ScalarType::F32, idx_u64), ScalarType::F32),
            other => {
                let elem_ty = ScalarType::from_quant_encoding(other);
                (load_global(buf, elem_ty, idx_u64), elem_ty)
            }
        })
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Lowers all ScalarExpr variants (including inline gelu, relu2, sign, erf expansions) in lane scope."
    )]
    fn lower_expr_lane(
        &mut self,
        expr: &ScalarExpr,
        out: &mut Vec<LaneStmt>,
    ) -> anyhow::Result<(BlockExpr, ScalarType)> {
        match expr {
            ScalarExpr::Float(v) => Ok((f32_lit(*v as f32), ScalarType::F32)),
            ScalarExpr::Int(v) => {
                if *v > u64::from(u32::MAX) {
                    Ok((u64_lit(*v), ScalarType::U64))
                } else {
                    Ok((u32_lit(*v as u32), ScalarType::U32))
                }
            }
            ScalarExpr::Bool(b) => Ok((BlockExpr::BoolLit(*b), ScalarType::Bool)),
            ScalarExpr::Var(name) => {
                if let Some(&ty) = self.var_types.get(name) {
                    Ok((var(name), ty))
                } else if name == "grid_rows" {
                    Ok((gdim_x(), ScalarType::U32))
                } else if name == "grid_groups" {
                    Ok((gdim_y(), ScalarType::U32))
                } else {
                    bail!("unknown variable `{name}`")
                }
            }
            ScalarExpr::Load { buf, index } => {
                let idx = self.lower_index_lane(index, out)?;
                self.lower_load(buf, idx)
            }
            ScalarExpr::Unary {
                op: ScalarUnaryOp::Gelu,
                expr: inner,
            } => {
                let (x_e, x_t) = self.lower_expr_lane(inner, out)?;
                let x_f = coerce_expr(x_e, x_t, ScalarType::F32)?;
                let x_var = if matches!(x_f, BlockExpr::Var(_)) {
                    x_f
                } else {
                    let tmp = self.fresh_temp("gelu");
                    out.push(l_let(&tmp, ScalarType::F32, x_f));
                    var(&tmp)
                };
                Ok((gelu_tanh_expr(&x_var), ScalarType::F32))
            }
            ScalarExpr::Unary {
                op: ScalarUnaryOp::Relu2,
                expr: inner,
            } => {
                let (x_e, x_t) = self.lower_expr_lane(inner, out)?;
                let x_f = coerce_expr(x_e, x_t, ScalarType::F32)?;
                let tmp = self.fresh_temp("relu2");
                out.push(l_let(&tmp, ScalarType::F32, x_f.max(f32_lit(0.0))));
                Ok((var(&tmp) * var(&tmp), ScalarType::F32))
            }
            ScalarExpr::Unary {
                op: ScalarUnaryOp::Sign,
                expr: inner,
            } => {
                let (x_e, x_t) = self.lower_expr_lane(inner, out)?;
                let x_f = coerce_expr(x_e, x_t, ScalarType::F32)?;
                let x_v = if matches!(x_f, BlockExpr::Var(_)) {
                    x_f
                } else {
                    let tmp = self.fresh_temp("sign");
                    out.push(l_let(&tmp, ScalarType::F32, x_f));
                    var(&tmp)
                };
                Ok((sign_expr(&x_v), ScalarType::F32))
            }
            ScalarExpr::Unary {
                op: ScalarUnaryOp::Erf,
                expr: inner,
            } => {
                let (x_e, x_t) = self.lower_expr_lane(inner, out)?;
                let x_f = coerce_expr(x_e, x_t, ScalarType::F32)?;
                let x_v = if matches!(x_f, BlockExpr::Var(_)) {
                    x_f
                } else {
                    let tmp = self.fresh_temp("erfx");
                    out.push(l_let(&tmp, ScalarType::F32, x_f));
                    var(&tmp)
                };
                let ax_name = self.fresh_temp("erfax");
                out.push(l_let(&ax_name, ScalarType::F32, x_v.clone().abs()));
                let t_name = self.fresh_temp("erft");
                out.push(l_let(
                    &t_name,
                    ScalarType::F32,
                    f32_lit(1.0) / fma(f32_lit(0.327_591_1), var(&ax_name), f32_lit(1.0)),
                ));
                let y_name = self.fresh_temp("erfy");
                out.push(l_let(
                    &y_name,
                    ScalarType::F32,
                    erf_mag_expr(&var(&ax_name), &var(&t_name)),
                ));
                Ok((
                    select(x_v.lt(f32_lit(0.0)), -var(&y_name), var(&y_name)),
                    ScalarType::F32,
                ))
            }
            ScalarExpr::Unary { op, expr: inner } => {
                let (e, t) = self.lower_expr_lane(inner, out)?;
                lower_unary_op(*op, e, t)
            }
            ScalarExpr::Binary { op, lhs, rhs } => {
                let (le, lt) = self.lower_expr_lane(lhs, out)?;
                let (re, rt) = self.lower_expr_lane(rhs, out)?;
                lower_binary_op(*op, le, lt, re, rt)
            }
            ScalarExpr::Clamp { x, lo, hi } => {
                let (xe, xt) = self.lower_expr_lane(x, out)?;
                let (loe, lot) = self.lower_expr_lane(lo, out)?;
                let (hie, hit) = self.lower_expr_lane(hi, out)?;
                let ty = common_numeric_type(common_numeric_type(xt, lot), hit);
                Ok((
                    coerce_expr(xe, xt, ty)?
                        .clamp(coerce_expr(loe, lot, ty)?, coerce_expr(hie, hit, ty)?),
                    ty,
                ))
            }
            ScalarExpr::Fma { a, b, c } => {
                let (ae, at) = self.lower_expr_lane(a, out)?;
                let (be, bt) = self.lower_expr_lane(b, out)?;
                let (ce, ct) = self.lower_expr_lane(c, out)?;
                Ok((
                    fma(
                        coerce_expr(ae, at, ScalarType::F32)?,
                        coerce_expr(be, bt, ScalarType::F32)?,
                        coerce_expr(ce, ct, ScalarType::F32)?,
                    ),
                    ScalarType::F32,
                ))
            }
            ScalarExpr::Select {
                cond,
                then_val,
                else_val,
            } => {
                let (ce, ct) = self.lower_expr_lane(cond, out)?;
                ensure!(
                    ct == ScalarType::Bool,
                    "`select` condition must be boolean, got {ct:?}"
                );
                let (te, tt) = self.lower_expr_lane(then_val, out)?;
                let (ee, et) = self.lower_expr_lane(else_val, out)?;
                let ty = common_numeric_type(tt, et);
                Ok((
                    select(ce, coerce_expr(te, tt, ty)?, coerce_expr(ee, et, ty)?),
                    ty,
                ))
            }
            ScalarExpr::Reduce { op, .. } => {
                bail!(
                    "internal error: unhoisted reduction `{}` reached lane lowering",
                    op.fn_name()
                )
            }
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Lowers all ScalarExpr variants (including inline gelu, relu2, sign, erf expansions) in CTA scope."
    )]
    fn lower_expr_cta(
        &mut self,
        expr: &ScalarExpr,
        out: &mut Vec<BlockStmt>,
    ) -> anyhow::Result<(BlockExpr, ScalarType)> {
        match expr {
            ScalarExpr::Float(v) => Ok((f32_lit(*v as f32), ScalarType::F32)),
            ScalarExpr::Int(v) => {
                if *v > u64::from(u32::MAX) {
                    Ok((u64_lit(*v), ScalarType::U64))
                } else {
                    Ok((u32_lit(*v as u32), ScalarType::U32))
                }
            }
            ScalarExpr::Bool(b) => Ok((BlockExpr::BoolLit(*b), ScalarType::Bool)),
            ScalarExpr::Var(name) => {
                if let Some(&ty) = self.var_types.get(name) {
                    Ok((var(name), ty))
                } else if name == "grid_rows" {
                    Ok((gdim_x(), ScalarType::U32))
                } else if name == "grid_groups" {
                    Ok((gdim_y(), ScalarType::U32))
                } else {
                    bail!("unknown variable `{name}`")
                }
            }
            ScalarExpr::Load { buf, index } => {
                let idx = self.lower_index_cta(index, out)?;
                self.lower_load(buf, idx)
            }
            ScalarExpr::Unary {
                op: ScalarUnaryOp::Gelu,
                expr: inner,
            } => {
                let (x_e, x_t) = self.lower_expr_cta(inner, out)?;
                let x_f = coerce_expr(x_e, x_t, ScalarType::F32)?;
                let x_var = if matches!(x_f, BlockExpr::Var(_)) {
                    x_f
                } else {
                    let tmp = self.fresh_temp("gelu");
                    out.push(BlockStmt::Let {
                        name: tmp.clone(),
                        ty: BlockType::scalar(ScalarType::F32),
                        expr: x_f,
                    });
                    var(&tmp)
                };
                Ok((gelu_tanh_expr(&x_var), ScalarType::F32))
            }
            ScalarExpr::Unary {
                op: ScalarUnaryOp::Relu2,
                expr: inner,
            } => {
                let (x_e, x_t) = self.lower_expr_cta(inner, out)?;
                let x_f = coerce_expr(x_e, x_t, ScalarType::F32)?;
                let tmp = self.fresh_temp("relu2");
                out.push(BlockStmt::Let {
                    name: tmp.clone(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: x_f.max(f32_lit(0.0)),
                });
                Ok((var(&tmp) * var(&tmp), ScalarType::F32))
            }
            ScalarExpr::Unary {
                op: ScalarUnaryOp::Sign,
                expr: inner,
            } => {
                let (x_e, x_t) = self.lower_expr_cta(inner, out)?;
                let x_f = coerce_expr(x_e, x_t, ScalarType::F32)?;
                let x_v = if matches!(x_f, BlockExpr::Var(_)) {
                    x_f
                } else {
                    let tmp = self.fresh_temp("sign");
                    out.push(BlockStmt::Let {
                        name: tmp.clone(),
                        ty: BlockType::scalar(ScalarType::F32),
                        expr: x_f,
                    });
                    var(&tmp)
                };
                Ok((sign_expr(&x_v), ScalarType::F32))
            }
            ScalarExpr::Unary {
                op: ScalarUnaryOp::Erf,
                expr: inner,
            } => {
                let (x_e, x_t) = self.lower_expr_cta(inner, out)?;
                let x_f = coerce_expr(x_e, x_t, ScalarType::F32)?;
                let x_v = if matches!(x_f, BlockExpr::Var(_)) {
                    x_f
                } else {
                    let tmp = self.fresh_temp("erfx");
                    out.push(BlockStmt::Let {
                        name: tmp.clone(),
                        ty: BlockType::scalar(ScalarType::F32),
                        expr: x_f,
                    });
                    var(&tmp)
                };
                let ax_name = self.fresh_temp("erfax");
                out.push(BlockStmt::Let {
                    name: ax_name.clone(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: x_v.clone().abs(),
                });
                let t_name = self.fresh_temp("erft");
                out.push(BlockStmt::Let {
                    name: t_name.clone(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: f32_lit(1.0) / fma(f32_lit(0.327_591_1), var(&ax_name), f32_lit(1.0)),
                });
                let y_name = self.fresh_temp("erfy");
                out.push(BlockStmt::Let {
                    name: y_name.clone(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: erf_mag_expr(&var(&ax_name), &var(&t_name)),
                });
                Ok((
                    select(x_v.lt(f32_lit(0.0)), -var(&y_name), var(&y_name)),
                    ScalarType::F32,
                ))
            }
            ScalarExpr::Unary { op, expr: inner } => {
                let (e, t) = self.lower_expr_cta(inner, out)?;
                lower_unary_op(*op, e, t)
            }
            ScalarExpr::Binary { op, lhs, rhs } => {
                let (le, lt) = self.lower_expr_cta(lhs, out)?;
                let (re, rt) = self.lower_expr_cta(rhs, out)?;
                lower_binary_op(*op, le, lt, re, rt)
            }
            ScalarExpr::Clamp { x, lo, hi } => {
                let (xe, xt) = self.lower_expr_cta(x, out)?;
                let (loe, lot) = self.lower_expr_cta(lo, out)?;
                let (hie, hit) = self.lower_expr_cta(hi, out)?;
                let ty = common_numeric_type(common_numeric_type(xt, lot), hit);
                Ok((
                    coerce_expr(xe, xt, ty)?
                        .clamp(coerce_expr(loe, lot, ty)?, coerce_expr(hie, hit, ty)?),
                    ty,
                ))
            }
            ScalarExpr::Fma { a, b, c } => {
                let (ae, at) = self.lower_expr_cta(a, out)?;
                let (be, bt) = self.lower_expr_cta(b, out)?;
                let (ce, ct) = self.lower_expr_cta(c, out)?;
                Ok((
                    fma(
                        coerce_expr(ae, at, ScalarType::F32)?,
                        coerce_expr(be, bt, ScalarType::F32)?,
                        coerce_expr(ce, ct, ScalarType::F32)?,
                    ),
                    ScalarType::F32,
                ))
            }
            ScalarExpr::Select {
                cond,
                then_val,
                else_val,
            } => {
                let (ce, ct) = self.lower_expr_cta(cond, out)?;
                ensure!(
                    ct == ScalarType::Bool,
                    "`select` condition must be boolean, got {ct:?}"
                );
                let (te, tt) = self.lower_expr_cta(then_val, out)?;
                let (ee, et) = self.lower_expr_cta(else_val, out)?;
                let ty = common_numeric_type(tt, et);
                Ok((
                    select(ce, coerce_expr(te, tt, ty)?, coerce_expr(ee, et, ty)?),
                    ty,
                ))
            }
            ScalarExpr::Reduce { op, .. } => {
                bail!(
                    "internal error: unhoisted reduction `{}` reached CTA lowering",
                    op.fn_name()
                )
            }
        }
    }
}

fn gelu_tanh_expr(x: &BlockExpr) -> BlockExpr {
    // 0.5 * x * (1.0 + tanh(0.7978845608 * (x + 0.044715 * x * x * x)))
    let x3 = x * x * x;
    let inner = f32_lit(0.797_884_6) * (x + f32_lit(0.044_715) * x3);
    f32_lit(0.5) * x * (f32_lit(1.0) + inner.tanh())
}

fn sign_expr(x: &BlockExpr) -> BlockExpr {
    select(
        x.clone().gt(f32_lit(0.0)),
        f32_lit(1.0),
        select(x.clone().lt(f32_lit(0.0)), f32_lit(-1.0), f32_lit(0.0)),
    )
}

fn erf_mag_expr(ax: &BlockExpr, t: &BlockExpr) -> BlockExpr {
    // Abramowitz & Stegun 7.1.26 (|err| < 1.5e-7)
    let p = fma(t.clone(), f32_lit(1.061_405_4), f32_lit(-1.453_152));
    let p = fma(p, t.clone(), f32_lit(1.421_413_7));
    let p = fma(p, t.clone(), f32_lit(-0.284_496_74));
    let p = fma(p, t.clone(), f32_lit(0.254_829_6));
    f32_lit(1.0) - (p * t.clone()) * (-(ax * ax)).exp()
}

#[expect(
    clippy::too_many_lines,
    reason = "Dispatches all ScalarUnaryOp math, rounding, and integer cast operators into BlockExpr."
)]
fn lower_unary_op(
    op: ScalarUnaryOp,
    expr: BlockExpr,
    ty: ScalarType,
) -> anyhow::Result<(BlockExpr, ScalarType)> {
    Ok(match op {
        ScalarUnaryOp::Neg => {
            if ty.is_float() || ty.is_signed_int() {
                (-expr, ty)
            } else if ty == ScalarType::U64 {
                let signed = match expr {
                    BlockExpr::UIntLit(n, _) => BlockExpr::IntLit(n.cast_signed(), ScalarType::I64),
                    other => other.cast(ScalarType::I64),
                };
                (-signed, ScalarType::I64)
            } else {
                // Negating an unsigned literal/int -> i32 (promotes to f32 if combined with f32)
                let signed = match expr {
                    BlockExpr::UIntLit(n, _) => i32_lit((n as u32).cast_signed()),
                    other => other.to_i32(),
                };
                (-signed, ScalarType::I32)
            }
        }
        ScalarUnaryOp::Not => {
            ensure!(ty == ScalarType::Bool, "`!` requires boolean operand");
            (!expr, ScalarType::Bool)
        }
        ScalarUnaryOp::Silu => (
            coerce_expr(expr, ty, ScalarType::F32)?.silu(),
            ScalarType::F32,
        ),
        ScalarUnaryOp::Sigmoid => (
            coerce_expr(expr, ty, ScalarType::F32)?.sigmoid(),
            ScalarType::F32,
        ),
        ScalarUnaryOp::Relu => (
            coerce_expr(expr, ty, ScalarType::F32)?.max(f32_lit(0.0)),
            ScalarType::F32,
        ),
        ScalarUnaryOp::Relu2 => {
            let r = coerce_expr(expr, ty, ScalarType::F32)?.max(f32_lit(0.0));
            (r.clone() * r, ScalarType::F32)
        }
        ScalarUnaryOp::Sign => {
            let x = coerce_expr(expr, ty, ScalarType::F32)?;
            (sign_expr(&x), ScalarType::F32)
        }
        ScalarUnaryOp::Erf => {
            let x = coerce_expr(expr, ty, ScalarType::F32)?;
            let ax = x.clone().abs();
            let t = f32_lit(1.0) / fma(f32_lit(0.327_591_1), ax.clone(), f32_lit(1.0));
            let y = erf_mag_expr(&ax, &t);
            (select(x.lt(f32_lit(0.0)), -y.clone(), y), ScalarType::F32)
        }
        ScalarUnaryOp::Exp => (
            coerce_expr(expr, ty, ScalarType::F32)?.exp(),
            ScalarType::F32,
        ),
        ScalarUnaryOp::Log => (
            coerce_expr(expr, ty, ScalarType::F32)?.log(),
            ScalarType::F32,
        ),
        ScalarUnaryOp::Sqrt => (
            coerce_expr(expr, ty, ScalarType::F32)?.sqrt(),
            ScalarType::F32,
        ),
        ScalarUnaryOp::Rsqrt => (
            coerce_expr(expr, ty, ScalarType::F32)?.rsqrt(),
            ScalarType::F32,
        ),
        ScalarUnaryOp::Abs => (
            coerce_expr(expr, ty, ScalarType::F32)?.abs(),
            ScalarType::F32,
        ),
        ScalarUnaryOp::Tanh => (
            coerce_expr(expr, ty, ScalarType::F32)?.tanh(),
            ScalarType::F32,
        ),
        ScalarUnaryOp::Floor => (
            coerce_expr(expr, ty, ScalarType::F32)?.floor(),
            ScalarType::F32,
        ),
        ScalarUnaryOp::Ceil => (
            coerce_expr(expr, ty, ScalarType::F32)?.ceil(),
            ScalarType::F32,
        ),
        ScalarUnaryOp::Sin => (
            coerce_expr(expr, ty, ScalarType::F32)?.sin(),
            ScalarType::F32,
        ),
        ScalarUnaryOp::Cos => (
            coerce_expr(expr, ty, ScalarType::F32)?.cos(),
            ScalarType::F32,
        ),
        ScalarUnaryOp::Gelu => (
            gelu_tanh_expr(&coerce_expr(expr, ty, ScalarType::F32)?),
            ScalarType::F32,
        ),
        ScalarUnaryOp::CastF32 => (coerce_expr(expr, ty, ScalarType::F32)?, ScalarType::F32),
        ScalarUnaryOp::CastU32 => (coerce_expr(expr, ty, ScalarType::U32)?, ScalarType::U32),
        ScalarUnaryOp::CastI32 => (coerce_expr(expr, ty, ScalarType::I32)?, ScalarType::I32),
        ScalarUnaryOp::CastU64 => (coerce_expr(expr, ty, ScalarType::U64)?, ScalarType::U64),
        ScalarUnaryOp::CastI64 => (coerce_expr(expr, ty, ScalarType::I64)?, ScalarType::I64),
        ScalarUnaryOp::RoundToBf16 => (
            coerce_expr(expr, ty, ScalarType::F32)?
                .f32_to_bf16()
                .bf16_to_f32(),
            ScalarType::F32,
        ),
        ScalarUnaryOp::RoundToF16 => (
            coerce_expr(expr, ty, ScalarType::F32)?
                .f32_to_f16()
                .f16_to_f32(),
            ScalarType::F32,
        ),
    })
}

const fn shift_lhs_type(lt: ScalarType) -> ScalarType {
    match lt {
        ScalarType::I64 => ScalarType::I64,
        ScalarType::U64 => ScalarType::U64,
        ScalarType::I8 | ScalarType::I16 | ScalarType::I32 => ScalarType::I32,
        _ => ScalarType::U32,
    }
}

fn lower_binary_op(
    op: ScalarBinaryOp,
    lhs: BlockExpr,
    lt: ScalarType,
    rhs: BlockExpr,
    rt: ScalarType,
) -> anyhow::Result<(BlockExpr, ScalarType)> {
    match op {
        ScalarBinaryOp::And | ScalarBinaryOp::Or => {
            ensure!(
                lt == ScalarType::Bool && rt == ScalarType::Bool,
                "logical operator requires boolean operands, got {lt:?} and {rt:?}"
            );
            let bop = if op == ScalarBinaryOp::And {
                BlockBinaryOp::And
            } else {
                BlockBinaryOp::Or
            };
            Ok((lhs.bin(bop, rhs), ScalarType::Bool))
        }
        ScalarBinaryOp::BitAnd | ScalarBinaryOp::BitOr | ScalarBinaryOp::BitXor => {
            ensure!(
                lt.is_int() && rt.is_int(),
                "bitwise operator `{}` requires integer operands, got {lt:?} and {rt:?}",
                op.infix_token().unwrap_or("?")
            );
            let ty = common_numeric_type(lt, rt);
            let l = coerce_expr(lhs, lt, ty)?;
            let r = coerce_expr(rhs, rt, ty)?;
            let bop = match op {
                ScalarBinaryOp::BitAnd => BlockBinaryOp::BitAnd,
                ScalarBinaryOp::BitOr => BlockBinaryOp::BitOr,
                ScalarBinaryOp::BitXor => BlockBinaryOp::BitXor,
                _ => unreachable!(),
            };
            Ok((l.bin(bop, r), ty))
        }
        ScalarBinaryOp::Shl | ScalarBinaryOp::Shr => {
            ensure!(
                lt.is_int() && rt.is_int(),
                "shift operator `{}` requires integer operands, got {lt:?} and {rt:?}",
                op.infix_token().unwrap_or("?")
            );
            let ty = shift_lhs_type(lt);
            let l = coerce_expr(lhs, lt, ty)?;
            let r = coerce_expr(rhs, rt, ty)?;
            let bop = if op == ScalarBinaryOp::Shl {
                BlockBinaryOp::Shl
            } else {
                BlockBinaryOp::Shr
            };
            Ok((l.bin(bop, r), ty))
        }
        ScalarBinaryOp::Eq
        | ScalarBinaryOp::Ne
        | ScalarBinaryOp::Lt
        | ScalarBinaryOp::Le
        | ScalarBinaryOp::Gt
        | ScalarBinaryOp::Ge => {
            let ty = common_numeric_type(lt, rt);
            let l = coerce_expr(lhs, lt, ty)?;
            let r = coerce_expr(rhs, rt, ty)?;
            let bop = match op {
                ScalarBinaryOp::Eq => BlockBinaryOp::Eq,
                ScalarBinaryOp::Ne => BlockBinaryOp::Ne,
                ScalarBinaryOp::Lt => BlockBinaryOp::Lt,
                ScalarBinaryOp::Le => BlockBinaryOp::Le,
                ScalarBinaryOp::Gt => BlockBinaryOp::Gt,
                ScalarBinaryOp::Ge => BlockBinaryOp::Ge,
                _ => unreachable!(),
            };
            Ok((l.bin(bop, r), ScalarType::Bool))
        }
        ScalarBinaryOp::Pow => {
            let l = coerce_expr(lhs, lt, ScalarType::F32)?;
            let r = coerce_expr(rhs, rt, ScalarType::F32)?;
            Ok((l.pow(r), ScalarType::F32))
        }
        ScalarBinaryOp::Add
        | ScalarBinaryOp::Sub
        | ScalarBinaryOp::Mul
        | ScalarBinaryOp::Div
        | ScalarBinaryOp::Rem
        | ScalarBinaryOp::Max
        | ScalarBinaryOp::Min => {
            let ty = common_numeric_type(lt, rt);
            let l = coerce_expr(lhs, lt, ty)?;
            let r = coerce_expr(rhs, rt, ty)?;
            let bop = match op {
                ScalarBinaryOp::Add => BlockBinaryOp::Add,
                ScalarBinaryOp::Sub => BlockBinaryOp::Sub,
                ScalarBinaryOp::Mul => BlockBinaryOp::Mul,
                ScalarBinaryOp::Div => BlockBinaryOp::Div,
                ScalarBinaryOp::Rem => BlockBinaryOp::Rem,
                ScalarBinaryOp::Max => BlockBinaryOp::Max,
                ScalarBinaryOp::Min => BlockBinaryOp::Min,
                _ => unreachable!(),
            };
            Ok((l.bin(bop, r), ty))
        }
    }
}

const fn common_numeric_type(a: ScalarType, b: ScalarType) -> ScalarType {
    if matches!(a, ScalarType::F64) || matches!(b, ScalarType::F64) {
        ScalarType::F64
    } else if a.is_float() || b.is_float() {
        ScalarType::F32
    } else if matches!(a, ScalarType::U64) || matches!(b, ScalarType::U64) {
        ScalarType::U64
    } else if matches!(a, ScalarType::I64) || matches!(b, ScalarType::I64) {
        ScalarType::I64
    } else if a.is_signed_int() || b.is_signed_int() {
        ScalarType::I32
    } else if matches!(a, ScalarType::Bool) && matches!(b, ScalarType::Bool) {
        ScalarType::Bool
    } else {
        ScalarType::U32
    }
}

fn coerce_expr(expr: BlockExpr, from: ScalarType, to: ScalarType) -> anyhow::Result<BlockExpr> {
    if from == to {
        return Ok(expr);
    }
    ensure!(
        from != ScalarType::Bool && to != ScalarType::Bool,
        "cannot implicitly cast between {from:?} and {to:?}"
    );
    // Cleanly re-type constant literals without wrapping in redundant casts.
    match (&expr, to) {
        (BlockExpr::UIntLit(n, _), ScalarType::F32) => return Ok(f32_lit(*n as f32)),
        (BlockExpr::IntLit(n, _), ScalarType::F32) => return Ok(f32_lit(*n as f32)),
        (BlockExpr::UIntLit(n, _), ScalarType::I32) => {
            return Ok(i32_lit((*n as u32).cast_signed()));
        }
        (BlockExpr::UIntLit(n, _), ScalarType::I64) => {
            return Ok(BlockExpr::IntLit((*n).cast_signed(), ScalarType::I64));
        }
        (BlockExpr::UIntLit(n, _), ScalarType::U64) => return Ok(BlockExpr::u64_lit(*n)),
        _ => {}
    }
    Ok(expr.cast(to))
}

fn coerce_to_u64_index(expr: BlockExpr, ty: ScalarType) -> anyhow::Result<BlockExpr> {
    ensure!(
        ty.is_int(),
        "buffer index must have an integer type, got {ty:?}"
    );
    coerce_expr(expr, ty, ScalarType::U64)
}

// ============================================================================
// Reduction Analysis & Column-Dependency Helpers
// ============================================================================

fn count_reductions_stmts(stmts: &[ScalarStmt]) -> usize {
    stmts.iter().map(count_reductions_stmt).sum()
}

fn count_reductions_stmt(stmt: &ScalarStmt) -> usize {
    match stmt {
        ScalarStmt::Let { expr, .. }
        | ScalarStmt::LetMut { expr, .. }
        | ScalarStmt::Assign { expr, .. } => count_reductions_expr(expr),
        ScalarStmt::Store { index, value, .. } | ScalarStmt::AtomicAdd { index, value, .. } => {
            count_reductions_index(index) + count_reductions_expr(value)
        }
        ScalarStmt::If {
            cond,
            then_stmts,
            else_stmts,
        } => {
            count_reductions_expr(cond)
                + count_reductions_stmts(then_stmts)
                + count_reductions_stmts(else_stmts)
        }
        ScalarStmt::Once { body } | ScalarStmt::For { body, .. } => count_reductions_stmts(body),
    }
}

fn count_reductions_index(index: &ScalarIndex) -> usize {
    match index {
        ScalarIndex::Idx1(e) => count_reductions_expr(e),
        ScalarIndex::Idx2(r, c) => count_reductions_expr(r) + count_reductions_expr(c),
    }
}

fn count_reductions_expr(expr: &ScalarExpr) -> usize {
    match expr {
        ScalarExpr::Float(_) | ScalarExpr::Int(_) | ScalarExpr::Bool(_) | ScalarExpr::Var(_) => 0,
        ScalarExpr::Load { index, .. } => count_reductions_index(index),
        ScalarExpr::Unary { expr, .. } => count_reductions_expr(expr),
        ScalarExpr::Binary { lhs, rhs, .. } => {
            count_reductions_expr(lhs) + count_reductions_expr(rhs)
        }
        ScalarExpr::Clamp { x, lo, hi } => {
            count_reductions_expr(x) + count_reductions_expr(lo) + count_reductions_expr(hi)
        }
        ScalarExpr::Fma { a, b, c } => {
            count_reductions_expr(a) + count_reductions_expr(b) + count_reductions_expr(c)
        }
        ScalarExpr::Select {
            cond,
            then_val,
            else_val,
        } => {
            count_reductions_expr(cond)
                + count_reductions_expr(then_val)
                + count_reductions_expr(else_val)
        }
        ScalarExpr::Reduce { expr, .. } => 1 + count_reductions_expr(expr),
    }
}

fn hoist_reductions_in_stmt(
    stmt: &mut ScalarStmt,
    cols_bound: &ScalarBound,
    next_id: &mut usize,
    out: &mut Vec<(ScalarReduceOp, ScalarExpr, String)>,
) {
    match stmt {
        ScalarStmt::Let { expr, .. }
        | ScalarStmt::LetMut { expr, .. }
        | ScalarStmt::Assign { expr, .. } => {
            hoist_reductions_in_expr(expr, cols_bound, next_id, out);
        }
        ScalarStmt::Store { index, value, .. } | ScalarStmt::AtomicAdd { index, value, .. } => {
            hoist_reductions_in_index(index, cols_bound, next_id, out);
            hoist_reductions_in_expr(value, cols_bound, next_id, out);
        }
        ScalarStmt::If {
            cond,
            then_stmts,
            else_stmts,
        } => {
            hoist_reductions_in_expr(cond, cols_bound, next_id, out);
            for s in then_stmts {
                hoist_reductions_in_stmt(s, cols_bound, next_id, out);
            }
            for s in else_stmts {
                hoist_reductions_in_stmt(s, cols_bound, next_id, out);
            }
        }
        ScalarStmt::Once { body } | ScalarStmt::For { body, .. } => {
            for s in body {
                hoist_reductions_in_stmt(s, cols_bound, next_id, out);
            }
        }
    }
}

fn hoist_reductions_in_index(
    index: &mut ScalarIndex,
    cols_bound: &ScalarBound,
    next_id: &mut usize,
    out: &mut Vec<(ScalarReduceOp, ScalarExpr, String)>,
) {
    match index {
        ScalarIndex::Idx1(e) => hoist_reductions_in_expr(e, cols_bound, next_id, out),
        ScalarIndex::Idx2(r, c) => {
            hoist_reductions_in_expr(r, cols_bound, next_id, out);
            hoist_reductions_in_expr(c, cols_bound, next_id, out);
        }
    }
}

fn hoist_reductions_in_expr(
    expr: &mut ScalarExpr,
    cols_bound: &ScalarBound,
    next_id: &mut usize,
    out: &mut Vec<(ScalarReduceOp, ScalarExpr, String)>,
) {
    match expr {
        ScalarExpr::Float(_) | ScalarExpr::Int(_) | ScalarExpr::Bool(_) | ScalarExpr::Var(_) => {}
        ScalarExpr::Load { index, .. } => {
            hoist_reductions_in_index(index, cols_bound, next_id, out);
        }
        ScalarExpr::Unary { expr: inner, .. } => {
            hoist_reductions_in_expr(inner, cols_bound, next_id, out);
        }
        ScalarExpr::Binary { lhs, rhs, .. } => {
            hoist_reductions_in_expr(lhs, cols_bound, next_id, out);
            hoist_reductions_in_expr(rhs, cols_bound, next_id, out);
        }
        ScalarExpr::Clamp { x, lo, hi } => {
            hoist_reductions_in_expr(x, cols_bound, next_id, out);
            hoist_reductions_in_expr(lo, cols_bound, next_id, out);
            hoist_reductions_in_expr(hi, cols_bound, next_id, out);
        }
        ScalarExpr::Fma { a, b, c } => {
            hoist_reductions_in_expr(a, cols_bound, next_id, out);
            hoist_reductions_in_expr(b, cols_bound, next_id, out);
            hoist_reductions_in_expr(c, cols_bound, next_id, out);
        }
        ScalarExpr::Select {
            cond,
            then_val,
            else_val,
        } => {
            hoist_reductions_in_expr(cond, cols_bound, next_id, out);
            hoist_reductions_in_expr(then_val, cols_bound, next_id, out);
            hoist_reductions_in_expr(else_val, cols_bound, next_id, out);
        }
        ScalarExpr::Reduce { op, expr: inner } => {
            // Post-order: hoist any nested reduction inside `inner` first.
            hoist_reductions_in_expr(inner, cols_bound, next_id, out);
            let id = *next_id;
            *next_id += 1;
            let red_name = format!("l_red_{id}");
            let op_copy = *op;
            let arg_expr = inner.as_ref().clone();
            out.push((op_copy, arg_expr, red_name.clone()));
            *expr = if op_copy == ScalarReduceOp::Mean {
                ScalarExpr::Binary {
                    op: ScalarBinaryOp::Div,
                    lhs: Box::new(ScalarExpr::Var(red_name)),
                    rhs: Box::new(cols_bound.to_scalar_expr()),
                }
            } else {
                ScalarExpr::Var(red_name)
            };
        }
    }
}

fn index_depends_on_col(
    index: &ScalarIndex,
    col_var: &str,
    col_def_names: &HashSet<String>,
) -> bool {
    match index {
        ScalarIndex::Idx1(e) => expr_depends_on_col(e, col_var, col_def_names),
        ScalarIndex::Idx2(r, c) => {
            expr_depends_on_col(r, col_var, col_def_names)
                || expr_depends_on_col(c, col_var, col_def_names)
        }
    }
}

fn expr_depends_on_col(expr: &ScalarExpr, col_var: &str, col_def_names: &HashSet<String>) -> bool {
    match expr {
        ScalarExpr::Float(_) | ScalarExpr::Int(_) | ScalarExpr::Bool(_) => false,
        ScalarExpr::Var(v) => v == col_var || col_def_names.contains(v),
        ScalarExpr::Load { index, .. } => index_depends_on_col(index, col_var, col_def_names),
        ScalarExpr::Unary { expr, .. } | ScalarExpr::Reduce { expr, .. } => {
            expr_depends_on_col(expr, col_var, col_def_names)
        }
        ScalarExpr::Binary { lhs, rhs, .. } => {
            expr_depends_on_col(lhs, col_var, col_def_names)
                || expr_depends_on_col(rhs, col_var, col_def_names)
        }
        ScalarExpr::Clamp { x, lo, hi } => {
            expr_depends_on_col(x, col_var, col_def_names)
                || expr_depends_on_col(lo, col_var, col_def_names)
                || expr_depends_on_col(hi, col_var, col_def_names)
        }
        ScalarExpr::Fma { a, b, c } => {
            expr_depends_on_col(a, col_var, col_def_names)
                || expr_depends_on_col(b, col_var, col_def_names)
                || expr_depends_on_col(c, col_var, col_def_names)
        }
        ScalarExpr::Select {
            cond,
            then_val,
            else_val,
        } => {
            expr_depends_on_col(cond, col_var, col_def_names)
                || expr_depends_on_col(then_val, col_var, col_def_names)
                || expr_depends_on_col(else_val, col_var, col_def_names)
        }
    }
}

fn collect_free_vars_expr(expr: &ScalarExpr, out: &mut HashSet<String>) {
    match expr {
        ScalarExpr::Float(_) | ScalarExpr::Int(_) | ScalarExpr::Bool(_) => {}
        ScalarExpr::Var(v) => {
            out.insert(v.clone());
        }
        ScalarExpr::Load { index, .. } => collect_free_vars_index(index, out),
        ScalarExpr::Unary { expr, .. } | ScalarExpr::Reduce { expr, .. } => {
            collect_free_vars_expr(expr, out);
        }
        ScalarExpr::Binary { lhs, rhs, .. } => {
            collect_free_vars_expr(lhs, out);
            collect_free_vars_expr(rhs, out);
        }
        ScalarExpr::Clamp { x, lo, hi } => {
            collect_free_vars_expr(x, out);
            collect_free_vars_expr(lo, out);
            collect_free_vars_expr(hi, out);
        }
        ScalarExpr::Fma { a, b, c } => {
            collect_free_vars_expr(a, out);
            collect_free_vars_expr(b, out);
            collect_free_vars_expr(c, out);
        }
        ScalarExpr::Select {
            cond,
            then_val,
            else_val,
        } => {
            collect_free_vars_expr(cond, out);
            collect_free_vars_expr(then_val, out);
            collect_free_vars_expr(else_val, out);
        }
    }
}

fn collect_free_vars_index(index: &ScalarIndex, out: &mut HashSet<String>) {
    match index {
        ScalarIndex::Idx1(e) => collect_free_vars_expr(e, out),
        ScalarIndex::Idx2(r, c) => {
            collect_free_vars_expr(r, out);
            collect_free_vars_expr(c, out);
        }
    }
}

fn collect_free_vars_stmts(stmts: &[ScalarStmt], out: &mut HashSet<String>) {
    for stmt in stmts {
        match stmt {
            ScalarStmt::Let { expr, .. } | ScalarStmt::LetMut { expr, .. } => {
                collect_free_vars_expr(expr, out);
            }
            ScalarStmt::Assign { name, expr } => {
                out.insert(name.clone());
                collect_free_vars_expr(expr, out);
            }
            ScalarStmt::Store { index, value, .. } | ScalarStmt::AtomicAdd { index, value, .. } => {
                collect_free_vars_index(index, out);
                collect_free_vars_expr(value, out);
            }
            ScalarStmt::If {
                cond,
                then_stmts,
                else_stmts,
            } => {
                collect_free_vars_expr(cond, out);
                collect_free_vars_stmts(then_stmts, out);
                collect_free_vars_stmts(else_stmts, out);
            }
            ScalarStmt::Once { body } => {
                collect_free_vars_stmts(body, out);
            }
            ScalarStmt::For { bound, body, .. } => {
                match bound {
                    ScalarBound::Param(p) => {
                        out.insert(p.clone());
                    }
                    ScalarBound::Expr(e) => collect_free_vars_expr(e, out),
                    ScalarBound::Lit(_) | ScalarBound::GridX | ScalarBound::GridY => {}
                }
                collect_free_vars_stmts(body, out);
            }
        }
    }
}

#[derive(Clone)]
struct ColDefEntry {
    targets: Vec<String>,
    stmt: ScalarStmt,
}

fn collect_mutated_vars_stmt(stmt: &ScalarStmt, out: &mut Vec<String>) {
    match stmt {
        ScalarStmt::Assign { name, .. } => {
            if !out.contains(name) {
                out.push(name.clone());
            }
        }
        ScalarStmt::If {
            then_stmts,
            else_stmts,
            ..
        } => {
            for s in then_stmts {
                collect_mutated_vars_stmt(s, out);
            }
            for s in else_stmts {
                collect_mutated_vars_stmt(s, out);
            }
        }
        ScalarStmt::For { body, .. } | ScalarStmt::Once { body } => {
            for s in body {
                collect_mutated_vars_stmt(s, out);
            }
        }
        ScalarStmt::Let { .. }
        | ScalarStmt::LetMut { .. }
        | ScalarStmt::Store { .. }
        | ScalarStmt::AtomicAdd { .. } => {}
    }
}

fn is_pure_col_mutating_stmt(stmt: &ScalarStmt, col_def_names: &HashSet<String>) -> bool {
    let mut written = HashSet::new();
    collect_written_bufs_stmt(stmt, &mut written);
    if !written.is_empty() {
        return false;
    }
    let mut mutated = Vec::new();
    collect_mutated_vars_stmt(stmt, &mut mutated);
    mutated.iter().any(|v| col_def_names.contains(v))
}

fn collect_loaded_bufs_stmt(stmt: &ScalarStmt, out: &mut HashSet<String>) {
    match stmt {
        ScalarStmt::Let { expr, .. }
        | ScalarStmt::LetMut { expr, .. }
        | ScalarStmt::Assign { expr, .. } => collect_loaded_bufs_expr(expr, out),
        ScalarStmt::Store { index, value, .. } | ScalarStmt::AtomicAdd { index, value, .. } => {
            match index {
                ScalarIndex::Idx1(e) => collect_loaded_bufs_expr(e, out),
                ScalarIndex::Idx2(r, c) => {
                    collect_loaded_bufs_expr(r, out);
                    collect_loaded_bufs_expr(c, out);
                }
            }
            collect_loaded_bufs_expr(value, out);
        }
        ScalarStmt::If {
            cond,
            then_stmts,
            else_stmts,
        } => {
            collect_loaded_bufs_expr(cond, out);
            for s in then_stmts {
                collect_loaded_bufs_stmt(s, out);
            }
            for s in else_stmts {
                collect_loaded_bufs_stmt(s, out);
            }
        }
        ScalarStmt::For { bound, body, .. } => {
            if let ScalarBound::Expr(e) = bound {
                collect_loaded_bufs_expr(e, out);
            }
            for s in body {
                collect_loaded_bufs_stmt(s, out);
            }
        }
        ScalarStmt::Once { body } => {
            for s in body {
                collect_loaded_bufs_stmt(s, out);
            }
        }
    }
}

fn resolve_transitive_col_defs(
    initial_vars: HashSet<String>,
    col_defs: &[ColDefEntry],
) -> Vec<ColDefEntry> {
    let mut needed_names = initial_vars;
    let mut keep = vec![false; col_defs.len()];
    for idx in (0..col_defs.len()).rev() {
        let entry = &col_defs[idx];
        if entry.targets.iter().any(|t| needed_names.contains(t)) {
            keep[idx] = true;
            collect_free_vars_stmts(std::slice::from_ref(&entry.stmt), &mut needed_names);
        }
    }
    col_defs
        .iter()
        .enumerate()
        .filter(|&(i, _)| keep[i])
        .map(|(_, def)| def.clone())
        .collect()
}

fn collect_loaded_bufs_expr(expr: &ScalarExpr, out: &mut HashSet<String>) {
    match expr {
        ScalarExpr::Float(_) | ScalarExpr::Int(_) | ScalarExpr::Bool(_) | ScalarExpr::Var(_) => {}
        ScalarExpr::Load { buf, index } => {
            out.insert(buf.clone());
            match index {
                ScalarIndex::Idx1(e) => collect_loaded_bufs_expr(e, out),
                ScalarIndex::Idx2(r, c) => {
                    collect_loaded_bufs_expr(r, out);
                    collect_loaded_bufs_expr(c, out);
                }
            }
        }
        ScalarExpr::Unary { expr, .. } | ScalarExpr::Reduce { expr, .. } => {
            collect_loaded_bufs_expr(expr, out);
        }
        ScalarExpr::Binary { lhs, rhs, .. } => {
            collect_loaded_bufs_expr(lhs, out);
            collect_loaded_bufs_expr(rhs, out);
        }
        ScalarExpr::Clamp { x, lo, hi } => {
            collect_loaded_bufs_expr(x, out);
            collect_loaded_bufs_expr(lo, out);
            collect_loaded_bufs_expr(hi, out);
        }
        ScalarExpr::Fma { a, b, c } => {
            collect_loaded_bufs_expr(a, out);
            collect_loaded_bufs_expr(b, out);
            collect_loaded_bufs_expr(c, out);
        }
        ScalarExpr::Select {
            cond,
            then_val,
            else_val,
        } => {
            collect_loaded_bufs_expr(cond, out);
            collect_loaded_bufs_expr(then_val, out);
            collect_loaded_bufs_expr(else_val, out);
        }
    }
}

fn collect_written_bufs_stmt(stmt: &ScalarStmt, out: &mut HashSet<String>) {
    match stmt {
        ScalarStmt::Store { buf, .. } | ScalarStmt::AtomicAdd { buf, .. } => {
            out.insert(buf.clone());
        }
        ScalarStmt::If {
            then_stmts,
            else_stmts,
            ..
        } => {
            for s in then_stmts {
                collect_written_bufs_stmt(s, out);
            }
            for s in else_stmts {
                collect_written_bufs_stmt(s, out);
            }
        }
        ScalarStmt::Once { body } | ScalarStmt::For { body, .. } => {
            for s in body {
                collect_written_bufs_stmt(s, out);
            }
        }
        ScalarStmt::Let { .. } | ScalarStmt::LetMut { .. } | ScalarStmt::Assign { .. } => {}
    }
}

fn mark_stale_col_defs_for_writes(
    col_defs: &[ColDefEntry],
    written_bufs: &HashSet<String>,
    stale: &mut HashSet<String>,
) {
    if written_bufs.is_empty() {
        return;
    }
    for entry in col_defs {
        let mut loaded = HashSet::new();
        collect_loaded_bufs_stmt(&entry.stmt, &mut loaded);
        let mut vars = HashSet::new();
        collect_free_vars_stmts(std::slice::from_ref(&entry.stmt), &mut vars);
        if loaded.iter().any(|b| written_bufs.contains(b)) || vars.iter().any(|v| stale.contains(v))
        {
            for name in &entry.targets {
                stale.insert(name.clone());
            }
        }
    }
}

fn check_not_stale(needed: &[ColDefEntry], stale: &HashSet<String>) -> anyhow::Result<()> {
    for entry in needed {
        for name in &entry.targets {
            if stale.contains(name) {
                bail!(
                    "column binding `{name}` depends on a buffer mutated by an earlier pass in `reduce_rows`; reload from the mutated buffer (e.g. `let v = buf[r, c];`) after storing"
                );
            }
        }
    }
    Ok(())
}

fn collect_needed_col_defs_expr(expr: &ScalarExpr, col_defs: &[ColDefEntry]) -> Vec<ColDefEntry> {
    let mut vars = HashSet::new();
    collect_free_vars_expr(expr, &mut vars);
    resolve_transitive_col_defs(vars, col_defs)
}

fn collect_needed_col_defs_stmts(
    stmts: &[ScalarStmt],
    col_defs: &[ColDefEntry],
) -> Vec<ColDefEntry> {
    let mut vars = HashSet::new();
    collect_free_vars_stmts(stmts, &mut vars);
    resolve_transitive_col_defs(vars, col_defs)
}

#[cfg(all(
    test,
    feature = "backend-cuda",
    feature = "backend-metal",
    feature = "backend-vulkan",
    feature = "backend-keel"
))]
mod tests {
    use crate::{
        dsl::{
            EvalPrecision, EvalScalar, KernelBody, TargetArch, emit_block_kernel_cuda,
            emit_block_kernel_keel, emit_block_kernel_metal, emit_block_kernel_vulkan,
            eval_block_ir,
            lowered_verifier::{LoweredBackend, verify_lowered_source},
            scalar_codec::{bf16_to_f64, f16_to_f64, f64_to_bf16, f64_to_f16},
            try_lower_to_block_ir,
        },
        lang::{format_lam as format_program, parse_lam_single},
    };

    const CUSTOM_GEGLU_LAM: &str = r"
#[doc(&quot;Custom inline GeGLU: y = gelu(gate) * up.&quot;)]
kernel custom_geglu_bf16(
    act gate: bf16,
    act up: bf16,
    out y: bf16,
    param n_elems: u32,
) {
    map idx in 0..n_elems {
        let g = gate[idx];
        let u = up[idx];
        y[idx] = gelu(g) * u;
    }
}
";

    const CUSTOM_SOFTCAP_LAM: &str = r"
kernel custom_softcap_tanh_f32(
    act x: f32,
    out y: f32,
    param n_elems: u32,
    param cap: f32,
) {
    map idx in 0..n_elems {
        y[idx] = cap * tanh(x[idx] / cap);
    }
}
";

    const CUSTOM_MOD_BIAS_LAM: &str = r"
kernel custom_mod_bias_bf16(
    act x: bf16,
    weight bias: bf16,
    out y: bf16,
    param n_elems: u32,
    param d: u32,
) {
    map idx in 0..n_elems {
        y[idx] = x[idx] + bias[idx % d];
    }
}
";

    const CUSTOM_RMSNORM_LAM: &str = r"
kernel custom_rmsnorm_bf16(
    act x: bf16,
    weight w: bf16,
    out y: bf16,
    param eps: f32,
    param cols: u32,
    param rows: u32,
) {
    reduce_rows r in 0..rows, c in 0..cols {
        let x_val = x[r, c];
        let mean_sq = sum(x_val * x_val) / cols;
        let inv = rsqrt(mean_sq + eps);
        y[r, c] = x_val * inv * w[c];
    }
}
";

    const CUSTOM_SOFTMAX_LAM: &str = r"
kernel custom_softmax_f32(
    act x: f32,
    out y: f32,
    param rows: u32,
    param cols: u32,
) {
    reduce_rows r in 0..rows, c in 0..cols {
        let v = x[r, c];
        let m = max(v);
        let e = exp(v - m);
        let s = sum(e);
        y[r, c] = e / s;
    }
}
";

    const CUSTOM_ROW_SUM_LAM: &str = r"
kernel custom_row_sum_bf16(
    act x: bf16,
    out row_out: f32,
    param rows: u32,
    param cols: u32,
) {
    reduce_rows r in 0..rows, c in 0..cols {
        row_out[r] = sum(x[r, c]);
    }
}
";

    const CUSTOM_F16_SCALE_LAM: &str = r"
kernel custom_f16_scale_clamp(
    act x: f16,
    out y: f16,
    param n_elems: u32,
    param scale: f32,
) {
    map idx in 0..n_elems {
        y[idx] = clamp(x[idx] * scale, -2.0, 2.0);
    }
}
";

    fn decode_lam(s: &str) -> String {
        s.replace("&quot;", "\"")
    }

    fn bf16_bytes(vals: &[u16]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn bytes_to_u16(bytes: &[u8]) -> Vec<u16> {
        bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| u16::from_le_bytes(*c))
            .collect()
    }

    fn f32_bytes(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn bytes_to_f32(bytes: &[u8]) -> Vec<f32> {
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect()
    }

    #[test]
    fn scalar_kernels_roundtrip_fmt_verify_and_emit_all_backends() {
        let samples = [
            decode_lam(CUSTOM_GEGLU_LAM),
            CUSTOM_SOFTCAP_LAM.to_owned(),
            CUSTOM_MOD_BIAS_LAM.to_owned(),
            CUSTOM_RMSNORM_LAM.to_owned(),
            CUSTOM_SOFTMAX_LAM.to_owned(),
            CUSTOM_ROW_SUM_LAM.to_owned(),
            CUSTOM_F16_SCALE_LAM.to_owned(),
        ];

        for src in &samples {
            let prog = parse_lam_single(src).unwrap_or_else(|e| panic!("parse failed: {e}\n{src}"));
            assert!(
                matches!(prog.body, KernelBody::ScalarKernel(_)),
                "expected ScalarKernel for `{}`",
                prog.name
            );

            // 1. Format round-trip idempotency
            let fmt1 = format_program(&prog);
            let prog2 = parse_lam_single(&fmt1)
                .unwrap_or_else(|e| panic!("re-parse failed for `{}`: {e}\n{fmt1}", prog.name));
            assert_eq!(prog, prog2, "AST mismatch after format for `{}`", prog.name);
            let fmt2 = format_program(&prog2);
            assert_eq!(
                fmt1, fmt2,
                "laminar fmt is not idempotent for `{}`",
                prog.name
            );

            // 2. All 4 BlockIr verification passes
            let (kernel, report) = try_lower_to_block_ir(&prog)
                .unwrap_or_else(|| panic!("ScalarKernel `{}` returned None", prog.name))
                .unwrap_or_else(|e| panic!("BlockIr passes failed for `{}`: {e:#}", prog.name));
            assert_eq!(report.verified_backends.len(), 4);

            // 3. Emit CUDA, Metal, Vulkan, Keel, and Level Zero
            let mut cu = String::new();
            emit_block_kernel_cuda(&mut cu, &kernel, false, false);
            assert!(cu.contains(&format!("void {}(", kernel.name)));
            let cu_rep = verify_lowered_source(LoweredBackend::Cuda, &kernel.name, &cu);
            assert!(
                cu_rep.passed,
                "CUDA lowered verifier failed for `{}`: {:?}",
                kernel.name, cu_rep.hazards
            );

            let mut msl = String::new();
            emit_block_kernel_metal(&mut msl, &kernel);
            assert!(msl.contains(&format!("kernel void {}(", kernel.name)));
            let msl_rep = verify_lowered_source(LoweredBackend::Metal, &kernel.name, &msl);
            assert!(
                msl_rep.passed,
                "Metal lowered verifier failed for `{}`: {:?}",
                kernel.name, msl_rep.hazards
            );

            let mut vk = String::new();
            emit_block_kernel_vulkan(&mut vk, &kernel);
            assert!(vk.contains("#version 460"));
            let vk_rep = verify_lowered_source(LoweredBackend::Vulkan, &kernel.name, &vk);
            assert!(
                vk_rep.passed,
                "Vulkan lowered verifier failed for `{}`: {:?}",
                kernel.name, vk_rep.hazards
            );

            let keel = emit_block_kernel_keel(&kernel, &report);
            assert!(keel.contains(&format!("func @{}(", kernel.name)));
            assert!(keel.contains(&format!("func @{}_thunk(", kernel.name)));

            let l0 = prog
                .adapted_for(TargetArch::LevelZero)
                .emit(TargetArch::LevelZero)
                .unwrap_or_else(|e| panic!("LevelZero emit failed for `{}`: {e:#}", prog.name));
            assert!(l0.source.contains(&format!("kernel void {}(", prog.name)));
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "Verifies 5 diverse custom inline .lam scalar kernels (GeGLU, mod-bias, 2-pass Softmax, row_sum, F16 clamp) against F64 and analytical references."
    )]
    fn scalar_kernels_eval_f32_vs_automatic_fp64_oracle_and_analytical_refs() {
        // 1. Custom GeGLU (BF16)
        {
            let prog = parse_lam_single(&decode_lam(CUSTOM_GEGLU_LAM)).unwrap();
            let (kernel, _) = try_lower_to_block_ir(&prog).unwrap().unwrap();
            let n = 313usize;
            let gate: Vec<u16> = (0..n)
                .map(|i| f64_to_bf16(((i as f64) * 0.17).sin() * 3.0))
                .collect();
            let up: Vec<u16> = (0..n)
                .map(|i| f64_to_bf16(((i as f64) * 0.13 + 0.4).cos() * 2.5))
                .collect();
            let mut g_b = bf16_bytes(&gate);
            let mut u_b = bf16_bytes(&up);
            let mut y_f32 = vec![0u8; n * 2];
            let mut y_f64 = vec![0u8; n * 2];
            let scalars = [EvalScalar::U32(n as u32)];
            let grid = [(n as u32).div_ceil(256), 1, 1];
            let block = [256, 1, 1];
            eval_block_ir(
                &kernel,
                &mut [&mut g_b, &mut u_b, &mut y_f32],
                &scalars,
                grid,
                block,
                EvalPrecision::F32,
            )
            .unwrap();
            eval_block_ir(
                &kernel,
                &mut [&mut g_b, &mut u_b, &mut y_f64],
                &scalars,
                grid,
                block,
                EvalPrecision::F64,
            )
            .unwrap();
            let out32 = bytes_to_u16(&y_f32);
            let out64 = bytes_to_u16(&y_f64);
            for i in 0..n {
                let g = bf16_to_f64(gate[i]);
                let u = bf16_to_f64(up[i]);
                let gelu = 0.5 * g * (1.0 + (0.797_884_560_8 * (g + 0.044_715 * g * g * g)).tanh());
                let expected = bf16_to_f64(f64_to_bf16(gelu * u));
                assert!(
                    (bf16_to_f64(out32[i]) - bf16_to_f64(out64[i])).abs() <= 0.02,
                    "geglu f32 vs f64 mismatch at {i}"
                );
                assert!(
                    (bf16_to_f64(out64[i]) - expected).abs() <= 0.02,
                    "geglu f64 vs analytical mismatch at {i}"
                );
            }
        }

        // 2. Custom modulo bias (`bias[idx % d]`, BF16)
        {
            let prog = parse_lam_single(CUSTOM_MOD_BIAS_LAM).unwrap();
            let (kernel, _) = try_lower_to_block_ir(&prog).unwrap().unwrap();
            let rows = 5usize;
            let d = 37usize;
            let n = rows * d;
            let x: Vec<u16> = (0..n)
                .map(|i| f64_to_bf16(((i as f64) * 0.11).sin()))
                .collect();
            let bias: Vec<u16> = (0..d)
                .map(|i| f64_to_bf16(((i as f64) * 0.23).cos() * 0.5))
                .collect();
            let mut x_b = bf16_bytes(&x);
            let mut b_b = bf16_bytes(&bias);
            let mut y_f32 = vec![0u8; n * 2];
            eval_block_ir(
                &kernel,
                &mut [&mut x_b, &mut b_b, &mut y_f32],
                &[EvalScalar::U32(n as u32), EvalScalar::U32(d as u32)],
                [(n as u32).div_ceil(256), 1, 1],
                [256, 1, 1],
                EvalPrecision::F32,
            )
            .unwrap();
            let out = bytes_to_u16(&y_f32);
            for i in 0..n {
                let expected =
                    bf16_to_f64(f64_to_bf16(bf16_to_f64(x[i]) + bf16_to_f64(bias[i % d])));
                assert!((bf16_to_f64(out[i]) - expected).abs() <= 1e-3);
            }
        }

        // 3. Custom 2-pass Softmax (`max` + `sum(exp(v - m))`, F32)
        {
            let prog = parse_lam_single(CUSTOM_SOFTMAX_LAM).unwrap();
            let (kernel, _) = try_lower_to_block_ir(&prog).unwrap().unwrap();
            let rows = 4usize;
            let cols = 300usize;
            let x: Vec<f32> = (0..rows * cols)
                .map(|i| ((i as f32) * 0.19).sin() * 4.0)
                .collect();
            let mut x_b = f32_bytes(&x);
            let mut y_f32 = vec![0u8; rows * cols * 4];
            let mut y_f64 = vec![0u8; rows * cols * 4];
            let scalars = [EvalScalar::U32(rows as u32), EvalScalar::U32(cols as u32)];
            eval_block_ir(
                &kernel,
                &mut [&mut x_b, &mut y_f32],
                &scalars,
                [rows as u32, 1, 1],
                [256, 1, 1],
                EvalPrecision::F32,
            )
            .unwrap();
            eval_block_ir(
                &kernel,
                &mut [&mut x_b, &mut y_f64],
                &scalars,
                [rows as u32, 1, 1],
                [256, 1, 1],
                EvalPrecision::F64,
            )
            .unwrap();
            let out32 = bytes_to_f32(&y_f32);
            let out64 = bytes_to_f32(&y_f64);
            for r in 0..rows {
                let slice = &x[r * cols..(r + 1) * cols];
                let m = slice.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let sum: f64 = slice.iter().map(|&v| f64::from(v - m).exp()).sum();
                let mut row_sum = 0.0_f64;
                for c in 0..cols {
                    let expected = f64::from(slice[c] - m).exp() / sum;
                    let v32 = f64::from(out32[r * cols + c]);
                    let v64 = f64::from(out64[r * cols + c]);
                    row_sum += v32;
                    assert!(
                        (v32 - expected).abs() < 1e-5,
                        "softmax mismatch at ({r},{c})"
                    );
                    assert!((v32 - v64).abs() < 1e-5);
                }
                assert!((row_sum - 1.0).abs() < 1e-5);
            }
        }

        // 4. Custom row_sum (`row_out[r] = sum(x[r, c])`, thread-0 single-writer store)
        {
            let prog = parse_lam_single(CUSTOM_ROW_SUM_LAM).unwrap();
            let (kernel, _) = try_lower_to_block_ir(&prog).unwrap().unwrap();
            let rows = 3usize;
            let cols = 277usize;
            let x: Vec<u16> = (0..rows * cols)
                .map(|i| f64_to_bf16(((i as f64) * 0.07).sin()))
                .collect();
            let mut x_b = bf16_bytes(&x);
            let mut out_b = vec![0u8; rows * 4];
            eval_block_ir(
                &kernel,
                &mut [&mut x_b, &mut out_b],
                &[EvalScalar::U32(rows as u32), EvalScalar::U32(cols as u32)],
                [rows as u32, 1, 1],
                [256, 1, 1],
                EvalPrecision::F64,
            )
            .unwrap();
            let got = bytes_to_f32(&out_b);
            for r in 0..rows {
                let expected: f64 = (0..cols).map(|c| bf16_to_f64(x[r * cols + c])).sum();
                assert!(
                    (f64::from(got[r]) - expected).abs() < 1e-4,
                    "row_sum mismatch at row {r}: got={} expected={expected}",
                    got[r]
                );
            }
        }

        // 5. F16 automatic promotion + clamp
        {
            let prog = parse_lam_single(CUSTOM_F16_SCALE_LAM).unwrap();
            let (kernel, _) = try_lower_to_block_ir(&prog).unwrap().unwrap();
            let n = 129usize;
            let x: Vec<u16> = (0..n)
                .map(|i| f64_to_f16(((i as f64) * 0.21).sin() * 3.0))
                .collect();
            let mut x_b = bf16_bytes(&x);
            let mut y_b = vec![0u8; n * 2];
            eval_block_ir(
                &kernel,
                &mut [&mut x_b, &mut y_b],
                &[EvalScalar::U32(n as u32), EvalScalar::F32(1.5)],
                [(n as u32).div_ceil(256), 1, 1],
                [256, 1, 1],
                EvalPrecision::F32,
            )
            .unwrap();
            let got = bytes_to_u16(&y_b);
            for i in 0..n {
                let expected = (f16_to_f64(x[i]) * 1.5).clamp(-2.0, 2.0);
                assert!((f16_to_f64(got[i]) - expected).abs() <= 5e-3);
            }
        }
    }

    #[test]
    fn scalar_kernel_validation_rejects_illegal_constructs() {
        // Reduction inside `map` is illegal.
        let bad_reduce = r"
kernel bad_map_reduce(act x: bf16, out y: bf16, param n: u32) {
    map i in 0..n {
        y[i] = sum(x[i]);
    }
}
";
        let prog = parse_lam_single(bad_reduce).unwrap();
        assert!(try_lower_to_block_ir(&prog).unwrap().is_err());

        // Writing to read-only `act` buffer is illegal.
        let bad_ro = r"
kernel bad_ro_write(act x: bf16, param n: u32) {
    map i in 0..n {
        x[i] = x[i] + 1.0;
    }
}
";
        let prog = parse_lam_single(bad_ro).unwrap();
        assert!(try_lower_to_block_ir(&prog).unwrap().is_err());

        // `grid_rows` with a warp per row would run rows past the grid.
        let grid_rows = |reduce: &str| {
            let src = format!(
                "kernel k(act x: bf16, out y: bf16) {{ schedule {{ threads: 64{reduce} }} \
                 reduce_rows r in 0..grid_rows, c in 0..64 {{ y[r, c] = x[r, c]; }} }}"
            );
            try_lower_to_block_ir(&parse_lam_single(&src).unwrap()).unwrap()
        };
        assert!(grid_rows("").is_err());
        assert!(grid_rows(", reduce: warp").is_err());
        assert!(grid_rows(", reduce: block").is_ok());

        // 2D indexing inside `map` is illegal.
        let bad_2d = r"
kernel bad_2d(act x: bf16, out y: bf16, param n: u32) {
    map i in 0..n {
        y[i] = x[0, i];
    }
}
";
        let prog = parse_lam_single(bad_2d).unwrap();
        assert!(try_lower_to_block_ir(&prog).unwrap().is_err());

        // Assigning to an immutable `let` binding is illegal.
        let bad_immut = r"
kernel bad_immut(act x: f32, out y: f32, param n: u32) {
    map i in 0..n {
        let a = x[i];
        a = a + 1.0;
        y[i] = a;
    }
}
";
        let prog = parse_lam_single(bad_immut).unwrap();
        assert!(try_lower_to_block_ir(&prog).unwrap().is_err());

        // CTA reduction inside an inner `for` loop is illegal.
        let bad_for_reduce = r"
kernel bad_for_reduce(act x: f32, out y: f32, param rows: u32, param cols: u32) {
    reduce_rows r in 0..rows, c in 0..cols {
        for k in 0..3 {
            let s = sum(x[r, c]);
            y[r, c] = s;
        }
    }
}
";
        let prog = parse_lam_single(bad_for_reduce).unwrap();
        assert!(try_lower_to_block_ir(&prog).unwrap().is_err());
    }

    #[test]
    fn canonical_spatial_lam_kernels_roundtrip_verify_and_emit_all_backends() {
        let progs = crate::dsl::canonical_spatial_programs();
        assert_eq!(progs.len(), 5);
        for prog in &progs {
            assert!(
                matches!(prog.body, KernelBody::ScalarKernel(_)),
                "spatial kernel `{}` must be a ScalarKernel",
                prog.name
            );
            let fmt1 = format_program(prog);
            let reparsed = parse_lam_single(&fmt1).unwrap_or_else(|e| {
                panic!(
                    "re-parse failed for spatial kernel `{}`: {e}\n{fmt1}",
                    prog.name
                )
            });
            assert_eq!(
                prog, &reparsed,
                "AST mismatch after format for `{}`",
                prog.name
            );
            let fmt2 = format_program(&reparsed);
            assert_eq!(fmt1, fmt2, "laminar fmt not idempotent for `{}`", prog.name);

            let (kernel, report) = try_lower_to_block_ir(prog)
                .unwrap_or_else(|| panic!("spatial kernel `{}` did not lower", prog.name))
                .unwrap_or_else(|e| panic!("BlockIr passes failed for `{}`: {e:#}", prog.name));
            assert_eq!(report.verified_backends.len(), 4);

            let mut cu = String::new();
            emit_block_kernel_cuda(&mut cu, &kernel, false, false);
            let cu_rep = verify_lowered_source(LoweredBackend::Cuda, &kernel.name, &cu);
            assert!(
                cu_rep.passed,
                "CUDA verify failed for `{}`: {:?}",
                kernel.name, cu_rep.hazards
            );

            let mut msl = String::new();
            emit_block_kernel_metal(&mut msl, &kernel);
            let msl_rep = verify_lowered_source(LoweredBackend::Metal, &kernel.name, &msl);
            assert!(
                msl_rep.passed,
                "Metal verify failed for `{}`: {:?}",
                kernel.name, msl_rep.hazards
            );

            let mut vk = String::new();
            emit_block_kernel_vulkan(&mut vk, &kernel);
            let vk_rep = verify_lowered_source(LoweredBackend::Vulkan, &kernel.name, &vk);
            assert!(
                vk_rep.passed,
                "Vulkan verify failed for `{}`: {:?}",
                kernel.name, vk_rep.hazards
            );

            let keel = emit_block_kernel_keel(&kernel, &report);
            assert!(keel.contains(&format!("func @{}(", kernel.name)));

            let l0 = prog
                .adapted_for(TargetArch::LevelZero)
                .emit(TargetArch::LevelZero)
                .unwrap_or_else(|e| panic!("LevelZero emit failed for `{}`: {e:#}", prog.name));
            assert!(l0.source.contains(&format!("kernel void {}(", prog.name)));
        }
    }

    #[cfg(feature = "vision")]
    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "Cross-checks conv2d, dwconv2d, and bilinear_resize_add against legacy Vision FP64 references."
    )]
    fn spatial_lam_kernels_match_legacy_vision_fp64_references() {
        use crate::dsl::{
            eval_canonical_block_ir,
            vision::reference_bilinear_upsample_add_f64,
            vision_l0_cnn::{
                L0Activation, L0ResidualMode, reference_conv2d_l0_f64, reference_dwconv3x3_f64,
            },
        };

        // 1. laminar_conv2d_nchw_f32 vs reference_conv2d_l0_f64 (Identity, ReLU, SiLU; stride 1 & 2)
        for (k, s, p, act_mode, l0_act) in [
            (3usize, 1usize, 1usize, 0u32, L0Activation::Identity),
            (3, 1, 1, 1, L0Activation::ReLU),
            (3, 2, 1, 2, L0Activation::SiLU),
            (1, 1, 0, 1, L0Activation::ReLU),
        ] {
            let (c_in, c_out, h_in, w_in) = (4usize, 6usize, 7usize, 9usize);
            let h_out = (h_in + 2 * p - k) / s + 1;
            let w_out = (w_in + 2 * p - k) / s + 1;
            let total_out = c_out * h_out * w_out;
            let input: Vec<f32> = (0..c_in * h_in * w_in)
                .map(|i| ((i as f32) * 0.13 + 0.2).sin() * 1.5)
                .collect();
            let weight: Vec<f32> = (0..c_out * c_in * k * k)
                .map(|i| ((i as f32) * 0.19 - 0.3).cos() * 0.6)
                .collect();
            let bias: Vec<f32> = (0..c_out)
                .map(|i| ((i as f32) * 0.31).sin() * 0.25)
                .collect();

            let expected = reference_conv2d_l0_f64(
                &input,
                &weight,
                &bias,
                None,
                c_in,
                c_out,
                h_in,
                w_in,
                k,
                s,
                p,
                l0_act,
                L0ResidualMode::None,
            )
            .unwrap();

            let mut in_b = f32_bytes(&input);
            let mut w_b = f32_bytes(&weight);
            let mut b_b = f32_bytes(&bias);
            let mut out_b = vec![0u8; total_out * 4];
            let scalars = [
                EvalScalar::U32(total_out as u32),
                EvalScalar::U32(c_in as u32),
                EvalScalar::U32(h_in as u32),
                EvalScalar::U32(w_in as u32),
                EvalScalar::U32(c_out as u32),
                EvalScalar::U32(h_out as u32),
                EvalScalar::U32(w_out as u32),
                EvalScalar::U32(k as u32),
                EvalScalar::U32(k as u32),
                EvalScalar::U32(s as u32),
                EvalScalar::U32(s as u32),
                EvalScalar::U32(p as u32),
                EvalScalar::U32(p as u32),
                EvalScalar::U32(act_mode),
            ];
            eval_canonical_block_ir(
                "laminar_conv2d_nchw_f32",
                &mut [&mut in_b, &mut w_b, &mut b_b, &mut out_b],
                &scalars,
                EvalPrecision::F32,
            )
            .unwrap();
            let got = bytes_to_f32(&out_b);
            let max_err = got
                .iter()
                .zip(expected.iter())
                .map(|(&a, &b)| f64::from((a - b).abs()))
                .fold(0.0_f64, f64::max);
            assert!(
                max_err < 1e-5,
                "conv2d (k={k}, s={s}, p={p}, act={act_mode}) max_err={max_err:.3e} >= 1e-5"
            );
        }

        // 2. laminar_dwconv2d_nchw_f32 vs reference_dwconv3x3_f64 (Identity, ReLU, SiLU)
        for (act_mode, l0_act) in [
            (0u32, L0Activation::Identity),
            (1, L0Activation::ReLU),
            (2, L0Activation::SiLU),
        ] {
            let (channels, h, w) = (8usize, 7usize, 9usize);
            let total_out = channels * h * w;
            let input: Vec<f32> = (0..total_out)
                .map(|i| ((i as f32) * 0.11).sin() * 1.4)
                .collect();
            let weight: Vec<f32> = (0..channels * 9)
                .map(|i| ((i as f32) * 0.23).cos() * 0.7)
                .collect();
            let bias: Vec<f32> = (0..channels)
                .map(|i| ((i as f32) * 0.37).sin() * 0.2)
                .collect();

            let expected = reference_dwconv3x3_f64(
                &input,
                &weight,
                &bias,
                None,
                channels,
                h,
                w,
                l0_act,
                L0ResidualMode::None,
            )
            .unwrap();

            let mut in_b = f32_bytes(&input);
            let mut w_b = f32_bytes(&weight);
            let mut b_b = f32_bytes(&bias);
            let mut out_b = vec![0u8; total_out * 4];
            let scalars = [
                EvalScalar::U32(total_out as u32),
                EvalScalar::U32(channels as u32),
                EvalScalar::U32(h as u32),
                EvalScalar::U32(w as u32),
                EvalScalar::U32(h as u32),
                EvalScalar::U32(w as u32),
                EvalScalar::U32(3),
                EvalScalar::U32(3),
                EvalScalar::U32(1),
                EvalScalar::U32(1),
                EvalScalar::U32(1),
                EvalScalar::U32(1),
                EvalScalar::U32(act_mode),
            ];
            eval_canonical_block_ir(
                "laminar_dwconv2d_nchw_f32",
                &mut [&mut in_b, &mut w_b, &mut b_b, &mut out_b],
                &scalars,
                EvalPrecision::F32,
            )
            .unwrap();
            let got = bytes_to_f32(&out_b);
            let max_err = got
                .iter()
                .zip(expected.iter())
                .map(|(&a, &b)| f64::from((a - b).abs()))
                .fold(0.0_f64, f64::max);
            assert!(
                max_err < 1e-5,
                "dwconv2d (act={act_mode}) max_err={max_err:.3e} >= 1e-5"
            );
        }

        // 3. laminar_bilinear_resize_add_nchw_f32 vs reference_bilinear_upsample_add_f64
        {
            let (batch, channels, h_in, w_in) = (2usize, 4usize, 5usize, 7usize);
            let (h_out, w_out) = (h_in * 2, w_in * 2);
            let total_out = batch * channels * h_out * w_out;
            let low: Vec<f32> = (0..batch * channels * h_in * w_in)
                .map(|i| ((i as f32) * 0.17).sin() * 2.0)
                .collect();
            let lateral: Vec<f32> = (0..total_out)
                .map(|i| ((i as f32) * 0.09 + 0.5).cos() * 0.8)
                .collect();
            let expected =
                reference_bilinear_upsample_add_f64(&low, &lateral, batch, channels, h_in, w_in)
                    .unwrap();

            let mut low_b = f32_bytes(&low);
            let mut lat_b = f32_bytes(&lateral);
            let mut out_b = vec![0u8; total_out * 4];
            let scalars = [
                EvalScalar::U32(total_out as u32),
                EvalScalar::U32(h_in as u32),
                EvalScalar::U32(w_in as u32),
                EvalScalar::U32(h_out as u32),
                EvalScalar::U32(w_out as u32),
                EvalScalar::U32(1),
                EvalScalar::U32(0),
            ];
            eval_canonical_block_ir(
                "laminar_bilinear_resize_add_nchw_f32",
                &mut [&mut low_b, &mut lat_b, &mut out_b],
                &scalars,
                EvalPrecision::F32,
            )
            .unwrap();
            let got = bytes_to_f32(&out_b);
            let max_err = got
                .iter()
                .zip(expected.iter())
                .map(|(&a, &b)| f64::from((a - b).abs()))
                .fold(0.0_f64, f64::max);
            assert!(
                max_err < 1e-5,
                "bilinear_resize_add max_err={max_err:.3e} >= 1e-5"
            );
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "Verifies bitwise operators, signed/unsigned shifts, round_to(bf16/f16), and minimal schedule across all backends."
    )]
    fn bitwise_ops_round_to_and_minimal_schedule_roundtrip_and_eval_exactly() {
        let bit_lam = r"
kernel custom_bitops_u32(
    act a: u32,
    act b: u32,
    out y: u32,
    param n: u32,
) {
    map idx in 0..n {
        let av = a[idx];
        let bv = b[idx];
        let low = av & 255 | (bv & 15) << 8;
        let xored = low ^ bv >> 4;
        if idx & 3 == 0 {
            y[idx] = xored ^ 170;
        } else {
            y[idx] = xored;
        }
    }

    schedule {
        threads: 128,
    }
}
";
        let prog = parse_lam_single(bit_lam).expect("parse custom_bitops_u32");
        let formatted = format_program(&prog);
        assert!(
            formatted.contains("schedule {\n        threads: 128,\n    }"),
            "minimal schedule must format without boilerplate:\n{formatted}"
        );
        assert!(
            !formatted.contains("split_k:") && !formatted.contains("mma:"),
            "minimal schedule must omit default fields:\n{formatted}"
        );
        let reparsed = parse_lam_single(&formatted).expect("reparse custom_bitops_u32");
        assert_eq!(prog, reparsed);

        let (bk, report) = try_lower_to_block_ir(&prog)
            .expect("lower bitops")
            .expect("verify bitops");
        assert_eq!(report.verified_backends.len(), 4);

        let mut cu = String::new();
        emit_block_kernel_cuda(&mut cu, &bk, false, false);
        let mut msl = String::new();
        emit_block_kernel_metal(&mut msl, &bk);
        let mut glsl = String::new();
        emit_block_kernel_vulkan(&mut glsl, &bk);
        let keel = emit_block_kernel_keel(&bk, &report);
        assert!(keel.contains("and ") && keel.contains("xor ") && keel.contains("ushr "));
        assert!(verify_lowered_source(LoweredBackend::Cuda, "custom_bitops_u32", &cu).passed);
        assert!(verify_lowered_source(LoweredBackend::Metal, "custom_bitops_u32", &msl).passed);
        assert!(verify_lowered_source(LoweredBackend::Vulkan, "custom_bitops_u32", &glsl).passed);

        let n = 64u32;
        let a_vals: Vec<u32> = (0..n).map(|i| i.wrapping_mul(2_654_435_761)).collect();
        let b_vals: Vec<u32> = (0..n)
            .map(|i| i.wrapping_mul(2_246_822_519) ^ 0x55AA)
            .collect();
        let mut a_bytes: Vec<u8> = a_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut b_bytes: Vec<u8> = b_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut y_bytes = vec![0u8; (n as usize) * 4];
        eval_block_ir(
            &bk,
            &mut [&mut a_bytes, &mut b_bytes, &mut y_bytes],
            &[EvalScalar::U32(n)],
            [1, 1, 1],
            [128, 1, 1],
            EvalPrecision::F32,
        )
        .expect("eval bitops u32");
        for i in 0..n as usize {
            let av = a_vals[i];
            let bv = b_vals[i];
            let low = (av & 0xff) | ((bv & 0x0f) << 8);
            let mut xored = low ^ (bv >> 4);
            if i.is_multiple_of(4) {
                xored ^= 0xaa;
            }
            let got = u32::from_le_bytes(y_bytes[i * 4..(i + 1) * 4].try_into().unwrap());
            assert_eq!(got, xored, "bitops mismatch at {i}");
        }

        // Signed arithmetic right shift (`i32 >> u32`) must preserve sign bit across Keel & eval_block_ir.
        let sshift_lam = r"
kernel custom_signed_shr(
    act x: i32,
    out y: i32,
    param n: u32,
) {
    map idx in 0..n {
        y[idx] = x[idx] >> 2;
    }
}
";
        let sp = parse_lam_single(sshift_lam).expect("parse signed shr");
        let (sbk, srep) = try_lower_to_block_ir(&sp).unwrap().unwrap();
        let skeel = emit_block_kernel_keel(&sbk, &srep);
        assert!(
            skeel.contains("sshr "),
            "signed i32 >> 2 must emit arithmetic sshr in Keel:\n{skeel}"
        );
        let in_i32: [i32; 4] = [-16, -1, 16, -100];
        let mut signed_in: Vec<u8> = in_i32.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut signed_out = vec![0u8; 16];
        eval_block_ir(
            &sbk,
            &mut [&mut signed_in, &mut signed_out],
            &[EvalScalar::U32(4)],
            [1, 1, 1],
            [256, 1, 1],
            EvalPrecision::F32,
        )
        .unwrap();
        for (i, &xv) in in_i32.iter().enumerate() {
            let got = i32::from_le_bytes(signed_out[i * 4..(i + 1) * 4].try_into().unwrap());
            assert_eq!(got, xv >> 2, "signed shr mismatch at {i}");
        }

        // Reject bitwise op on float operands.
        let bad_float_bit = r"
kernel bad_float_bit(act x: f32, out y: f32, param n: u32) {
    map idx in 0..n {
        y[idx] = x[idx] & 1;
    }
}
";
        let bad_p = parse_lam_single(bad_float_bit).expect("parse bad_float_bit");
        let err = try_lower_to_block_ir(&bad_p)
            .unwrap()
            .expect_err("float bitwise op must fail lowering");
        assert!(err.to_string().contains("integer operands"), "{err}");

        // `round_to(bf16, ...)` and `round_to(f16, ...)` round-trip, emit, and match exact codec rounding.
        let round_lam = r"
kernel custom_round_to_f32(
    act x: f32,
    out y_bf16: f32,
    out y_f16: f32,
    param n: u32,
) {
    map idx in 0..n {
        let v = x[idx];
        y_bf16[idx] = round_to(bf16, v);
        y_f16[idx] = round_to(f16, v);
    }
}
";
        let rp = parse_lam_single(round_lam).expect("parse round_to");
        let rfmt = format_program(&rp);
        assert_eq!(rp, parse_lam_single(&rfmt).expect("reparse round_to"));
        let (rbk, rrep) = try_lower_to_block_ir(&rp).unwrap().unwrap();
        let mut r_cu = String::new();
        emit_block_kernel_cuda(&mut r_cu, &rbk, false, false);
        assert!(verify_lowered_source(LoweredBackend::Cuda, "custom_round_to_f32", &r_cu).passed);
        let mut r_msl = String::new();
        emit_block_kernel_metal(&mut r_msl, &rbk);
        assert!(verify_lowered_source(LoweredBackend::Metal, "custom_round_to_f32", &r_msl).passed);
        let mut r_vk = String::new();
        emit_block_kernel_vulkan(&mut r_vk, &rbk);
        assert!(verify_lowered_source(LoweredBackend::Vulkan, "custom_round_to_f32", &r_vk).passed);
        let _ = emit_block_kernel_keel(&rbk, &rrep);

        let xs: [f32; 4] = [1.234_567_9, -0.333_333_34, 42.125, 0.000_123_456];
        let mut x_bytes: Vec<u8> = xs.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut bf16_buf = vec![0u8; 16];
        let mut half_buf = vec![0u8; 16];
        eval_block_ir(
            &rbk,
            &mut [&mut x_bytes, &mut bf16_buf, &mut half_buf],
            &[EvalScalar::U32(4)],
            [1, 1, 1],
            [256, 1, 1],
            EvalPrecision::F32,
        )
        .unwrap();
        for (i, &xv) in xs.iter().enumerate() {
            let got_bf = f32::from_le_bytes(bf16_buf[i * 4..(i + 1) * 4].try_into().unwrap());
            let got_f16 = f32::from_le_bytes(half_buf[i * 4..(i + 1) * 4].try_into().unwrap());
            let exp_bf = bf16_to_f64(f64_to_bf16(f64::from(xv))) as f32;
            let exp_f16 = f16_to_f64(f64_to_f16(f64::from(xv))) as f32;
            assert_eq!(got_bf.to_bits(), exp_bf.to_bits(), "round_to(bf16) at {i}");
            assert_eq!(got_f16.to_bits(), exp_f16.to_bits(), "round_to(f16) at {i}");
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "Verifies migrated laminar_post_norm_add_rmsnorm_bf16 against an independent f64 oracle for do_next=0/1 and stale-def rejection."
    )]
    fn post_norm_add_rmsnorm_bf16_scalar_kernel_matches_independent_f64_oracle() {
        let prog = crate::dsl::canonical_core_programs()
            .into_iter()
            .find(|k| k.name == "laminar_post_norm_add_rmsnorm_bf16")
            .expect("canonical laminar_post_norm_add_rmsnorm_bf16");
        assert!(
            matches!(prog.body, KernelBody::ScalarKernel(_)),
            "laminar_post_norm_add_rmsnorm_bf16 should be a pure .lam ScalarKernel"
        );
        let (bk, report) = try_lower_to_block_ir(&prog).unwrap().unwrap();
        assert_eq!(report.verified_backends.len(), 4);
        let mut cu = String::new();
        emit_block_kernel_cuda(&mut cu, &bk, false, false);
        assert!(
            verify_lowered_source(
                LoweredBackend::Cuda,
                "laminar_post_norm_add_rmsnorm_bf16",
                &cu
            )
            .passed
        );
        let mut msl = String::new();
        emit_block_kernel_metal(&mut msl, &bk);
        assert!(
            verify_lowered_source(
                LoweredBackend::Metal,
                "laminar_post_norm_add_rmsnorm_bf16",
                &msl
            )
            .passed
        );
        let mut vk = String::new();
        emit_block_kernel_vulkan(&mut vk, &bk);
        assert!(
            verify_lowered_source(
                LoweredBackend::Vulkan,
                "laminar_post_norm_add_rmsnorm_bf16",
                &vk
            )
            .passed
        );
        let _ = emit_block_kernel_keel(&bk, &report);

        let (rows, dim) = (3usize, 130usize);
        let (post_eps, next_eps) = (1e-6_f32, 1e-5_f32);
        let mk_bf16 = |n: usize, seed: f64| -> Vec<u16> {
            (0..n)
                .map(|i| f64_to_bf16(((i as f64) * 0.13 + seed).sin() * 1.25))
                .collect()
        };

        let init_res = mk_bf16(rows * dim, 1.0);
        let sub_out = mk_bf16(rows * dim, 2.0);
        let w_post = mk_bf16(dim, 3.0);
        let w_next = mk_bf16(dim, 4.0);

        for do_next in [0u32, 1u32] {
            // Independent mathematical f64 reference (no circular call to BlockIr).
            let mut exp_res = init_res.clone();
            let sentinel = 0x3F80_u16;
            let mut exp_out = vec![sentinel; rows * dim];
            for r in 0..rows {
                let ss_post: f64 = (0..dim)
                    .map(|c| {
                        let v = bf16_to_f64(sub_out[r * dim + c]);
                        v * v
                    })
                    .sum();
                let inv_post = 1.0 / (ss_post / (dim as f64) + f64::from(post_eps)).sqrt();
                let mut ss_next = 0.0_f64;
                for c in 0..dim {
                    let sr = bf16_to_f64(sub_out[r * dim + c]);
                    let wp = bf16_to_f64(w_post[c]);
                    let post = bf16_to_f64(f64_to_bf16(sr * inv_post * (1.0 + wp)));
                    let r_new_u16 = f64_to_bf16(bf16_to_f64(exp_res[r * dim + c]) + post);
                    exp_res[r * dim + c] = r_new_u16;
                    let rv = bf16_to_f64(r_new_u16);
                    ss_next += rv * rv;
                }
                if do_next != 0 {
                    let inv_next = 1.0 / (ss_next / (dim as f64) + f64::from(next_eps)).sqrt();
                    for c in 0..dim {
                        let rv = bf16_to_f64(exp_res[r * dim + c]);
                        let wn = bf16_to_f64(w_next[c]);
                        exp_out[r * dim + c] = f64_to_bf16(rv * inv_next * (1.0 + wn));
                    }
                }
            }

            let mut rb = bf16_bytes(&init_res);
            let mut sb = bf16_bytes(&sub_out);
            let mut wpb = bf16_bytes(&w_post);
            let mut wnb = bf16_bytes(&w_next);
            let mut ob = bf16_bytes(&vec![sentinel; rows * dim]);
            eval_block_ir(
                &bk,
                &mut [&mut rb, &mut sb, &mut wpb, &mut wnb, &mut ob],
                &[
                    EvalScalar::F32(post_eps),
                    EvalScalar::F32(next_eps),
                    EvalScalar::U32(dim as u32),
                    EvalScalar::U32(rows as u32),
                    EvalScalar::U32(do_next),
                ],
                [rows as u32, 1, 1],
                [256, 1, 1],
                EvalPrecision::F32,
            )
            .expect("eval post_norm_add_rmsnorm_bf16");

            let got_res = bytes_to_u16(&rb);
            let got_out = bytes_to_u16(&ob);
            let res_err = got_res
                .iter()
                .zip(&exp_res)
                .map(|(&a, &b)| (bf16_to_f64(a) - bf16_to_f64(b)).abs())
                .fold(0.0_f64, f64::max);
            assert!(res_err < 2e-2, "do_next={do_next} res_err={res_err}");
            if do_next == 0 {
                assert_eq!(
                    got_out, exp_out,
                    "out_normed must remain untouched when do_next=0"
                );
            } else {
                let out_err = got_out
                    .iter()
                    .zip(&exp_out)
                    .map(|(&a, &b)| (bf16_to_f64(a) - bf16_to_f64(b)).abs())
                    .fold(0.0_f64, f64::max);
                assert!(out_err < 2e-2, "do_next=1 out_err={out_err}");
            }
        }

        // Verify stale `col_def` after buffer mutation is rejected instead of silently re-reading.
        let stale_lam = r"
kernel bad_stale_col_def(
    state buf: f32,
    out y: f32,
    param rows: u32,
    param cols: u32,
) {
    reduce_rows r in 0..rows, c in 0..cols {
        let v = buf[r, c] + 1.0;
        buf[r, c] = v;
        let s = sum(v);
        y[r, c] = v / s;
    }
}
";
        let sp = parse_lam_single(stale_lam).expect("parse stale_lam");
        let err = try_lower_to_block_ir(&sp)
            .unwrap()
            .expect_err("referencing stale col_def after store must fail");
        assert!(
            err.to_string().contains("mutated by an earlier pass"),
            "{err}"
        );
    }
}
