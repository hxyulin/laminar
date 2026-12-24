//! First-Class Inline Scalar Kernel IR (`KernelBody::ScalarKernel`) & `BlockIr` Lowering.
//!
//! Allows `.lam` kernels to express pure 1D elementwise (`map`) and 2D row-reduction
//! (`reduce_rows`) scalar math directly in `.lam` files and compile automatically via Laminar's
//! 4-pass-verified [`BlockIr`](super::block_ir) to all GPU/CPU/Keel backends and the unified
//! `eval_block_ir` F32/F64 interpreter.

mod lower;
#[cfg(all(
    test,
    feature = "backend-cuda",
    feature = "backend-metal",
    feature = "backend-vulkan",
    feature = "backend-keel"
))]
mod tests;

pub use lower::{lower_scalar_kernel_to_block_ir, lower_scalar_kernel_to_block_ir_with_schedule};

use std::collections::{BTreeSet, HashMap, HashSet};

use anyhow::{Context as _, bail, ensure};
use lower::count_reductions_stmts;
use serde::{Deserialize, Serialize};

use crate::dsl::{
    epilogue_expr::TileParam,
    eval_block_ir::EvalScalar,
    schedule::{
        KReductionOrder, L2Swizzle, LoadPolicy, MmaInst, OccupancyContract, PdlPolicy, ReduceScope,
        StagingMode, TileSchedule, WarpSpecialize,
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
