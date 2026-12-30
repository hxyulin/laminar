//! Checks scalar kernel bodies before lowering.

use std::{
    collections::{HashMap, HashSet},
    error::Error,
    fmt,
};

use super::{
    ScalarBound, ScalarDomain, ScalarExpr, ScalarIndex, ScalarKernelSpec, ScalarReduceOp,
    ScalarStmt,
};
use crate::dsl::{epilogue_expr::TileParam, spec::QuantEncoding};

/// The range that a [`ScalarBound`] limits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScalarBoundRole {
    /// Elements of a `map`.
    Map,
    /// Groups of a `reduce_rows`.
    Groups,
    /// Rows of a `reduce_rows`.
    Rows,
    /// Columns of a `reduce_rows`.
    Cols,
    /// Iterations of a `for` loop.
    Loop,
}

impl fmt::Display for ScalarBoundRole {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Map => "map upper bound",
            Self::Groups => "reduce_rows groups bound",
            Self::Rows => "reduce_rows rows bound",
            Self::Cols => "reduce_rows cols bound",
            Self::Loop => "for loop upper bound",
        })
    }
}

/// A statement that writes to a buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScalarWrite {
    /// `buf[i] = value;`
    Store,
    /// `atomic_add(buf[i], value);`
    AtomicAdd,
}

/// The reason a scalar kernel body is invalid.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ScalarIssue {
    /// Two parameters have the same name.
    DuplicateParam(String),
    /// The row and column variables have the same name.
    SameAxes {
        /// Row variable.
        row: String,
        /// Column variable.
        col: String,
    },
    /// The group variable has the name of another axis.
    GroupAxis {
        /// Group variable.
        group: String,
        /// Row variable.
        row: String,
        /// Column variable.
        col: String,
    },
    /// A bound names something other than a scalar in scope.
    UnknownBound(ScalarBoundRole, String),
    /// An expression reads a variable that is not in scope.
    UndefinedVariable(String),
    /// A load names something other than a buffer.
    UnknownSource(String),
    /// A `map` or a bound uses a 2D index.
    FlatIndex,
    /// A `map` or a bound contains a reduction.
    ReduceOutsideRows(ScalarReduceOp),
    /// A reduction is inside control flow.
    NestedReduce(ScalarReduceOp),
    /// An assignment names something other than a mutable local.
    Immutable(String),
    /// A write names something other than a buffer.
    UnknownTarget(ScalarWrite, String),
    /// A write names a read-only buffer.
    ReadOnly(ScalarWrite, String),
    /// An atomic addition targets a buffer with an unsupported encoding.
    AtomicEncoding(String, QuantEncoding),
    /// A `map` contains `once`.
    OnceOutsideRows,
    /// A `once` is inside control flow.
    NestedOnce,
}

impl fmt::Display for ScalarIssue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        use ScalarWrite::{AtomicAdd, Store};

        match self {
            Self::DuplicateParam(name) => {
                write!(f, "duplicate parameter `{name}` in scalar kernel")
            }
            Self::SameAxes { row, col } => write!(
                f,
                "reduce_rows row variable `{row}` and column variable `{col}` must be distinct"
            ),
            Self::GroupAxis { group, row, col } => write!(
                f,
                "reduce_rows group variable `{group}` must be distinct from `{row}` and `{col}`"
            ),
            Self::UnknownBound(role, name) => write!(
                f,
                "{role} `{name}` is not a declared scalar parameter or local variable"
            ),
            Self::UndefinedVariable(name) => {
                write!(f, "undefined variable `{name}` in scalar kernel expression")
            }
            Self::UnknownSource(buf) => {
                write!(f, "load source `{buf}` is not a declared buffer parameter")
            }
            Self::FlatIndex => {
                f.write_str("2D indexing `buf[r, c]` is only valid inside `reduce_rows` kernels")
            }
            Self::ReduceOutsideRows(op) => write!(
                f,
                "CTA reduction `{}(...)` is only valid inside `reduce_rows` kernels",
                op.fn_name()
            ),
            Self::NestedReduce(op) => write!(
                f,
                "CTA reduction `{}(...)` cannot appear inside a conditional `if` block",
                op.fn_name()
            ),
            Self::Immutable(name) => write!(
                f,
                "cannot assign to immutable or undeclared variable `{name}` (declare with `let mut {name} = ...;`)"
            ),
            Self::UnknownTarget(write, buf) => {
                let name = match write {
                    Store => "store",
                    AtomicAdd => "atomic_add",
                };
                write!(
                    f,
                    "{name} target `{buf}` is not a declared buffer parameter"
                )
            }
            Self::ReadOnly(write, buf) => {
                let action = match write {
                    Store => "store",
                    AtomicAdd => "atomic_add",
                };
                write!(
                    f,
                    "cannot {action} into read-only buffer parameter `{buf}` (declare as `out` or `state`)"
                )
            }
            Self::AtomicEncoding(buf, encoding) => write!(
                f,
                "atomic_add buffer `{buf}` must have f32/u32/i32 encoding, got {encoding:?}"
            ),
            Self::OnceOutsideRows => {
                f.write_str("`once { ... }` is only valid inside `reduce_rows` kernels")
            }
            Self::NestedOnce => f.write_str(
                "`once { ... }` cannot appear nested inside `if`, `for`, or another `once`",
            ),
        }
    }
}

impl Error for ScalarIssue {}

fn ensure(valid: bool, issue: impl FnOnce() -> ScalarIssue) -> Result<(), ScalarIssue> {
    if valid { Ok(()) } else { Err(issue()) }
}

impl ScalarKernelSpec {
    /// Checks names, buffer access, indexing and the placement of reductions.
    ///
    /// # Errors
    /// Returns the first issue in source order.
    pub fn check(&self) -> Result<(), ScalarIssue> {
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
                    ensure(seen_names.insert(name.as_str()), || {
                        ScalarIssue::DuplicateParam(name.clone())
                    })?;
                    buffers.insert(name.as_str(), (*encoding, *read_only));
                }
                TileParam::Scalar { name, .. } => {
                    ensure(seen_names.insert(name.as_str()), || {
                        ScalarIssue::DuplicateParam(name.clone())
                    })?;
                    scalars.insert(name.as_str());
                }
            }
        }

        let mut env: HashSet<String> = scalars.iter().map(|&s| s.to_owned()).collect();
        let is_reduce_rows = match &self.domain {
            ScalarDomain::Map { var, bound } => {
                validate_bound(bound, ScalarBoundRole::Map, &buffers, &env)?;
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
                ensure(row_var != col_var, || ScalarIssue::SameAxes {
                    row: row_var.clone(),
                    col: col_var.clone(),
                })?;
                if let Some(gv) = group_var {
                    ensure(gv != row_var && gv != col_var, || ScalarIssue::GroupAxis {
                        group: gv.clone(),
                        row: row_var.clone(),
                        col: col_var.clone(),
                    })?;
                }
                if let Some(gb) = groups_bound {
                    validate_bound(gb, ScalarBoundRole::Groups, &buffers, &env)?;
                }
                validate_bound(rows_bound, ScalarBoundRole::Rows, &buffers, &env)?;
                validate_bound(cols_bound, ScalarBoundRole::Cols, &buffers, &env)?;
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
) -> Result<(), ScalarIssue> {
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
                ensure(mut_vars.contains(name), || {
                    ScalarIssue::Immutable(name.clone())
                })?;
                validate_expr(expr, buffers, env, is_reduce_rows, inside_control)?;
            }
            ScalarStmt::Store { buf, index, value } => {
                let Some(&(_, read_only)) = buffers.get(buf.as_str()) else {
                    return Err(ScalarIssue::UnknownTarget(ScalarWrite::Store, buf.clone()));
                };
                ensure(!read_only, || {
                    ScalarIssue::ReadOnly(ScalarWrite::Store, buf.clone())
                })?;
                validate_index(index, buffers, env, is_reduce_rows, inside_control)?;
                validate_expr(value, buffers, env, is_reduce_rows, inside_control)?;
            }
            ScalarStmt::AtomicAdd { buf, index, value } => {
                let Some(&(enc, read_only)) = buffers.get(buf.as_str()) else {
                    return Err(ScalarIssue::UnknownTarget(
                        ScalarWrite::AtomicAdd,
                        buf.clone(),
                    ));
                };
                ensure(!read_only, || {
                    ScalarIssue::ReadOnly(ScalarWrite::AtomicAdd, buf.clone())
                })?;
                ensure(
                    matches!(
                        enc,
                        QuantEncoding::F32 | QuantEncoding::U32 | QuantEncoding::I32
                    ),
                    || ScalarIssue::AtomicEncoding(buf.clone(), enc),
                )?;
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
                ensure(is_reduce_rows, || ScalarIssue::OnceOutsideRows)?;
                ensure(!inside_control, || ScalarIssue::NestedOnce)?;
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
                validate_bound(bound, ScalarBoundRole::Loop, buffers, env)?;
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
    role: ScalarBoundRole,
    buffers: &HashMap<&str, (QuantEncoding, bool)>,
    env: &HashSet<String>,
) -> Result<(), ScalarIssue> {
    match bound {
        ScalarBound::Lit(_) | ScalarBound::GridX | ScalarBound::GridY => Ok(()),
        ScalarBound::Param(p) => {
            ensure(env.contains(p), || {
                ScalarIssue::UnknownBound(role, p.clone())
            })?;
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
) -> Result<(), ScalarIssue> {
    match index {
        ScalarIndex::Idx1(i) => validate_expr(i, buffers, env, is_reduce_rows, inside_if),
        ScalarIndex::Idx2(r, c) => {
            ensure(is_reduce_rows, || ScalarIssue::FlatIndex)?;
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
) -> Result<(), ScalarIssue> {
    match expr {
        ScalarExpr::Float(_) | ScalarExpr::Int(_) | ScalarExpr::Bool(_) => Ok(()),
        ScalarExpr::Var(name) => {
            ensure(env.contains(name), || {
                ScalarIssue::UndefinedVariable(name.clone())
            })?;
            Ok(())
        }
        ScalarExpr::Load { buf, index } => {
            ensure(buffers.contains_key(buf.as_str()), || {
                ScalarIssue::UnknownSource(buf.clone())
            })?;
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
            ensure(is_reduce_rows, || ScalarIssue::ReduceOutsideRows(*op))?;
            ensure(!inside_if, || ScalarIssue::NestedReduce(*op))?;
            validate_expr(expr, buffers, env, is_reduce_rows, inside_if)
        }
    }
}
