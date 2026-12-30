//! Version 33 checks the bodies of scalar kernels. A body becomes a list of
//! steps in the order of the checks, and a reply names the step that failed.

use std::collections::BTreeMap;

use laminar_core::{
    dsl::{
        QuantEncoding, ScalarBound, ScalarBoundRole as Role, ScalarDomain, ScalarExpr, ScalarIndex,
        ScalarIssue as Issue, ScalarKernelSpec, ScalarReduceOp, ScalarStmt, ScalarWrite as Write,
        TileParam,
    },
    lang::ParseError,
};

use super::{WordExecutable, invalid, typecheck::size};

/// Names of the launch grid. They are visible in every computed bound.
const GRID: [&str; 2] = ["grid_rows", "grid_groups"];

#[derive(Clone, Copy)]
enum Step<'a> {
    Buffer(&'a str, bool, QuantEncoding),
    Scalar(&'a str),
    Map,
    Rows {
        group: Option<&'a str>,
        row: &'a str,
        col: &'a str,
    },
    Bound(Role, &'a str),
    /// Start of a computed bound.
    OpenBound,
    CloseBound,
    /// Declare an index of the domain.
    Axis(&'a str),
    Read(&'a str),
    Load(&'a str),
    /// A 2D index.
    Pair,
    Reduce(ScalarReduceOp),
    Let(&'a str),
    LetMut(&'a str),
    Assign(&'a str),
    Store(&'a str),
    Atomic(&'a str),
    /// Open the scope of a `once` block.
    Once,
    /// Open the scope of a branch.
    Open,
    /// Open the scope of a loop and declare its index.
    Loop(&'a str),
    Close,
}

impl WordExecutable {
    /// Check the names, buffer access and reductions in a scalar kernel.
    pub fn check_scalar(&self, spec: &ScalarKernelSpec) -> Result<Result<(), Issue>, ParseError> {
        let steps = steps(spec);
        match self.run_parser(&encode(&steps)?)?.as_slice() {
            [33, 0, 0, 0] => Ok(Ok(())),
            [33, 0, code, step] => {
                let step = steps.get(*step as usize);
                let issue = step.and_then(|step| issue(*code, *step, &steps));
                issue
                    .map(Err)
                    .ok_or_else(|| invalid("scalar check does not fit the kernel"))
            }
            _ => Err(invalid("invalid scalar check")),
        }
    }
}

/// Describe the issue at a step, or return `None` when it cannot occur there.
fn issue(code: u32, step: Step<'_>, steps: &[Step<'_>]) -> Option<Issue> {
    let issue = match (code, step) {
        (1, Step::Buffer(name, ..) | Step::Scalar(name)) => Issue::DuplicateParam(name.to_owned()),
        (2, Step::Rows { row, col, .. }) => Issue::SameAxes {
            row: row.to_owned(),
            col: col.to_owned(),
        },
        (3, Step::Rows { group, row, col }) => Issue::GroupAxis {
            group: group?.to_owned(),
            row: row.to_owned(),
            col: col.to_owned(),
        },
        (4, Step::Bound(role, name)) => Issue::UnknownBound(role, name.to_owned()),
        (5, Step::Read(name)) => Issue::UndefinedVariable(name.to_owned()),
        (6, Step::Load(name)) => Issue::UnknownSource(name.to_owned()),
        (7, Step::Pair) => Issue::FlatIndex,
        (8, Step::Reduce(op)) => Issue::ReduceOutsideRows(op),
        (9, Step::Reduce(op)) => Issue::NestedReduce(op),
        (10, Step::Assign(name)) => Issue::Immutable(name.to_owned()),
        (11, Step::Store(name)) => Issue::UnknownTarget(Write::Store, name.to_owned()),
        (11, Step::Atomic(name)) => Issue::UnknownTarget(Write::AtomicAdd, name.to_owned()),
        (12, Step::Store(name)) => Issue::ReadOnly(Write::Store, name.to_owned()),
        (12, Step::Atomic(name)) => Issue::ReadOnly(Write::AtomicAdd, name.to_owned()),
        (13, Step::Atomic(name)) => {
            let encoding = steps.iter().find_map(|step| match step {
                Step::Buffer(buffer, _, encoding) if *buffer == name => Some(*encoding),
                _ => None,
            });
            Issue::AtomicEncoding(name.to_owned(), encoding?)
        }
        (14, Step::Once) => Issue::OnceOutsideRows,
        (15, Step::Once) => Issue::NestedOnce,
        _ => return None,
    };
    Some(issue)
}

fn encode(steps: &[Step<'_>]) -> Result<Vec<u8>, ParseError> {
    let mut names: BTreeMap<&str, u32> = GRID.into_iter().zip(0..).collect();
    let mut words = vec![0];
    for step in steps {
        let mut symbol = |name| {
            let next = size(names.len())?;
            Ok::<_, ParseError>(*names.entry(name).or_insert(next))
        };
        words.extend(match *step {
            Step::Buffer(name, writable, encoding) => {
                [0, symbol(name)?, writable.into(), encoding as u32]
            }
            Step::Scalar(name) => [1, symbol(name)?, 0, 0],
            Step::Map => [2, 0, 0, 0],
            Step::Rows { group, row, col } => {
                let group = group.map(&mut symbol).transpose()?;
                let group = group.map_or(0, |group| group + 1);
                [3, symbol(row)?, symbol(col)?, group]
            }
            Step::Bound(_, name) => [4, symbol(name)?, 0, 0],
            Step::OpenBound => [5, 0, 0, 0],
            Step::CloseBound => [6, 0, 0, 0],
            Step::Axis(name) => [7, symbol(name)?, 0, 0],
            Step::Read(name) => [8, symbol(name)?, 0, 0],
            Step::Load(name) => [9, symbol(name)?, 0, 0],
            Step::Pair => [10, 0, 0, 0],
            Step::Reduce(_) => [11, 0, 0, 0],
            Step::Let(name) => [12, symbol(name)?, 0, 0],
            Step::LetMut(name) => [13, symbol(name)?, 0, 0],
            Step::Assign(name) => [14, symbol(name)?, 0, 0],
            Step::Store(name) => [15, symbol(name)?, 0, 0],
            Step::Atomic(name) => [16, symbol(name)?, 0, 0],
            Step::Once => [17, 0, 0, 0],
            Step::Open => [18, 0, 0, 0],
            Step::Loop(name) => [19, symbol(name)?, 0, 0],
            Step::Close => [20, 0, 0, 0],
        });
    }
    words[0] = size(names.len())?;
    let mut input = vec![255, 86, 0];
    input.extend(words.into_iter().flat_map(u32::to_le_bytes));
    Ok(input)
}

/// List the steps of a kernel in the order in which they are checked.
fn steps(spec: &ScalarKernelSpec) -> Vec<Step<'_>> {
    let mut steps: Vec<Step<'_>> = spec
        .params
        .iter()
        .map(|param| match param {
            TileParam::Buffer {
                name,
                encoding,
                read_only,
                ..
            } => Step::Buffer(name, !read_only, *encoding),
            TileParam::Scalar { name, .. } => Step::Scalar(name),
        })
        .collect();
    match &spec.domain {
        ScalarDomain::Map { var, bound } => {
            steps.push(Step::Map);
            push_bound(Role::Map, bound, &mut steps);
            steps.push(Step::Axis(var));
        }
        ScalarDomain::ReduceRows {
            group_var,
            groups_bound,
            row_var,
            rows_bound,
            col_var,
            cols_bound,
        } => {
            steps.push(Step::Rows {
                group: group_var.as_deref(),
                row: row_var,
                col: col_var,
            });
            if let Some(bound) = groups_bound {
                push_bound(Role::Groups, bound, &mut steps);
            }
            push_bound(Role::Rows, rows_bound, &mut steps);
            push_bound(Role::Cols, cols_bound, &mut steps);
            let axes = group_var.iter().chain([row_var, col_var]);
            steps.extend(axes.map(|name| Step::Axis(name)));
        }
    }
    push_block(&spec.stmts, &mut steps);
    steps
}

fn push_block<'a>(stmts: &'a [ScalarStmt], steps: &mut Vec<Step<'a>>) {
    for stmt in stmts {
        match stmt {
            ScalarStmt::Let { name, expr } => {
                push_expr(expr, steps);
                steps.push(Step::Let(name));
            }
            ScalarStmt::LetMut { name, expr } => {
                push_expr(expr, steps);
                steps.push(Step::LetMut(name));
            }
            ScalarStmt::Assign { name, expr } => {
                steps.push(Step::Assign(name));
                push_expr(expr, steps);
            }
            ScalarStmt::Store { buf, index, value } => {
                steps.push(Step::Store(buf));
                push_index(index, steps);
                push_expr(value, steps);
            }
            ScalarStmt::AtomicAdd { buf, index, value } => {
                steps.push(Step::Atomic(buf));
                push_index(index, steps);
                push_expr(value, steps);
            }
            ScalarStmt::If {
                cond,
                then_stmts,
                else_stmts,
            } => {
                push_expr(cond, steps);
                for branch in [then_stmts, else_stmts] {
                    steps.push(Step::Open);
                    push_block(branch, steps);
                    steps.push(Step::Close);
                }
            }
            ScalarStmt::Once { body } => {
                steps.push(Step::Once);
                push_block(body, steps);
                steps.push(Step::Close);
            }
            ScalarStmt::For { var, bound, body } => {
                push_bound(Role::Loop, bound, steps);
                steps.push(Step::Loop(var));
                push_block(body, steps);
                steps.push(Step::Close);
            }
        }
    }
}

fn push_bound<'a>(role: Role, bound: &'a ScalarBound, steps: &mut Vec<Step<'a>>) {
    match bound {
        ScalarBound::Lit(_) | ScalarBound::GridX | ScalarBound::GridY => {}
        ScalarBound::Param(name) => steps.push(Step::Bound(role, name)),
        ScalarBound::Expr(expr) => {
            steps.push(Step::OpenBound);
            push_expr(expr, steps);
            steps.push(Step::CloseBound);
        }
    }
}

fn push_index<'a>(index: &'a ScalarIndex, steps: &mut Vec<Step<'a>>) {
    match index {
        ScalarIndex::Idx1(index) => push_expr(index, steps),
        ScalarIndex::Idx2(row, col) => {
            steps.push(Step::Pair);
            push_expr(row, steps);
            push_expr(col, steps);
        }
    }
}

fn push_expr<'a>(expr: &'a ScalarExpr, steps: &mut Vec<Step<'a>>) {
    match expr {
        ScalarExpr::Float(_) | ScalarExpr::Int(_) | ScalarExpr::Bool(_) => {}
        ScalarExpr::Var(name) => steps.push(Step::Read(name)),
        ScalarExpr::Load { buf, index } => {
            steps.push(Step::Load(buf));
            push_index(index, steps);
        }
        ScalarExpr::Unary { expr, .. } => push_expr(expr, steps),
        ScalarExpr::Binary { lhs, rhs, .. } => {
            push_expr(lhs, steps);
            push_expr(rhs, steps);
        }
        ScalarExpr::Clamp { x, lo, hi } => {
            for expr in [x, lo, hi] {
                push_expr(expr, steps);
            }
        }
        ScalarExpr::Fma { a, b, c } => {
            for expr in [a, b, c] {
                push_expr(expr, steps);
            }
        }
        ScalarExpr::Select {
            cond,
            then_val,
            else_val,
        } => {
            for expr in [cond, then_val, else_val] {
                push_expr(expr, steps);
            }
        }
        ScalarExpr::Reduce { op, expr } => {
            steps.push(Step::Reduce(*op));
            push_expr(expr, steps);
        }
    }
}
