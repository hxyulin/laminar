//! Version 37 checks which values in a block kernel are the same for every
//! thread. The kernel becomes a list of steps in the order of the checks.
//! Expressions are in postfix order, and a reply names the step that failed.

use std::collections::BTreeMap;

use laminar_core::{
    dsl::{
        BlockBuiltin, BlockExpr, BlockKernel, BlockStmt, CopyTileOp, ForStep, FragStoreOp,
        GuardedOp, LaneStmt, MemSpace, MmaAccumOp, MmaTailGuard, MmaTileOp, Uniformity,
        UniformityIssue as Issue,
    },
    lang::ParseError,
};

use super::{START, WordExecutable, invalid, typecheck::size};

#[derive(Clone, Copy)]
enum Step<'a> {
    /// A constant.
    Value,
    Read(&'a str),
    Builtin(BlockBuiltin),
    /// Combine the last operands.
    Join(u32),
    /// Replace an index by the value loaded from it.
    Load(MemSpace),
    /// Two bases, a block index, a block count and an element index, then an
    /// outer scale if there is one.
    Quant {
        scaled: bool,
    },
    /// A reduction over a warp.
    Vote,
    Let(&'a str),
    Assign(&'a str),
    /// Declare a value that differs between threads.
    Vary(&'a str),
    /// Declare the result of a reduction over a block.
    Reduce(&'a str),
    Return,
    /// An operand of a collective operation.
    Field {
        construct: &'static str,
        label: &'a str,
        field: &'static str,
    },
    /// The condition of a tail guard.
    Guard(GuardedOp, &'a str),
    If,
    For(&'a str),
    LaneIf,
    LaneFor(&'a str),
    Else,
    End,
}

impl WordExecutable {
    /// Check that all threads agree on collective control flow and operands.
    pub(super) fn check_uniformity(
        &self,
        kernel: &BlockKernel,
    ) -> Result<Result<(), Issue>, ParseError> {
        let mut steps = Vec::new();
        push_block(&kernel.body, &mut steps)?;
        match *self.run_parser(&encode(&steps)?)?.as_slice() {
            [37, 9, 0, 0, 0, 0, 0] => Ok(Ok(())),
            [37, 9, code, site, a, b, c] => steps
                .get(site as usize)
                .and_then(|step| issue(code, *step, [a, b, c]))
                .map(Err)
                .ok_or_else(|| invalid("uniformity check does not fit the kernel")),
            _ => Err(invalid("invalid uniformity check")),
        }
    }
}

fn level(word: u32) -> Option<Uniformity> {
    match word {
        0 => Some(Uniformity::CtaUniform),
        1 => Some(Uniformity::WarpUniform),
        2 => Some(Uniformity::LaneVarying),
        _ => None,
    }
}

/// Describe the issue at a step, or return `None` when it cannot occur there.
fn issue(code: u32, step: Step<'_>, words: [u32; 3]) -> Option<Issue> {
    if words == [0; 3] || (code != 4 && words[1..] != [0; 2]) {
        return None;
    }
    let found = level(words[0])?;
    let issue = match (code, step) {
        (1, Step::Return) => Issue::EarlyReturn(found),
        (
            2,
            Step::Field {
                construct,
                label,
                field,
            },
        ) => Issue::Field {
            construct,
            label: label.to_owned(),
            field,
            found,
        },
        (2, Step::Guard(op, label)) => Issue::Guard {
            op,
            label: label.to_owned(),
            found,
        },
        (3, Step::If) => Issue::If(found),
        (4, Step::For(var)) => Issue::For {
            var: var.to_owned(),
            bounds: [found, level(words[1])?, level(words[2])?],
        },
        _ => return None,
    };
    Some(issue)
}

fn encode(steps: &[Step<'_>]) -> Result<Vec<u8>, ParseError> {
    let mut names = BTreeMap::new();
    let mut words = vec![0];
    for step in steps {
        let mut symbol = |name| {
            let next = size(names.len())?;
            Ok::<_, ParseError>(*names.entry(name).or_insert(next))
        };
        words.extend(match *step {
            Step::Value => [0, 0],
            Step::Read(name) => [1, symbol(name)?],
            Step::Builtin(builtin) => [2, builtin as u32],
            Step::Join(count) => [3, count],
            Step::Load(space) => [4, space as u32],
            Step::Quant { scaled } => [5, scaled.into()],
            Step::Vote => [6, 0],
            Step::Let(name) => [7, symbol(name)?],
            Step::Assign(name) => [8, symbol(name)?],
            Step::Vary(name) => [9, symbol(name)?],
            Step::Reduce(name) => [10, symbol(name)?],
            Step::Return => [11, 0],
            Step::Field { .. } | Step::Guard(..) => [12, 0],
            Step::If => [13, 0],
            Step::For(name) => [14, symbol(name)?],
            Step::LaneIf => [15, 0],
            Step::LaneFor(name) => [16, symbol(name)?],
            Step::Else => [17, 0],
            Step::End => [18, 0],
        });
    }
    words[0] = size(names.len())?;
    let mut input = vec![255, 86, 9];
    input.extend(words.into_iter().flat_map(u32::to_le_bytes));
    Ok(input)
}

fn push_block<'a>(stmts: &'a [BlockStmt], steps: &mut Vec<Step<'a>>) -> Result<(), ParseError> {
    for stmt in stmts {
        match stmt {
            BlockStmt::Let { name, expr, .. } => {
                push_expr(expr, steps);
                steps.push(Step::Let(name));
            }
            BlockStmt::Assign { name, expr } => {
                push_expr(expr, steps);
                steps.push(Step::Assign(name));
            }
            BlockStmt::LocalArray { name, .. }
            | BlockStmt::FragZero { name, .. }
            | BlockStmt::AtomicRmw {
                dst: Some(name), ..
            } => steps.push(Step::Vary(name)),
            BlockStmt::BlockReduce { dst, .. } => steps.push(Step::Reduce(dst)),
            BlockStmt::UniformEarlyReturn { cond } => {
                push_expr(cond, steps);
                steps.push(Step::Return);
            }
            BlockStmt::UniformIf {
                cond,
                then_body,
                else_body,
            } => {
                push_expr(cond, steps);
                steps.push(Step::If);
                push_block(then_body, steps)?;
                steps.push(Step::Else);
                push_block(else_body, steps)?;
                steps.push(Step::End);
            }
            BlockStmt::UniformFor {
                var,
                start,
                end,
                step,
                body,
                ..
            } => {
                push_bounds(start, end, step, steps);
                steps.push(Step::For(var));
                push_block(body, steps)?;
                steps.push(Step::End);
            }
            BlockStmt::LanePredicated { cond, body } => push_branch(cond, body, &[], steps)?,
            BlockStmt::LaneIf {
                cond,
                then_body,
                else_body,
            } => push_branch(cond, then_body, else_body, steps)?,
            BlockStmt::LaneFor {
                var,
                start,
                end,
                step,
                body,
                ..
            } => push_loop(var, [start, end], step, body, steps)?,
            BlockStmt::MmaTile(op) => push_matrix(op, steps)?,
            BlockStmt::CopyTile(op) => push_copy(op, steps),
            BlockStmt::MmaAccum(op) => push_accum(op, steps),
            BlockStmt::FragStore(op) => push_store(op, steps)?,
            BlockStmt::ComptimeIf { .. } | BlockStmt::ComptimeFor { .. } => {
                return Err(unspecialized());
            }
            // These never change which threads agree on a variable.
            BlockStmt::Store { .. }
            | BlockStmt::VecStore(_)
            | BlockStmt::AtomicRmw { dst: None, .. }
            | BlockStmt::Sync(_)
            | BlockStmt::AsyncCopy(_)
            | BlockStmt::Pdl(_)
            | BlockStmt::Comment(_) => {}
        }
    }
    Ok(())
}

pub(super) fn unspecialized() -> ParseError {
    ParseError::new(START, "block kernel still has compile-time statements")
}

fn push_lanes<'a>(stmts: &'a [LaneStmt], steps: &mut Vec<Step<'a>>) -> Result<(), ParseError> {
    for stmt in stmts {
        match stmt {
            LaneStmt::Let { name, expr, .. } => {
                push_expr(expr, steps);
                steps.push(Step::Let(name));
            }
            LaneStmt::Assign { name, expr } => {
                push_expr(expr, steps);
                steps.push(Step::Assign(name));
            }
            LaneStmt::LocalArray { name, .. }
            | LaneStmt::AtomicRmw {
                dst: Some(name), ..
            } => steps.push(Step::Vary(name)),
            LaneStmt::If {
                cond,
                then_body,
                else_body,
            } => push_branch(cond, then_body, else_body, steps)?,
            LaneStmt::For {
                var,
                start,
                end,
                step,
                body,
                ..
            } => push_loop(var, [start, end], step, body, steps)?,
            LaneStmt::ComptimeIf { .. } | LaneStmt::ComptimeFor { .. } => {
                return Err(unspecialized());
            }
            LaneStmt::Store { .. }
            | LaneStmt::VecStore(_)
            | LaneStmt::AtomicRmw { dst: None, .. }
            | LaneStmt::Comment(_) => {}
        }
    }
    Ok(())
}

fn push_branch<'a>(
    cond: &'a BlockExpr,
    then_body: &'a [LaneStmt],
    else_body: &'a [LaneStmt],
    steps: &mut Vec<Step<'a>>,
) -> Result<(), ParseError> {
    push_expr(cond, steps);
    steps.push(Step::LaneIf);
    push_lanes(then_body, steps)?;
    steps.push(Step::Else);
    push_lanes(else_body, steps)?;
    steps.push(Step::End);
    Ok(())
}

fn push_loop<'a>(
    var: &'a str,
    [start, end]: [&'a BlockExpr; 2],
    step: &'a ForStep,
    body: &'a [LaneStmt],
    steps: &mut Vec<Step<'a>>,
) -> Result<(), ParseError> {
    push_bounds(start, end, step, steps);
    steps.push(Step::LaneFor(var));
    push_lanes(body, steps)?;
    steps.push(Step::End);
    Ok(())
}

fn push_bounds<'a>(
    start: &'a BlockExpr,
    end: &'a BlockExpr,
    step: &'a ForStep,
    steps: &mut Vec<Step<'a>>,
) {
    push_expr(start, steps);
    push_expr(end, steps);
    match step {
        ForStep::Add(step) => push_expr(step, steps),
        ForStep::Shr(_) => steps.push(Step::Value),
    }
}

fn push_matrix<'a>(op: &'a MmaTileOp, steps: &mut Vec<Step<'a>>) -> Result<(), ParseError> {
    if let Some(compute) = &op.compute {
        push_fields(
            "MmaTile::compute",
            &op.label,
            [
                ("lda", Some(&compute.lda)),
                ("ldb", Some(&compute.ldb)),
                ("a_offset", Some(&compute.a_offset)),
                ("b_offset", Some(&compute.b_offset)),
                ("m_valid", Some(&compute.m_valid)),
                ("n_valid", Some(&compute.n_valid)),
            ],
            steps,
        );
        if let Some(dst) = &compute.direct_dst {
            push_fields(
                "MmaTile::compute::direct_dst",
                &op.label,
                [("ldc", Some(&dst.ldc)), ("c_offset", Some(&dst.c_offset))],
                steps,
            );
        }
    }
    push_block(&op.fast_body, steps)?;
    push_guard(GuardedOp::MmaTile, &op.label, &op.tail_guard, steps)
}

fn push_copy<'a>(op: &'a CopyTileOp, steps: &mut Vec<Step<'a>>) {
    push_fields(
        "CopyTile",
        &op.label,
        [
            ("src_offset", Some(&op.src_offset)),
            ("src_stride", Some(&op.src_stride)),
            ("dst_offset", Some(&op.dst_offset)),
            ("dst_stride", Some(&op.dst_stride)),
            ("row_limit", op.row_limit.as_ref()),
            ("col_limit", op.col_limit.as_ref()),
        ],
        steps,
    );
}

fn push_accum<'a>(op: &'a MmaAccumOp, steps: &mut Vec<Step<'a>>) {
    push_fields(
        "MmaAccum",
        &op.label,
        [
            ("a_offset", Some(&op.a_offset)),
            ("a_stride", Some(&op.a_stride)),
            ("b_offset", Some(&op.b_offset)),
            ("b_stride", Some(&op.b_stride)),
        ],
        steps,
    );
}

fn push_store<'a>(op: &'a FragStoreOp, steps: &mut Vec<Step<'a>>) -> Result<(), ParseError> {
    push_fields(
        "FragStore",
        &op.label,
        [
            ("dst_offset", Some(&op.dst_offset)),
            ("dst_stride", Some(&op.dst_stride)),
            ("row_limit", op.row_limit.as_ref()),
            ("col_limit", op.col_limit.as_ref()),
        ],
        steps,
    );
    match &op.guard {
        Some(guard) => push_guard(GuardedOp::FragStore, &op.label, guard, steps),
        None => Ok(()),
    }
}

fn push_guard<'a>(
    op: GuardedOp,
    label: &'a str,
    guard: &'a MmaTailGuard,
    steps: &mut Vec<Step<'a>>,
) -> Result<(), ParseError> {
    if let MmaTailGuard::UniformGuarded {
        guard_cond,
        tail_fallback,
    } = guard
    {
        push_expr(guard_cond, steps);
        steps.push(Step::Guard(op, label));
        push_block(tail_fallback, steps)?;
    }
    Ok(())
}

fn push_fields<'a, const N: usize>(
    construct: &'static str,
    label: &'a str,
    fields: [(&'static str, Option<&'a BlockExpr>); N],
    steps: &mut Vec<Step<'a>>,
) {
    for (field, expr) in fields {
        if let Some(expr) = expr {
            push_expr(expr, steps);
            steps.push(Step::Field {
                construct,
                label,
                field,
            });
        }
    }
}

fn push_expr<'a>(expr: &'a BlockExpr, steps: &mut Vec<Step<'a>>) {
    match expr {
        BlockExpr::IntLit(..)
        | BlockExpr::UIntLit(..)
        | BlockExpr::FloatLit(..)
        | BlockExpr::BoolLit(_) => steps.push(Step::Value),
        BlockExpr::Var(name) => steps.push(Step::Read(name)),
        BlockExpr::Builtin(builtin) => steps.push(Step::Builtin(*builtin)),
        BlockExpr::Cast { expr, .. }
        | BlockExpr::CodecConvert { expr, .. }
        | BlockExpr::Unary { expr, .. }
        | BlockExpr::VecExtract { vec: expr, .. } => push_expr(expr, steps),
        BlockExpr::Binary { lhs, rhs, .. }
        | BlockExpr::WarpShuffleXor {
            value: lhs,
            mask: rhs,
        } => push_join([lhs, rhs], steps),
        BlockExpr::Fma { a, b, c }
        | BlockExpr::Dot4I8 { a, b, acc: c }
        | BlockExpr::Select {
            cond: a,
            then_val: b,
            else_val: c,
        } => push_join([a, b, c], steps),
        BlockExpr::Load { space, index, .. } => {
            push_expr(index, steps);
            steps.push(Step::Load(*space));
        }
        BlockExpr::VecLoad(load) => {
            push_expr(&load.index, steps);
            steps.push(Step::Load(load.space));
        }
        BlockExpr::QuantRead(read) => {
            for expr in [
                &read.data_base,
                &read.scale_base,
                &read.block_index,
                &read.n_blocks,
                &read.elem_in_block,
            ] {
                push_expr(expr, steps);
            }
            if let Some(scale) = &read.outer_scale {
                push_expr(scale, steps);
            }
            let scaled = read.outer_scale.is_some();
            steps.push(Step::Quant { scaled });
        }
        BlockExpr::WarpReduce { value, .. } => {
            push_expr(value, steps);
            steps.push(Step::Vote);
        }
    }
}

fn push_join<'a, const N: usize>(operands: [&'a BlockExpr; N], steps: &mut Vec<Step<'a>>) {
    for operand in operands {
        push_expr(operand, steps);
    }
    steps.push(Step::Join(N as u32));
}
