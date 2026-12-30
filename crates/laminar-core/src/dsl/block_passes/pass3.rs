//! Pass 3 — Alignment, Bounds & Precision-Safety Verification.

use std::collections::{BTreeMap, BTreeSet};

use crate::dsl::block_ir::{
    AlignProof, AsyncCopyOp, BlockBinaryOp, BlockExpr, BlockKernel, BlockQuantAccess, BlockStmt,
    BlockUnaryOp, CommonLeafStmtRef, CopyTileOp, ForStep, FragStoreOp, LaneStmt, MemSpace,
    MmaAccumOp, MmaSourceKind, MmaTailGuard, MmaTileOp, ScalarType, SwizzleMode, VecLoadStore,
};

use super::BlockPassError;

/// What is known at one point of the kernel. A write ends every fact about the
/// old value.
#[derive(Clone)]
struct ProofEnv<'a> {
    kernel: &'a BlockKernel,
    /// Every value of the variable is a multiple of its factor.
    known_factors: BTreeMap<String, usize>,
    active_guards: Vec<BlockExpr>,
    in_dynamic_loop: bool,
    fragments: BTreeMap<String, (u8, u8, ScalarType)>,
}

impl ProofEnv<'_> {
    /// Drop the guards that read a variable or buffer.
    fn forget(&mut self, name: &str) {
        self.active_guards.retain(|guard| !expr_reads(guard, name));
    }

    /// Continue after a nested body that may have run instead of the state in `self`.
    fn join(&mut self, body: &Self, written: &BTreeSet<&str>) {
        for (name, factor) in &mut self.known_factors {
            if let Some(other) = body.known_factors.get(name) {
                *factor = gcd_usize(*factor, *other);
            }
        }
        for name in written {
            self.forget(name);
        }
    }
}

#[derive(Clone, Copy, Default)]
struct Pass3Counts {
    vecs: usize,
    quants: usize,
    mmas: usize,
}

/// Runs Pass 3 (alignment proofs, `BlockQuantAccess` bounds, `MmaTileOp` tail guards,
/// and `F16 * 16384.0` overflow rejection).
///
/// # Errors
/// Returns a Pass 3 [`BlockPassError`] on the first proof or safety violation.
pub fn verify_alignment_bounds_and_codecs(
    kernel: &BlockKernel,
) -> Result<(usize, usize, usize), BlockPassError> {
    let mut env = ProofEnv {
        kernel,
        known_factors: BTreeMap::new(),
        active_guards: Vec::new(),
        in_dynamic_loop: false,
        fragments: BTreeMap::new(),
    };
    let mut counts = Pass3Counts::default();
    verify_block_stmts(&kernel.body, &mut env, &mut counts)?;
    Ok((counts.vecs, counts.quants, counts.mmas))
}

fn verify_common_leaf(
    leaf: CommonLeafStmtRef<'_>,
    env: &mut ProofEnv<'_>,
    counts: &mut Pass3Counts,
) -> Result<(), BlockPassError> {
    match leaf {
        CommonLeafStmtRef::Let { name, expr, .. } => {
            verify_expr(expr, env, counts)?;
            let factor = symbolic_factor(expr, &env.known_factors);
            env.known_factors.insert(name.to_owned(), factor);
            env.forget(name);
        }
        CommonLeafStmtRef::Assign { name, expr } => {
            verify_expr(expr, env, counts)?;
            let factor = symbolic_factor(expr, &env.known_factors);
            let prev = env.known_factors.get(name).copied().unwrap_or(1);
            env.known_factors
                .insert(name.to_owned(), gcd_usize(prev, factor));
            env.forget(name);
        }
        CommonLeafStmtRef::LocalArray { name, .. } => env.forget(name),
        CommonLeafStmtRef::Comment(_) => {}
        CommonLeafStmtRef::AtomicRmw {
            dst,
            buf,
            index,
            value,
            ..
        } => {
            verify_expr(index, env, counts)?;
            verify_expr(value, env, counts)?;
            env.forget(buf);
            if let Some(var) = dst {
                env.known_factors.insert(var.to_owned(), 1);
                env.forget(var);
            }
        }
        CommonLeafStmtRef::Store {
            elem_ty,
            index,
            value,
            align,
            buf,
            ..
        } => {
            verify_expr(index, env, counts)?;
            verify_expr(value, env, counts)?;
            verify_scalar_align(buf, elem_ty, index, align, env)?;
            env.forget(buf);
        }
        CommonLeafStmtRef::VecStore(vs) => {
            verify_expr(&vs.index, env, counts)?;
            if let Some(v) = &vs.value {
                verify_expr(v, env, counts)?;
            }
            verify_vec_align(vs, env)?;
            counts.vecs += 1;
            env.forget(&vs.buf);
        }
    }
    Ok(())
}

/// The header of a loop.
struct LoopHeader<'a> {
    var: &'a str,
    start: &'a BlockExpr,
    end: &'a BlockExpr,
    step: &'a ForStep,
}

/// Verify a loop. Each iteration starts with what the previous ones left, so the
/// body is verified again until no factor changes.
fn verify_loop<'k>(
    header: &LoopHeader<'_>,
    written: &BTreeSet<&str>,
    env: &mut ProofEnv<'k>,
    counts: &mut Pass3Counts,
    mut verify_body: impl FnMut(&mut ProofEnv<'k>, &mut Pass3Counts) -> Result<(), BlockPassError>,
) -> Result<(), BlockPassError> {
    let LoopHeader {
        var,
        start,
        end,
        step,
    } = *header;
    verify_expr(start, env, counts)?;
    let first = symbolic_factor(start, &env.known_factors);
    // A factor of zero places no limit on the multiple yet.
    let mut carried = 0;
    for name in written {
        env.forget(name);
    }
    loop {
        let mut body_env = env.clone();
        let mut body_counts = *counts;
        // The bound and the step are evaluated again in each iteration.
        verify_expr(end, &body_env, &mut body_counts)?;
        let factor = match step {
            ForStep::Add(s) => {
                verify_expr(s, &body_env, &mut body_counts)?;
                let step = symbolic_factor(s, &body_env.known_factors);
                gcd_usize(gcd_usize(first, step), carried)
            }
            ForStep::Shr(_) => 1,
        };
        body_env.known_factors.insert(var.to_owned(), factor);
        body_env.forget(var);
        if matches!(step, ForStep::Add(_)) {
            body_env
                .active_guards
                .push(BlockExpr::var(var.to_owned()).bin(BlockBinaryOp::Lt, end.clone()));
        }
        verify_body(&mut body_env, &mut body_counts)?;
        let last = body_env.known_factors[var];
        let before = env.known_factors.clone();
        env.join(&body_env, written);
        if env.known_factors == before && gcd_usize(factor, last) == factor {
            *counts = body_counts;
            return Ok(());
        }
        carried = gcd_usize(carried, last);
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "Walks all BlockStmt forms maintaining dominating guard predicates, symbolic divisibility factors, and dynamic loop depth."
)]
fn verify_block_stmts(
    stmts: &[BlockStmt],
    env: &mut ProofEnv<'_>,
    counts: &mut Pass3Counts,
) -> Result<(), BlockPassError> {
    for stmt in stmts {
        if let Some(leaf) = stmt.as_common_leaf() {
            verify_common_leaf(leaf, env, counts)?;
            continue;
        }
        match stmt {
            BlockStmt::Sync(_) | BlockStmt::Pdl(_) => {}
            BlockStmt::AsyncCopy(copy) => {
                verify_async_copy(copy, env, counts)?;
                if let AsyncCopyOp::Copy { dst_shared, .. } = copy {
                    env.forget(dst_shared);
                }
            }
            BlockStmt::BlockReduce {
                value,
                dst,
                scratch,
                ..
            } => {
                verify_expr(value, env, counts)?;
                env.known_factors.insert(dst.clone(), 1);
                env.forget(dst);
                env.forget(scratch);
            }
            BlockStmt::UniformEarlyReturn { cond } => {
                verify_expr(cond, env, counts)?;
                env.active_guards.push(negate_guard(cond));
            }
            BlockStmt::UniformIf {
                cond,
                then_body,
                else_body,
            } => {
                verify_expr(cond, env, counts)?;
                let mut then_env = env.clone();
                then_env.active_guards.push(cond.clone());
                verify_block_stmts(then_body, &mut then_env, counts)?;
                let mut else_env = env.clone();
                else_env.active_guards.push(negate_guard(cond));
                verify_block_stmts(else_body, &mut else_env, counts)?;
                let mut written = BTreeSet::new();
                block_writes(then_body, &mut written);
                block_writes(else_body, &mut written);
                env.join(&then_env, &written);
                env.join(&else_env, &written);
            }
            BlockStmt::UniformFor {
                var,
                start,
                end,
                step,
                body,
                ..
            } => {
                let mut written = BTreeSet::new();
                block_writes(body, &mut written);
                let header = LoopHeader {
                    var,
                    start,
                    end,
                    step,
                };
                let dynamic = eval_const_u64(end).is_none();
                verify_loop(&header, &written, env, counts, |env, counts| {
                    env.in_dynamic_loop |= dynamic;
                    verify_block_stmts(body, env, counts)
                })?;
            }
            BlockStmt::LanePredicated { cond, body } => {
                verify_expr(cond, env, counts)?;
                let mut sub = env.clone();
                sub.active_guards.push(cond.clone());
                verify_lane_stmts(body, &mut sub, counts)?;
                let mut written = BTreeSet::new();
                lane_writes(body, &mut written);
                env.join(&sub, &written);
            }
            BlockStmt::LaneIf {
                cond,
                then_body,
                else_body,
            } => verify_lane_if(cond, then_body, else_body, env, counts)?,
            BlockStmt::LaneFor {
                var,
                start,
                end,
                step,
                body,
                ..
            } => {
                let header = LoopHeader {
                    var,
                    start,
                    end,
                    step,
                };
                verify_lane_for(&header, body, env, counts)?;
            }
            BlockStmt::MmaTile(mma) => {
                if let Some(comp) = &mma.compute {
                    for e in [
                        &comp.lda,
                        &comp.ldb,
                        &comp.a_offset,
                        &comp.b_offset,
                        &comp.m_valid,
                        &comp.n_valid,
                    ] {
                        verify_expr(e, env, counts)?;
                    }
                    if let Some(d) = &comp.direct_dst {
                        verify_expr(&d.ldc, env, counts)?;
                        verify_expr(&d.c_offset, env, counts)?;
                    }
                }
                let before = env.clone();
                if let Some(buf) = mma_target(mma) {
                    env.forget(buf);
                }
                verify_block_stmts(&mma.fast_body, env, counts)?;
                verify_mma_tail_guard(mma, before, env, counts)?;
                counts.mmas += 1;
            }
            BlockStmt::CopyTile(ct) => {
                verify_copy_tile(ct, env, counts)?;
                env.forget(&ct.dst_buf);
            }
            BlockStmt::FragZero {
                name,
                rows,
                cols,
                elem_ty,
            } => {
                if *rows == 0 || *cols == 0 || !rows.is_multiple_of(8) || !cols.is_multiple_of(8) {
                    return Err(BlockPassError::InvalidTileFragment {
                        label: name.clone(),
                        detail: format!(
                            "FragZero `{name}` dimensions ({rows}x{cols}) must be non-zero multiples of 8"
                        ),
                    });
                }
                env.fragments.insert(name.clone(), (*rows, *cols, *elem_ty));
            }
            BlockStmt::MmaAccum(ma) => {
                verify_mma_accum(ma, env, counts)?;
                counts.mmas += 1;
            }
            BlockStmt::FragStore(fs) => verify_frag_store(fs, env, counts)?,
            BlockStmt::ComptimeIf { .. } | BlockStmt::ComptimeFor { .. } => {
                return Err(BlockPassError::UnspecializedComptime {
                    detail: "ComptimeIf/ComptimeFor must be specialized by Pass 0 before Pass 3"
                        .to_owned(),
                });
            }
            BlockStmt::Let { .. }
            | BlockStmt::LocalArray { .. }
            | BlockStmt::Assign { .. }
            | BlockStmt::Store { .. }
            | BlockStmt::VecStore(_)
            | BlockStmt::AtomicRmw { .. }
            | BlockStmt::Comment(_) => unreachable!("handled by as_common_leaf"),
        }
    }
    Ok(())
}

fn verify_lane_stmts(
    stmts: &[LaneStmt],
    env: &mut ProofEnv<'_>,
    counts: &mut Pass3Counts,
) -> Result<(), BlockPassError> {
    for stmt in stmts {
        if let Some(leaf) = stmt.as_common_leaf() {
            verify_common_leaf(leaf, env, counts)?;
            continue;
        }
        match stmt {
            LaneStmt::ComptimeIf { .. } | LaneStmt::ComptimeFor { .. } => {
                return Err(BlockPassError::UnspecializedComptime {
                    detail:
                        "LaneStmt ComptimeIf/ComptimeFor must be specialized by Pass 0 before Passes 2-4"
                            .to_owned(),
                });
            }
            LaneStmt::If {
                cond,
                then_body,
                else_body,
            } => verify_lane_if(cond, then_body, else_body, env, counts)?,
            LaneStmt::For {
                var,
                start,
                end,
                step,
                body,
                ..
            } => {
                let header = LoopHeader {
                    var,
                    start,
                    end,
                    step,
                };
                verify_lane_for(&header, body, env, counts)?;
            }
            LaneStmt::Let { .. }
            | LaneStmt::LocalArray { .. }
            | LaneStmt::Assign { .. }
            | LaneStmt::Store { .. }
            | LaneStmt::VecStore(_)
            | LaneStmt::AtomicRmw { .. }
            | LaneStmt::Comment(_) => unreachable!("handled by as_common_leaf"),
        }
    }
    Ok(())
}

fn verify_lane_if(
    cond: &BlockExpr,
    then_body: &[LaneStmt],
    else_body: &[LaneStmt],
    env: &mut ProofEnv<'_>,
    counts: &mut Pass3Counts,
) -> Result<(), BlockPassError> {
    verify_expr(cond, env, counts)?;
    let mut then_env = env.clone();
    then_env.active_guards.push(cond.clone());
    verify_lane_stmts(then_body, &mut then_env, counts)?;
    let mut else_env = env.clone();
    else_env.active_guards.push(negate_guard(cond));
    verify_lane_stmts(else_body, &mut else_env, counts)?;
    let mut written = BTreeSet::new();
    lane_writes(then_body, &mut written);
    lane_writes(else_body, &mut written);
    env.join(&then_env, &written);
    env.join(&else_env, &written);
    Ok(())
}

fn verify_lane_for(
    header: &LoopHeader<'_>,
    body: &[LaneStmt],
    env: &mut ProofEnv<'_>,
    counts: &mut Pass3Counts,
) -> Result<(), BlockPassError> {
    let mut written = BTreeSet::new();
    lane_writes(body, &mut written);
    verify_loop(header, &written, env, counts, |env, counts| {
        verify_lane_stmts(body, env, counts)
    })
}

/// Verify a fallback that runs instead of a tile operation if its guard fails.
fn verify_fallback<'k>(
    guard_cond: &BlockExpr,
    fallback: &[BlockStmt],
    before: ProofEnv<'k>,
    env: &mut ProofEnv<'k>,
    counts: &mut Pass3Counts,
) -> Result<(), BlockPassError> {
    verify_expr(guard_cond, &before, counts)?;
    let mut fallback_env = before;
    fallback_env.active_guards.push(negate_guard(guard_cond));
    verify_block_stmts(fallback, &mut fallback_env, counts)?;
    let mut written = BTreeSet::new();
    block_writes(fallback, &mut written);
    env.join(&fallback_env, &written);
    Ok(())
}

/// Collect the variables and buffers that the statements write.
fn block_writes<'a>(stmts: &'a [BlockStmt], out: &mut BTreeSet<&'a str>) {
    for stmt in stmts {
        if let Some(leaf) = stmt.as_common_leaf() {
            leaf_writes(leaf, out);
            continue;
        }
        match stmt {
            BlockStmt::BlockReduce { dst, scratch, .. } => {
                out.extend([dst.as_str(), scratch.as_str()]);
            }
            BlockStmt::AsyncCopy(AsyncCopyOp::Copy { dst_shared, .. }) => {
                out.insert(dst_shared);
            }
            BlockStmt::CopyTile(ct) => {
                out.insert(&ct.dst_buf);
            }
            BlockStmt::UniformIf {
                then_body,
                else_body,
                ..
            } => {
                block_writes(then_body, out);
                block_writes(else_body, out);
            }
            BlockStmt::UniformFor { var, body, .. } => {
                out.insert(var);
                block_writes(body, out);
            }
            BlockStmt::LanePredicated { body, .. } => lane_writes(body, out),
            BlockStmt::LaneIf {
                then_body,
                else_body,
                ..
            } => {
                lane_writes(then_body, out);
                lane_writes(else_body, out);
            }
            BlockStmt::LaneFor { var, body, .. } => {
                out.insert(var);
                lane_writes(body, out);
            }
            BlockStmt::MmaTile(mma) => {
                out.extend(mma_target(mma));
                block_writes(&mma.fast_body, out);
                if let MmaTailGuard::UniformGuarded { tail_fallback, .. } = &mma.tail_guard {
                    block_writes(tail_fallback, out);
                }
            }
            BlockStmt::FragStore(fs) => {
                out.insert(&fs.dst_buf);
                if let Some(MmaTailGuard::UniformGuarded { tail_fallback, .. }) = &fs.guard {
                    block_writes(tail_fallback, out);
                }
            }
            _ => {}
        }
    }
}

fn lane_writes<'a>(stmts: &'a [LaneStmt], out: &mut BTreeSet<&'a str>) {
    for stmt in stmts {
        if let Some(leaf) = stmt.as_common_leaf() {
            leaf_writes(leaf, out);
            continue;
        }
        match stmt {
            LaneStmt::If {
                then_body,
                else_body,
                ..
            } => {
                lane_writes(then_body, out);
                lane_writes(else_body, out);
            }
            LaneStmt::For { var, body, .. } => {
                out.insert(var);
                lane_writes(body, out);
            }
            _ => {}
        }
    }
}

fn leaf_writes<'a>(leaf: CommonLeafStmtRef<'a>, out: &mut BTreeSet<&'a str>) {
    match leaf {
        CommonLeafStmtRef::Let { name, .. }
        | CommonLeafStmtRef::Assign { name, .. }
        | CommonLeafStmtRef::LocalArray { name, .. } => {
            out.insert(name);
        }
        CommonLeafStmtRef::AtomicRmw { dst, buf, .. } => {
            out.insert(buf);
            out.extend(dst);
        }
        CommonLeafStmtRef::Store { buf, .. } => {
            out.insert(buf);
        }
        CommonLeafStmtRef::VecStore(vs) => {
            out.insert(&vs.buf);
        }
        CommonLeafStmtRef::Comment(_) => {}
    }
}

/// The buffer that a matrix product writes itself.
fn mma_target(mma: &MmaTileOp) -> Option<&str> {
    let compute = mma.compute.as_ref()?;
    let direct = compute.direct_dst.as_ref();
    Some(direct.map_or(&compute.c_shared, |dst| &dst.dst_buf))
}

fn verify_expr(
    expr: &BlockExpr,
    env: &ProofEnv<'_>,
    counts: &mut Pass3Counts,
) -> Result<(), BlockPassError> {
    match expr {
        BlockExpr::IntLit(..)
        | BlockExpr::UIntLit(..)
        | BlockExpr::FloatLit(..)
        | BlockExpr::BoolLit(_)
        | BlockExpr::Var(_)
        | BlockExpr::Builtin(_) => Ok(()),
        BlockExpr::Cast { expr, .. }
        | BlockExpr::CodecConvert { expr, .. }
        | BlockExpr::Unary { expr, .. }
        | BlockExpr::WarpReduce { value: expr, .. }
        | BlockExpr::VecExtract { vec: expr, .. } => verify_expr(expr, env, counts),
        BlockExpr::Binary { op, lhs, rhs } => {
            if *op == BlockBinaryOp::Mul && (is_f16_16384_lit(lhs) || is_f16_16384_lit(rhs)) {
                return Err(BlockPassError::Fp16FastMathOverflow {
                    detail: "F16 multiplication by 16384.0 overflows under Metal fast-math; \
                             use QuantDecodeMode::BitConstructF16 or LutF32 instead"
                        .to_owned(),
                });
            }
            verify_expr(lhs, env, counts)?;
            verify_expr(rhs, env, counts)
        }
        BlockExpr::Fma { a, b, c } => {
            if is_f16_16384_lit(a) || is_f16_16384_lit(b) {
                return Err(BlockPassError::Fp16FastMathOverflow {
                    detail: "F16 FMA with 16384.0 overflows under Metal fast-math".to_owned(),
                });
            }
            verify_expr(a, env, counts)?;
            verify_expr(b, env, counts)?;
            verify_expr(c, env, counts)
        }
        BlockExpr::Dot4I8 { a, b, acc: c }
        | BlockExpr::Select {
            cond: a,
            then_val: b,
            else_val: c,
        } => {
            verify_expr(a, env, counts)?;
            verify_expr(b, env, counts)?;
            verify_expr(c, env, counts)
        }
        BlockExpr::Load {
            buf,
            elem_ty,
            index,
            align,
            ..
        } => {
            verify_expr(index, env, counts)?;
            verify_scalar_align(buf, *elem_ty, index, align, env)
        }
        BlockExpr::VecLoad(vl) => {
            verify_expr(&vl.index, env, counts)?;
            verify_vec_align(vl, env)?;
            counts.vecs += 1;
            Ok(())
        }
        BlockExpr::QuantRead(q) => {
            for e in [
                Some(&*q.data_base),
                Some(&*q.scale_base),
                Some(&*q.block_index),
                Some(&*q.n_blocks),
                Some(&*q.elem_in_block),
                q.outer_scale.as_deref(),
            ]
            .into_iter()
            .flatten()
            {
                verify_expr(e, env, counts)?;
            }
            verify_quant_access(q, env)?;
            counts.quants += 1;
            Ok(())
        }
        BlockExpr::WarpShuffleXor { value, mask } => {
            verify_expr(value, env, counts)?;
            verify_expr(mask, env, counts)
        }
    }
}

fn is_f16_16384_lit(expr: &BlockExpr) -> bool {
    match expr {
        BlockExpr::FloatLit(v, ScalarType::F16) => (v.abs() - 16384.0).abs() < 1e-6,
        BlockExpr::Cast {
            expr,
            to: ScalarType::F16,
        } => matches!(
            expr.as_ref(),
            BlockExpr::FloatLit(v, _) if (v.abs() - 16384.0).abs() < 1e-6
        ),
        _ => false,
    }
}

// Both operands are indexed in elements, while the transfer and proof
// widths are in bytes. The two buffers can have different storage types.
fn verify_async_copy(
    copy: &AsyncCopyOp,
    env: &ProofEnv<'_>,
    counts: &mut Pass3Counts,
) -> Result<(), BlockPassError> {
    let AsyncCopyOp::Copy {
        label,
        dst_shared,
        dst_index,
        src_global,
        src_index,
        bytes,
        align,
    } = copy
    else {
        return Ok(());
    };
    verify_expr(dst_index, env, counts)?;
    verify_expr(src_index, env, counts)?;
    let invalid = |detail| BlockPassError::InvalidAsyncCopy {
        label: label.clone(),
        detail,
    };
    if !matches!(bytes, 4 | 8 | 16) {
        return Err(invalid(format!("expected 4, 8 or 16 bytes, found {bytes}")));
    }
    let src = env
        .kernel
        .abi
        .buffers()
        .find(|b| b.name == *src_global)
        .ok_or_else(|| invalid(format!("unknown global buffer `{src_global}`")))?;
    let dst = env
        .kernel
        .shared_allocs
        .iter()
        .find(|a| a.name == *dst_shared)
        .ok_or_else(|| invalid(format!("unknown shared allocation `{dst_shared}`")))?;
    let src_size = ScalarType::from_quant_encoding(src.encoding).byte_size();
    verify_align_proof(label, *bytes, src_size, src_index, align, env)?;
    verify_align_proof(
        label,
        *bytes,
        dst.elem_ty.byte_size(),
        dst_index,
        align,
        env,
    )?;
    counts.vecs += 1;
    Ok(())
}

fn verify_scalar_align(
    buf: &str,
    elem_ty: ScalarType,
    index: &BlockExpr,
    align: &AlignProof,
    env: &ProofEnv<'_>,
) -> Result<(), BlockPassError> {
    match align {
        AlignProof::Unaligned => Ok(()),
        AlignProof::StaticMultiple(req) => {
            verify_align_proof(buf, *req, elem_ty.byte_size(), index, align, env)
        }
        AlignProof::RuntimeGuarded { alignment, .. } => {
            verify_align_proof(buf, *alignment, elem_ty.byte_size(), index, align, env)
        }
    }
}

fn verify_vec_align(vs: &VecLoadStore, env: &ProofEnv<'_>) -> Result<(), BlockPassError> {
    verify_align_proof(
        &vs.label,
        vs.access_bytes(),
        vs.elem_ty.byte_size(),
        &vs.index,
        &vs.align,
        env,
    )
}

fn verify_align_proof(
    label: &str,
    required_bytes: usize,
    elem_bytes: usize,
    index: &BlockExpr,
    align: &AlignProof,
    env: &ProofEnv<'_>,
) -> Result<(), BlockPassError> {
    if required_bytes <= elem_bytes && matches!(align, AlignProof::Unaligned) {
        return Ok(());
    }
    match align {
        AlignProof::Unaligned => Err(BlockPassError::UnalignedVectorAccess {
            label: label.to_owned(),
            required_bytes,
            detail: format!(
                "{required_bytes}-byte access `{label}` requires AlignProof::StaticMultiple or RuntimeGuarded"
            ),
        }),
        AlignProof::StaticMultiple(claimed) => {
            let need = required_bytes.max(*claimed);
            let idx_factor = symbolic_factor(index, &env.known_factors);
            let byte_factor = idx_factor.saturating_mul(elem_bytes);
            if need == 0 || !byte_factor.is_multiple_of(need) {
                return Err(BlockPassError::AlignmentProofFailed {
                    label: label.to_owned(),
                    required_bytes: need,
                    detail: format!(
                        "symbolic byte-offset factor is {byte_factor}B (elem={elem_bytes}B * idx_factor={idx_factor}), \
                         which is not a proven multiple of {need}B (e.g., dynamic odd stride / odd n_blk)"
                    ),
                });
            }
            Ok(())
        }
        AlignProof::RuntimeGuarded {
            alignment,
            guard_expr,
        } => {
            let need = required_bytes.max(*alignment);
            if !has_dominating_alignment_guard(&env.active_guards, guard_expr, need) {
                return Err(BlockPassError::MissingRuntimeAlignmentGuard {
                    label: label.to_owned(),
                    required_bytes: need,
                    guard_expr: guard_expr.clone(),
                });
            }
            Ok(())
        }
    }
}

fn verify_quant_access(q: &BlockQuantAccess, env: &ProofEnv<'_>) -> Result<(), BlockPassError> {
    if eval_const_u64(&q.n_blocks) == Some(0) {
        return Err(BlockPassError::UnguardedQuantAccess {
            label: q.label.clone(),
            detail: "BlockQuantAccess has trivial zero `n_blocks` bound".to_owned(),
        });
    }
    if q.predicated || has_dominating_upper_bound(&env.active_guards, &q.block_index, &q.n_blocks) {
        return Ok(());
    }
    Err(BlockPassError::UnguardedQuantAccess {
        label: q.label.clone(),
        detail: format!(
            "BlockQuantAccess `{}` on `{}`/`{}` is neither predicated nor dominated by a `< n_blocks` bounds guard",
            q.label, q.data_buf, q.scale_buf
        ),
    })
}

fn verify_swizzle_mode(label: &str, swizzle: SwizzleMode) -> Result<(), BlockPassError> {
    if let SwizzleMode::Xor { bits, shift, .. } = swizzle
        && (bits > 4 || shift < 1)
    {
        return Err(BlockPassError::InvalidSwizzle {
            label: label.to_owned(),
            detail: format!(
                "SwizzleMode::Xor requires bits <= 4 and shift >= 1, got bits={bits}, shift={shift}"
            ),
        });
    }
    Ok(())
}

fn verify_fragment_dims(
    op_name: &str,
    label: &str,
    frag_name: &str,
    m: u8,
    n: u8,
    env: &ProofEnv<'_>,
) -> Result<(), BlockPassError> {
    let Some(&(frag_rows, frag_cols, _)) = env.fragments.get(frag_name) else {
        return Err(BlockPassError::InvalidTileFragment {
            label: label.to_owned(),
            detail: format!(
                "{op_name} `{label}` references undeclared TileFragment `{frag_name}` (declare with FragZero first)"
            ),
        });
    };
    if frag_rows != m || frag_cols != n {
        return Err(BlockPassError::InvalidTileFragment {
            label: label.to_owned(),
            detail: format!(
                "{op_name} `{label}` dimensions ({m}x{n}) do not match TileFragment `{frag_name}` ({frag_rows}x{frag_cols})"
            ),
        });
    }
    Ok(())
}

fn verify_copy_tile(
    ct: &CopyTileOp,
    env: &ProofEnv<'_>,
    counts: &mut Pass3Counts,
) -> Result<(), BlockPassError> {
    if ct.rows == 0 || ct.cols == 0 {
        return Err(BlockPassError::InvalidTileFragment {
            label: ct.label.clone(),
            detail: format!(
                "CopyTile `{}` requires non-zero tile dimensions, got {}x{}",
                ct.label, ct.rows, ct.cols
            ),
        });
    }
    if !matches!(ct.src_space, MemSpace::Global | MemSpace::Shared)
        || !matches!(ct.dst_space, MemSpace::Global | MemSpace::Shared)
    {
        return Err(BlockPassError::InvalidTileFragment {
            label: ct.label.clone(),
            detail: format!(
                "CopyTile `{}` only supports Global/Shared transfers (got {:?} -> {:?})",
                ct.label, ct.src_space, ct.dst_space
            ),
        });
    }
    verify_swizzle_mode(&ct.label, ct.swizzle)?;
    for e in [
        Some(&ct.src_offset),
        Some(&ct.src_stride),
        Some(&ct.dst_offset),
        Some(&ct.dst_stride),
        ct.row_limit.as_ref(),
        ct.col_limit.as_ref(),
    ]
    .into_iter()
    .flatten()
    {
        verify_expr(e, env, counts)?;
    }
    if !matches!(ct.align, AlignProof::Unaligned) {
        let check_offset = if ct.src_space == MemSpace::Global {
            &ct.src_offset
        } else {
            &ct.dst_offset
        };
        verify_scalar_align(&ct.label, ct.elem_ty, check_offset, &ct.align, env)?;
        counts.vecs += 1;
    }
    Ok(())
}

fn verify_mma_accum(
    ma: &MmaAccumOp,
    env: &ProofEnv<'_>,
    counts: &mut Pass3Counts,
) -> Result<(), BlockPassError> {
    verify_swizzle_mode(&ma.label, ma.a_swizzle)?;
    verify_swizzle_mode(&ma.label, ma.b_swizzle)?;
    if ma.m == 0
        || ma.n == 0
        || ma.k == 0
        || !ma.m.is_multiple_of(8)
        || !ma.n.is_multiple_of(8)
        || !ma.k.is_multiple_of(8)
    {
        return Err(BlockPassError::InvalidTileFragment {
            label: ma.label.clone(),
            detail: format!(
                "MmaAccum `{}` dimensions ({}x{}x{}) must be non-zero multiples of 8",
                ma.label, ma.m, ma.n, ma.k
            ),
        });
    }
    verify_fragment_dims("MmaAccum", &ma.label, &ma.acc, ma.m, ma.n, env)?;
    for e in [&ma.a_offset, &ma.a_stride, &ma.b_offset, &ma.b_stride] {
        verify_expr(e, env, counts)?;
    }
    Ok(())
}

fn verify_frag_store(
    fs: &FragStoreOp,
    env: &mut ProofEnv<'_>,
    counts: &mut Pass3Counts,
) -> Result<(), BlockPassError> {
    if !matches!(fs.dst_space, MemSpace::Global | MemSpace::Shared) {
        return Err(BlockPassError::InvalidTileFragment {
            label: fs.label.clone(),
            detail: format!(
                "FragStore `{}` destination space must be Global or Shared (got {:?})",
                fs.label, fs.dst_space
            ),
        });
    }
    verify_fragment_dims("FragStore", &fs.label, &fs.src, fs.m, fs.n, env)?;
    for e in [
        Some(&fs.dst_offset),
        Some(&fs.dst_stride),
        fs.row_limit.as_ref(),
        fs.col_limit.as_ref(),
    ]
    .into_iter()
    .flatten()
    {
        verify_expr(e, env, counts)?;
    }
    let before = env.clone();
    env.forget(&fs.dst_buf);
    if let Some(MmaTailGuard::UniformGuarded {
        guard_cond,
        tail_fallback,
    }) = &fs.guard
    {
        verify_fallback(guard_cond, tail_fallback, before, env, counts)?;
    }
    Ok(())
}

fn verify_mma_tail_guard<'k>(
    mma: &MmaTileOp,
    before: ProofEnv<'k>,
    env: &mut ProofEnv<'k>,
    counts: &mut Pass3Counts,
) -> Result<(), BlockPassError> {
    let touches_device =
        mma.a_src == MmaSourceKind::DeviceTensor || mma.b_src == MmaSourceKind::DeviceTensor;
    let dynamic_context = mma.in_dynamic_loop || env.in_dynamic_loop;

    match &mma.tail_guard {
        MmaTailGuard::StaticallyFull => {
            if touches_device && dynamic_context {
                return Err(BlockPassError::UncheckedMmaTail {
                    label: mma.label.clone(),
                    detail: format!(
                        "MmaTile `{}` reads DeviceTensor inside a dynamic/ring loop without UniformGuarded tail_fallback",
                        mma.label
                    ),
                });
            }
            Ok(())
        }
        MmaTailGuard::UniformGuarded {
            guard_cond,
            tail_fallback,
        } => {
            if touches_device && dynamic_context && tail_fallback.is_empty() {
                return Err(BlockPassError::UncheckedMmaTail {
                    label: mma.label.clone(),
                    detail: format!(
                        "MmaTile `{}` has empty tail_fallback for partial/ring-wrap DeviceTensor step",
                        mma.label
                    ),
                });
            }
            verify_fallback(guard_cond, tail_fallback, before, env, counts)
        }
    }
}

fn symbolic_factor(expr: &BlockExpr, known: &BTreeMap<String, usize>) -> usize {
    match expr {
        BlockExpr::IntLit(v, _) => usize::try_from(v.unsigned_abs()).unwrap_or(1),
        BlockExpr::UIntLit(v, _) => usize::try_from(*v).unwrap_or(1),
        BlockExpr::Var(name) => known.get(name).copied().unwrap_or(1),
        BlockExpr::Cast { expr, .. } => symbolic_factor(expr, known),
        BlockExpr::Binary { op, lhs, rhs } => match op {
            BlockBinaryOp::Mul => {
                symbolic_factor(lhs, known).saturating_mul(symbolic_factor(rhs, known))
            }
            BlockBinaryOp::Add | BlockBinaryOp::Sub => {
                gcd_usize(symbolic_factor(lhs, known), symbolic_factor(rhs, known))
            }
            BlockBinaryOp::Shl => {
                let lf = symbolic_factor(lhs, known);
                if let Some(shift) = eval_const_u64(rhs).and_then(|s| u32::try_from(s).ok()) {
                    lf.saturating_mul(1usize.checked_shl(shift).unwrap_or(1))
                } else {
                    lf
                }
            }
            _ => 1,
        },
        _ => 1,
    }
}

fn eval_const_u64(expr: &BlockExpr) -> Option<u64> {
    match expr {
        BlockExpr::UIntLit(v, _) => Some(*v),
        BlockExpr::IntLit(v, _) => u64::try_from(*v).ok(),
        BlockExpr::Cast { expr, .. } => eval_const_u64(expr),
        _ => None,
    }
}

pub(super) const fn gcd_usize(mut a: usize, mut b: usize) -> usize {
    if a == 0 {
        return b;
    }
    if b == 0 {
        return a;
    }
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

fn negate_guard(cond: &BlockExpr) -> BlockExpr {
    if let BlockExpr::Binary { op, lhs, rhs } = cond {
        let inv = match op {
            BlockBinaryOp::Lt => Some(BlockBinaryOp::Ge),
            BlockBinaryOp::Le => Some(BlockBinaryOp::Gt),
            BlockBinaryOp::Gt => Some(BlockBinaryOp::Le),
            BlockBinaryOp::Ge => Some(BlockBinaryOp::Lt),
            BlockBinaryOp::Eq => Some(BlockBinaryOp::Ne),
            BlockBinaryOp::Ne => Some(BlockBinaryOp::Eq),
            _ => None,
        };
        if let Some(iop) = inv {
            return BlockExpr::Binary {
                op: iop,
                lhs: lhs.clone(),
                rhs: rhs.clone(),
            };
        }
    }
    cond.clone().unary(BlockUnaryOp::Not)
}

fn has_dominating_alignment_guard(
    guards: &[BlockExpr],
    guard_expr: &str,
    required_bytes: usize,
) -> bool {
    let mask_needed = required_bytes.saturating_sub(1) as u64;
    guards
        .iter()
        .any(|g| guard_proves_alignment(g, guard_expr, required_bytes as u64, mask_needed))
}

fn guard_proves_alignment(
    guard: &BlockExpr,
    target_var: &str,
    required: u64,
    mask_needed: u64,
) -> bool {
    match guard {
        BlockExpr::Binary {
            op: BlockBinaryOp::And,
            lhs,
            rhs,
        } => {
            guard_proves_alignment(lhs, target_var, required, mask_needed)
                || guard_proves_alignment(rhs, target_var, required, mask_needed)
        }
        BlockExpr::Binary {
            op: BlockBinaryOp::Eq,
            lhs,
            rhs,
        } => {
            let check_zero = |expr: &BlockExpr, zero: &BlockExpr| -> bool {
                if eval_const_u64(zero) != Some(0) {
                    return false;
                }
                match expr {
                    BlockExpr::Binary {
                        op: BlockBinaryOp::BitAnd,
                        lhs: a,
                        rhs: b,
                    } => {
                        (expr_mentions_var(a, target_var)
                            && eval_const_u64(b).is_some_and(|m| (m & mask_needed) == mask_needed))
                            || (expr_mentions_var(b, target_var)
                                && eval_const_u64(a)
                                    .is_some_and(|m| (m & mask_needed) == mask_needed))
                    }
                    BlockExpr::Binary {
                        op: BlockBinaryOp::Rem,
                        lhs: a,
                        rhs: b,
                    } => {
                        expr_mentions_var(a, target_var)
                            && eval_const_u64(b).is_some_and(|d| d > 0 && d % required == 0)
                    }
                    _ => false,
                }
            };
            check_zero(lhs, rhs) || check_zero(rhs, lhs)
        }
        _ => false,
    }
}

fn has_dominating_upper_bound(
    guards: &[BlockExpr],
    block_index: &BlockExpr,
    n_blocks: &BlockExpr,
) -> bool {
    guards
        .iter()
        .any(|g| guard_proves_upper_bound(g, block_index, n_blocks))
}

fn guard_proves_upper_bound(
    guard: &BlockExpr,
    block_index: &BlockExpr,
    n_blocks: &BlockExpr,
) -> bool {
    match guard {
        BlockExpr::Binary {
            op: BlockBinaryOp::And,
            lhs,
            rhs,
        } => {
            guard_proves_upper_bound(lhs, block_index, n_blocks)
                || guard_proves_upper_bound(rhs, block_index, n_blocks)
        }
        BlockExpr::Binary {
            op: BlockBinaryOp::Lt,
            lhs,
            rhs,
        } => {
            if lhs.as_ref() == block_index && rhs.as_ref() == n_blocks {
                return true;
            }
            if let (
                BlockExpr::Binary {
                    op: BlockBinaryOp::Shr,
                    lhs: bi_base,
                    rhs: bi_sh,
                },
                BlockExpr::Binary {
                    op: BlockBinaryOp::Shr,
                    lhs: nb_base,
                    rhs: nb_sh,
                },
            ) = (block_index, n_blocks)
                && bi_sh == nb_sh
                && lhs.as_ref() == bi_base.as_ref()
                && rhs.as_ref() == nb_base.as_ref()
            {
                return true;
            }
            false
        }
        _ => false,
    }
}

fn expr_mentions_var(expr: &BlockExpr, name: &str) -> bool {
    match expr {
        BlockExpr::Var(v) => v == name,
        BlockExpr::Cast { expr, .. }
        | BlockExpr::CodecConvert { expr, .. }
        | BlockExpr::Unary { expr, .. } => expr_mentions_var(expr, name),
        BlockExpr::Binary { lhs, rhs, .. } => {
            expr_mentions_var(lhs, name) || expr_mentions_var(rhs, name)
        }
        _ => false,
    }
}

/// Whether the value of an expression depends on a variable or a buffer.
fn expr_reads(expr: &BlockExpr, name: &str) -> bool {
    let reads = |expr: &BlockExpr| expr_reads(expr, name);
    match expr {
        BlockExpr::IntLit(..)
        | BlockExpr::UIntLit(..)
        | BlockExpr::FloatLit(..)
        | BlockExpr::BoolLit(_)
        | BlockExpr::Builtin(_) => false,
        BlockExpr::Var(var) => var == name,
        BlockExpr::Cast { expr, .. }
        | BlockExpr::CodecConvert { expr, .. }
        | BlockExpr::Unary { expr, .. }
        | BlockExpr::WarpReduce { value: expr, .. }
        | BlockExpr::VecExtract { vec: expr, .. } => reads(expr),
        BlockExpr::Binary { lhs, rhs, .. }
        | BlockExpr::WarpShuffleXor {
            value: lhs,
            mask: rhs,
        } => reads(lhs) || reads(rhs),
        BlockExpr::Fma { a, b, c }
        | BlockExpr::Dot4I8 { a, b, acc: c }
        | BlockExpr::Select {
            cond: a,
            then_val: b,
            else_val: c,
        } => reads(a) || reads(b) || reads(c),
        BlockExpr::Load { buf, index, .. } => buf == name || reads(index),
        BlockExpr::VecLoad(load) => load.buf == name || reads(&load.index),
        BlockExpr::QuantRead(q) => {
            q.data_buf == name
                || q.scale_buf == name
                || [
                    &q.data_base,
                    &q.scale_base,
                    &q.block_index,
                    &q.n_blocks,
                    &q.elem_in_block,
                ]
                .into_iter()
                .chain(&q.outer_scale)
                .any(|expr| reads(expr))
        }
    }
}
