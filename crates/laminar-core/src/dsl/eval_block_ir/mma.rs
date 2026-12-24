//! Tile-copy and MMA fragment evaluation helpers for [`super::CompiledBlockKernel`].

use anyhow::ensure;

use crate::dsl::{
    block_ir::{MemSpace, MmaSourceKind, ScalarType},
    scalar_codec::{bf16_to_f64, f16_to_f64, f64_to_bf16, f64_to_f16, fp8_e4m3_to_f64},
};

use super::{
    CCopyTile, CFragStore, CMmaAccum, CTileMmaCompute, EvalPrecision, Val,
    exec::{LaneCtx, ThreadCoords, read_global_elem, write_global_elem},
};

#[inline]
fn val_to_f64_with_ty(v: Val, ty: ScalarType) -> f64 {
    match ty {
        ScalarType::Fp8E4m3 => fp8_e4m3_to_f64(u8::try_from(v.as_u32() & 0xFF).unwrap_or(0)),
        ScalarType::F16 => f16_to_f64(u16::try_from(v.as_u32() & 0xFFFF).unwrap_or(0)),
        ScalarType::Bf16 => bf16_to_f64(u16::try_from(v.as_u32() & 0xFFFF).unwrap_or(0)),
        _ => v.as_f64(),
    }
}

#[inline]
fn read_mma_operand(
    ctx: &LaneCtx<'_, '_>,
    src: MmaSourceKind,
    slot: usize,
    idx: usize,
    ty: ScalarType,
) -> anyhow::Result<f64> {
    let raw = match src {
        MmaSourceKind::SharedTile => ctx.shared[slot + idx],
        MmaSourceKind::DeviceTensor => read_global_elem(
            &ctx.kernel.name,
            &ctx.kernel.buffer_names[slot],
            ctx.bufs[slot],
            ty,
            idx,
            ctx.prec,
        )?,
    };
    Ok(val_to_f64_with_ty(raw, ty))
}

#[inline]
fn fma_step(acc: &mut Val, a: f64, b: f64, prec: EvalPrecision) {
    *acc = match prec {
        EvalPrecision::F32 => Val::F32((a as f32).mul_add(b as f32, acc.as_f32())),
        EvalPrecision::F64 => Val::F64(a.mul_add(b, acc.as_f64())),
    };
}

pub(super) fn exec_tile_mma_compute(
    ctx: &mut LaneCtx<'_, '_>,
    comp: &CTileMmaCompute,
    regs0: &[Val],
    vec0: &[[Val; 8]],
    local0: &[Val],
    coord0: ThreadCoords,
) -> anyhow::Result<()> {
    let lda = ctx
        .eval_expr(&comp.lda, regs0, vec0, local0, coord0)?
        .as_usize();
    let ldb = ctx
        .eval_expr(&comp.ldb, regs0, vec0, local0, coord0)?
        .as_usize();
    let a_off = ctx
        .eval_expr(&comp.a_offset, regs0, vec0, local0, coord0)?
        .as_usize();
    let b_off = ctx
        .eval_expr(&comp.b_offset, regs0, vec0, local0, coord0)?
        .as_usize();
    let m_valid = ctx
        .eval_expr(&comp.m_valid, regs0, vec0, local0, coord0)?
        .as_usize()
        .min(comp.m);
    let n_valid = ctx
        .eval_expr(&comp.n_valid, regs0, vec0, local0, coord0)?
        .as_usize()
        .min(comp.n);
    let direct_info = if let Some(d) = &comp.direct_dst {
        let ldc = ctx
            .eval_expr(&d.ldc, regs0, vec0, local0, coord0)?
            .as_usize();
        let c_off = ctx
            .eval_expr(&d.c_offset, regs0, vec0, local0, coord0)?
            .as_usize();
        Some((d.buf_id, d.dst_ty, ldc, c_off, d.add_inplace))
    } else {
        None
    };

    for r in 0..comp.m {
        for c in 0..comp.n {
            let c_idx = comp.c_base + r * comp.n + c;
            if r >= m_valid || c >= n_valid {
                if direct_info.is_none() && comp.zero_init_c {
                    ctx.shared[c_idx] = Val::zero_for(ScalarType::F32, ctx.prec);
                }
                continue;
            }
            let mut acc = if let Some((buf_id, dst_ty, ldc, c_off, add_inplace)) = direct_info {
                if add_inplace {
                    let cur = read_global_elem(
                        &ctx.kernel.name,
                        &ctx.kernel.buffer_names[buf_id],
                        ctx.bufs[buf_id],
                        dst_ty,
                        c_off + r * ldc + c,
                        ctx.prec,
                    )?;
                    Val::float_val(val_to_f64_with_ty(cur, dst_ty), ctx.prec)
                } else {
                    Val::zero_for(ScalarType::F32, ctx.prec)
                }
            } else if comp.zero_init_c {
                Val::zero_for(ScalarType::F32, ctx.prec)
            } else {
                Val::float_val(ctx.shared[c_idx].as_f64(), ctx.prec)
            };

            for kk in 0..comp.k {
                let a_idx = a_off + r * lda + kk;
                let b_idx = if comp.transpose_b {
                    b_off + c * ldb + kk
                } else {
                    b_off + kk * ldb + c
                };
                let av = read_mma_operand(ctx, comp.a_src, comp.a_slot, a_idx, comp.a_ty)?;
                let bv = read_mma_operand(ctx, comp.b_src, comp.b_slot, b_idx, comp.b_ty)?;
                fma_step(&mut acc, av, bv, ctx.prec);
            }

            if let Some((buf_id, dst_ty, ldc, c_off, _)) = direct_info {
                let stored = match dst_ty {
                    ScalarType::F16 => Val::U32(u32::from(f64_to_f16(acc.as_f64()))),
                    ScalarType::Bf16 => Val::U32(u32::from(f64_to_bf16(acc.as_f64()))),
                    _ => acc,
                };
                write_global_elem(
                    &ctx.kernel.name,
                    &ctx.kernel.buffer_names[buf_id],
                    ctx.bufs[buf_id],
                    dst_ty,
                    c_off + r * ldc + c,
                    stored,
                )?;
            } else {
                ctx.shared[c_idx] = acc;
            }
        }
    }
    Ok(())
}

pub(super) fn exec_copy_tile(
    ctx: &mut LaneCtx<'_, '_>,
    ct: &CCopyTile,
    regs0: &[Val],
    vec0: &[[Val; 8]],
    local0: &[Val],
    coord0: ThreadCoords,
) -> anyhow::Result<()> {
    let src_off = ctx
        .eval_expr(&ct.src_offset, regs0, vec0, local0, coord0)?
        .as_usize();
    let src_stride = ctx
        .eval_expr(&ct.src_stride, regs0, vec0, local0, coord0)?
        .as_usize();
    let dst_off = ctx
        .eval_expr(&ct.dst_offset, regs0, vec0, local0, coord0)?
        .as_usize();
    let dst_stride = ctx
        .eval_expr(&ct.dst_stride, regs0, vec0, local0, coord0)?
        .as_usize();
    let rlim = match &ct.row_limit {
        Some(e) => ctx
            .eval_expr(e, regs0, vec0, local0, coord0)?
            .as_usize()
            .min(ct.rows),
        None => ct.rows,
    };
    let clim = match &ct.col_limit {
        Some(e) => ctx
            .eval_expr(e, regs0, vec0, local0, coord0)?
            .as_usize()
            .min(ct.cols),
        None => ct.cols,
    };
    let zero = Val::zero_for(ct.elem_ty, ctx.prec);
    let swizzle_src = ct.src_space == MemSpace::Shared && ct.dst_space != MemSpace::Shared;
    let swizzle_dst = ct.dst_space == MemSpace::Shared;

    for r in 0..ct.rows {
        for c in 0..ct.cols {
            let in_bounds = r < rlim && c < clim;
            let src_idx = if swizzle_src {
                src_off + ct.swizzle.apply_offset(r, c, src_stride)
            } else {
                src_off + r * src_stride + c
            };
            let dst_idx = if swizzle_dst {
                dst_off + ct.swizzle.apply_offset(r, c, dst_stride)
            } else {
                dst_off + r * dst_stride + c
            };

            let val = if in_bounds {
                match ct.src_space {
                    MemSpace::Global => read_global_elem(
                        &ctx.kernel.name,
                        &ctx.kernel.buffer_names[ct.src_slot],
                        ctx.bufs[ct.src_slot],
                        ct.elem_ty,
                        src_idx,
                        ctx.prec,
                    )?,
                    MemSpace::Shared => {
                        ensure!(
                            src_idx < ct.src_count,
                            "eval_block_ir(`{}`): CopyTile `{}` shared src index {src_idx} >= {}",
                            ctx.kernel.name,
                            ct.label,
                            ct.src_count
                        );
                        ctx.shared[ct.src_slot + src_idx]
                    }
                    _ => unreachable!("validated at compile time"),
                }
            } else {
                zero
            };

            match ct.dst_space {
                MemSpace::Shared => {
                    ensure!(
                        dst_idx < ct.dst_count,
                        "eval_block_ir(`{}`): CopyTile `{}` shared dst index {dst_idx} >= {}",
                        ctx.kernel.name,
                        ct.label,
                        ct.dst_count
                    );
                    ctx.shared[ct.dst_slot + dst_idx] = val;
                }
                MemSpace::Global => {
                    if in_bounds {
                        write_global_elem(
                            &ctx.kernel.name,
                            &ctx.kernel.buffer_names[ct.dst_slot],
                            ctx.bufs[ct.dst_slot],
                            ct.elem_ty,
                            dst_idx,
                            val,
                        )?;
                    }
                }
                _ => unreachable!("validated at compile time"),
            }
        }
    }
    Ok(())
}

pub(super) fn exec_mma_accum(
    ctx: &mut LaneCtx<'_, '_>,
    ma: &CMmaAccum,
    regs0: &[Val],
    vec0: &[[Val; 8]],
    local0: &[Val],
    coord0: ThreadCoords,
) -> anyhow::Result<()> {
    let a_off = ctx
        .eval_expr(&ma.a_offset, regs0, vec0, local0, coord0)?
        .as_usize();
    let a_stride = ctx
        .eval_expr(&ma.a_stride, regs0, vec0, local0, coord0)?
        .as_usize();
    let b_off = ctx
        .eval_expr(&ma.b_offset, regs0, vec0, local0, coord0)?
        .as_usize();
    let b_stride = ctx
        .eval_expr(&ma.b_stride, regs0, vec0, local0, coord0)?
        .as_usize();

    for r in 0..ma.m {
        for c in 0..ma.n {
            let f_idx = ma.frag_base + r * ma.n + c;
            let mut acc = Val::float_val(ctx.frags[f_idx].as_f64(), ctx.prec);
            for kk in 0..ma.k {
                let a_idx = a_off + ma.a_swizzle.apply_offset(r, kk, a_stride);
                ensure!(
                    a_idx < ma.a_count,
                    "eval_block_ir(`{}`): MmaAccum `{}` shared A index {a_idx} >= {}",
                    ctx.kernel.name,
                    ma.label,
                    ma.a_count
                );
                let b_idx = if ma.b_transposed {
                    b_off + ma.b_swizzle.apply_offset(c, kk, b_stride)
                } else {
                    b_off + ma.b_swizzle.apply_offset(kk, c, b_stride)
                };
                ensure!(
                    b_idx < ma.b_count,
                    "eval_block_ir(`{}`): MmaAccum `{}` shared B index {b_idx} >= {}",
                    ctx.kernel.name,
                    ma.label,
                    ma.b_count
                );
                let av = val_to_f64_with_ty(ctx.shared[ma.a_base + a_idx], ma.a_ty);
                let bv = val_to_f64_with_ty(ctx.shared[ma.b_base + b_idx], ma.b_ty);
                fma_step(&mut acc, av, bv, ctx.prec);
            }
            ctx.frags[f_idx] = acc;
        }
    }
    Ok(())
}

pub(super) fn exec_frag_store(
    ctx: &mut LaneCtx<'_, '_>,
    fs: &CFragStore,
    regs0: &[Val],
    vec0: &[[Val; 8]],
    local0: &[Val],
    coord0: ThreadCoords,
) -> anyhow::Result<()> {
    let dst_off = ctx
        .eval_expr(&fs.dst_offset, regs0, vec0, local0, coord0)?
        .as_usize();
    let dst_stride = ctx
        .eval_expr(&fs.dst_stride, regs0, vec0, local0, coord0)?
        .as_usize();
    let rlim = match &fs.row_limit {
        Some(e) => ctx
            .eval_expr(e, regs0, vec0, local0, coord0)?
            .as_usize()
            .min(fs.m),
        None => fs.m,
    };
    let clim = match &fs.col_limit {
        Some(e) => ctx
            .eval_expr(e, regs0, vec0, local0, coord0)?
            .as_usize()
            .min(fs.n),
        None => fs.n,
    };

    for r in 0..rlim {
        for c in 0..clim {
            let val = ctx.frags[fs.frag_base + r * fs.n + c];
            let stored = match fs.dst_ty {
                ScalarType::F16 => Val::U32(u32::from(f64_to_f16(val.as_f64()))),
                ScalarType::Bf16 => Val::U32(u32::from(f64_to_bf16(val.as_f64()))),
                other => val.coerce_to(other, ctx.prec),
            };
            let idx = dst_off + r * dst_stride + c;
            match fs.dst_space {
                MemSpace::Global => {
                    write_global_elem(
                        &ctx.kernel.name,
                        &ctx.kernel.buffer_names[fs.dst_slot],
                        ctx.bufs[fs.dst_slot],
                        fs.dst_ty,
                        idx,
                        stored,
                    )?;
                }
                MemSpace::Shared => {
                    ensure!(
                        idx < fs.dst_count,
                        "eval_block_ir(`{}`): FragStore `{}` shared dst index {idx} >= {}",
                        ctx.kernel.name,
                        fs.label,
                        fs.dst_count
                    );
                    ctx.shared[fs.dst_slot + idx] = stored;
                }
                _ => unreachable!("validated at compile time"),
            }
        }
    }
    Ok(())
}
