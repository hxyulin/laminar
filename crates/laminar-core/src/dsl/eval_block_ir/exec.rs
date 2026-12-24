//! Fast slot-indexed execution engine for [`CompiledBlockKernel`].

use std::ops::Range;

use anyhow::{Context as _, bail, ensure};

use crate::dsl::{
    block_ir::{
        AtomicOp, BlockBinaryOp, BlockBuiltin, BlockReduceOp, BlockUnaryOp, CodecConvertOp,
        MemSpace, ScalarType,
    },
    scalar_codec::{
        bf16_to_f64, f16_to_f64, f64_to_bf16, f64_to_f16, f64_to_fp4_e2m1, f64_to_fp8_e4m3,
        fp4_e2m1_to_f64, fp8_e4m3_to_f64, ue8m0_to_f64,
    },
};

use super::{
    CBlockStmt, CExpr, CForStep, CLaneStmt, CLeafStmt, CVecLoad, CompiledBlockKernel,
    EvalPrecision, EvalScalar, Val,
    mma::{exec_copy_tile, exec_frag_store, exec_mma_accum, exec_tile_mma_compute},
};

#[derive(Clone, Copy)]
pub(super) struct ThreadCoords {
    pub(super) bid: [u32; 3],
    pub(super) tid: [u32; 3],
    pub(super) bdim: [u32; 3],
    pub(super) gdim: [u32; 3],
    pub(super) linear_tid: u32,
}

#[inline]
pub(super) fn read_global_elem(
    kernel_name: &str,
    buf_name: &str,
    buf: &[u8],
    elem_ty: ScalarType,
    idx: usize,
    prec: EvalPrecision,
) -> anyhow::Result<Val> {
    let sz = elem_ty.byte_size();
    let off = idx.checked_mul(sz).with_context(|| {
        format!("eval_block_ir(`{kernel_name}`): index overflow on `{buf_name}`")
    })?;
    let end = off + sz;
    if end > buf.len() {
        bail!(
            "eval_block_ir(`{kernel_name}`): OOB global read on `{buf_name}` idx={idx} (byte {off}..{end}, len={})",
            buf.len()
        );
    }
    let val = match elem_ty {
        ScalarType::Bool => Val::Bool(buf[off] != 0),
        ScalarType::I8 => Val::I32(i32::from(buf[off].cast_signed())),
        ScalarType::U8 | ScalarType::Fp8E4m3 => Val::U32(u32::from(buf[off])),
        ScalarType::I16 => Val::I32(i32::from(i16::from_le_bytes([buf[off], buf[off + 1]]))),
        ScalarType::U16 | ScalarType::F16 | ScalarType::Bf16 => {
            Val::U32(u32::from(u16::from_le_bytes([buf[off], buf[off + 1]])))
        }
        ScalarType::I32 => Val::I32(i32::from_le_bytes([
            buf[off],
            buf[off + 1],
            buf[off + 2],
            buf[off + 3],
        ])),
        ScalarType::U32 => Val::U32(u32::from_le_bytes([
            buf[off],
            buf[off + 1],
            buf[off + 2],
            buf[off + 3],
        ])),
        ScalarType::I64 => Val::I64(i64::from_le_bytes(
            buf[off..end].try_into().expect("8-byte slice"),
        )),
        ScalarType::U64 => Val::U64(u64::from_le_bytes(
            buf[off..end].try_into().expect("8-byte slice"),
        )),
        ScalarType::F32 => {
            let f = f32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]]);
            match prec {
                EvalPrecision::F32 => Val::F32(f),
                EvalPrecision::F64 => Val::F64(f64::from(f)),
            }
        }
        ScalarType::F64 => Val::F64(f64::from_le_bytes(
            buf[off..end].try_into().expect("8-byte slice"),
        )),
    };
    Ok(val)
}

#[inline]
pub(super) fn write_global_elem(
    kernel_name: &str,
    buf_name: &str,
    buf: &mut [u8],
    elem_ty: ScalarType,
    idx: usize,
    val: Val,
) -> anyhow::Result<()> {
    let sz = elem_ty.byte_size();
    let off = idx.checked_mul(sz).with_context(|| {
        format!("eval_block_ir(`{kernel_name}`): index overflow on `{buf_name}`")
    })?;
    let end = off + sz;
    if end > buf.len() {
        bail!(
            "eval_block_ir(`{kernel_name}`): OOB global write on `{buf_name}` idx={idx} (byte {off}..{end}, len={})",
            buf.len()
        );
    }
    match elem_ty {
        ScalarType::Bool => buf[off] = u8::from(val.as_bool()),
        ScalarType::I8 => buf[off] = (val.as_i32() as i8).cast_unsigned(),
        ScalarType::U8 => buf[off] = val.as_u32() as u8,
        ScalarType::Fp8E4m3 => {
            buf[off] = match val {
                Val::U32(b) => b as u8,
                other => f64_to_fp8_e4m3(other.as_f64()),
            };
        }
        ScalarType::I16 => buf[off..end].copy_from_slice(&(val.as_i32() as i16).to_le_bytes()),
        ScalarType::U16 => buf[off..end].copy_from_slice(&(val.as_u32() as u16).to_le_bytes()),
        ScalarType::F16 => {
            let bits = match val {
                Val::U32(b) => b as u16,
                other => f64_to_f16(other.as_f64()),
            };
            buf[off..end].copy_from_slice(&bits.to_le_bytes());
        }
        ScalarType::Bf16 => {
            let bits = match val {
                Val::U32(b) => b as u16,
                other => f64_to_bf16(other.as_f64()),
            };
            buf[off..end].copy_from_slice(&bits.to_le_bytes());
        }
        ScalarType::I32 => buf[off..end].copy_from_slice(&val.as_i32().to_le_bytes()),
        ScalarType::U32 => buf[off..end].copy_from_slice(&val.as_u32().to_le_bytes()),
        ScalarType::I64 => buf[off..end].copy_from_slice(&val.as_i64().to_le_bytes()),
        ScalarType::U64 => buf[off..end].copy_from_slice(&val.as_u64().to_le_bytes()),
        ScalarType::F32 => buf[off..end].copy_from_slice(&val.as_f32().to_le_bytes()),
        ScalarType::F64 => buf[off..end].copy_from_slice(&val.as_f64().to_le_bytes()),
    }
    Ok(())
}

#[inline]
fn eval_codec(op: CodecConvertOp, v: Val, prec: EvalPrecision) -> Val {
    match op {
        CodecConvertOp::Bf16ToF32 => {
            let f = match v {
                Val::U32(bits) => bf16_to_f64(bits as u16),
                other => other.as_f64(),
            };
            Val::float_val(f, prec)
        }
        CodecConvertOp::F32ToBf16 => Val::U32(u32::from(f64_to_bf16(v.as_f64()))),
        CodecConvertOp::F16ToF32 => {
            let f = match v {
                Val::U32(bits) => f16_to_f64(bits as u16),
                other => other.as_f64(),
            };
            Val::float_val(f, prec)
        }
        CodecConvertOp::F32ToF16 => Val::U32(u32::from(f64_to_f16(v.as_f64()))),
        CodecConvertOp::E4m3ToF32 => Val::float_val(fp8_e4m3_to_f64(v.as_u32() as u8), prec),
        CodecConvertOp::F32ToE4m3 => Val::U32(u32::from(f64_to_fp8_e4m3(v.as_f64()))),
        CodecConvertOp::E2m1NibbleToF32 => {
            Val::float_val(fp4_e2m1_to_f64((v.as_u32() & 0xF) as u8), prec)
        }
        CodecConvertOp::F32ToE2m1Nibble => Val::U32(u32::from(f64_to_fp4_e2m1(v.as_f64()))),
        CodecConvertOp::Ue8m0ToF32 => Val::float_val(ue8m0_to_f64(v.as_u32() as u8), prec),
        CodecConvertOp::F32BitsToU32 => Val::U32(v.as_f32().to_bits()),
        CodecConvertOp::U32BitsToF32 => Val::float_val(f64::from(f32::from_bits(v.as_u32())), prec),
        CodecConvertOp::F32ToOrderedU32 => {
            let u = v.as_f32().to_bits();
            let mask = if (u & 0x8000_0000) != 0 {
                0xFFFF_FFFF
            } else {
                0x8000_0000
            };
            Val::U32(u ^ mask)
        }
    }
}

#[inline]
fn eval_atomic_rmw_val(
    op: AtomicOp,
    old: Val,
    delta: Val,
    elem_ty: ScalarType,
    prec: EvalPrecision,
) -> Val {
    match op {
        AtomicOp::Add => match elem_ty {
            ScalarType::U32 => Val::U32(old.as_u32().wrapping_add(delta.as_u32())),
            ScalarType::I32 => Val::I32(old.as_i32().wrapping_add(delta.as_i32())),
            ScalarType::F32 => match prec {
                EvalPrecision::F32 => Val::F32(old.as_f32() + delta.as_f32()),
                EvalPrecision::F64 => Val::F64(old.as_f64() + delta.as_f64()),
            },
            other => eval_binary(BlockBinaryOp::Add, old, delta, prec).coerce_to(other, prec),
        },
    }
}

macro_rules! float_unary {
    ($prec:expr, $v:expr, |$x:ident| $body:expr) => {
        match $prec {
            EvalPrecision::F32 => {
                let $x = $v.as_f32();
                Val::F32($body)
            }
            EvalPrecision::F64 => {
                let $x = $v.as_f64();
                Val::F64($body)
            }
        }
    };
}

#[inline]
fn eval_unary(op: BlockUnaryOp, v: Val, prec: EvalPrecision) -> Val {
    match op {
        BlockUnaryOp::Neg => match v {
            Val::F32(x) => Val::F32(-x),
            Val::F64(x) => Val::F64(-x),
            Val::I32(x) => Val::I32(x.wrapping_neg()),
            Val::I64(x) => Val::I64(x.wrapping_neg()),
            Val::U32(x) => Val::U32(x.wrapping_neg()),
            Val::U64(x) => Val::U64(x.wrapping_neg()),
            Val::Bool(b) => Val::Bool(!b),
        },
        BlockUnaryOp::Not => Val::Bool(!v.as_bool()),
        BlockUnaryOp::Abs => float_unary!(prec, v, |x| x.abs()),
        BlockUnaryOp::Sqrt => float_unary!(prec, v, |x| x.sqrt()),
        BlockUnaryOp::Rsqrt => float_unary!(prec, v, |x| 1.0 / x.sqrt()),
        BlockUnaryOp::Exp => float_unary!(prec, v, |x| x.exp()),
        BlockUnaryOp::FastExp2 => float_unary!(prec, v, |x| x.exp2()),
        BlockUnaryOp::Log => float_unary!(prec, v, |x| x.ln()),
        BlockUnaryOp::Tanh => float_unary!(prec, v, |x| x.tanh()),
        BlockUnaryOp::Sigmoid => float_unary!(prec, v, |x| 1.0 / (1.0 + (-x).exp())),
        BlockUnaryOp::Silu => float_unary!(prec, v, |x| x / (1.0 + (-x).exp())),
        BlockUnaryOp::Floor => float_unary!(prec, v, |x| x.floor()),
        BlockUnaryOp::Ceil => float_unary!(prec, v, |x| x.ceil()),
        BlockUnaryOp::RoundEven => float_unary!(prec, v, |x| x.round_ties_even()),
        BlockUnaryOp::Sin => float_unary!(prec, v, |x| x.sin()),
        BlockUnaryOp::Cos => float_unary!(prec, v, |x| x.cos()),
    }
}

macro_rules! eval_float_binop {
    ($op:expr, $a:expr, $b:expr, $ctor:path) => {
        match $op {
            BlockBinaryOp::Add => $ctor($a + $b),
            BlockBinaryOp::Sub => $ctor($a - $b),
            BlockBinaryOp::Mul => $ctor($a * $b),
            BlockBinaryOp::Div => $ctor($a / $b),
            BlockBinaryOp::Rem => $ctor($a % $b),
            BlockBinaryOp::Min => $ctor($a.min($b)),
            BlockBinaryOp::Max => $ctor($a.max($b)),
            BlockBinaryOp::Eq => Val::Bool($a == $b),
            BlockBinaryOp::Ne => Val::Bool($a != $b),
            BlockBinaryOp::Lt => Val::Bool($a < $b),
            BlockBinaryOp::Le => Val::Bool($a <= $b),
            BlockBinaryOp::Gt => Val::Bool($a > $b),
            BlockBinaryOp::Ge => Val::Bool($a >= $b),
            _ => $ctor(0.0),
        }
    };
}

macro_rules! eval_int_binop {
    ($op:expr, $a:expr, $b:expr, $sh:expr, $ctor:path, $div:expr, $rem:expr) => {
        match $op {
            BlockBinaryOp::Add => $ctor($a.wrapping_add($b)),
            BlockBinaryOp::Sub => $ctor($a.wrapping_sub($b)),
            BlockBinaryOp::Mul => $ctor($a.wrapping_mul($b)),
            BlockBinaryOp::Div => $ctor($div),
            BlockBinaryOp::Rem => $ctor($rem),
            BlockBinaryOp::BitAnd => $ctor($a & $b),
            BlockBinaryOp::BitOr => $ctor($a | $b),
            BlockBinaryOp::BitXor => $ctor($a ^ $b),
            BlockBinaryOp::Shl => $ctor($a.wrapping_shl($sh)),
            BlockBinaryOp::Shr => $ctor($a.wrapping_shr($sh)),
            BlockBinaryOp::Min => $ctor($a.min($b)),
            BlockBinaryOp::Max => $ctor($a.max($b)),
            BlockBinaryOp::Eq => Val::Bool($a == $b),
            BlockBinaryOp::Ne => Val::Bool($a != $b),
            BlockBinaryOp::Lt => Val::Bool($a < $b),
            BlockBinaryOp::Le => Val::Bool($a <= $b),
            BlockBinaryOp::Gt => Val::Bool($a > $b),
            BlockBinaryOp::Ge => Val::Bool($a >= $b),
            _ => $ctor(0),
        }
    };
}

#[expect(
    clippy::float_cmp,
    reason = "Matches exact IEEE float equality semantics for BlockIr tie-breaking."
)]
#[inline]
fn eval_binary(op: BlockBinaryOp, lhs: Val, rhs: Val, prec: EvalPrecision) -> Val {
    match op {
        BlockBinaryOp::And => return Val::Bool(lhs.as_bool() && rhs.as_bool()),
        BlockBinaryOp::Or => return Val::Bool(lhs.as_bool() || rhs.as_bool()),
        BlockBinaryOp::Pow => {
            return match prec {
                EvalPrecision::F32 => Val::F32(lhs.as_f32().powf(rhs.as_f32())),
                EvalPrecision::F64 => Val::F64(lhs.as_f64().powf(rhs.as_f64())),
            };
        }
        _ => {}
    }

    if lhs.is_float() || rhs.is_float() {
        return match prec {
            EvalPrecision::F32 => eval_float_binop!(op, lhs.as_f32(), rhs.as_f32(), Val::F32),
            EvalPrecision::F64 => eval_float_binop!(op, lhs.as_f64(), rhs.as_f64(), Val::F64),
        };
    }

    match (lhs, rhs) {
        (Val::U64(_), _) | (_, Val::U64(_)) => {
            let (a, b) = (lhs.as_u64(), rhs.as_u64());
            eval_int_binop!(
                op,
                a,
                b,
                b as u32,
                Val::U64,
                a.checked_div(b).unwrap_or(0),
                a.checked_rem(b).unwrap_or(0)
            )
        }
        (Val::I64(_), _) | (_, Val::I64(_)) => {
            let (a, b) = (lhs.as_i64(), rhs.as_i64());
            eval_int_binop!(
                op,
                a,
                b,
                b.cast_unsigned() as u32,
                Val::I64,
                if b == 0 { 0 } else { a.wrapping_div(b) },
                if b == 0 { 0 } else { a.wrapping_rem(b) }
            )
        }
        (Val::I32(a), Val::I32(b)) => eval_int_binop!(
            op,
            a,
            b,
            b.cast_unsigned(),
            Val::I32,
            if b == 0 { 0 } else { a.wrapping_div(b) },
            if b == 0 { 0 } else { a.wrapping_rem(b) }
        ),
        _ => {
            let (a, b) = (lhs.as_u32(), rhs.as_u32());
            eval_int_binop!(
                op,
                a,
                b,
                b,
                Val::U32,
                a.checked_div(b).unwrap_or(0),
                a.checked_rem(b).unwrap_or(0)
            )
        }
    }
}

pub(super) struct LaneCtx<'a, 'b> {
    pub(super) kernel: &'a CompiledBlockKernel,
    pub(super) bufs: &'a mut [&'b mut [u8]],
    pub(super) shared: &'a mut [Val],
    pub(super) frags: &'a mut [Val],
    pub(super) prec: EvalPrecision,
}

impl LaneCtx<'_, '_> {
    #[expect(
        clippy::too_many_lines,
        reason = "Evaluates all CExpr variants directly on dense register slices."
    )]
    #[inline]
    pub(super) fn eval_expr(
        &self,
        expr: &CExpr,
        regs: &[Val],
        vec_regs: &[[Val; 8]],
        local: &[Val],
        tc: ThreadCoords,
    ) -> anyhow::Result<Val> {
        match expr {
            CExpr::IntLit(v, ScalarType::I64) => Ok(Val::I64(*v)),
            CExpr::IntLit(v, _) => Ok(Val::I32(*v as i32)),
            CExpr::UIntLit(v, ScalarType::U64) => Ok(Val::U64(*v)),
            CExpr::UIntLit(v, _) => Ok(Val::U32(*v as u32)),
            CExpr::FloatLit(v, ScalarType::F64) => Ok(Val::F64(*v)),
            CExpr::FloatLit(v, ScalarType::F16) => Ok(Val::U32(u32::from(f64_to_f16(*v)))),
            CExpr::FloatLit(v, ScalarType::Bf16) => Ok(Val::U32(u32::from(f64_to_bf16(*v)))),
            CExpr::FloatLit(v, _) => Ok(Val::float_val(*v, self.prec)),
            CExpr::BoolLit(b) => Ok(Val::Bool(*b)),
            CExpr::Var(slot) => Ok(regs[*slot]),
            CExpr::Builtin(b) => Ok(match b {
                BlockBuiltin::BlockIdxX => Val::U32(tc.bid[0]),
                BlockBuiltin::BlockIdxY => Val::U32(tc.bid[1]),
                BlockBuiltin::BlockIdxZ => Val::U32(tc.bid[2]),
                BlockBuiltin::ThreadIdxX => Val::U32(tc.tid[0]),
                BlockBuiltin::ThreadIdxY => Val::U32(tc.tid[1]),
                BlockBuiltin::ThreadIdxZ => Val::U32(tc.tid[2]),
                BlockBuiltin::BlockDimX => Val::U32(tc.bdim[0]),
                BlockBuiltin::GridDimX => Val::U32(tc.gdim[0]),
                BlockBuiltin::GridDimY => Val::U32(tc.gdim[1]),
                BlockBuiltin::WarpId => Val::U32(tc.linear_tid >> 5),
                BlockBuiltin::LaneId => Val::U32(tc.linear_tid & 31),
            }),
            CExpr::Cast { expr, to } => Ok(self
                .eval_expr(expr, regs, vec_regs, local, tc)?
                .coerce_to(*to, self.prec)),
            CExpr::CodecConvert { op, expr } => Ok(eval_codec(
                *op,
                self.eval_expr(expr, regs, vec_regs, local, tc)?,
                self.prec,
            )),
            CExpr::Unary { op, expr } => Ok(eval_unary(
                *op,
                self.eval_expr(expr, regs, vec_regs, local, tc)?,
                self.prec,
            )),
            CExpr::Binary { op, lhs, rhs } => {
                // Short-circuit logical && and || (important for guarded memory loads!).
                if *op == BlockBinaryOp::And {
                    let l = self.eval_expr(lhs, regs, vec_regs, local, tc)?.as_bool();
                    return Ok(Val::Bool(
                        l && self.eval_expr(rhs, regs, vec_regs, local, tc)?.as_bool(),
                    ));
                }
                if *op == BlockBinaryOp::Or {
                    let l = self.eval_expr(lhs, regs, vec_regs, local, tc)?.as_bool();
                    return Ok(Val::Bool(
                        l || self.eval_expr(rhs, regs, vec_regs, local, tc)?.as_bool(),
                    ));
                }
                let l = self.eval_expr(lhs, regs, vec_regs, local, tc)?;
                let r = self.eval_expr(rhs, regs, vec_regs, local, tc)?;
                Ok(eval_binary(*op, l, r, self.prec))
            }
            CExpr::Fma { a, b, c } => {
                let va = self.eval_expr(a, regs, vec_regs, local, tc)?;
                let vb = self.eval_expr(b, regs, vec_regs, local, tc)?;
                let vc = self.eval_expr(c, regs, vec_regs, local, tc)?;
                Ok(match self.prec {
                    EvalPrecision::F32 => Val::F32(va.as_f32().mul_add(vb.as_f32(), vc.as_f32())),
                    EvalPrecision::F64 => Val::F64(va.as_f64().mul_add(vb.as_f64(), vc.as_f64())),
                })
            }
            CExpr::Dot4I8 { a, b, acc } => {
                let au = self.eval_expr(a, regs, vec_regs, local, tc)?.as_u32();
                let bu = self.eval_expr(b, regs, vec_regs, local, tc)?.as_u32();
                let mut sum = self.eval_expr(acc, regs, vec_regs, local, tc)?.as_i32();
                for sh in [0u32, 8, 16, 24] {
                    let ab = i32::from((((au >> sh) & 0xFF) as u8).cast_signed());
                    let bb = i32::from((((bu >> sh) & 0xFF) as u8).cast_signed());
                    sum = sum.wrapping_add(ab * bb);
                }
                Ok(Val::I32(sum))
            }
            CExpr::Select {
                cond,
                then_val,
                else_val,
            } => {
                if self.eval_expr(cond, regs, vec_regs, local, tc)?.as_bool() {
                    self.eval_expr(then_val, regs, vec_regs, local, tc)
                } else {
                    self.eval_expr(else_val, regs, vec_regs, local, tc)
                }
            }
            CExpr::LoadGlobal {
                buf_id,
                elem_ty,
                index,
            } => {
                let idx = self.eval_expr(index, regs, vec_regs, local, tc)?.as_usize();
                read_global_elem(
                    &self.kernel.name,
                    &self.kernel.buffer_names[*buf_id],
                    self.bufs[*buf_id],
                    *elem_ty,
                    idx,
                    self.prec,
                )
            }
            CExpr::LoadShared { base, count, index } => {
                let idx = self.eval_expr(index, regs, vec_regs, local, tc)?.as_usize();
                ensure!(
                    idx < *count,
                    "eval_block_ir(`{}`): OOB shared read idx={idx} count={count}",
                    self.kernel.name
                );
                Ok(self.shared[*base + idx])
            }
            CExpr::LoadLocal { base, len, index } => {
                let idx = self.eval_expr(index, regs, vec_regs, local, tc)?.as_usize();
                ensure!(
                    idx < *len,
                    "eval_block_ir(`{}`): OOB local read idx={idx} len={len}",
                    self.kernel.name
                );
                Ok(local[*base + idx])
            }
            CExpr::VecExtract { vec_slot, lane } => Ok(vec_regs[*vec_slot][usize::from(*lane)]),
            CExpr::QuantRead(q) => {
                let bi = self
                    .eval_expr(&q.block_index, regs, vec_regs, local, tc)?
                    .as_u64();
                let nb = self
                    .eval_expr(&q.n_blocks, regs, vec_regs, local, tc)?
                    .as_u64();
                if q.predicated && bi >= nb {
                    return Ok(Val::float_val(0.0, self.prec));
                }
                let dbase = self
                    .eval_expr(&q.data_base, regs, vec_regs, local, tc)?
                    .as_u64();
                let sbase = self
                    .eval_expr(&q.scale_base, regs, vec_regs, local, tc)?
                    .as_u64();
                let eib = self
                    .eval_expr(&q.elem_in_block, regs, vec_regs, local, tc)?
                    .as_u64();
                let byte_idx = (dbase + bi * 8 + (eib >> 1)) as usize;
                let shift = ((eib & 1) << 2) as u32;
                let packed = read_global_elem(
                    &self.kernel.name,
                    &self.kernel.buffer_names[q.data_buf],
                    self.bufs[q.data_buf],
                    ScalarType::U8,
                    byte_idx,
                    self.prec,
                )?
                .as_u32();
                let nib = ((packed >> shift) & 0xF) as u8;
                let sc_byte = read_global_elem(
                    &self.kernel.name,
                    &self.kernel.buffer_names[q.scale_buf],
                    self.bufs[q.scale_buf],
                    ScalarType::U8,
                    (sbase + bi) as usize,
                    self.prec,
                )?
                .as_u32() as u8;
                let sc = fp8_e4m3_to_f64(sc_byte);
                let full_sc = match &q.outer_scale {
                    Some(os) => {
                        let o = self.eval_expr(os, regs, vec_regs, local, tc)?.as_f64();
                        match self.prec {
                            EvalPrecision::F32 => f64::from((sc as f32) * (o as f32)),
                            EvalPrecision::F64 => sc * o,
                        }
                    }
                    None => sc,
                };
                let e2m1 = fp4_e2m1_to_f64(nib);
                Ok(match self.prec {
                    EvalPrecision::F32 => Val::F32((e2m1 as f32) * (full_sc as f32)),
                    EvalPrecision::F64 => Val::F64(e2m1 * full_sc),
                })
            }
            CExpr::WarpShuffleXor { .. } | CExpr::WarpReduce { .. } => bail!(
                "eval_block_ir(`{}`): warp collective cannot be evaluated in single-lane context",
                self.kernel.name
            ),
        }
    }

    fn eval_vec_load(
        &self,
        vl: &CVecLoad,
        regs: &[Val],
        vec_regs: &[[Val; 8]],
        local: &[Val],
        tc: ThreadCoords,
    ) -> anyhow::Result<[Val; 8]> {
        let base_idx = self
            .eval_expr(&vl.index, regs, vec_regs, local, tc)?
            .as_usize();
        let mut out = [Val::default(); 8];
        for lane in 0..usize::from(vl.lanes) {
            out[lane] = match vl.space {
                MemSpace::Global | MemSpace::Constant => read_global_elem(
                    &self.kernel.name,
                    &self.kernel.buffer_names[vl.slot],
                    self.bufs[vl.slot],
                    vl.elem_ty,
                    base_idx + lane,
                    self.prec,
                )?,
                MemSpace::Shared => self.shared[vl.slot + base_idx + lane],
                MemSpace::Register => local[vl.slot + base_idx + lane],
            };
        }
        Ok(out)
    }

    /// Executes a single [`CLeafStmt`] for one thread lane.
    #[expect(
        clippy::too_many_lines,
        reason = "Executes all CLeafStmt variants directly on dense register/memory slices."
    )]
    #[inline]
    fn exec_leaf(
        &mut self,
        leaf: &CLeafStmt,
        regs: &mut [Val],
        vec_regs: &mut [[Val; 8]],
        local: &mut [Val],
        tc: ThreadCoords,
    ) -> anyhow::Result<()> {
        match leaf {
            CLeafStmt::LetScalar { slot, ty, expr, .. }
            | CLeafStmt::Assign { slot, ty, expr, .. } => {
                let v = self.eval_expr(expr, regs, vec_regs, local, tc)?;
                regs[*slot] = v.coerce_to(*ty, self.prec);
            }
            CLeafStmt::LetVec { vec_slot, load } => {
                vec_regs[*vec_slot] = self.eval_vec_load(load, regs, vec_regs, local, tc)?;
            }
            CLeafStmt::StoreGlobal {
                buf_id,
                elem_ty,
                index,
                value,
            } => {
                let idx = self.eval_expr(index, regs, vec_regs, local, tc)?.as_usize();
                let val = self.eval_expr(value, regs, vec_regs, local, tc)?;
                write_global_elem(
                    &self.kernel.name,
                    &self.kernel.buffer_names[*buf_id],
                    self.bufs[*buf_id],
                    *elem_ty,
                    idx,
                    val,
                )?;
            }
            CLeafStmt::StoreShared {
                base,
                count,
                elem_ty,
                index,
                value,
            } => {
                let idx = self.eval_expr(index, regs, vec_regs, local, tc)?.as_usize();
                ensure!(
                    idx < *count,
                    "eval_block_ir(`{}`): OOB shared write idx={idx} count={count}",
                    self.kernel.name
                );
                let val = self
                    .eval_expr(value, regs, vec_regs, local, tc)?
                    .coerce_to(*elem_ty, self.prec);
                self.shared[*base + idx] = val;
            }
            CLeafStmt::StoreLocal {
                base,
                len,
                elem_ty,
                index,
                value,
            } => {
                let idx = self.eval_expr(index, regs, vec_regs, local, tc)?.as_usize();
                ensure!(
                    idx < *len,
                    "eval_block_ir(`{}`): OOB local write idx={idx} len={len}",
                    self.kernel.name
                );
                let val = self
                    .eval_expr(value, regs, vec_regs, local, tc)?
                    .coerce_to(*elem_ty, self.prec);
                local[*base + idx] = val;
            }
            CLeafStmt::AtomicRmwGlobal {
                dst,
                buf_id,
                elem_ty,
                index,
                value,
                op,
            } => {
                let idx = self.eval_expr(index, regs, vec_regs, local, tc)?.as_usize();
                let delta = self.eval_expr(value, regs, vec_regs, local, tc)?;
                let old = read_global_elem(
                    &self.kernel.name,
                    &self.kernel.buffer_names[*buf_id],
                    self.bufs[*buf_id],
                    *elem_ty,
                    idx,
                    self.prec,
                )?;
                let updated = eval_atomic_rmw_val(*op, old, delta, *elem_ty, self.prec);
                write_global_elem(
                    &self.kernel.name,
                    &self.kernel.buffer_names[*buf_id],
                    self.bufs[*buf_id],
                    *elem_ty,
                    idx,
                    updated,
                )?;
                if let Some((slot, ty)) = dst {
                    regs[*slot] = old.coerce_to(*ty, self.prec);
                }
            }
            CLeafStmt::AtomicRmwShared {
                dst,
                base,
                count,
                elem_ty,
                index,
                value,
                op,
            } => {
                let idx = self.eval_expr(index, regs, vec_regs, local, tc)?.as_usize();
                ensure!(
                    idx < *count,
                    "eval_block_ir(`{}`): OOB shared atomic idx={idx} count={count}",
                    self.kernel.name
                );
                let delta = self.eval_expr(value, regs, vec_regs, local, tc)?;
                let old = self.shared[*base + idx];
                self.shared[*base + idx] =
                    eval_atomic_rmw_val(*op, old, delta, *elem_ty, self.prec);
                if let Some((slot, ty)) = dst {
                    regs[*slot] = old.coerce_to(*ty, self.prec);
                }
            }
        }
        Ok(())
    }

    fn exec_lane_stmts(
        &mut self,
        stmts: &[CLaneStmt],
        regs: &mut [Val],
        vec_regs: &mut [[Val; 8]],
        local: &mut [Val],
        tc: ThreadCoords,
    ) -> anyhow::Result<()> {
        for stmt in stmts {
            match stmt {
                CLaneStmt::Leaf(leaf) => self.exec_leaf(leaf, regs, vec_regs, local, tc)?,
                CLaneStmt::If {
                    cond,
                    then_body,
                    else_body,
                } => {
                    if self.eval_expr(cond, regs, vec_regs, local, tc)?.as_bool() {
                        self.exec_lane_stmts(then_body, regs, vec_regs, local, tc)?;
                    } else if !else_body.is_empty() {
                        self.exec_lane_stmts(else_body, regs, vec_regs, local, tc)?;
                    }
                }
                CLaneStmt::For {
                    slot,
                    ty,
                    start,
                    end,
                    step,
                    body,
                } => {
                    let _ = exec_lane_for_loop(
                        self,
                        *slot,
                        *ty,
                        start,
                        end,
                        step,
                        regs,
                        vec_regs,
                        local,
                        tc,
                        |ctx, r, vr, lc| {
                            ctx.exec_lane_stmts(body, r, vr, lc, tc)?;
                            Ok(false)
                        },
                    )?;
                }
            }
        }
        Ok(())
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "Shared single-lane Add/Shr loop driver used by LaneFor, CLaneStmt::For, and UniformFor fast path."
)]
fn exec_lane_for_loop<F>(
    ctx: &mut LaneCtx<'_, '_>,
    slot: usize,
    ty: ScalarType,
    start: &CExpr,
    end: &CExpr,
    step: &CForStep,
    regs: &mut [Val],
    vec_regs: &mut [[Val; 8]],
    local: &mut [Val],
    tc: ThreadCoords,
    mut body_fn: F,
) -> anyhow::Result<bool>
where
    F: FnMut(&mut LaneCtx<'_, '_>, &mut [Val], &mut [[Val; 8]], &mut [Val]) -> anyhow::Result<bool>,
{
    let mut cur = ctx
        .eval_expr(start, regs, vec_regs, local, tc)?
        .coerce_to(ty, ctx.prec);
    let end_v = ctx
        .eval_expr(end, regs, vec_regs, local, tc)?
        .coerce_to(ty, ctx.prec);
    match step {
        CForStep::Add(step_expr) => {
            let step_v = ctx
                .eval_expr(step_expr, regs, vec_regs, local, tc)?
                .coerce_to(ty, ctx.prec);
            while eval_binary(BlockBinaryOp::Lt, cur, end_v, ctx.prec).as_bool() {
                regs[slot] = cur;
                if body_fn(ctx, regs, vec_regs, local)? {
                    return Ok(true);
                }
                cur =
                    eval_binary(BlockBinaryOp::Add, cur, step_v, ctx.prec).coerce_to(ty, ctx.prec);
            }
        }
        CForStep::Shr(shift) => {
            let sh = Val::U32(*shift);
            while eval_binary(BlockBinaryOp::Gt, cur, end_v, ctx.prec).as_bool() {
                regs[slot] = cur;
                if body_fn(ctx, regs, vec_regs, local)? {
                    return Ok(true);
                }
                cur = eval_binary(BlockBinaryOp::Shr, cur, sh, ctx.prec).coerce_to(ty, ctx.prec);
            }
        }
    }
    Ok(false)
}

#[expect(
    clippy::too_many_arguments,
    reason = "Reduces a value expression over a contiguous thread range (warp or CTA) in F32 or F64."
)]
fn reduce_thread_range(
    ctx: &LaneCtx<'_, '_>,
    op: BlockReduceOp,
    value: &CExpr,
    regs_all: &[Val],
    vec_all: &[[Val; 8]],
    local_all: &[Val],
    coords: &[ThreadCoords],
    range: Range<usize>,
) -> anyhow::Result<Val> {
    let nv = ctx.kernel.num_vars;
    let nvv = ctx.kernel.num_vec_vars;
    let nl = ctx.kernel.local_mem_len;
    match ctx.prec {
        EvalPrecision::F32 => {
            let mut acc = match op {
                BlockReduceOp::Sum => 0.0_f32,
                BlockReduceOp::Max => -3.402_823_5e38_f32,
                BlockReduceOp::Min => 3.402_823_5e38_f32,
            };
            for (t, &tc) in coords.iter().enumerate().take(range.end).skip(range.start) {
                let r = &regs_all[t * nv..(t + 1) * nv];
                let vr = &vec_all[t * nvv..(t + 1) * nvv];
                let lc = &local_all[t * nl..(t + 1) * nl];
                let v = ctx.eval_expr(value, r, vr, lc, tc)?.as_f32();
                match op {
                    BlockReduceOp::Sum => acc += v,
                    BlockReduceOp::Max => acc = acc.max(v),
                    BlockReduceOp::Min => acc = acc.min(v),
                }
            }
            Ok(Val::F32(acc))
        }
        EvalPrecision::F64 => {
            let mut acc = match op {
                BlockReduceOp::Sum => 0.0_f64,
                BlockReduceOp::Max => f64::NEG_INFINITY,
                BlockReduceOp::Min => f64::INFINITY,
            };
            for (t, &tc) in coords.iter().enumerate().take(range.end).skip(range.start) {
                let r = &regs_all[t * nv..(t + 1) * nv];
                let vr = &vec_all[t * nvv..(t + 1) * nvv];
                let lc = &local_all[t * nl..(t + 1) * nl];
                let v = ctx.eval_expr(value, r, vr, lc, tc)?.as_f64();
                match op {
                    BlockReduceOp::Sum => acc += v,
                    BlockReduceOp::Max => acc = acc.max(v),
                    BlockReduceOp::Min => acc = acc.min(v),
                }
            }
            Ok(Val::F64(acc))
        }
    }
}

/// Executes CTA-uniform block statements in lockstep across `n_threads`.
/// Returns `Ok(true)` if CTA exited via `UniformEarlyReturn`.
#[expect(
    clippy::too_many_lines,
    reason = "Lockstep CTA block-statement interpreter across all BlockStmt variants."
)]
pub(super) fn exec_cta_stmts(
    ctx: &mut LaneCtx<'_, '_>,
    stmts: &[CBlockStmt],
    regs_all: &mut [Val],
    vec_all: &mut [[Val; 8]],
    local_all: &mut [Val],
    coords: &[ThreadCoords],
) -> anyhow::Result<bool> {
    let n_threads = coords.len();
    let nv = ctx.kernel.num_vars;
    let nvv = ctx.kernel.num_vec_vars;
    let nl = ctx.kernel.local_mem_len;

    for stmt in stmts {
        match stmt {
            CBlockStmt::Leaf(leaf) => {
                if let Some((slot, ty, expr)) = leaf.warp_assign() {
                    exec_warp_expr_assign(
                        ctx, slot, ty, expr, regs_all, vec_all, local_all, coords,
                    )?;
                } else {
                    for (t, &tc) in coords.iter().enumerate() {
                        let r = &mut regs_all[t * nv..(t + 1) * nv];
                        let vr = &mut vec_all[t * nvv..(t + 1) * nvv];
                        let lc = &mut local_all[t * nl..(t + 1) * nl];
                        ctx.exec_leaf(leaf, r, vr, lc, tc)?;
                    }
                }
            }
            CBlockStmt::UniformEarlyReturn { cond } => {
                if ctx
                    .eval_expr(
                        cond,
                        &regs_all[0..nv],
                        &vec_all[0..nvv],
                        &local_all[0..nl],
                        coords[0],
                    )?
                    .as_bool()
                {
                    return Ok(true);
                }
            }
            CBlockStmt::UniformIf {
                cond,
                then_body,
                else_body,
            } => {
                let c = ctx
                    .eval_expr(
                        cond,
                        &regs_all[0..nv],
                        &vec_all[0..nvv],
                        &local_all[0..nl],
                        coords[0],
                    )?
                    .as_bool();
                if c {
                    if exec_cta_stmts(ctx, then_body, regs_all, vec_all, local_all, coords)? {
                        return Ok(true);
                    }
                } else if !else_body.is_empty()
                    && exec_cta_stmts(ctx, else_body, regs_all, vec_all, local_all, coords)?
                {
                    return Ok(true);
                }
            }
            CBlockStmt::UniformFor {
                slot,
                ty,
                start,
                end,
                step,
                body,
            } => {
                let mut cur = ctx
                    .eval_expr(
                        start,
                        &regs_all[0..nv],
                        &vec_all[0..nvv],
                        &local_all[0..nl],
                        coords[0],
                    )?
                    .coerce_to(*ty, ctx.prec);
                let end_v = ctx
                    .eval_expr(
                        end,
                        &regs_all[0..nv],
                        &vec_all[0..nvv],
                        &local_all[0..nl],
                        coords[0],
                    )?
                    .coerce_to(*ty, ctx.prec);
                match step {
                    CForStep::Add(step_expr) => {
                        let step_v = ctx
                            .eval_expr(
                                step_expr,
                                &regs_all[0..nv],
                                &vec_all[0..nvv],
                                &local_all[0..nl],
                                coords[0],
                            )?
                            .coerce_to(*ty, ctx.prec);
                        while eval_binary(BlockBinaryOp::Lt, cur, end_v, ctx.prec).as_bool() {
                            for t in 0..n_threads {
                                regs_all[t * nv + *slot] = cur;
                            }
                            if exec_cta_stmts(ctx, body, regs_all, vec_all, local_all, coords)? {
                                return Ok(true);
                            }
                            cur = eval_binary(BlockBinaryOp::Add, cur, step_v, ctx.prec)
                                .coerce_to(*ty, ctx.prec);
                        }
                    }
                    CForStep::Shr(shift) => {
                        let sh = Val::U32(*shift);
                        while eval_binary(BlockBinaryOp::Gt, cur, end_v, ctx.prec).as_bool() {
                            for t in 0..n_threads {
                                regs_all[t * nv + *slot] = cur;
                            }
                            if exec_cta_stmts(ctx, body, regs_all, vec_all, local_all, coords)? {
                                return Ok(true);
                            }
                            cur = eval_binary(BlockBinaryOp::Shr, cur, sh, ctx.prec)
                                .coerce_to(*ty, ctx.prec);
                        }
                    }
                }
            }
            CBlockStmt::LanePredicated { cond, body } => {
                for (t, &tc) in coords.iter().enumerate() {
                    let r = &mut regs_all[t * nv..(t + 1) * nv];
                    let vr = &mut vec_all[t * nvv..(t + 1) * nvv];
                    let lc = &mut local_all[t * nl..(t + 1) * nl];
                    if ctx.eval_expr(cond, r, vr, lc, tc)?.as_bool() {
                        ctx.exec_lane_stmts(body, r, vr, lc, tc)?;
                    }
                }
            }
            CBlockStmt::LaneIf {
                cond,
                then_body,
                else_body,
            } => {
                for (t, &tc) in coords.iter().enumerate() {
                    let r = &mut regs_all[t * nv..(t + 1) * nv];
                    let vr = &mut vec_all[t * nvv..(t + 1) * nvv];
                    let lc = &mut local_all[t * nl..(t + 1) * nl];
                    if ctx.eval_expr(cond, r, vr, lc, tc)?.as_bool() {
                        ctx.exec_lane_stmts(then_body, r, vr, lc, tc)?;
                    } else if !else_body.is_empty() {
                        ctx.exec_lane_stmts(else_body, r, vr, lc, tc)?;
                    }
                }
            }
            CBlockStmt::LaneFor {
                slot,
                ty,
                start,
                end,
                step,
                body,
            } => {
                for (t, &tc) in coords.iter().enumerate() {
                    let r = &mut regs_all[t * nv..(t + 1) * nv];
                    let vr = &mut vec_all[t * nvv..(t + 1) * nvv];
                    let lc = &mut local_all[t * nl..(t + 1) * nl];
                    let _ = exec_lane_for_loop(
                        ctx,
                        *slot,
                        *ty,
                        start,
                        end,
                        step,
                        r,
                        vr,
                        lc,
                        tc,
                        |c, r, vr, lc| {
                            c.exec_lane_stmts(body, r, vr, lc, tc)?;
                            Ok(false)
                        },
                    )?;
                }
            }
            CBlockStmt::Sync => {}
            CBlockStmt::BlockReduce {
                dst_slot,
                op,
                value,
                width,
            } => {
                let active = (*width as usize).min(n_threads);
                let result = reduce_thread_range(
                    ctx,
                    *op,
                    value,
                    regs_all,
                    vec_all,
                    local_all,
                    coords,
                    0..active,
                )?;
                for t in 0..n_threads {
                    regs_all[t * nv + *dst_slot] = result;
                }
            }
            CBlockStmt::AsyncCopy {
                dst_base,
                dst_count,
                dst_elem_ty,
                dst_index,
                src_buf,
                src_index,
                bytes,
            } => {
                let elems = (*bytes / dst_elem_ty.byte_size().max(1)).max(1);
                for (t, &tc) in coords.iter().enumerate() {
                    let r = &regs_all[t * nv..(t + 1) * nv];
                    let vr = &vec_all[t * nvv..(t + 1) * nvv];
                    let lc = &local_all[t * nl..(t + 1) * nl];
                    let di = ctx.eval_expr(dst_index, r, vr, lc, tc)?.as_usize();
                    let si = ctx.eval_expr(src_index, r, vr, lc, tc)?.as_usize();
                    ensure!(
                        di + elems <= *dst_count,
                        "eval_block_ir(`{}`): OOB AsyncCopy shared write",
                        ctx.kernel.name
                    );
                    for k in 0..elems {
                        ctx.shared[*dst_base + di + k] = read_global_elem(
                            &ctx.kernel.name,
                            &ctx.kernel.buffer_names[*src_buf],
                            ctx.bufs[*src_buf],
                            *dst_elem_ty,
                            si + k,
                            ctx.prec,
                        )?;
                    }
                }
            }
            CBlockStmt::MmaTile {
                guard_cond,
                compute,
                fast_body,
                tail_fallback,
            } => {
                let take_fast = match guard_cond {
                    None => true,
                    Some(c) => ctx
                        .eval_expr(
                            c,
                            &regs_all[0..nv],
                            &vec_all[0..nvv],
                            &local_all[0..nl],
                            coords[0],
                        )?
                        .as_bool(),
                };
                if take_fast {
                    if let Some(comp) = compute {
                        exec_tile_mma_compute(
                            ctx,
                            comp,
                            &regs_all[0..nv],
                            &vec_all[0..nvv],
                            &local_all[0..nl],
                            coords[0],
                        )?;
                    }
                    if exec_cta_stmts(ctx, fast_body, regs_all, vec_all, local_all, coords)? {
                        return Ok(true);
                    }
                } else if exec_cta_stmts(ctx, tail_fallback, regs_all, vec_all, local_all, coords)?
                {
                    return Ok(true);
                }
            }
            CBlockStmt::CopyTile(ct) => {
                exec_copy_tile(
                    ctx,
                    ct,
                    &regs_all[0..nv],
                    &vec_all[0..nvv],
                    &local_all[0..nl],
                    coords[0],
                )?;
            }
            CBlockStmt::FragZero { base, len, elem_ty } => {
                ctx.frags[*base..*base + *len].fill(Val::zero_for(*elem_ty, ctx.prec));
            }
            CBlockStmt::MmaAccum(ma) => {
                exec_mma_accum(
                    ctx,
                    ma,
                    &regs_all[0..nv],
                    &vec_all[0..nvv],
                    &local_all[0..nl],
                    coords[0],
                )?;
            }
            CBlockStmt::FragStore(fs) => {
                let take_fast = match &fs.guard_cond {
                    None => true,
                    Some(c) => ctx
                        .eval_expr(
                            c,
                            &regs_all[0..nv],
                            &vec_all[0..nvv],
                            &local_all[0..nl],
                            coords[0],
                        )?
                        .as_bool(),
                };
                if take_fast {
                    exec_frag_store(
                        ctx,
                        fs,
                        &regs_all[0..nv],
                        &vec_all[0..nvv],
                        &local_all[0..nl],
                        coords[0],
                    )?;
                } else if exec_cta_stmts(
                    ctx,
                    &fs.tail_fallback,
                    regs_all,
                    vec_all,
                    local_all,
                    coords,
                )? {
                    return Ok(true);
                }
            }
        }
    }
    Ok(false)
}

#[expect(
    clippy::too_many_arguments,
    reason = "Evaluates WarpReduce and WarpShuffleXor lockstep across each 32-lane warp."
)]
fn exec_warp_expr_assign(
    ctx: &LaneCtx<'_, '_>,
    slot: usize,
    ty: ScalarType,
    expr: &CExpr,
    regs_all: &mut [Val],
    vec_all: &[[Val; 8]],
    local_all: &[Val],
    coords: &[ThreadCoords],
) -> anyhow::Result<()> {
    let n_threads = coords.len();
    let nv = ctx.kernel.num_vars;
    let nvv = ctx.kernel.num_vec_vars;
    let nl = ctx.kernel.local_mem_len;

    match expr {
        CExpr::WarpReduce { op, value } => {
            let mut warp_start = 0usize;
            while warp_start < n_threads {
                let warp_end = (warp_start + 32).min(n_threads);
                let result = reduce_thread_range(
                    ctx,
                    *op,
                    value,
                    regs_all,
                    vec_all,
                    local_all,
                    coords,
                    warp_start..warp_end,
                )?;
                let coerced = result.coerce_to(ty, ctx.prec);
                for t in warp_start..warp_end {
                    regs_all[t * nv + slot] = coerced;
                }
                warp_start = warp_end;
            }
            Ok(())
        }
        CExpr::WarpShuffleXor { value, mask } => {
            let mut vals = [Val::default(); 32];
            let mut masks = [0u32; 32];
            let mut warp_start = 0usize;
            while warp_start < n_threads {
                let warp_end = (warp_start + 32).min(n_threads);
                let warp_len = warp_end - warp_start;
                for lane in 0..warp_len {
                    let t = warp_start + lane;
                    let r = &regs_all[t * nv..(t + 1) * nv];
                    let vr = &vec_all[t * nvv..(t + 1) * nvv];
                    let lc = &local_all[t * nl..(t + 1) * nl];
                    vals[lane] = ctx.eval_expr(value, r, vr, lc, coords[t])?;
                    masks[lane] = ctx.eval_expr(mask, r, vr, lc, coords[t])?.as_u32();
                }
                for lane in 0..warp_len {
                    let peer = lane ^ ((masks[lane] as usize) & 31);
                    let chosen = if peer < warp_len {
                        vals[peer]
                    } else {
                        vals[lane]
                    };
                    regs_all[(warp_start + lane) * nv + slot] = chosen.coerce_to(ty, ctx.prec);
                }
                warp_start = warp_end;
            }
            Ok(())
        }
        _ => bail!(
            "eval_block_ir(`{}`): warp collective must be top-level RHS of Let/Assign",
            ctx.kernel.name
        ),
    }
}

/// Fast-path single-lane execution for kernels with zero CTA collectives or shared memory.
#[expect(
    clippy::too_many_lines,
    reason = "Fast-path single-lane interpreter for lane-independent BlockIr kernels."
)]
pub(super) fn exec_lane_independent_stmts(
    ctx: &mut LaneCtx<'_, '_>,
    stmts: &[CBlockStmt],
    regs: &mut [Val],
    vec_regs: &mut [[Val; 8]],
    local: &mut [Val],
    tc: ThreadCoords,
) -> anyhow::Result<bool> {
    for stmt in stmts {
        match stmt {
            CBlockStmt::Leaf(leaf) => ctx.exec_leaf(leaf, regs, vec_regs, local, tc)?,
            CBlockStmt::UniformEarlyReturn { cond } => {
                if ctx.eval_expr(cond, regs, vec_regs, local, tc)?.as_bool() {
                    return Ok(true);
                }
            }
            CBlockStmt::UniformIf {
                cond,
                then_body,
                else_body,
            } => {
                if ctx.eval_expr(cond, regs, vec_regs, local, tc)?.as_bool() {
                    if exec_lane_independent_stmts(ctx, then_body, regs, vec_regs, local, tc)? {
                        return Ok(true);
                    }
                } else if !else_body.is_empty()
                    && exec_lane_independent_stmts(ctx, else_body, regs, vec_regs, local, tc)?
                {
                    return Ok(true);
                }
            }
            CBlockStmt::UniformFor {
                slot,
                ty,
                start,
                end,
                step,
                body,
            } => {
                if exec_lane_for_loop(
                    ctx,
                    *slot,
                    *ty,
                    start,
                    end,
                    step,
                    regs,
                    vec_regs,
                    local,
                    tc,
                    |c, r, vr, lc| exec_lane_independent_stmts(c, body, r, vr, lc, tc),
                )? {
                    return Ok(true);
                }
            }
            CBlockStmt::LanePredicated { cond, body } => {
                if ctx.eval_expr(cond, regs, vec_regs, local, tc)?.as_bool() {
                    ctx.exec_lane_stmts(body, regs, vec_regs, local, tc)?;
                }
            }
            CBlockStmt::LaneIf {
                cond,
                then_body,
                else_body,
            } => {
                if ctx.eval_expr(cond, regs, vec_regs, local, tc)?.as_bool() {
                    ctx.exec_lane_stmts(then_body, regs, vec_regs, local, tc)?;
                } else if !else_body.is_empty() {
                    ctx.exec_lane_stmts(else_body, regs, vec_regs, local, tc)?;
                }
            }
            CBlockStmt::LaneFor {
                slot,
                ty,
                start,
                end,
                step,
                body,
            } => {
                let _ = exec_lane_for_loop(
                    ctx,
                    *slot,
                    *ty,
                    start,
                    end,
                    step,
                    regs,
                    vec_regs,
                    local,
                    tc,
                    |c, r, vr, lc| {
                        c.exec_lane_stmts(body, r, vr, lc, tc)?;
                        Ok(false)
                    },
                )?;
            }
            CBlockStmt::Sync
            | CBlockStmt::BlockReduce { .. }
            | CBlockStmt::AsyncCopy { .. }
            | CBlockStmt::MmaTile { .. }
            | CBlockStmt::CopyTile(_)
            | CBlockStmt::FragZero { .. }
            | CBlockStmt::MmaAccum(_)
            | CBlockStmt::FragStore(_) => {
                unreachable!("lane_independent kernel cannot contain CTA collective statements")
            }
        }
    }
    Ok(false)
}

#[inline]
pub(super) fn init_shared_val(v: f64, elem_ty: ScalarType, prec: EvalPrecision) -> Val {
    match elem_ty {
        ScalarType::Bool => Val::Bool(v != 0.0),
        ScalarType::I8 | ScalarType::I16 | ScalarType::I32 =>
        {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "Static LUT initializer cast"
            )]
            Val::I32(v as i32)
        }
        ScalarType::I64 =>
        {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "Static LUT initializer cast"
            )]
            Val::I64(v as i64)
        }
        ScalarType::U8 | ScalarType::U16 | ScalarType::U32 =>
        {
            #[expect(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "Static LUT initializer cast"
            )]
            Val::U32(v as u32)
        }
        ScalarType::U64 =>
        {
            #[expect(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "Static LUT initializer cast"
            )]
            Val::U64(v as u64)
        }
        ScalarType::Fp8E4m3 => Val::U32(u32::from(f64_to_fp8_e4m3(v))),
        ScalarType::F16 => Val::U32(u32::from(f64_to_f16(v))),
        ScalarType::Bf16 => Val::U32(u32::from(f64_to_bf16(v))),
        ScalarType::F32 | ScalarType::F64 => Val::float_val(v, prec),
    }
}

pub(super) fn scalar_arg_to_val(arg: EvalScalar, ty: ScalarType, prec: EvalPrecision) -> Val {
    match ty {
        ScalarType::Bool => Val::Bool(arg.as_u32() != 0),
        ScalarType::I8 | ScalarType::I16 | ScalarType::I32 => {
            let v = match arg {
                EvalScalar::I32(i) => i,
                EvalScalar::U32(u) => u.cast_signed(),
                EvalScalar::I64(i) => i as i32,
                EvalScalar::U64(u) => u as i32,
                EvalScalar::F32(f) => f.to_bits().cast_signed(),
                EvalScalar::F64(f) => (f as f32).to_bits().cast_signed(),
            };
            Val::I32(v).coerce_to(ty, prec)
        }
        ScalarType::U8 | ScalarType::Fp8E4m3 | ScalarType::U16 | ScalarType::U32 => {
            Val::U32(arg.as_u32()).coerce_to(ty, prec)
        }
        ScalarType::U64 => match arg {
            EvalScalar::U64(v) => Val::U64(v),
            other => Val::U64(u64::from(other.as_u32())),
        },
        ScalarType::I64 => match arg {
            EvalScalar::I64(v) => Val::I64(v),
            EvalScalar::I32(v) => Val::I64(i64::from(v)),
            other => Val::I64(i64::from(other.as_u32())),
        },
        ScalarType::F32 => Val::float_val(arg.as_f64(), prec),
        ScalarType::F64 => Val::F64(arg.as_f64()),
        ScalarType::F16 => Val::U32(u32::from(f64_to_f16(arg.as_f64()))),
        ScalarType::Bf16 => Val::U32(u32::from(f64_to_bf16(arg.as_f64()))),
    }
}
