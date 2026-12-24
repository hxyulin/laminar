//! Shared `TileExpr` / `IndexExpr` -> `BlockExpr` lowering and typed global load/store
//! helpers used by `lower_to_block_ir_scan.rs` and `lower_to_block_ir_contract.rs`.

use std::collections::BTreeMap;

use crate::dsl::{
    block_dsl::{
        f32_lit, fma, gdim_x, gdim_y, i32_lit, l_store_bf16, l_store_f16, l_store_f32,
        l_store_global, l_store_i32, l_store_u8, l_store_u32, load_bf16, load_e4m3, load_f16,
        load_f32, load_global, load_i32, load_u8, load_u32, select, u32_lit, var,
    },
    block_ir::{BlockBinaryOp, BlockExpr, CodecConvertOp, LaneStmt, ScalarType},
    epilogue_expr::{IndexCmpOp, IndexCond, IndexExpr, TileBinaryOp, TileExpr, TileUnaryOp},
    spec::QuantEncoding,
};

/// Context for lowering a [`TileExpr`] epilogue DAG into a [`BlockExpr`] (`f32`).
pub(crate) struct EpilogueCtx<'a> {
    /// Map from accumulator symbol (`"acc"`, `"gate"`, `"up"`, `"routed"`, `"outer_scale"`)
    /// to its `BlockExpr` (`f32`).
    pub accs: BTreeMap<&'a str, BlockExpr>,
    /// Declared buffer parameter storage encodings.
    pub buf_encs: &'a BTreeMap<String, QuantEncoding>,
    /// Declared scalar parameter encodings.
    pub scalar_encs: &'a BTreeMap<String, QuantEncoding>,
    /// `IndexExpr::Row` expression (`i64` / `u64` / `u32` — converted to `u64` when indexing).
    pub row_expr: BlockExpr,
    /// `IndexExpr::Group` expression.
    pub group_expr: BlockExpr,
    /// `IndexExpr::Elem` expression.
    pub elem_expr: BlockExpr,
}

/// Returns `true` when `expr` can be lowered to portable `BlockIr` without raw pointer casts
/// or unlowerable tile reductions.
#[must_use]
pub(crate) fn tile_expr_is_block_ir_lowerable(expr: &TileExpr) -> bool {
    match expr {
        TileExpr::Var(_) | TileExpr::Param(_) | TileExpr::ConstF32(_) | TileExpr::ConstI32(_) => {
            true
        }
        TileExpr::LoadScalar { index, .. } | TileExpr::LoadTile { base: index, .. } => {
            index_expr_is_block_ir_lowerable(index)
        }
        TileExpr::IndexAsF32(idx) => index_expr_is_block_ir_lowerable(idx),
        TileExpr::Unary { operand, .. } => tile_expr_is_block_ir_lowerable(operand),
        TileExpr::Binary { lhs, rhs, .. } => {
            tile_expr_is_block_ir_lowerable(lhs) && tile_expr_is_block_ir_lowerable(rhs)
        }
        TileExpr::Fma { a, b, c } => {
            tile_expr_is_block_ir_lowerable(a)
                && tile_expr_is_block_ir_lowerable(b)
                && tile_expr_is_block_ir_lowerable(c)
        }
        TileExpr::Select {
            cond,
            then_val,
            else_val,
        } => {
            tile_expr_is_block_ir_lowerable(cond)
                && tile_expr_is_block_ir_lowerable(then_val)
                && tile_expr_is_block_ir_lowerable(else_val)
        }
        TileExpr::Macro { .. } => tile_expr_is_block_ir_lowerable(&expr.desugar()),
        TileExpr::LoadScalarOpt { .. }
        | TileExpr::LoadPtrTile { .. }
        | TileExpr::Reduce { .. }
        | TileExpr::Mean(_)
        | TileExpr::Fwht256(_) => false,
    }
}

/// Returns `true` when an [`IndexExpr`] requires no raw device-pointer dereference or nullability.
#[must_use]
pub(crate) fn index_expr_is_block_ir_lowerable(idx: &IndexExpr) -> bool {
    match idx {
        IndexExpr::Const(_)
        | IndexExpr::Param(_)
        | IndexExpr::GridRows
        | IndexExpr::GridGroups
        | IndexExpr::Row
        | IndexExpr::Group
        | IndexExpr::Elem
        | IndexExpr::LoopVar(_) => true,
        IndexExpr::Add(a, b)
        | IndexExpr::Sub(a, b)
        | IndexExpr::Mul(a, b)
        | IndexExpr::Div(a, b)
        | IndexExpr::Mod(a, b) => {
            index_expr_is_block_ir_lowerable(a) && index_expr_is_block_ir_lowerable(b)
        }
        IndexExpr::LoadInt { index, .. } => index_expr_is_block_ir_lowerable(index),
        IndexExpr::Select {
            cond,
            then_val,
            else_val,
        } => {
            index_cond_is_block_ir_lowerable(cond)
                && index_expr_is_block_ir_lowerable(then_val)
                && index_expr_is_block_ir_lowerable(else_val)
        }
        IndexExpr::LoadPtrInt { .. } => false,
    }
}

fn index_cond_is_block_ir_lowerable(cond: &IndexCond) -> bool {
    match cond {
        IndexCond::Cmp { lhs, rhs, .. } => {
            index_expr_is_block_ir_lowerable(lhs) && index_expr_is_block_ir_lowerable(rhs)
        }
        IndexCond::And(a, b) | IndexCond::Or(a, b) => {
            index_cond_is_block_ir_lowerable(a) && index_cond_is_block_ir_lowerable(b)
        }
        IndexCond::NonNull(_) => false,
    }
}

/// Decodes a single element at `idx` from global buffer `buf` (with storage `enc`) into `f32`.
#[must_use]
pub(crate) fn decode_global_f32(buf: &str, idx: BlockExpr, enc: QuantEncoding) -> BlockExpr {
    match enc {
        QuantEncoding::F32 => load_f32(buf, idx),
        QuantEncoding::F64 => load_global(buf, ScalarType::F64, idx).to_f32(),
        QuantEncoding::Bf16 => load_bf16(buf, idx),
        QuantEncoding::F16 => load_f16(buf, idx),
        QuantEncoding::Fp8E4m3 | QuantEncoding::Mxfp8 => load_e4m3(buf, idx),
        QuantEncoding::U8 => load_u8(buf, idx).to_f32(),
        QuantEncoding::Int8 => load_global(buf, ScalarType::I8, idx).to_f32(),
        QuantEncoding::U16 => load_global(buf, ScalarType::U16, idx).to_f32(),
        QuantEncoding::I32 => load_i32(buf, idx).to_f32(),
        QuantEncoding::U32 => load_u32(buf, idx).to_f32(),
        QuantEncoding::I64 => load_global(buf, ScalarType::I64, idx).to_f32(),
        QuantEncoding::U64 => load_global(buf, ScalarType::U64, idx).to_f32(),
        QuantEncoding::Nvfp4 | QuantEncoding::Int4G32 | QuantEncoding::Int4G64 => {
            load_u8(buf, idx).to_f32()
        }
    }
}

/// Encodes an `f32` value `val` and stores it into global buffer `buf[idx]` with storage `enc`.
#[must_use]
pub(crate) fn l_store_encoded_f32(
    buf: &str,
    idx: BlockExpr,
    val: BlockExpr,
    enc: QuantEncoding,
) -> LaneStmt {
    match enc {
        QuantEncoding::F32 => l_store_f32(buf, idx, val),
        QuantEncoding::F64 => l_store_global(buf, ScalarType::F64, idx, val.cast(ScalarType::F64)),
        QuantEncoding::Bf16 => l_store_bf16(buf, idx, val),
        QuantEncoding::F16 => l_store_f16(buf, idx, val),
        QuantEncoding::Fp8E4m3 | QuantEncoding::Mxfp8 => l_store_u8(buf, idx, val.f32_to_e4m3()),
        QuantEncoding::U8 => l_store_u8(
            buf,
            idx,
            val.clamp(f32_lit(0.0), f32_lit(255.0)).round_even().to_u8(),
        ),
        QuantEncoding::Int8 => l_store_global(
            buf,
            ScalarType::I8,
            idx,
            val.clamp(f32_lit(-128.0), f32_lit(127.0))
                .round_even()
                .to_i32()
                .cast(ScalarType::I8),
        ),
        QuantEncoding::U16 => l_store_global(buf, ScalarType::U16, idx, val.to_u16()),
        QuantEncoding::I32 => l_store_i32(buf, idx, val.to_i32()),
        QuantEncoding::U32 => l_store_u32(buf, idx, val.to_u32()),
        QuantEncoding::I64 => l_store_global(buf, ScalarType::I64, idx, val.cast(ScalarType::I64)),
        QuantEncoding::U64 => l_store_global(buf, ScalarType::U64, idx, val.to_u64()),
        QuantEncoding::Nvfp4 | QuantEncoding::Int4G32 | QuantEncoding::Int4G64 => {
            l_store_u8(buf, idx, val.to_u8())
        }
    }
}

/// Lowers a [`TileExpr`] scalar epilogue DAG to an `f32` [`BlockExpr`].
#[must_use]
pub(crate) fn lower_tile_expr(expr: &TileExpr, ctx: &EpilogueCtx<'_>) -> BlockExpr {
    match expr {
        TileExpr::Var(name) | TileExpr::Param(name) => {
            if let Some(acc) = ctx.accs.get(name.as_str()) {
                acc.clone()
            } else if let Some(&enc) = ctx.scalar_encs.get(name.as_str()) {
                if enc == QuantEncoding::F32 {
                    var(name)
                } else {
                    var(name).to_f32()
                }
            } else {
                var(name)
            }
        }
        TileExpr::ConstF32(v) => f32_lit(*v),
        TileExpr::ConstI32(v) => f32_lit(*v as f32),
        TileExpr::IndexAsF32(idx) => lower_index_expr_u64(idx, ctx).to_f32(),
        TileExpr::LoadScalar { buf, index } | TileExpr::LoadTile { buf, base: index } => {
            let idx = lower_index_expr_u64(index, ctx);
            let enc = ctx
                .buf_encs
                .get(buf.as_str())
                .copied()
                .unwrap_or(QuantEncoding::F32);
            decode_global_f32(buf, idx, enc)
        }
        TileExpr::Select {
            cond,
            then_val,
            else_val,
        } => {
            let c = lower_tile_expr(cond, ctx).ne_val(f32_lit(0.0));
            let t = lower_tile_expr(then_val, ctx);
            let e = lower_tile_expr(else_val, ctx);
            select(c, t, e)
        }
        TileExpr::Unary { op, operand } => {
            let a = lower_tile_expr(operand, ctx);
            match op {
                TileUnaryOp::Neg => -a,
                TileUnaryOp::Abs => a.abs(),
                TileUnaryOp::Sqrt => a.sqrt(),
                TileUnaryOp::Rsqrt => a.rsqrt(),
                TileUnaryOp::Exp => a.exp(),
                TileUnaryOp::Log => a.log(),
                TileUnaryOp::Tanh => a.tanh(),
                TileUnaryOp::Sigmoid => a.sigmoid(),
                TileUnaryOp::Silu => a.silu(),
                TileUnaryOp::Relu2 => {
                    let r = a.max(f32_lit(0.0));
                    r.clone() * r
                }
                TileUnaryOp::GeluTanh => {
                    // 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
                    let x3 = a.clone() * a.clone() * a.clone();
                    let inner = f32_lit(0.797_884_6) * fma(f32_lit(0.044_715), x3, a.clone());
                    f32_lit(0.5) * a * (f32_lit(1.0) + inner.tanh())
                }
                TileUnaryOp::GeluErf => {
                    // High-accuracy tanh-form fallback portable across all BlockIr backends.
                    let x3 = a.clone() * a.clone() * a.clone();
                    let inner = f32_lit(0.797_884_6) * fma(f32_lit(0.044_715), x3, a.clone());
                    f32_lit(0.5) * a * (f32_lit(1.0) + inner.tanh())
                }
                TileUnaryOp::Sign => select(
                    a.clone().gt(f32_lit(0.0)),
                    f32_lit(1.0),
                    select(a.lt(f32_lit(0.0)), f32_lit(-1.0), f32_lit(0.0)),
                ),
                TileUnaryOp::RoundTo(QuantEncoding::Bf16) => a.f32_to_bf16().bf16_to_f32(),
                TileUnaryOp::RoundTo(QuantEncoding::F16) => a.f32_to_f16().f16_to_f32(),
                TileUnaryOp::RoundTo(QuantEncoding::Fp8E4m3) => a.f32_to_e4m3().e4m3_to_f32(),
                TileUnaryOp::RoundTo(_) => a,
            }
        }
        TileExpr::Binary { op, lhs, rhs } => {
            let l = lower_tile_expr(lhs, ctx);
            let r = lower_tile_expr(rhs, ctx);
            match op {
                TileBinaryOp::Add => l + r,
                TileBinaryOp::Sub => l - r,
                TileBinaryOp::Mul => l * r,
                TileBinaryOp::Div => l / r,
                TileBinaryOp::Max => l.max(r),
                TileBinaryOp::Min => l.min(r),
            }
        }
        TileExpr::Fma { a, b, c } => fma(
            lower_tile_expr(a, ctx),
            lower_tile_expr(b, ctx),
            lower_tile_expr(c, ctx),
        ),
        TileExpr::Macro { .. } => lower_tile_expr(&expr.desugar(), ctx),
        TileExpr::LoadScalarOpt { default, .. } => lower_tile_expr(default, ctx),
        TileExpr::LoadPtrTile { .. }
        | TileExpr::Reduce { .. }
        | TileExpr::Mean(_)
        | TileExpr::Fwht256(_) => f32_lit(0.0),
    }
}

/// Lowers an [`IndexExpr`] to a `u64` element offset [`BlockExpr`].
#[must_use]
pub(crate) fn lower_index_expr_u64(idx: &IndexExpr, ctx: &EpilogueCtx<'_>) -> BlockExpr {
    lower_index_expr_i64(idx, ctx).to_u64()
}

fn lower_index_expr_i64(idx: &IndexExpr, ctx: &EpilogueCtx<'_>) -> BlockExpr {
    match idx {
        IndexExpr::Const(v) => BlockExpr::IntLit(*v, ScalarType::I64),
        IndexExpr::Param(name) | IndexExpr::LoopVar(name) => var(name).cast(ScalarType::I64),
        IndexExpr::GridRows => gdim_x().cast(ScalarType::I64),
        IndexExpr::GridGroups => gdim_y().cast(ScalarType::I64),
        IndexExpr::Row => ctx.row_expr.clone().cast(ScalarType::I64),
        IndexExpr::Group => ctx.group_expr.clone().cast(ScalarType::I64),
        IndexExpr::Elem => ctx.elem_expr.clone().cast(ScalarType::I64),
        IndexExpr::Add(a, b) => lower_index_expr_i64(a, ctx) + lower_index_expr_i64(b, ctx),
        IndexExpr::Sub(a, b) => lower_index_expr_i64(a, ctx) - lower_index_expr_i64(b, ctx),
        IndexExpr::Mul(a, b) => lower_index_expr_i64(a, ctx) * lower_index_expr_i64(b, ctx),
        IndexExpr::Div(a, b) => lower_index_expr_i64(a, ctx) / lower_index_expr_i64(b, ctx),
        IndexExpr::Mod(a, b) => lower_index_expr_i64(a, ctx) % lower_index_expr_i64(b, ctx),
        IndexExpr::LoadInt { buf, index } => {
            let i = lower_index_expr_u64(index, ctx);
            let enc = ctx
                .buf_encs
                .get(buf.as_str())
                .copied()
                .unwrap_or(QuantEncoding::I32);
            let ty = ScalarType::from_quant_encoding(enc);
            load_global(buf, ty, i).cast(ScalarType::I64)
        }
        IndexExpr::Select {
            cond,
            then_val,
            else_val,
        } => select(
            lower_index_cond(cond, ctx),
            lower_index_expr_i64(then_val, ctx),
            lower_index_expr_i64(else_val, ctx),
        ),
        IndexExpr::LoadPtrInt { .. } => i32_lit(0).cast(ScalarType::I64),
    }
}

fn lower_index_cond(cond: &IndexCond, ctx: &EpilogueCtx<'_>) -> BlockExpr {
    match cond {
        IndexCond::Cmp { op, lhs, rhs } => {
            let l = lower_index_expr_i64(lhs, ctx);
            let r = lower_index_expr_i64(rhs, ctx);
            let bop = match op {
                IndexCmpOp::Eq => BlockBinaryOp::Eq,
                IndexCmpOp::Ne => BlockBinaryOp::Ne,
                IndexCmpOp::Lt => BlockBinaryOp::Lt,
                IndexCmpOp::Le => BlockBinaryOp::Le,
                IndexCmpOp::Gt => BlockBinaryOp::Gt,
                IndexCmpOp::Ge => BlockBinaryOp::Ge,
            };
            BlockExpr::Binary {
                op: bop,
                lhs: Box::new(l),
                rhs: Box::new(r),
            }
        }
        IndexCond::And(a, b) => lower_index_cond(a, ctx).and(lower_index_cond(b, ctx)),
        IndexCond::Or(a, b) => lower_index_cond(a, ctx).or(lower_index_cond(b, ctx)),
        IndexCond::NonNull(_) => BlockExpr::BoolLit(true),
    }
}

/// Decodes an IEEE-754 binary16 bit pattern held in the low 16 bits of a `u32` expression
/// into `f32` using pure portable `BlockIr` bitwise + `U32BitsToF32` arithmetic.
#[must_use]
pub(crate) fn f16_bits_u32_to_f32(bits_u32: BlockExpr) -> BlockExpr {
    let sign = (bits_u32.clone() & u32_lit(0x8000)) << u32_lit(16);
    let exp = (bits_u32.clone() >> u32_lit(10)) & u32_lit(0x1F);
    let mant = bits_u32 & u32_lit(0x03FF);
    let normal_bits = sign.clone()
        | ((exp.clone() + u32_lit(112)) << u32_lit(23))
        | (mant.clone() << u32_lit(13));
    let normal_val = BlockExpr::CodecConvert {
        op: CodecConvertOp::U32BitsToF32,
        expr: Box::new(normal_bits),
    };
    let sub_mag = mant.to_f32() * f32_lit(5.960_464_5e-8); // 2^-24
    let sub_val = select(sign.ne_val(u32_lit(0)), -sub_mag.clone(), sub_mag);
    select(exp.eq_val(u32_lit(0)), sub_val, normal_val)
}
