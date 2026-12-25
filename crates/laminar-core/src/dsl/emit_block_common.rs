//! Shared utilities across all `BlockIr` backend emitters (`CUDA`, `ROCm`, `Metal`, `Vulkan`,
//! `LevelZero`, `WGSL`, `CPU`).

#[cfg(any(feature = "backend-cuda", feature = "backend-rocm"))]
use std::collections::BTreeMap;

#[cfg(any(
    feature = "backend-cuda",
    feature = "backend-rocm",
    feature = "backend-metal",
    feature = "backend-vulkan",
))]
use crate::dsl::block_ir::BlockBinaryOp;
#[cfg(any(
    feature = "backend-cuda",
    feature = "backend-rocm",
    feature = "backend-cpu-cpp",
))]
use crate::dsl::block_ir::SwizzleMode;
#[cfg(any(feature = "backend-cuda", feature = "backend-rocm"))]
use crate::dsl::block_ir::{BlockExpr, BlockStmt, BlockUnaryOp, CodecConvertOp, ScalarType};

/// Returns `true` if any statement in `stmts` contains a [`BlockStmt::BlockReduce`].
#[cfg(any(feature = "backend-cuda", feature = "backend-rocm"))]
#[must_use]
pub(crate) fn block_stmts_has_block_reduce(stmts: &[BlockStmt]) -> bool {
    stmts.iter().any(|stmt| match stmt {
        BlockStmt::BlockReduce { .. } => true,
        BlockStmt::UniformIf {
            then_body,
            else_body,
            ..
        } => block_stmts_has_block_reduce(then_body) || block_stmts_has_block_reduce(else_body),
        BlockStmt::UniformFor { body, .. } => block_stmts_has_block_reduce(body),
        _ => false,
    })
}

/// Formats a C/CUDA/HIP/MSL/OpenCL `float` literal (`f` suffix, finite clamp for infinities).
#[cfg(any(
    feature = "backend-cuda",
    feature = "backend-rocm",
    feature = "backend-metal",
))]
#[must_use]
pub(crate) fn format_f32_lit(v: f64) -> String {
    if v.is_infinite() {
        return if v.is_sign_negative() {
            "-3.402823466e38f".to_owned()
        } else {
            "3.402823466e38f".to_owned()
        };
    }
    if v != 0.0 && (v.abs() >= 1e12 || v.abs() < 1e-6) {
        return format!("{v:e}f");
    }
    let s = format!("{v}");
    if s.contains('.') || s.contains('e') || s.contains('E') {
        format!("{s}f")
    } else {
        format!("{s}.0f")
    }
}

/// Formats a C/CUDA/HIP `double` literal.
#[cfg(any(feature = "backend-cuda", feature = "backend-rocm"))]
#[must_use]
pub(crate) fn format_f64_lit(v: f64) -> String {
    let s = format!("{v}");
    if s.contains('.') || s.contains('e') || s.contains('E') {
        s
    } else {
        format!("{s}.0")
    }
}

/// Emits a `size_t` C++ swizzled 2D shared-memory offset expression.
#[cfg(any(
    feature = "backend-cuda",
    feature = "backend-rocm",
    feature = "backend-cpu-cpp",
))]
#[must_use]
pub(crate) fn c_swizzle_offset(swizzle: SwizzleMode, row: &str, col: &str, stride: &str) -> String {
    match swizzle {
        SwizzleMode::None => format!(
            "(static_cast<size_t>({row}) * static_cast<size_t>({stride}) + static_cast<size_t>({col}))"
        ),
        SwizzleMode::Xor { bits, base, shift } => {
            let mask = (1u32 << bits) - 1;
            format!(
                "((static_cast<size_t>({row}) * static_cast<size_t>({stride}) + static_cast<size_t>({col})) ^ (((static_cast<size_t>({row}) >> {base}u) & {mask}u) << {shift}u))"
            )
        }
    }
}

/// Maps infix [`BlockBinaryOp`] variants to their C/GLSL/MSL/WGSL operator token.
#[cfg(any(
    feature = "backend-cuda",
    feature = "backend-rocm",
    feature = "backend-metal",
    feature = "backend-vulkan",
))]
#[must_use]
pub(crate) const fn c_binary_op_token(op: BlockBinaryOp) -> &'static str {
    match op {
        BlockBinaryOp::Add => "+",
        BlockBinaryOp::Sub => "-",
        BlockBinaryOp::Mul => "*",
        BlockBinaryOp::Div => "/",
        BlockBinaryOp::Rem => "%",
        BlockBinaryOp::BitAnd => "&",
        BlockBinaryOp::BitOr => "|",
        BlockBinaryOp::BitXor => "^",
        BlockBinaryOp::Shl => "<<",
        BlockBinaryOp::Shr => ">>",
        BlockBinaryOp::Eq => "==",
        BlockBinaryOp::Ne => "!=",
        BlockBinaryOp::Lt => "<",
        BlockBinaryOp::Le => "<=",
        BlockBinaryOp::Gt => ">",
        BlockBinaryOp::Ge => ">=",
        BlockBinaryOp::And => "&&",
        BlockBinaryOp::Or => "||",
        BlockBinaryOp::Min | BlockBinaryOp::Max | BlockBinaryOp::Pow => "",
    }
}

/// Returns `true` when `expr` evaluates to a floating-point scalar given `var_types`.
#[cfg(any(feature = "backend-cuda", feature = "backend-rocm"))]
#[must_use]
pub(crate) fn is_float_block_expr(
    expr: &BlockExpr,
    var_types: &BTreeMap<String, ScalarType>,
) -> bool {
    match expr {
        BlockExpr::FloatLit(..)
        | BlockExpr::Fma { .. }
        | BlockExpr::QuantRead(_)
        | BlockExpr::WarpReduce { .. } => true,
        BlockExpr::Var(n) => var_types.get(n).is_some_and(|t| t.is_float()),
        BlockExpr::Cast { to, .. } => to.is_float(),
        BlockExpr::CodecConvert { op, .. } => matches!(
            op,
            CodecConvertOp::Bf16ToF32
                | CodecConvertOp::F16ToF32
                | CodecConvertOp::E4m3ToF32
                | CodecConvertOp::E2m1NibbleToF32
                | CodecConvertOp::Ue8m0ToF32
                | CodecConvertOp::U32BitsToF32
        ),
        BlockExpr::Load { elem_ty, .. } | BlockExpr::VecExtract { elem_ty, .. } => {
            elem_ty.is_float()
        }
        BlockExpr::Unary { op, expr } => match op {
            BlockUnaryOp::Not => false,
            BlockUnaryOp::Neg => is_float_block_expr(expr, var_types),
            _ => true,
        },
        BlockExpr::Binary { lhs, rhs, .. } => {
            is_float_block_expr(lhs, var_types) || is_float_block_expr(rhs, var_types)
        }
        BlockExpr::Select { then_val, .. } => is_float_block_expr(then_val, var_types),
        BlockExpr::WarpShuffleXor { value, .. } => is_float_block_expr(value, var_types),
        _ => false,
    }
}
