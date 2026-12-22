//! Intel Level Zero OpenCL-C 2.0 backend printer for [`crate::dsl::block_ir::BlockKernel`].
//!
//! Lowers any 4-pass-verified `BlockIr` kernel (including all inline `.lam` `ScalarKernel`s
//! and `Fwht256`) into Intel Level Zero OpenCL-C 2.0 (`cl_intel_subgroups`), preserving
//! SIMD16/SIMD32 subgroup reductions, local-memory CTA reductions, and exact ABI ordering.

use std::fmt::Write as _;

use crate::dsl::{
    abi::KernelAbiParam,
    block_ir::{
        BlockBinaryOp, BlockBuiltin, BlockExpr, BlockKernel, BlockReduceOp, BlockStmt, BlockType,
        BlockUnaryOp, CodecConvertOp, ForStep, LaneStmt, ScalarType,
    },
    spec::QuantEncoding,
};

/// Emits a verified [`BlockKernel`] as an OpenCL-C 2.0 `kernel void` function into `out`.
///
/// Assumes the OpenCL-C preamble and canonical helpers (`l0_bf16_to_f32`, `l0_f32_to_bf16`,
/// `l0_e4m3_to_f32`, `l0_f32_to_e4m3`, `l0_e2m1_decode`, `l0_ue8m0_to_f32`) have already been
/// emitted by the caller.
///
/// Returns `(launch_grid, launch_block)`.
pub fn emit_block_kernel_l0(out: &mut String, kernel: &BlockKernel) -> ([u32; 3], [u32; 3]) {
    let mut sig = Vec::with_capacity(kernel.abi.params.len());
    for param in &kernel.abi.params {
        match param {
            KernelAbiParam::Buffer(arg) => {
                let cq = if arg.read_only { "const " } else { "" };
                let sname = l0_safe_ident(&arg.name);
                sig.push(format!(
                    "global {cq}{}* restrict {sname}",
                    ocl_storage_ty(arg.encoding)
                ));
            }
            KernelAbiParam::Scalar(s) => {
                let ty = match s.encoding {
                    QuantEncoding::I32 => "int",
                    other => ocl_storage_ty(other),
                };
                sig.push(format!("{ty} {}", l0_safe_ident(&s.name)));
            }
        }
    }

    let needs_warp32 = block_stmts_use_warp_ops(&kernel.body);
    let threads = kernel.launch.block_dim[0].max(if needs_warp32 { 32 } else { 16 });
    let use_subgroup16_reduce = !needs_warp32 && threads == 16;
    let sub_group_attr = if needs_warp32 {
        "__attribute__((intel_reqd_sub_group_size(32)))\n"
    } else if threads.is_multiple_of(16) {
        "__attribute__((intel_reqd_sub_group_size(16)))\n"
    } else {
        ""
    };
    let _ = writeln!(
        out,
        "\n// Lowered via Laminar BlockIr -> Intel Level Zero OpenCL-C 2.0 (4-pass verified)\n\
         {sub_group_attr}__attribute__((reqd_work_group_size({threads}, 1, 1)))\n\
         kernel void {}(\n    {}\n) {{",
        kernel.name,
        sig.join(",\n    ")
    );

    for sh in &kernel.shared_allocs {
        if block_stmts_reference_shared(&kernel.body, &sh.name, use_subgroup16_reduce) {
            let _ = writeln!(
                out,
                "    local {} {}[{}];",
                ocl_block_scalar_ty(sh.elem_ty),
                l0_safe_ident(&sh.name),
                sh.count
            );
        }
    }

    let ctx = L0Printer {
        needs_warp32,
        use_subgroup16_reduce,
    };
    for stmt in &kernel.body {
        ctx.emit_block_stmt(out, stmt, "    ");
    }
    out.push_str("}\n");

    (kernel.launch.default_grid, [threads, 1, 1])
}

/// Returns `true` if the kernel requires `cl_khr_fp16` extension pragmas.
#[must_use]
pub fn block_kernel_needs_l0_f16(kernel: &BlockKernel) -> bool {
    kernel.abi.params.iter().any(|p| {
        matches!(
            p,
            KernelAbiParam::Buffer(arg) if arg.encoding == QuantEncoding::F16
        )
    })
}

/// Returns `true` if any statement in `stmts` uses `WarpReduce` or `WarpShuffleXor`.
fn block_stmts_use_warp_ops(stmts: &[BlockStmt]) -> bool {
    stmts.iter().any(|s| match s {
        BlockStmt::Let { expr, .. } | BlockStmt::Assign { expr, .. } => expr_uses_warp_op(expr),
        BlockStmt::Store { index, value, .. } => {
            expr_uses_warp_op(index) || expr_uses_warp_op(value)
        }
        BlockStmt::UniformIf {
            cond,
            then_body,
            else_body,
        } => {
            expr_uses_warp_op(cond)
                || block_stmts_use_warp_ops(then_body)
                || block_stmts_use_warp_ops(else_body)
        }
        BlockStmt::UniformFor { body, .. } => block_stmts_use_warp_ops(body),
        BlockStmt::LanePredicated { cond, body } => {
            expr_uses_warp_op(cond) || lane_stmts_use_warp_ops(body)
        }
        BlockStmt::LaneIf {
            cond,
            then_body,
            else_body,
        } => {
            expr_uses_warp_op(cond)
                || lane_stmts_use_warp_ops(then_body)
                || lane_stmts_use_warp_ops(else_body)
        }
        BlockStmt::LaneFor { body, .. } => lane_stmts_use_warp_ops(body),
        _ => false,
    })
}

fn lane_stmts_use_warp_ops(stmts: &[LaneStmt]) -> bool {
    stmts.iter().any(|s| match s {
        LaneStmt::Let { expr, .. } | LaneStmt::Assign { expr, .. } => expr_uses_warp_op(expr),
        LaneStmt::Store { index, value, .. } => {
            expr_uses_warp_op(index) || expr_uses_warp_op(value)
        }
        LaneStmt::If {
            cond,
            then_body,
            else_body,
        } => {
            expr_uses_warp_op(cond)
                || lane_stmts_use_warp_ops(then_body)
                || lane_stmts_use_warp_ops(else_body)
        }
        LaneStmt::For { body, .. } => lane_stmts_use_warp_ops(body),
        _ => false,
    })
}

fn expr_uses_warp_op(expr: &BlockExpr) -> bool {
    match expr {
        BlockExpr::WarpReduce { .. } | BlockExpr::WarpShuffleXor { .. } => true,
        BlockExpr::Cast { expr, .. }
        | BlockExpr::CodecConvert { expr, .. }
        | BlockExpr::Unary { expr, .. } => expr_uses_warp_op(expr),
        BlockExpr::Binary { lhs, rhs, .. } => expr_uses_warp_op(lhs) || expr_uses_warp_op(rhs),
        BlockExpr::Fma { a, b, c } => {
            expr_uses_warp_op(a) || expr_uses_warp_op(b) || expr_uses_warp_op(c)
        }
        BlockExpr::Select {
            cond,
            then_val,
            else_val,
        } => expr_uses_warp_op(cond) || expr_uses_warp_op(then_val) || expr_uses_warp_op(else_val),
        BlockExpr::Load { index, .. } => expr_uses_warp_op(index),
        _ => false,
    }
}

fn block_stmts_reference_shared(
    stmts: &[BlockStmt],
    name: &str,
    use_subgroup16_reduce: bool,
) -> bool {
    stmts.iter().any(|s| match s {
        BlockStmt::Let { expr, .. } | BlockStmt::Assign { expr, .. } => {
            expr_references_buf(expr, name)
        }
        BlockStmt::Store {
            buf, index, value, ..
        } => buf == name || expr_references_buf(index, name) || expr_references_buf(value, name),
        BlockStmt::BlockReduce {
            scratch,
            width,
            value,
            ..
        } => {
            expr_references_buf(value, name)
                || (scratch == name && !(use_subgroup16_reduce && *width <= 16))
        }
        BlockStmt::UniformIf {
            cond,
            then_body,
            else_body,
        } => {
            expr_references_buf(cond, name)
                || block_stmts_reference_shared(then_body, name, use_subgroup16_reduce)
                || block_stmts_reference_shared(else_body, name, use_subgroup16_reduce)
        }
        BlockStmt::UniformFor { body, .. } => {
            block_stmts_reference_shared(body, name, use_subgroup16_reduce)
        }
        BlockStmt::LanePredicated { cond, body } => {
            expr_references_buf(cond, name) || lane_stmts_reference_buf(body, name)
        }
        BlockStmt::LaneIf {
            cond,
            then_body,
            else_body,
        } => {
            expr_references_buf(cond, name)
                || lane_stmts_reference_buf(then_body, name)
                || lane_stmts_reference_buf(else_body, name)
        }
        BlockStmt::LaneFor { body, .. } => lane_stmts_reference_buf(body, name),
        _ => false,
    })
}

fn lane_stmts_reference_buf(stmts: &[LaneStmt], name: &str) -> bool {
    stmts.iter().any(|s| match s {
        LaneStmt::Let { expr, .. } | LaneStmt::Assign { expr, .. } => {
            expr_references_buf(expr, name)
        }
        LaneStmt::Store {
            buf, index, value, ..
        } => buf == name || expr_references_buf(index, name) || expr_references_buf(value, name),
        LaneStmt::If {
            cond,
            then_body,
            else_body,
        } => {
            expr_references_buf(cond, name)
                || lane_stmts_reference_buf(then_body, name)
                || lane_stmts_reference_buf(else_body, name)
        }
        LaneStmt::For { body, .. } => lane_stmts_reference_buf(body, name),
        _ => false,
    })
}

fn expr_references_buf(expr: &BlockExpr, name: &str) -> bool {
    match expr {
        BlockExpr::Load { buf, index, .. } => buf == name || expr_references_buf(index, name),
        BlockExpr::Cast { expr, .. }
        | BlockExpr::CodecConvert { expr, .. }
        | BlockExpr::Unary { expr, .. }
        | BlockExpr::WarpReduce { value: expr, .. } => expr_references_buf(expr, name),
        BlockExpr::Binary { lhs, rhs, .. }
        | BlockExpr::WarpShuffleXor {
            value: lhs,
            mask: rhs,
        } => expr_references_buf(lhs, name) || expr_references_buf(rhs, name),
        BlockExpr::Fma { a, b, c } => {
            expr_references_buf(a, name)
                || expr_references_buf(b, name)
                || expr_references_buf(c, name)
        }
        BlockExpr::Select {
            cond,
            then_val,
            else_val,
        } => {
            expr_references_buf(cond, name)
                || expr_references_buf(then_val, name)
                || expr_references_buf(else_val, name)
        }
        _ => false,
    }
}

struct L0Printer {
    needs_warp32: bool,
    use_subgroup16_reduce: bool,
}

impl L0Printer {
    #[expect(
        clippy::too_many_lines,
        reason = "Formats all BlockIr scalar/warp expressions into OpenCL-C 2.0."
    )]
    fn emit_expr(&self, expr: &BlockExpr) -> String {
        match expr {
            BlockExpr::BoolLit(b) => if *b { "1" } else { "0" }.to_owned(),
            BlockExpr::IntLit(v, ScalarType::I64) => format!("{v}L"),
            BlockExpr::IntLit(v, _) => format!("{v}"),
            BlockExpr::UIntLit(v, ScalarType::U64) => format!("{v}UL"),
            BlockExpr::UIntLit(v, _) => format!("{v}u"),
            BlockExpr::FloatLit(v, ScalarType::F64) => format!("({v:.17e})"),
            BlockExpr::FloatLit(v, _) => format!("({:.9e}f)", *v as f32),
            BlockExpr::Var(n) => l0_safe_ident(n),
            BlockExpr::Builtin(b) => match b {
                BlockBuiltin::BlockIdxX => "((uint)get_group_id(0))".to_owned(),
                BlockBuiltin::BlockIdxY => "((uint)get_group_id(1))".to_owned(),
                BlockBuiltin::BlockIdxZ => "((uint)get_group_id(2))".to_owned(),
                BlockBuiltin::ThreadIdxX => "((uint)get_local_id(0))".to_owned(),
                BlockBuiltin::ThreadIdxY => "((uint)get_local_id(1))".to_owned(),
                BlockBuiltin::ThreadIdxZ => "((uint)get_local_id(2))".to_owned(),
                BlockBuiltin::BlockDimX => "((uint)get_local_size(0))".to_owned(),
                BlockBuiltin::GridDimX => "((uint)get_num_groups(0))".to_owned(),
                BlockBuiltin::GridDimY => "((uint)get_num_groups(1))".to_owned(),
                BlockBuiltin::WarpId => {
                    if self.needs_warp32 {
                        "((uint)(get_local_id(0) >> 5))".to_owned()
                    } else {
                        "((uint)(get_local_id(0) >> 4))".to_owned()
                    }
                }
                BlockBuiltin::LaneId => {
                    if self.needs_warp32 {
                        "((uint)(get_local_id(0) & 31))".to_owned()
                    } else {
                        "((uint)(get_local_id(0) & 15))".to_owned()
                    }
                }
            },
            BlockExpr::Load { buf, index, .. } => {
                format!("{}[{}]", l0_safe_ident(buf), self.emit_expr(index))
            }
            BlockExpr::Unary { op, expr } => {
                let x = self.emit_expr(expr);
                match op {
                    BlockUnaryOp::Neg => format!("(-({x}))"),
                    BlockUnaryOp::Not => format!("(!({x}))"),
                    BlockUnaryOp::Abs => format!("fabs((float)({x}))"),
                    BlockUnaryOp::Sqrt => format!("sqrt((float)({x}))"),
                    BlockUnaryOp::Rsqrt => format!("rsqrt((float)({x}))"),
                    BlockUnaryOp::Exp => format!("exp((float)({x}))"),
                    BlockUnaryOp::Log => format!("log((float)({x}))"),
                    BlockUnaryOp::Tanh => format!("tanh((float)({x}))"),
                    BlockUnaryOp::Sigmoid => format!("l0_sigmoid((float)({x}))"),
                    BlockUnaryOp::Silu => format!("l0_silu((float)({x}))"),
                    BlockUnaryOp::Floor => format!("floor((float)({x}))"),
                    BlockUnaryOp::Ceil => format!("ceil((float)({x}))"),
                    BlockUnaryOp::RoundEven => format!("rint((float)({x}))"),
                    BlockUnaryOp::Sin => format!("sin((float)({x}))"),
                    BlockUnaryOp::Cos => format!("cos((float)({x}))"),
                }
            }
            BlockExpr::Binary { op, lhs, rhs } => {
                let l = self.emit_expr(lhs);
                let r = self.emit_expr(rhs);
                match op {
                    BlockBinaryOp::Min => format!("fmin((float)({l}), (float)({r}))"),
                    BlockBinaryOp::Max => format!("fmax((float)({l}), (float)({r}))"),
                    BlockBinaryOp::Pow => format!("pow((float)({l}), (float)({r}))"),
                    _ => {
                        let tok = match op {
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
                            BlockBinaryOp::Min | BlockBinaryOp::Max | BlockBinaryOp::Pow => {
                                unreachable!()
                            }
                        };
                        format!("(({l}) {tok} ({r}))")
                    }
                }
            }
            BlockExpr::Fma { a, b, c } => format!(
                "fma((float)({}), (float)({}), (float)({}))",
                self.emit_expr(a),
                self.emit_expr(b),
                self.emit_expr(c)
            ),
            BlockExpr::Select {
                cond,
                then_val,
                else_val,
            } => format!(
                "(({}) ? ({}) : ({}))",
                self.emit_expr(cond),
                self.emit_expr(then_val),
                self.emit_expr(else_val)
            ),
            BlockExpr::Cast { expr, to } => {
                format!("(({})({}))", ocl_block_scalar_ty(*to), self.emit_expr(expr))
            }
            BlockExpr::CodecConvert { op, expr } => {
                let x = self.emit_expr(expr);
                match op {
                    CodecConvertOp::Bf16ToF32 => format!("l0_bf16_to_f32((ushort)({x}))"),
                    CodecConvertOp::F32ToBf16 => format!("l0_f32_to_bf16((float)({x}))"),
                    CodecConvertOp::F16ToF32 => format!("((float)({x}))"),
                    CodecConvertOp::F32ToF16 => format!("((half)({x}))"),
                    CodecConvertOp::E4m3ToF32 => format!("l0_e4m3_to_f32((uchar)({x}))"),
                    CodecConvertOp::F32ToE4m3 => format!("l0_f32_to_e4m3((float)({x}))"),
                    CodecConvertOp::E2m1NibbleToF32 => format!("l0_e2m1_decode((uint)({x}))"),
                    CodecConvertOp::Ue8m0ToF32 => format!("l0_ue8m0_to_f32((uchar)({x}))"),
                    CodecConvertOp::F32ToE2m1Nibble => format!("((uchar)({x}))"),
                }
            }
            BlockExpr::WarpReduce { op, value } => {
                let fn_name = match op {
                    BlockReduceOp::Sum => "sub_group_reduce_add",
                    BlockReduceOp::Max => "sub_group_reduce_max",
                    BlockReduceOp::Min => "sub_group_reduce_min",
                };
                format!("{fn_name}((float)({}))", self.emit_expr(value))
            }
            BlockExpr::WarpShuffleXor { value, mask } => format!(
                "intel_sub_group_shuffle_xor({}, (uint)({}))",
                self.emit_expr(value),
                self.emit_expr(mask)
            ),
            _ => "0.0f".to_owned(),
        }
    }

    fn emit_lane_stmt(&self, out: &mut String, stmt: &LaneStmt, ind: &str) {
        match stmt {
            LaneStmt::Let { name, ty, expr } => {
                let ty_s = match ty {
                    BlockType::Scalar(s) => ocl_block_scalar_ty(*s),
                    _ => "float",
                };
                let _ = writeln!(
                    out,
                    "{ind}{ty_s} {} = {};",
                    l0_safe_ident(name),
                    self.emit_expr(expr)
                );
            }
            LaneStmt::LocalArray { name, elem_ty, len } => {
                let _ = writeln!(
                    out,
                    "{ind}{} {}[{len}];",
                    ocl_block_scalar_ty(*elem_ty),
                    l0_safe_ident(name)
                );
            }
            LaneStmt::Assign { name, expr } => {
                let _ = writeln!(
                    out,
                    "{ind}{} = {};",
                    l0_safe_ident(name),
                    self.emit_expr(expr)
                );
            }
            LaneStmt::Store {
                buf, index, value, ..
            } => {
                let _ = writeln!(
                    out,
                    "{ind}{}[{}] = {};",
                    l0_safe_ident(buf),
                    self.emit_expr(index),
                    self.emit_expr(value)
                );
            }
            LaneStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                let _ = writeln!(out, "{ind}if ({}) {{", self.emit_expr(cond));
                let inner = format!("{ind}    ");
                for s in then_body {
                    self.emit_lane_stmt(out, s, &inner);
                }
                if !else_body.is_empty() {
                    let _ = writeln!(out, "{ind}}} else {{");
                    for s in else_body {
                        self.emit_lane_stmt(out, s, &inner);
                    }
                }
                let _ = writeln!(out, "{ind}}}");
            }
            LaneStmt::For {
                var,
                ty,
                start,
                end,
                step,
                body,
                ..
            } => {
                let ty_s = ocl_block_scalar_ty(*ty);
                let svar = l0_safe_ident(var);
                let (cmp, inc) = match step {
                    ForStep::Add(s) => ("<", format!("{svar} += {}", self.emit_expr(s))),
                    ForStep::Shr(sh) => (">", format!("{svar} >>= {sh}u")),
                };
                let _ = writeln!(
                    out,
                    "{ind}for ({ty_s} {svar} = {}; {svar} {cmp} {}; {inc}) {{",
                    self.emit_expr(start),
                    self.emit_expr(end)
                );
                let inner = format!("{ind}    ");
                for s in body {
                    self.emit_lane_stmt(out, s, &inner);
                }
                let _ = writeln!(out, "{ind}}}");
            }
            LaneStmt::VecStore(_) | LaneStmt::Comment(_) => {}
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Formats all CTA-level BlockIr statements including tree/subgroup reductions into OpenCL-C 2.0."
    )]
    fn emit_block_stmt(&self, out: &mut String, stmt: &BlockStmt, ind: &str) {
        match stmt {
            BlockStmt::Let { name, ty, expr } => {
                let ty_s = match ty {
                    BlockType::Scalar(s) => ocl_block_scalar_ty(*s),
                    _ => "float",
                };
                let _ = writeln!(
                    out,
                    "{ind}{ty_s} {} = {};",
                    l0_safe_ident(name),
                    self.emit_expr(expr)
                );
            }
            BlockStmt::LocalArray { name, elem_ty, len } => {
                let _ = writeln!(
                    out,
                    "{ind}{} {}[{len}];",
                    ocl_block_scalar_ty(*elem_ty),
                    l0_safe_ident(name)
                );
            }
            BlockStmt::Assign { name, expr } => {
                let _ = writeln!(
                    out,
                    "{ind}{} = {};",
                    l0_safe_ident(name),
                    self.emit_expr(expr)
                );
            }
            BlockStmt::Store {
                buf, index, value, ..
            } => {
                let _ = writeln!(
                    out,
                    "{ind}{}[{}] = {};",
                    l0_safe_ident(buf),
                    self.emit_expr(index),
                    self.emit_expr(value)
                );
            }
            BlockStmt::UniformEarlyReturn { cond } => {
                let _ = writeln!(out, "{ind}if ({}) return;", self.emit_expr(cond));
            }
            BlockStmt::UniformIf {
                cond,
                then_body,
                else_body,
            } => {
                let _ = writeln!(out, "{ind}if ({}) {{", self.emit_expr(cond));
                let inner = format!("{ind}    ");
                for s in then_body {
                    self.emit_block_stmt(out, s, &inner);
                }
                if !else_body.is_empty() {
                    let _ = writeln!(out, "{ind}}} else {{");
                    for s in else_body {
                        self.emit_block_stmt(out, s, &inner);
                    }
                }
                let _ = writeln!(out, "{ind}}}");
            }
            BlockStmt::UniformFor {
                var,
                ty,
                start,
                end,
                step,
                body,
                ..
            } => {
                let ty_s = ocl_block_scalar_ty(*ty);
                let svar = l0_safe_ident(var);
                let (cmp, inc) = match step {
                    ForStep::Add(s) => ("<", format!("{svar} += {}", self.emit_expr(s))),
                    ForStep::Shr(sh) => (">", format!("{svar} >>= {sh}u")),
                };
                let _ = writeln!(
                    out,
                    "{ind}for ({ty_s} {svar} = {}; {svar} {cmp} {}; {inc}) {{",
                    self.emit_expr(start),
                    self.emit_expr(end)
                );
                let inner = format!("{ind}    ");
                for s in body {
                    self.emit_block_stmt(out, s, &inner);
                }
                let _ = writeln!(out, "{ind}}}");
            }
            BlockStmt::LanePredicated { cond, body } => {
                let _ = writeln!(out, "{ind}if ({}) {{", self.emit_expr(cond));
                let inner = format!("{ind}    ");
                for s in body {
                    self.emit_lane_stmt(out, s, &inner);
                }
                let _ = writeln!(out, "{ind}}}");
            }
            BlockStmt::LaneIf {
                cond,
                then_body,
                else_body,
            } => {
                let _ = writeln!(out, "{ind}if ({}) {{", self.emit_expr(cond));
                let inner = format!("{ind}    ");
                for s in then_body {
                    self.emit_lane_stmt(out, s, &inner);
                }
                if !else_body.is_empty() {
                    let _ = writeln!(out, "{ind}}} else {{");
                    for s in else_body {
                        self.emit_lane_stmt(out, s, &inner);
                    }
                }
                let _ = writeln!(out, "{ind}}}");
            }
            BlockStmt::LaneFor {
                var,
                ty,
                start,
                end,
                step,
                body,
                ..
            } => {
                let ty_s = ocl_block_scalar_ty(*ty);
                let svar = l0_safe_ident(var);
                let (cmp, inc) = match step {
                    ForStep::Add(s) => ("<", format!("{svar} += {}", self.emit_expr(s))),
                    ForStep::Shr(sh) => (">", format!("{svar} >>= {sh}u")),
                };
                let _ = writeln!(
                    out,
                    "{ind}for ({ty_s} {svar} = {}; {svar} {cmp} {}; {inc}) {{",
                    self.emit_expr(start),
                    self.emit_expr(end)
                );
                let inner = format!("{ind}    ");
                for s in body {
                    self.emit_lane_stmt(out, s, &inner);
                }
                let _ = writeln!(out, "{ind}}}");
            }
            BlockStmt::Sync(_) => {
                let _ = writeln!(out, "{ind}barrier(CLK_LOCAL_MEM_FENCE);");
            }
            BlockStmt::BlockReduce {
                dst,
                op,
                value,
                scratch,
                width,
                trailing_barrier,
            } => {
                let sdst = l0_safe_ident(dst);
                if self.use_subgroup16_reduce && *width <= 16 {
                    let fn_name = match op {
                        BlockReduceOp::Sum => "sub_group_reduce_add",
                        BlockReduceOp::Max => "sub_group_reduce_max",
                        BlockReduceOp::Min => "sub_group_reduce_min",
                    };
                    let _ = writeln!(
                        out,
                        "{ind}float {sdst} = {fn_name}((float)({}));",
                        self.emit_expr(value)
                    );
                } else {
                    let sscratch = l0_safe_ident(scratch);
                    let _ = writeln!(
                        out,
                        "{ind}{sscratch}[get_local_id(0)] = {};",
                        self.emit_expr(value)
                    );
                    let _ = writeln!(out, "{ind}barrier(CLK_LOCAL_MEM_FENCE);");
                    let combine = match op {
                        BlockReduceOp::Sum => {
                            format!(
                                "{sscratch}[get_local_id(0)] += {sscratch}[get_local_id(0) + __s];"
                            )
                        }
                        BlockReduceOp::Max => format!(
                            "{sscratch}[get_local_id(0)] = fmax({sscratch}[get_local_id(0)], {sscratch}[get_local_id(0) + __s]);"
                        ),
                        BlockReduceOp::Min => format!(
                            "{sscratch}[get_local_id(0)] = fmin({sscratch}[get_local_id(0)], {sscratch}[get_local_id(0) + __s]);"
                        ),
                    };
                    let half = width / 2;
                    let _ = writeln!(
                        out,
                        "{ind}for (uint __s = {half}u; __s > 0u; __s >>= 1u) {{\n\
                         {ind}    if ((uint)get_local_id(0) < __s) {{ {combine} }}\n\
                         {ind}    barrier(CLK_LOCAL_MEM_FENCE);\n\
                         {ind}}}"
                    );
                    let _ = writeln!(out, "{ind}float {sdst} = {sscratch}[0];");
                    if *trailing_barrier {
                        let _ = writeln!(out, "{ind}barrier(CLK_LOCAL_MEM_FENCE);");
                    }
                }
            }
            BlockStmt::AsyncCopy(_)
            | BlockStmt::Pdl(_)
            | BlockStmt::VecStore(_)
            | BlockStmt::MmaTile(_)
            | BlockStmt::Comment(_) => {}
        }
    }
}

const fn ocl_storage_ty(enc: QuantEncoding) -> &'static str {
    match enc {
        QuantEncoding::F32 => "float",
        QuantEncoding::F64 => "double",
        QuantEncoding::F16 => "half",
        QuantEncoding::Bf16 | QuantEncoding::U16 => "ushort",
        QuantEncoding::I32 => "int",
        QuantEncoding::U32 => "uint",
        QuantEncoding::I64 => "long",
        QuantEncoding::U64 => "ulong",
        QuantEncoding::Int8 => "char",
        _ => "uchar",
    }
}

const fn ocl_block_scalar_ty(ty: ScalarType) -> &'static str {
    match ty {
        ScalarType::I8 => "char",
        ScalarType::U8 => "uchar",
        ScalarType::I16 => "short",
        ScalarType::U16 | ScalarType::Bf16 => "ushort",
        ScalarType::Bool | ScalarType::I32 => "int",
        ScalarType::U32 => "uint",
        ScalarType::I64 => "long",
        ScalarType::U64 => "ulong",
        ScalarType::F16 => "half",
        ScalarType::F32 => "float",
        ScalarType::F64 => "double",
    }
}

fn l0_safe_ident(name: &str) -> String {
    match name {
        "kernel" | "global" | "local" | "constant" | "private" | "half" | "read_only"
        | "write_only" | "read_write" | "sampler_t" | "image2d_t" | "image3d_t" | "event_t"
        | "auto" | "register" | "restrict" | "volatile" | "inline" | "extern" | "static"
        | "default" => format!("l0_{name}"),
        _ => name.to_owned(),
    }
}
