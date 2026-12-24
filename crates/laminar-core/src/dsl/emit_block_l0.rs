//! Intel Level Zero OpenCL-C 2.0 backend printer for [`crate::dsl::block_ir::BlockKernel`].
//!
//! Lowers any 4-pass-verified `BlockIr` kernel (including all inline `.lam` `ScalarKernel`s
//! and `Fwht256`) into Intel Level Zero OpenCL-C 2.0 (`cl_intel_subgroups`), preserving
//! SIMD16/SIMD32 subgroup reductions, local-memory CTA reductions, and exact ABI ordering.

use std::fmt::Write as _;

use crate::dsl::{
    abi::KernelAbiParam,
    block_ir::{
        AtomicOp, BlockBinaryOp, BlockBuiltin, BlockExpr, BlockKernel, BlockReduceOp, BlockStmt,
        BlockType, BlockUnaryOp, CodecConvertOp, CopyTileOp, ForStep, FragStoreOp, LaneStmt,
        MemSpace, MmaAccumOp, MmaTailGuard, MmaTileOp, ScalarType, SwizzleMode, TileMmaCompute,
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

    let mut has_shared_inits = false;
    for sh in &kernel.shared_allocs {
        if sh.init_values.is_some()
            || block_stmts_reference_shared(&kernel.body, &sh.name, use_subgroup16_reduce)
        {
            let _ = writeln!(
                out,
                "    local {} {}[{}];",
                ocl_block_scalar_ty(sh.elem_ty),
                l0_safe_ident(&sh.name),
                sh.count
            );
            if sh.init_values.is_some() {
                has_shared_inits = true;
            }
        }
    }
    if has_shared_inits {
        let _ = writeln!(
            out,
            "    {{\n        const uint _lam_tid = (uint)get_local_id(0);\n\
             \x20       const uint _lam_nt = (uint)get_local_size(0);"
        );
        for sh in &kernel.shared_allocs {
            if let Some(vals) = &sh.init_values {
                let sname = l0_safe_ident(&sh.name);
                let oty = ocl_block_scalar_ty(sh.elem_ty);
                let lits: Vec<String> = vals
                    .iter()
                    .map(|&v| format_l0_init_lit(v, sh.elem_ty))
                    .collect();
                let _ = writeln!(
                    out,
                    "        const {oty} _lam_init_{sname}[{}] = {{ {} }};\n\
                     \x20       for (uint _lam_i = _lam_tid; _lam_i < {}u; _lam_i += _lam_nt) {{\n\
                     \x20           {sname}[_lam_i] = _lam_init_{sname}[_lam_i];\n\
                     \x20       }}",
                    vals.len(),
                    lits.join(", "),
                    vals.len()
                );
            }
        }
        let _ = writeln!(out, "        barrier(CLK_LOCAL_MEM_FENCE);\n    }}");
    }

    let ctx = L0Printer {
        needs_warp32,
        use_subgroup16_reduce,
        threads,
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
        BlockStmt::Store { index, value, .. } | BlockStmt::AtomicRmw { index, value, .. } => {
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
        LaneStmt::Store { index, value, .. } | LaneStmt::AtomicRmw { index, value, .. } => {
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
        BlockExpr::Fma { a, b, c } | BlockExpr::Dot4I8 { a, b, acc: c } => {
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
        }
        | BlockStmt::AtomicRmw {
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
        BlockStmt::MmaTile(mma) => {
            mma.a_buf == name
                || mma.b_buf == name
                || mma.compute.as_ref().is_some_and(|c| c.c_shared == name)
                || block_stmts_reference_shared(&mma.fast_body, name, use_subgroup16_reduce)
        }
        BlockStmt::CopyTile(ct) => {
            (ct.src_space == MemSpace::Shared && ct.src_buf == name)
                || (ct.dst_space == MemSpace::Shared && ct.dst_buf == name)
        }
        BlockStmt::MmaAccum(ma) => ma.a_buf == name || ma.b_buf == name,
        BlockStmt::FragStore(fs) => {
            (fs.dst_space == MemSpace::Shared && fs.dst_buf == name)
                || matches!(
                    &fs.guard,
                    Some(MmaTailGuard::UniformGuarded { tail_fallback, .. })
                        if block_stmts_reference_shared(tail_fallback, name, use_subgroup16_reduce)
                )
        }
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
        }
        | LaneStmt::AtomicRmw {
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
        BlockExpr::Fma { a, b, c } | BlockExpr::Dot4I8 { a, b, acc: c } => {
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
    threads: u32,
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
                    BlockUnaryOp::FastExp2 => format!("exp2((float)({x}))"),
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
            BlockExpr::Dot4I8 { a, b, acc } => format!(
                "l0_dot4_i8((int)({}), (int)({}), (int)({}))",
                self.emit_expr(a),
                self.emit_expr(b),
                self.emit_expr(acc)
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
                    CodecConvertOp::F32BitsToU32 => format!("as_uint((float)({x}))"),
                    CodecConvertOp::U32BitsToF32 => format!("as_float((uint)({x}))"),
                    CodecConvertOp::F32ToOrderedU32 => {
                        format!("l0_float_to_ordered_u32((float)({x}))")
                    }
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

    #[expect(
        clippy::too_many_lines,
        reason = "Directly prints every LaneStmt variant to OpenCL-C 2.0."
    )]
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
            LaneStmt::AtomicRmw {
                dst,
                space,
                buf,
                elem_ty,
                index,
                value,
                op,
            } => {
                self.emit_atomic_rmw(
                    out,
                    dst.as_deref(),
                    *space,
                    buf,
                    *elem_ty,
                    index,
                    value,
                    *op,
                    ind,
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
            LaneStmt::VecStore(_)
            | LaneStmt::ComptimeIf { .. }
            | LaneStmt::ComptimeFor { .. }
            | LaneStmt::Comment(_) => {}
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Emits OpenCL-C 2.0 atomic_add or CAS float atomicAdd for BlockStmt/LaneStmt."
    )]
    fn emit_atomic_rmw(
        &self,
        out: &mut String,
        dst: Option<&str>,
        space: MemSpace,
        buf: &str,
        elem_ty: ScalarType,
        index: &BlockExpr,
        value: &BlockExpr,
        op: AtomicOp,
        ind: &str,
    ) {
        let sbuf = l0_safe_ident(buf);
        let idx = self.emit_expr(index);
        let val = self.emit_expr(value);
        let addr_space = match space {
            MemSpace::Shared => "local",
            _ => "global",
        };
        let call = match (op, elem_ty) {
            (AtomicOp::Add, ScalarType::F32) => {
                let helper = match space {
                    MemSpace::Shared => "l0_atomic_add_f32_local",
                    _ => "l0_atomic_add_f32_global",
                };
                format!(
                    "{helper}((volatile {addr_space} uint*)&{sbuf}[(uint)({idx})], (float)({val}))"
                )
            }
            (AtomicOp::Add, ScalarType::I32) => {
                format!(
                    "atomic_add((volatile {addr_space} int*)&{sbuf}[(uint)({idx})], (int)({val}))"
                )
            }
            (AtomicOp::Add, _) => {
                format!(
                    "atomic_add((volatile {addr_space} uint*)&{sbuf}[(uint)({idx})], (uint)({val}))"
                )
            }
        };
        if let Some(d) = dst {
            let sd = l0_safe_ident(d);
            let _ = writeln!(out, "{ind}{sd} = {call};");
        } else {
            let _ = writeln!(out, "{ind}(void){call};");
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
            BlockStmt::AtomicRmw {
                dst,
                space,
                buf,
                elem_ty,
                index,
                value,
                op,
            } => {
                self.emit_atomic_rmw(
                    out,
                    dst.as_deref(),
                    *space,
                    buf,
                    *elem_ty,
                    index,
                    value,
                    *op,
                    ind,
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
            BlockStmt::MmaTile(mma) => match &mma.tail_guard {
                MmaTailGuard::StaticallyFull => {
                    if let Some(comp) = &mma.compute {
                        self.emit_tile_mma_compute(out, mma, comp, ind);
                    }
                    for s in &mma.fast_body {
                        self.emit_block_stmt(out, s, ind);
                    }
                }
                MmaTailGuard::UniformGuarded {
                    guard_cond,
                    tail_fallback,
                } => {
                    let g = self.emit_expr(guard_cond);
                    let _ = writeln!(out, "{ind}if ({g}) {{");
                    let inner = format!("{ind}    ");
                    if let Some(comp) = &mma.compute {
                        self.emit_tile_mma_compute(out, mma, comp, &inner);
                    }
                    for s in &mma.fast_body {
                        self.emit_block_stmt(out, s, &inner);
                    }
                    let _ = writeln!(out, "{ind}}} else {{");
                    for s in tail_fallback {
                        self.emit_block_stmt(out, s, &inner);
                    }
                    let _ = writeln!(out, "{ind}}}");
                }
            },
            BlockStmt::CopyTile(ct) => {
                self.emit_copy_tile(out, ct, ind);
            }
            BlockStmt::FragZero {
                name,
                rows,
                cols,
                elem_ty,
            } => {
                self.emit_frag_zero(out, name, *rows, *cols, *elem_ty, ind);
            }
            BlockStmt::MmaAccum(ma) => {
                self.emit_mma_accum(out, ma, ind);
            }
            BlockStmt::FragStore(fs) => {
                self.emit_frag_store(out, fs, ind);
            }
            BlockStmt::AsyncCopy(_)
            | BlockStmt::Pdl(_)
            | BlockStmt::VecStore(_)
            | BlockStmt::ComptimeIf { .. }
            | BlockStmt::ComptimeFor { .. }
            | BlockStmt::Comment(_) => {}
        }
    }

    fn emit_copy_tile(&self, out: &mut String, ct: &CopyTileOp, ind: &str) {
        let src_buf = l0_safe_ident(&ct.src_buf);
        let dst_buf = l0_safe_ident(&ct.dst_buf);
        let src_off = self.emit_expr(&ct.src_offset);
        let src_st = self.emit_expr(&ct.src_stride);
        let dst_off = self.emit_expr(&ct.dst_offset);
        let dst_st = self.emit_expr(&ct.dst_stride);
        let rlim = ct
            .row_limit
            .as_ref()
            .map_or_else(|| format!("{}u", ct.rows), |e| self.emit_expr(e));
        let clim = ct
            .col_limit
            .as_ref()
            .map_or_else(|| format!("{}u", ct.cols), |e| self.emit_expr(e));
        let total = ct.rows * ct.cols;
        let swizzle_src = ct.src_space == MemSpace::Shared && ct.dst_space != MemSpace::Shared;
        let swizzle_dst = ct.dst_space == MemSpace::Shared;
        let src_rel = if swizzle_src {
            l0_swizzle_offset(ct.swizzle, "_r", "_c", "_src_st")
        } else {
            "((ulong)_r * _src_st + _c)".to_owned()
        };
        let dst_rel = if swizzle_dst {
            l0_swizzle_offset(ct.swizzle, "_r", "_c", "_dst_st")
        } else {
            "((ulong)_r * _dst_st + _c)".to_owned()
        };
        let zero = format_l0_init_lit(0.0, ct.elem_ty);
        let assign_stmt = if ct.dst_space == MemSpace::Shared {
            format!(
                "{dst_buf}[_dst_off + {dst_rel}] = (_r < _rlim && _c < _clim) ? {src_buf}[_src_off + {src_rel}] : {zero};"
            )
        } else {
            format!(
                "if (_r < _rlim && _c < _clim) {{ {dst_buf}[_dst_off + {dst_rel}] = {src_buf}[_src_off + {src_rel}]; }}"
            )
        };
        let _ = writeln!(
            out,
            "{ind}// CopyTile `{}` ({}x{}, swizzle={:?})\n\
             {ind}{{\n\
             {ind}    const uint _tid = (uint)get_local_id(0);\n\
             {ind}    const uint _nt = (uint)get_local_size(0);\n\
             {ind}    const ulong _src_off = (ulong)({src_off});\n\
             {ind}    const ulong _src_st = (ulong)({src_st});\n\
             {ind}    const ulong _dst_off = (ulong)({dst_off});\n\
             {ind}    const ulong _dst_st = (ulong)({dst_st});\n\
             {ind}    const uint _rlim = min((uint)({rlim}), {}u);\n\
             {ind}    const uint _clim = min((uint)({clim}), {}u);\n\
             {ind}    for (uint _i = _tid; _i < {total}u; _i += _nt) {{\n\
             {ind}        const uint _r = _i / {}u;\n\
             {ind}        const uint _c = _i % {}u;\n\
             {ind}        {assign_stmt}\n\
             {ind}    }}\n\
             {ind}}}",
            ct.label, ct.rows, ct.cols, ct.swizzle, ct.rows, ct.cols, ct.cols, ct.cols
        );
    }

    fn emit_frag_zero(
        &self,
        out: &mut String,
        name: &str,
        rows: u8,
        cols: u8,
        elem_ty: ScalarType,
        ind: &str,
    ) {
        let sname = l0_safe_ident(name);
        let total_elems = u32::from(rows) * u32::from(cols);
        let elems_per_thread = total_elems.div_ceil(self.threads.max(1)).max(1);
        let _ = writeln!(
            out,
            "{ind}// FragZero `{name}` ({rows}x{cols} {elem_ty:?}, register-resident)\n\
             {ind}float {sname}[{elems_per_thread}];\n\
             {ind}for (uint _fi = 0u; _fi < {elems_per_thread}u; ++_fi) {{ {sname}[_fi] = 0.0f; }}"
        );
    }

    fn emit_mma_accum(&self, out: &mut String, ma: &MmaAccumOp, ind: &str) {
        let acc = l0_safe_ident(&ma.acc);
        let a_buf = l0_safe_ident(&ma.a_buf);
        let b_buf = l0_safe_ident(&ma.b_buf);
        let a_off = self.emit_expr(&ma.a_offset);
        let a_st = self.emit_expr(&ma.a_stride);
        let b_off = self.emit_expr(&ma.b_offset);
        let b_st = self.emit_expr(&ma.b_stride);
        let m = u32::from(ma.m);
        let n = u32::from(ma.n);
        let k = u32::from(ma.k);
        let mn_total = m * n;
        let elems_per_thread = mn_total.div_ceil(self.threads.max(1)).max(1);
        let to_f32 = |expr: &str, ty: ScalarType| match ty {
            ScalarType::Bf16 => format!("l0_bf16_to_f32((ushort)({expr}))"),
            _ => format!("((float)({expr}))"),
        };
        let a_rel = l0_swizzle_offset(ma.a_swizzle, "_r", "_kk", "_a_st");
        let b_rel = if ma.b_transposed {
            l0_swizzle_offset(ma.b_swizzle, "_c", "_kk", "_b_st")
        } else {
            l0_swizzle_offset(ma.b_swizzle, "_kk", "_c", "_b_st")
        };
        let a_elem = to_f32(&format!("{a_buf}[_a_off + {a_rel}]"), ma.a_ty);
        let b_elem = to_f32(&format!("{b_buf}[_b_off + {b_rel}]"), ma.b_ty);
        let _ = writeln!(
            out,
            "{ind}// MmaAccum `{}` ({m}x{n}x{k}, acc={}, A={}, B={})\n\
             {ind}{{\n\
             {ind}    const uint _tid = (uint)get_local_id(0);\n\
             {ind}    const uint _nt = (uint)get_local_size(0);\n\
             {ind}    const ulong _a_off = (ulong)({a_off});\n\
             {ind}    const ulong _a_st = (ulong)({a_st});\n\
             {ind}    const ulong _b_off = (ulong)({b_off});\n\
             {ind}    const ulong _b_st = (ulong)({b_st});\n\
             {ind}    for (uint _ei = 0u; _ei < {elems_per_thread}u; ++_ei) {{\n\
             {ind}        const uint _mn = _tid + _ei * _nt;\n\
             {ind}        if (_mn >= {mn_total}u) break;\n\
             {ind}        const uint _r = _mn / {n}u;\n\
             {ind}        const uint _c = _mn % {n}u;\n\
             {ind}        float _sum = {acc}[_ei];\n\
             {ind}        for (uint _kk = 0u; _kk < {k}u; ++_kk) {{\n\
             {ind}            _sum = fma({a_elem}, {b_elem}, _sum);\n\
             {ind}        }}\n\
             {ind}        {acc}[_ei] = _sum;\n\
             {ind}    }}\n\
             {ind}}}",
            ma.label, ma.acc, ma.a_buf, ma.b_buf
        );
    }

    fn emit_frag_store(&self, out: &mut String, fs: &FragStoreOp, ind: &str) {
        if let Some(MmaTailGuard::UniformGuarded {
            guard_cond,
            tail_fallback,
        }) = &fs.guard
        {
            let g = self.emit_expr(guard_cond);
            let _ = writeln!(out, "{ind}if ({g}) {{");
            let inner = format!("{ind}    ");
            self.emit_frag_store_body(out, fs, &inner);
            let _ = writeln!(out, "{ind}}} else {{");
            for s in tail_fallback {
                self.emit_block_stmt(out, s, &inner);
            }
            let _ = writeln!(out, "{ind}}}");
        } else {
            self.emit_frag_store_body(out, fs, ind);
        }
    }

    fn emit_frag_store_body(&self, out: &mut String, fs: &FragStoreOp, ind: &str) {
        let src = l0_safe_ident(&fs.src);
        let dst = l0_safe_ident(&fs.dst_buf);
        let dst_off = self.emit_expr(&fs.dst_offset);
        let dst_st = self.emit_expr(&fs.dst_stride);
        let m = u32::from(fs.m);
        let n = u32::from(fs.n);
        let mn_total = m * n;
        let elems_per_thread = mn_total.div_ceil(self.threads.max(1)).max(1);
        let rlim = fs
            .row_limit
            .as_ref()
            .map_or_else(|| format!("{m}u"), |e| self.emit_expr(e));
        let clim = fs
            .col_limit
            .as_ref()
            .map_or_else(|| format!("{n}u"), |e| self.emit_expr(e));
        let store_val = match fs.dst_ty {
            ScalarType::Bf16 => format!("l0_f32_to_bf16({src}[_ei])"),
            ScalarType::F16 => format!("(half)({src}[_ei])"),
            ScalarType::F32 => format!("{src}[_ei]"),
            other => format!("({})({src}[_ei])", ocl_block_scalar_ty(other)),
        };
        let _ = writeln!(
            out,
            "{ind}// FragStore `{}` ({m}x{n}, src={} -> dst={})\n\
             {ind}{{\n\
             {ind}    const uint _tid = (uint)get_local_id(0);\n\
             {ind}    const uint _nt = (uint)get_local_size(0);\n\
             {ind}    const ulong _dst_off = (ulong)({dst_off});\n\
             {ind}    const ulong _dst_st = (ulong)({dst_st});\n\
             {ind}    const uint _rlim = min((uint)({rlim}), {m}u);\n\
             {ind}    const uint _clim = min((uint)({clim}), {n}u);\n\
             {ind}    for (uint _ei = 0u; _ei < {elems_per_thread}u; ++_ei) {{\n\
             {ind}        const uint _mn = _tid + _ei * _nt;\n\
             {ind}        if (_mn >= {mn_total}u) break;\n\
             {ind}        const uint _r = _mn / {n}u;\n\
             {ind}        const uint _c = _mn % {n}u;\n\
             {ind}        if (_r < _rlim && _c < _clim) {dst}[_dst_off + (ulong)_r * _dst_st + _c] = {store_val};\n\
             {ind}    }}\n\
             {ind}}}",
            fs.label, fs.src, fs.dst_buf
        );
    }

    fn emit_tile_mma_compute(
        &self,
        out: &mut String,
        mma: &MmaTileOp,
        comp: &TileMmaCompute,
        ind: &str,
    ) {
        let a_buf = l0_safe_ident(&mma.a_buf);
        let b_buf = l0_safe_ident(&mma.b_buf);
        let c_buf = l0_safe_ident(&comp.c_shared);
        let lda = self.emit_expr(&comp.lda);
        let ldb = self.emit_expr(&comp.ldb);
        let a_off = self.emit_expr(&comp.a_offset);
        let b_off = self.emit_expr(&comp.b_offset);
        let mv = self.emit_expr(&comp.m_valid);
        let nv = self.emit_expr(&comp.n_valid);
        let m = mma.m;
        let n = mma.n;
        let k = mma.k;
        let to_f32 = |expr: &str, ty: ScalarType| match ty {
            ScalarType::Bf16 => format!("l0_bf16_to_f32((ushort)({expr}))"),
            _ => format!("((float)({expr}))"),
        };
        let a_elem = to_f32(
            &format!("{a_buf}[_a_off + (ulong)_r * _lda + _kk]"),
            comp.a_ty,
        );
        let b_idx = if comp.transpose_b {
            "_b_off + (ulong)_c * _ldb + _kk"
        } else {
            "_b_off + (ulong)_kk * _ldb + _c"
        };
        let b_elem = to_f32(&format!("{b_buf}[{b_idx}]"), comp.b_ty);
        let init_acc = if comp.zero_init_c {
            "0.0f".to_owned()
        } else {
            format!("{c_buf}[_mn]")
        };
        let oob_else = if comp.zero_init_c {
            format!(" else {{ {c_buf}[_mn] = 0.0f; }}")
        } else {
            String::new()
        };
        let mn_total = m * n;
        let _ = writeln!(
            out,
            "{ind}{{\n\
             {ind}    const ulong _lda = (ulong)({lda});\n\
             {ind}    const ulong _ldb = (ulong)({ldb});\n\
             {ind}    const ulong _a_off = (ulong)({a_off});\n\
             {ind}    const ulong _b_off = (ulong)({b_off});\n\
             {ind}    const uint _mv = min((uint)({mv}), {m}u);\n\
             {ind}    const uint _nv = min((uint)({nv}), {n}u);\n\
             {ind}    const uint _tid = (uint)get_local_id(0);\n\
             {ind}    const uint _nt = (uint)get_local_size(0);\n\
             {ind}    for (uint _mn = _tid; _mn < {mn_total}u; _mn += _nt) {{\n\
             {ind}        uint _r = _mn / {n}u;\n\
             {ind}        uint _c = _mn % {n}u;\n\
             {ind}        if (_r < _mv && _c < _nv) {{\n\
             {ind}            float _acc = {init_acc};\n\
             {ind}            for (uint _kk = 0u; _kk < {k}u; ++_kk) {{\n\
             {ind}                _acc = fma({a_elem}, {b_elem}, _acc);\n\
             {ind}            }}\n\
             {ind}            {c_buf}[_mn] = _acc;\n\
             {ind}        }}{oob_else}\n\
             {ind}    }}\n\
             {ind}}}"
        );
    }
}

fn l0_swizzle_offset(swizzle: SwizzleMode, row: &str, col: &str, stride: &str) -> String {
    match swizzle {
        SwizzleMode::None => format!("((ulong){row} * {stride} + (ulong){col})"),
        SwizzleMode::Xor { bits, base, shift } => {
            let mask = (1u32 << bits) - 1;
            format!(
                "(((ulong){row} * {stride} + (ulong){col}) ^ ((((ulong){row} >> {base}u) & {mask}u) << {shift}u))"
            )
        }
    }
}

fn format_l0_init_lit(v: f64, ty: ScalarType) -> String {
    match ty {
        ScalarType::F16 => format!("(half)({v:.9}f)"),
        ScalarType::Bf16 => format!("(ushort){}u", crate::dsl::scalar_codec::f64_to_bf16(v)),
        ScalarType::F32 => format!("{v:.9}f"),
        ScalarType::F64 => format!("{v:.17}"),
        ScalarType::Bool | ScalarType::I8 | ScalarType::I16 | ScalarType::I32 | ScalarType::I64 => {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "Static LUT integer literal"
            )]
            let iv = v as i64;
            format!("{iv}")
        }
        ScalarType::U8
        | ScalarType::Fp8E4m3
        | ScalarType::U16
        | ScalarType::U32
        | ScalarType::U64 => {
            #[expect(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "Static LUT unsigned literal"
            )]
            let uv = v as u64;
            format!("{uv}u")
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
        ScalarType::U8 | ScalarType::Fp8E4m3 => "uchar",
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
