//! Declarative TileProgram, Contract, TiledGemmDesc, and Scan Vulkan GLSL codegen.

use std::fmt::Write as _;

use crate::dsl::{spec::KernelProgram, spec::QuantEncoding};

use super::{emit_common_preamble, sanitize_glsl_ident};

#[expect(
    clippy::too_many_lines,
    clippy::items_after_statements,
    reason = "Vulkan GLSL 4.60 compute shader lowering for composable TileProgramSpec."
)]
pub(super) fn emit_tile_program_vulkan(
    out: &mut String,
    spec: &crate::dsl::tile_ir::TileProgramSpec,
    program: &KernelProgram,
) -> [u32; 3] {
    use std::collections::{BTreeMap, BTreeSet};

    use crate::dsl::tile_ir::{
        IndexExpr, TileBinaryOp, TileDomain, TileExpr, TileParam, TileReduceKind, TileStmt,
        TileStoreOp, TileUnaryOp,
    };

    let lowered = spec.lowered_form();
    let spec = &lowered;

    let mut need_16bit = false;
    let mut need_8bit = false;
    let mut buf_encs: BTreeMap<String, QuantEncoding> = BTreeMap::new();
    for p in &spec.params {
        if let TileParam::Buffer { name, encoding, .. } = p {
            buf_encs.insert(name.clone(), *encoding);
            if matches!(
                encoding,
                QuantEncoding::Bf16 | QuantEncoding::F16 | QuantEncoding::U16
            ) {
                need_16bit = true;
            }
            if matches!(encoding, QuantEncoding::U8 | QuantEncoding::Int8) {
                need_8bit = true;
            }
        }
    }
    let mut extra_exts: Vec<&str> = Vec::new();
    if need_16bit {
        extra_exts.push("GL_EXT_shader_16bit_storage");
        extra_exts.push("GL_EXT_shader_explicit_arithmetic_types_int16");
    }
    if need_8bit {
        extra_exts.push("GL_EXT_shader_8bit_storage");
        extra_exts.push("GL_EXT_shader_explicit_arithmetic_types_int8");
    }

    emit_common_preamble(out, program, &extra_exts);
    let threads = program.schedule.block_threads.max(32);

    if need_16bit {
        let _ = writeln!(
            out,
            "float tp_bf16_to_f32(uint16_t b) {{ return uintBitsToFloat(uint(b) << 16u); }}\n\
             uint16_t tp_f32_to_bf16(float v) {{\n\
                 uint u = floatBitsToUint(v);\n\
                 if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) return uint16_t((u >> 16u) | 0x0040u);\n\
                 uint lsb = (u >> 16u) & 1u;\n\
                 return uint16_t((u + 0x7FFFu + lsb) >> 16u);\n\
             }}"
        );
    }

    let mut binding = 0usize;
    let mut scalar_fields = Vec::new();
    let mut scalar_names = BTreeSet::new();
    for p in &spec.params {
        match p {
            TileParam::Buffer {
                name,
                encoding,
                read_only,
                ..
            } => {
                let qual = if *read_only {
                    "readonly buffer"
                } else {
                    "buffer"
                };
                let bty = match encoding {
                    QuantEncoding::Bf16 | QuantEncoding::F16 | QuantEncoding::U16 => "uint16_t",
                    QuantEncoding::U8 => "uint8_t",
                    QuantEncoding::Int8 => "int8_t",
                    QuantEncoding::I32 => "int",
                    QuantEncoding::U32 => "uint",
                    _ => "float",
                };
                let sname = sanitize_glsl_ident(name);
                let _ = writeln!(
                    out,
                    "layout(std430, set = 0, binding = {binding}) {qual} Buf_{binding} {{ {bty} {sname}[]; }};"
                );
                binding += 1;
            }
            TileParam::Scalar { name, encoding } => {
                let gty = match encoding {
                    QuantEncoding::F32 | QuantEncoding::F64 => "float",
                    QuantEncoding::U32 | QuantEncoding::U64 => "uint",
                    _ => "int",
                };
                let sname = sanitize_glsl_ident(name);
                scalar_fields.push(format!("{gty} {sname};"));
                scalar_names.insert(name.clone());
            }
        }
    }
    if !scalar_fields.is_empty() {
        let _ = writeln!(
            out,
            "layout(push_constant) uniform Params {{ {} }} pc;",
            scalar_fields.join(" ")
        );
    }
    if spec.has_reduction() {
        let _ = writeln!(out, "shared float tile_red[{threads}];");
    }

    fn glsl_load_buf(buf: &str, enc: QuantEncoding, idx: &str) -> String {
        let sb = sanitize_glsl_ident(buf);
        match enc {
            QuantEncoding::Bf16 => format!("tp_bf16_to_f32({sb}[{idx}])"),
            QuantEncoding::F32 => format!("{sb}[{idx}]"),
            QuantEncoding::U8 | QuantEncoding::U16 | QuantEncoding::U32 => {
                format!("float(uint({sb}[{idx}]))")
            }
            QuantEncoding::Int8 | QuantEncoding::I32 => format!("float(int({sb}[{idx}]))"),
            _ => format!("float({sb}[{idx}])"),
        }
    }

    fn glsl_encode_buf(val: &str, enc: QuantEncoding) -> String {
        match enc {
            QuantEncoding::Bf16 => format!("tp_f32_to_bf16({val})"),
            QuantEncoding::U8 => format!("uint8_t(clamp({val}, 0.0, 255.0) + 0.5)"),
            QuantEncoding::Int8 => format!("int8_t(clamp({val}, -128.0, 127.0))"),
            QuantEncoding::U16 => format!("uint16_t({val})"),
            QuantEncoding::U32 => format!("uint({val})"),
            QuantEncoding::I32 => format!("int({val})"),
            _ => val.to_owned(),
        }
    }

    fn glsl_cond(
        cond: &crate::dsl::tile_ir::IndexCond,
        scalars: &BTreeSet<String>,
        elem_name: &str,
    ) -> String {
        use crate::dsl::tile_ir::IndexCond;
        match cond {
            IndexCond::NonNull(_) => "true".to_owned(),
            IndexCond::Cmp { op, lhs, rhs } => format!(
                "({} {} {})",
                glsl_idx(lhs, scalars, elem_name),
                op.as_str(),
                glsl_idx(rhs, scalars, elem_name)
            ),
            IndexCond::And(a, b) => format!(
                "({} && {})",
                glsl_cond(a, scalars, elem_name),
                glsl_cond(b, scalars, elem_name)
            ),
            IndexCond::Or(a, b) => format!(
                "({} || {})",
                glsl_cond(a, scalars, elem_name),
                glsl_cond(b, scalars, elem_name)
            ),
        }
    }

    fn glsl_idx(expr: &IndexExpr, scalars: &BTreeSet<String>, elem_name: &str) -> String {
        match expr {
            IndexExpr::Const(v) => format!("{v}"),
            IndexExpr::Param(n) => {
                let s = sanitize_glsl_ident(n);
                if scalars.contains(n) {
                    format!("int(pc.{s})")
                } else {
                    format!("int({s})")
                }
            }
            IndexExpr::GridRows => "int(gl_NumWorkGroups.x)".to_owned(),
            IndexExpr::GridGroups => "int(gl_NumWorkGroups.y)".to_owned(),
            IndexExpr::Row => "row".to_owned(),
            IndexExpr::Group => "grp".to_owned(),
            IndexExpr::Elem => elem_name.to_owned(),
            IndexExpr::LoopVar(n) => sanitize_glsl_ident(n),
            IndexExpr::LoadInt { buf, index } => {
                let sb = sanitize_glsl_ident(buf);
                format!("int({sb}[{}])", glsl_idx(index, scalars, elem_name))
            }
            IndexExpr::LoadPtrInt { .. } => "0".to_owned(),
            IndexExpr::Select {
                cond,
                then_val,
                else_val,
            } => format!(
                "({} ? {} : {})",
                glsl_cond(cond, scalars, elem_name),
                glsl_idx(then_val, scalars, elem_name),
                glsl_idx(else_val, scalars, elem_name)
            ),
            IndexExpr::Add(a, b) => format!(
                "({} + {})",
                glsl_idx(a, scalars, elem_name),
                glsl_idx(b, scalars, elem_name)
            ),
            IndexExpr::Sub(a, b) => format!(
                "({} - {})",
                glsl_idx(a, scalars, elem_name),
                glsl_idx(b, scalars, elem_name)
            ),
            IndexExpr::Mul(a, b) => format!(
                "({} * {})",
                glsl_idx(a, scalars, elem_name),
                glsl_idx(b, scalars, elem_name)
            ),
            IndexExpr::Div(a, b) => format!(
                "({} / {})",
                glsl_idx(a, scalars, elem_name),
                glsl_idx(b, scalars, elem_name)
            ),
            IndexExpr::Mod(a, b) => format!(
                "({} % {})",
                glsl_idx(a, scalars, elem_name),
                glsl_idx(b, scalars, elem_name)
            ),
        }
    }

    fn glsl_expr(
        expr: &TileExpr,
        scalars: &BTreeSet<String>,
        buf_encs: &BTreeMap<String, QuantEncoding>,
        elem_name: &str,
    ) -> String {
        match expr {
            TileExpr::LoadTile { buf, base } => {
                let enc = buf_encs.get(buf).copied().unwrap_or(QuantEncoding::F32);
                let idx = format!("({}) + ({elem_name})", glsl_idx(base, scalars, elem_name));
                glsl_load_buf(buf, enc, &idx)
            }
            TileExpr::LoadPtrTile { .. }
            | TileExpr::Reduce { .. }
            | TileExpr::Mean(_)
            | TileExpr::Fwht256(_)
            | TileExpr::Macro { .. } => "0.0".to_owned(),
            TileExpr::LoadScalar { buf, index }
            | TileExpr::LoadScalarOpt {
                buf,
                index,
                default: _,
            } => {
                let enc = buf_encs.get(buf).copied().unwrap_or(QuantEncoding::F32);
                let idx = glsl_idx(index, scalars, elem_name);
                glsl_load_buf(buf, enc, &idx)
            }
            TileExpr::Select {
                cond,
                then_val,
                else_val,
            } => format!(
                "(({}) != 0.0 ? ({}) : ({}))",
                glsl_expr(cond, scalars, buf_encs, elem_name),
                glsl_expr(then_val, scalars, buf_encs, elem_name),
                glsl_expr(else_val, scalars, buf_encs, elem_name)
            ),
            TileExpr::Param(n) => {
                let s = sanitize_glsl_ident(n);
                if scalars.contains(n) {
                    format!("float(pc.{s})")
                } else {
                    format!("float({s})")
                }
            }
            TileExpr::Var(n) => sanitize_glsl_ident(n),
            TileExpr::ConstF32(v) => {
                if v.fract() == 0.0 && v.abs() < 1e7 {
                    format!("{v:.1}")
                } else {
                    format!("{v:.8e}")
                }
            }
            TileExpr::ConstI32(v) => format!("{v}.0"),
            TileExpr::IndexAsF32(idx) => format!("float({})", glsl_idx(idx, scalars, elem_name)),
            TileExpr::Unary { op, operand } => {
                let x = glsl_expr(operand, scalars, buf_encs, elem_name);
                match op {
                    TileUnaryOp::Neg => format!("(-({x}))"),
                    TileUnaryOp::Abs => format!("abs({x})"),
                    TileUnaryOp::Sqrt => format!("sqrt({x})"),
                    TileUnaryOp::Rsqrt => format!("inversesqrt({x})"),
                    TileUnaryOp::Exp => format!("exp({x})"),
                    TileUnaryOp::Sigmoid => format!("(1.0 / (1.0 + exp(-({x}))))"),
                    TileUnaryOp::Silu => format!("(({x}) / (1.0 + exp(-({x}))))"),
                    TileUnaryOp::Tanh => format!("tanh({x})"),
                    TileUnaryOp::GeluTanh | TileUnaryOp::GeluErf => {
                        format!(
                            "(0.5 * ({x}) * (1.0 + tanh(0.79788456 * (({x}) + 0.044715 * ({x}) * ({x}) * ({x})))))"
                        )
                    }
                    TileUnaryOp::Log => format!("log({x})"),
                    TileUnaryOp::Relu2 => format!("(max(({x}), 0.0) * max(({x}), 0.0))"),
                    TileUnaryOp::Sign => format!("sign({x})"),
                    TileUnaryOp::RoundTo(QuantEncoding::Bf16) => {
                        format!("tp_bf16_to_f32(tp_f32_to_bf16({x}))")
                    }
                    TileUnaryOp::RoundTo(_) => x,
                }
            }
            TileExpr::Binary { op, lhs, rhs } => {
                let a = glsl_expr(lhs, scalars, buf_encs, elem_name);
                let b = glsl_expr(rhs, scalars, buf_encs, elem_name);
                match op {
                    TileBinaryOp::Add => format!("({a} + {b})"),
                    TileBinaryOp::Sub => format!("({a} - {b})"),
                    TileBinaryOp::Mul => format!("({a} * {b})"),
                    TileBinaryOp::Div => format!("({a} / {b})"),
                    TileBinaryOp::Max => format!("max({a}, {b})"),
                    TileBinaryOp::Min => format!("min({a}, {b})"),
                }
            }
            TileExpr::Fma { a, b, c } => format!(
                "fma({}, {}, {})",
                glsl_expr(a, scalars, buf_encs, elem_name),
                glsl_expr(b, scalars, buf_encs, elem_name),
                glsl_expr(c, scalars, buf_encs, elem_name)
            ),
        }
    }

    fn extract_vk_reds(
        expr: &TileExpr,
        out_reds: &mut Vec<(usize, TileReduceKind, bool, TileExpr)>,
        next_id: &mut usize,
    ) -> TileExpr {
        match expr {
            TileExpr::Reduce { kind, expr: inner } => {
                let id = *next_id;
                *next_id += 1;
                out_reds.push((id, *kind, false, (**inner).clone()));
                TileExpr::Var(format!("_red_{id}"))
            }
            TileExpr::Mean(inner) => {
                let id = *next_id;
                *next_id += 1;
                out_reds.push((id, TileReduceKind::Sum, true, (**inner).clone()));
                TileExpr::Var(format!("_red_{id}"))
            }
            TileExpr::Fwht256(inner) => {
                TileExpr::fwht256(extract_vk_reds(inner, out_reds, next_id))
            }
            TileExpr::Unary { op, operand } => TileExpr::Unary {
                op: *op,
                operand: Box::new(extract_vk_reds(operand, out_reds, next_id)),
            },
            TileExpr::Binary { op, lhs, rhs } => TileExpr::Binary {
                op: *op,
                lhs: Box::new(extract_vk_reds(lhs, out_reds, next_id)),
                rhs: Box::new(extract_vk_reds(rhs, out_reds, next_id)),
            },
            TileExpr::Fma { a, b, c } => TileExpr::Fma {
                a: Box::new(extract_vk_reds(a, out_reds, next_id)),
                b: Box::new(extract_vk_reds(b, out_reds, next_id)),
                c: Box::new(extract_vk_reds(c, out_reds, next_id)),
            },
            other => other.clone(),
        }
    }

    if spec.has_fwht256() {
        let _ = writeln!(out, "\nshared float _vk_fwht[256];");
    }
    let _ = writeln!(out, "\nvoid main() {{");
    let _ = writeln!(out, "    int tid = int(gl_LocalInvocationID.x);");
    let has_red = spec.has_reduction();

    let (extent_expr, stride_expr) = match &spec.domain {
        TileDomain::RowParallel { rows, width } | TileDomain::WarpRowParallel { rows, width } => {
            let _ = writeln!(out, "    int row = int(gl_WorkGroupID.x);");
            if !matches!(rows, IndexExpr::GridRows) {
                let _ = writeln!(
                    out,
                    "    if (row >= {}) return;",
                    glsl_idx(rows, &scalar_names, "0")
                );
            }
            let _ = writeln!(
                out,
                "    int width_val = {};",
                glsl_idx(width, &scalar_names, "0")
            );
            ("width_val".to_owned(), format!("{threads}"))
        }
        TileDomain::GroupRowParallel {
            rows,
            groups,
            group_width,
        } => {
            let _ = writeln!(out, "    int row = int(gl_WorkGroupID.x);");
            let _ = writeln!(out, "    int grp = int(gl_WorkGroupID.y);");
            let g_c = glsl_idx(groups, &scalar_names, "0");
            if matches!(rows, IndexExpr::GridRows) {
                let _ = writeln!(out, "    if (grp >= {g_c}) return;");
            } else {
                let r_c = glsl_idx(rows, &scalar_names, "0");
                let _ = writeln!(out, "    if (row >= {r_c} || grp >= {g_c}) return;");
            }
            let _ = writeln!(
                out,
                "    int width_val = {};",
                glsl_idx(group_width, &scalar_names, "0")
            );
            ("width_val".to_owned(), format!("{threads}"))
        }
        TileDomain::ElementParallel { count } => {
            let _ = writeln!(
                out,
                "    int width_val = {};",
                glsl_idx(count, &scalar_names, "0")
            );
            (
                "width_val".to_owned(),
                format!("(int(gl_NumWorkGroups.x) * {threads})"),
            )
        }
    };

    let init_e = if matches!(spec.domain, TileDomain::ElementParallel { .. }) {
        format!("(int(gl_WorkGroupID.x) * {threads} + tid)")
    } else {
        "tid".to_owned()
    };

    fn emit_vk_body(
        out: &mut String,
        indent: &str,
        stmts: &[TileStmt],
        scalars: &BTreeSet<String>,
        buf_encs: &BTreeMap<String, QuantEncoding>,
        elem_var: &str,
    ) {
        for stmt in stmts {
            match stmt {
                TileStmt::Let { name, expr, .. } => {
                    let sname = sanitize_glsl_ident(name);
                    let rhs = glsl_expr(expr, scalars, buf_encs, elem_var);
                    let _ = writeln!(out, "{indent}float {sname} = {rhs};");
                }
                TileStmt::Assign { name, expr, op } => {
                    let sname = sanitize_glsl_ident(name);
                    let rhs = glsl_expr(expr, scalars, buf_encs, elem_var);
                    match op {
                        TileStoreOp::Assign => {
                            let _ = writeln!(out, "{indent}{sname} = {rhs};");
                        }
                        TileStoreOp::AddAssign => {
                            let _ = writeln!(out, "{indent}{sname} += {rhs};");
                        }
                    }
                }
                TileStmt::Store {
                    buf,
                    base,
                    value,
                    op,
                } => {
                    let sb = sanitize_glsl_ident(buf);
                    let enc = buf_encs.get(buf).copied().unwrap_or(QuantEncoding::F32);
                    let idx = format!("({}) + ({elem_var})", glsl_idx(base, scalars, elem_var));
                    let rhs = glsl_expr(value, scalars, buf_encs, elem_var);
                    let final_v = match op {
                        TileStoreOp::Assign => rhs,
                        TileStoreOp::AddAssign => {
                            format!("({} + ({rhs}))", glsl_load_buf(buf, enc, &idx))
                        }
                    };
                    let enc_v = glsl_encode_buf(&final_v, enc);
                    let _ = writeln!(out, "{indent}{sb}[{idx}] = {enc_v};");
                }
                TileStmt::StoreScalar {
                    buf,
                    index,
                    value,
                    op,
                } => {
                    let sb = sanitize_glsl_ident(buf);
                    let enc = buf_encs.get(buf).copied().unwrap_or(QuantEncoding::F32);
                    let idx = glsl_idx(index, scalars, elem_var);
                    let rhs = glsl_expr(value, scalars, buf_encs, elem_var);
                    let final_v = match op {
                        TileStoreOp::Assign => rhs,
                        TileStoreOp::AddAssign => {
                            format!("({} + ({rhs}))", glsl_load_buf(buf, enc, &idx))
                        }
                    };
                    let enc_v = glsl_encode_buf(&final_v, enc);
                    let _ = writeln!(out, "{indent}if (tid == 0) {{ {sb}[{idx}] = {enc_v}; }}");
                }
                TileStmt::LetInt { name, expr, .. } => {
                    let sname = sanitize_glsl_ident(name);
                    let rhs = glsl_idx(expr, scalars, elem_var);
                    let _ = writeln!(out, "{indent}int {sname} = {rhs};");
                }
                TileStmt::AssignInt { name, expr } => {
                    let sname = sanitize_glsl_ident(name);
                    let rhs = glsl_idx(expr, scalars, elem_var);
                    let _ = writeln!(out, "{indent}{sname} = {rhs};");
                }
                TileStmt::StoreInt { buf, index, value } => {
                    let sb = sanitize_glsl_ident(buf);
                    let enc = buf_encs.get(buf).copied().unwrap_or(QuantEncoding::F32);
                    let idx = glsl_idx(index, scalars, elem_var);
                    let rhs = glsl_idx(value, scalars, elem_var);
                    let enc_v = glsl_encode_buf(&format!("float({rhs})"), enc);
                    let _ = writeln!(out, "{indent}{sb}[{idx}] = {enc_v};");
                }
                TileStmt::StorePtrInt { .. } | TileStmt::StorePtrTile { .. } => {
                    let _ = writeln!(out, "{indent}// indirect pointer store (CUDA/Metal/CPU)");
                }
                TileStmt::If {
                    cond,
                    then_body,
                    else_body,
                } => {
                    let c = glsl_cond(cond, scalars, elem_var);
                    let _ = writeln!(out, "{indent}if ({c}) {{");
                    emit_vk_body(
                        out,
                        &format!("{indent}    "),
                        then_body,
                        scalars,
                        buf_encs,
                        elem_var,
                    );
                    if !else_body.is_empty() {
                        let _ = writeln!(out, "{indent}}} else {{");
                        emit_vk_body(
                            out,
                            &format!("{indent}    "),
                            else_body,
                            scalars,
                            buf_encs,
                            elem_var,
                        );
                    }
                    let _ = writeln!(out, "{indent}}}");
                }
                TileStmt::Once { body } => {
                    let _ = writeln!(out, "{indent}if ({elem_var} == 0) {{");
                    emit_vk_body(
                        out,
                        &format!("{indent}    "),
                        body,
                        scalars,
                        buf_encs,
                        elem_var,
                    );
                    let _ = writeln!(out, "{indent}}}");
                }
                TileStmt::ForUnroll {
                    var,
                    start,
                    bound,
                    body,
                } => {
                    let sv = sanitize_glsl_ident(var);
                    let s = start
                        .as_ref()
                        .map_or_else(|| "0".to_owned(), |e| glsl_idx(e, scalars, elem_var));
                    let b = glsl_idx(bound, scalars, elem_var);
                    let _ = writeln!(out, "{indent}for (int {sv} = {s}; {sv} < {b}; ++{sv}) {{");
                    emit_vk_body(
                        out,
                        &format!("{indent}    "),
                        body,
                        scalars,
                        buf_encs,
                        elem_var,
                    );
                    let _ = writeln!(out, "{indent}}}");
                }
            }
        }
    }

    if !has_red && spec.has_fwht256() {
        // 3-phase shared-memory 256-point normalized FWHT (wave32/wave64 agnostic).
        let fwht_idx = spec.stmts.iter().position(|s| {
            matches!(
                s,
                TileStmt::Let {
                    expr: TileExpr::Fwht256(_),
                    ..
                }
            )
        });
        if let Some(fidx) = fwht_idx
            && let TileStmt::Let {
                name: dst_var,
                expr: TileExpr::Fwht256(inner),
                ..
            } = &spec.stmts[fidx]
        {
            let _ = writeln!(
                out,
                "    for (int _e = {init_e}; _e < {extent_expr}; _e += {stride_expr}) {{"
            );
            emit_vk_body(
                out,
                "        ",
                &spec.stmts[..fidx],
                &scalar_names,
                &buf_encs,
                "_e",
            );
            let inner_s = glsl_expr(inner, &scalar_names, &buf_encs, "_e");
            let _ = writeln!(out, "        _vk_fwht[_e] = {inner_s};");
            let _ = writeln!(out, "    }}");
            let _ = writeln!(out, "    memoryBarrierShared(); barrier();");
            let _ = writeln!(out, "    for (int _st = 1; _st < 256; _st <<= 1) {{");
            let _ = writeln!(
                out,
                "        for (int _p = tid; _p < 128; _p += {threads}) {{"
            );
            let _ = writeln!(out, "            int _g = _p / _st;");
            let _ = writeln!(out, "            int _o = _p - _g * _st;");
            let _ = writeln!(out, "            int _i0 = _g * (_st << 1) + _o;");
            let _ = writeln!(out, "            int _i1 = _i0 + _st;");
            let _ = writeln!(out, "            float _a = _vk_fwht[_i0];");
            let _ = writeln!(out, "            float _b = _vk_fwht[_i1];");
            let _ = writeln!(out, "            _vk_fwht[_i0] = _a + _b;");
            let _ = writeln!(out, "            _vk_fwht[_i1] = _a - _b;");
            let _ = writeln!(out, "        }}");
            let _ = writeln!(out, "        memoryBarrierShared(); barrier();");
            let _ = writeln!(out, "    }}");
            let sdst = sanitize_glsl_ident(dst_var);
            let _ = writeln!(
                out,
                "    for (int _e = {init_e}; _e < {extent_expr}; _e += {stride_expr}) {{"
            );
            let _ = writeln!(out, "        float {sdst} = _vk_fwht[_e] * 0.0625;");
            emit_vk_body(
                out,
                "        ",
                &spec.stmts[fidx + 1..],
                &scalar_names,
                &buf_encs,
                "_e",
            );
            let _ = writeln!(out, "    }}");
        }
    } else if !has_red {
        let _ = writeln!(
            out,
            "    for (int _e = {init_e}; _e < {extent_expr}; _e += {stride_expr}) {{"
        );
        emit_vk_body(out, "        ", &spec.stmts, &scalar_names, &buf_encs, "_e");
        let _ = writeln!(out, "    }}");
    } else {
        // Multi-pass deterministic shared-memory tree reduction layout (wave32/wave64 agnostic).
        let mut red_id = 0usize;
        let mut stored_var: BTreeMap<String, (String, IndexExpr)> = BTreeMap::new();
        let mut prior: Vec<&TileStmt> = Vec::new();
        let mut scalar_defs: BTreeSet<String> = BTreeSet::new();
        let mut seg_start = 0usize;
        for (idx, stmt) in spec.stmts.iter().enumerate() {
            let has_r = match stmt {
                TileStmt::Let { expr, .. } | TileStmt::Assign { expr, .. } => {
                    expr.contains_reduction()
                }
                TileStmt::Store { value, .. }
                | TileStmt::StoreScalar { value, .. }
                | TileStmt::StorePtrTile { value, .. } => value.contains_reduction(),
                TileStmt::LetInt { .. }
                | TileStmt::AssignInt { .. }
                | TileStmt::StoreInt { .. }
                | TileStmt::StorePtrInt { .. }
                | TileStmt::If { .. }
                | TileStmt::Once { .. }
                | TileStmt::ForUnroll { .. } => false,
            };
            if has_r {
                let mut reds = Vec::new();
                let rew = match stmt {
                    TileStmt::Let { expr, .. } | TileStmt::Assign { expr, .. } => {
                        extract_vk_reds(expr, &mut reds, &mut red_id)
                    }
                    TileStmt::Store { value, .. }
                    | TileStmt::StoreScalar { value, .. }
                    | TileStmt::StorePtrTile { value, .. } => {
                        extract_vk_reds(value, &mut reds, &mut red_id)
                    }
                    TileStmt::LetInt { .. }
                    | TileStmt::AssignInt { .. }
                    | TileStmt::StoreInt { .. }
                    | TileStmt::StorePtrInt { .. }
                    | TileStmt::If { .. }
                    | TileStmt::Once { .. }
                    | TileStmt::ForUnroll { .. } => TileExpr::ConstF32(0.0),
                };
                for (id, kind, _, _) in &reds {
                    let init = match kind {
                        TileReduceKind::Sum => "0.0",
                        TileReduceKind::Max => "-3.402823466e+38",
                        TileReduceKind::Min => "3.402823466e+38",
                    };
                    let _ = writeln!(out, "    float _acc_{id} = {init};");
                }
                let _ = writeln!(
                    out,
                    "    for (int _e = {init_e}; _e < {extent_expr}; _e += {stride_expr}) {{"
                );
                for (v, (buf, base)) in &stored_var {
                    let sv = sanitize_glsl_ident(v);
                    let enc = buf_encs.get(buf).copied().unwrap_or(QuantEncoding::F32);
                    let idx_s = format!("({}) + _e", glsl_idx(base, &scalar_names, "_e"));
                    let _ = writeln!(
                        out,
                        "        float {sv} = {};",
                        glsl_load_buf(buf, enc, &idx_s)
                    );
                }
                for st in &prior {
                    match st {
                        TileStmt::Store { .. } => {}
                        TileStmt::Let { name, .. }
                            if stored_var.contains_key(name) || scalar_defs.contains(name) => {}
                        _ => emit_vk_body(
                            out,
                            "        ",
                            std::slice::from_ref(st),
                            &scalar_names,
                            &buf_encs,
                            "_e",
                        ),
                    }
                }
                emit_vk_body(
                    out,
                    "        ",
                    &spec.stmts[seg_start..idx],
                    &scalar_names,
                    &buf_encs,
                    "_e",
                );
                for (id, kind, _, inner) in &reds {
                    let v = glsl_expr(inner, &scalar_names, &buf_encs, "_e");
                    match kind {
                        TileReduceKind::Sum => {
                            let _ = writeln!(out, "        _acc_{id} += {v};");
                        }
                        TileReduceKind::Max => {
                            let _ = writeln!(out, "        _acc_{id} = max(_acc_{id}, {v});");
                        }
                        TileReduceKind::Min => {
                            let _ = writeln!(out, "        _acc_{id} = min(_acc_{id}, {v});");
                        }
                    }
                }
                let _ = writeln!(out, "    }}");
                for st in &spec.stmts[seg_start..idx] {
                    if let TileStmt::Store {
                        buf,
                        base,
                        value: TileExpr::Var(v),
                        op: TileStoreOp::Assign,
                    } = st
                    {
                        stored_var.insert(v.clone(), (buf.clone(), base.clone()));
                    }
                    prior.push(st);
                }
                for (id, kind, is_mean, _) in &reds {
                    let _ = writeln!(out, "    tile_red[tid] = _acc_{id};");
                    let _ = writeln!(out, "    memoryBarrierShared();");
                    let _ = writeln!(out, "    barrier();");
                    let mut stride = threads / 2;
                    while stride > 0 {
                        match kind {
                            TileReduceKind::Sum => {
                                let _ = writeln!(
                                    out,
                                    "    if (tid < {stride}) tile_red[tid] += tile_red[tid + {stride}];"
                                );
                            }
                            TileReduceKind::Max => {
                                let _ = writeln!(
                                    out,
                                    "    if (tid < {stride}) tile_red[tid] = max(tile_red[tid], tile_red[tid + {stride}]);"
                                );
                            }
                            TileReduceKind::Min => {
                                let _ = writeln!(
                                    out,
                                    "    if (tid < {stride}) tile_red[tid] = min(tile_red[tid], tile_red[tid + {stride}]);"
                                );
                            }
                        }
                        let _ = writeln!(out, "    memoryBarrierShared();");
                        let _ = writeln!(out, "    barrier();");
                        stride >>= 1;
                    }
                    let _ = writeln!(out, "    float _tot_{id} = tile_red[0];");
                    if *is_mean {
                        let _ = writeln!(
                            out,
                            "    float _red_{id} = _tot_{id} / float({extent_expr});"
                        );
                    } else {
                        let _ = writeln!(out, "    float _red_{id} = _tot_{id};");
                    }
                }
                match stmt {
                    TileStmt::Let { name, .. } => {
                        let sname = sanitize_glsl_ident(name);
                        let rhs = glsl_expr(&rew, &scalar_names, &buf_encs, "0");
                        let _ = writeln!(out, "    float {sname} = {rhs};");
                        scalar_defs.insert(name.clone());
                    }
                    TileStmt::Store { buf, base, op, .. } => {
                        let rewritten_store = TileStmt::Store {
                            buf: buf.clone(),
                            base: base.clone(),
                            value: rew,
                            op: *op,
                        };
                        let _ = writeln!(
                            out,
                            "    for (int _e = {init_e}; _e < {extent_expr}; _e += {stride_expr}) {{"
                        );
                        for (v, (sbuf, sbase)) in &stored_var {
                            let sv = sanitize_glsl_ident(v);
                            let enc = buf_encs.get(sbuf).copied().unwrap_or(QuantEncoding::F32);
                            let idx_s = format!("({}) + _e", glsl_idx(sbase, &scalar_names, "_e"));
                            let _ = writeln!(
                                out,
                                "        float {sv} = {};",
                                glsl_load_buf(sbuf, enc, &idx_s)
                            );
                        }
                        for st in &prior {
                            match st {
                                TileStmt::Store { .. } => {}
                                TileStmt::Let { name, .. }
                                    if stored_var.contains_key(name)
                                        || scalar_defs.contains(name) => {}
                                _ => emit_vk_body(
                                    out,
                                    "        ",
                                    std::slice::from_ref(st),
                                    &scalar_names,
                                    &buf_encs,
                                    "_e",
                                ),
                            }
                        }
                        emit_vk_body(
                            out,
                            "        ",
                            &[rewritten_store],
                            &scalar_names,
                            &buf_encs,
                            "_e",
                        );
                        let _ = writeln!(out, "    }}");
                    }
                    _ => {}
                }
                seg_start = idx + 1;
            }
        }
        if seg_start < spec.stmts.len() {
            let _ = writeln!(
                out,
                "    for (int _e = {init_e}; _e < {extent_expr}; _e += {stride_expr}) {{"
            );
            // Reload stored vars or recompute prior non-store defs.
            for (v, (buf, base)) in &stored_var {
                let sv = sanitize_glsl_ident(v);
                let enc = buf_encs.get(buf).copied().unwrap_or(QuantEncoding::F32);
                let idx_s = format!("({}) + _e", glsl_idx(base, &scalar_names, "_e"));
                let _ = writeln!(
                    out,
                    "        float {sv} = {};",
                    glsl_load_buf(buf, enc, &idx_s)
                );
            }
            for st in &prior {
                match st {
                    TileStmt::Store { .. } => {}
                    TileStmt::Let { name, .. }
                        if stored_var.contains_key(name) || scalar_defs.contains(name) => {}
                    _ => emit_vk_body(
                        out,
                        "        ",
                        std::slice::from_ref(st),
                        &scalar_names,
                        &buf_encs,
                        "_e",
                    ),
                }
            }
            emit_vk_body(
                out,
                "        ",
                &spec.stmts[seg_start..],
                &scalar_names,
                &buf_encs,
                "_e",
            );
            let _ = writeln!(out, "    }}");
        }
    }
    let _ = writeln!(out, "}}");
    spec.default_grid(threads)
}

#[expect(
    clippy::too_many_lines,
    reason = "Vulkan GLSL 4.60 compute shader lowering for composable ContractSpec."
)]
pub(super) fn emit_contract_vulkan(
    out: &mut String,
    spec: &crate::dsl::contract_ir::ContractSpec,
    program: &KernelProgram,
) -> [u32; 3] {
    use crate::dsl::{contract_ir::ContractGeometry, tile_ir::TileParam};

    let threads = program.schedule.block_threads.max(32);
    let _ = writeln!(
        out,
        "#version 460\nlayout(local_size_x = {threads}, local_size_y = 1, local_size_z = 1) in;"
    );

    let full = spec.full_cuda_params();
    let mut binding = 0usize;
    let mut scalar_names = std::collections::BTreeSet::new();
    let mut push_fields = Vec::new();
    for p in &full {
        match p {
            TileParam::Buffer {
                name,
                read_only,
                encoding,
                ..
            } => {
                let ro = if *read_only { "readonly " } else { "" };
                let gty = match encoding {
                    QuantEncoding::I32 => "int",
                    QuantEncoding::U32
                    | QuantEncoding::U8
                    | QuantEncoding::Fp8E4m3
                    | QuantEncoding::Mxfp8
                    | QuantEncoding::Nvfp4
                    | QuantEncoding::Int4G64 => "uint",
                    _ => "float",
                };
                let sname = sanitize_glsl_ident(name);
                let _ = writeln!(
                    out,
                    "layout(std430, set = 0, binding = {binding}) {ro}buffer Buf_{sname} {{ {gty} {sname}[]; }};"
                );
                binding += 1;
            }
            TileParam::Scalar { name, encoding } => {
                if name != "pdl_active" {
                    let gty = match encoding {
                        QuantEncoding::F32 | QuantEncoding::F64 => "float",
                        _ => "int",
                    };
                    let sname = sanitize_glsl_ident(name);
                    push_fields.push(format!("    {gty} {sname};"));
                    scalar_names.insert(name.clone());
                }
            }
        }
    }
    if !push_fields.is_empty() {
        let _ = writeln!(out, "layout(push_constant) uniform PushParams {{");
        for f in &push_fields {
            let _ = writeln!(out, "{f}");
        }
        let _ = writeln!(out, "}} pc;");
    }

    let _ = writeln!(
        out,
        "float _laminar_silu(float x) {{ return x / (1.0 + exp(-x)); }}\n\
         float _laminar_sigmoid(float x) {{ return 1.0 / (1.0 + exp(-x)); }}"
    );
    let _ = writeln!(out, "void main() {{");
    let _ = writeln!(
        out,
        "    // Composable Contract IR ({}) | weight={} act={} out={}",
        spec.geometry.keyword(),
        spec.weight_enc,
        spec.act_enc,
        spec.out_enc
    );
    match spec.geometry {
        ContractGeometry::DenseGemv { .. } => {
            let _ = writeln!(
                out,
                "    int row = int(gl_GlobalInvocationID.x);\n\
                     if (row >= pc.M) return;\n\
                     float acc = 0.0;\n\
                     for (int k = 0; k < pc.K; ++k) {{\n\
                         acc += float(w[row * pc.K + k]) * float(x[k]);\n\
                     }}\n\
                     out_buf_store: ;\n\
                     out[row] = acc;"
            );
        }
        ContractGeometry::GroupedMoeGateUp { .. } => {
            let _ = writeln!(
                out,
                "    int idx = int(gl_GlobalInvocationID.x);\n\
                     if (idx >= pc.top_k * pc.inter) return;\n\
                     int slot = idx / pc.inter;\n\
                     int n = idx - slot * pc.inter;\n\
                     int e = topk_ids[slot];\n\
                     float gate = 0.0;\n\
                     float up = 0.0;\n\
                     int base = (e * pc.inter + n) * pc.hidden;\n\
                     for (int k = 0; k < pc.hidden; ++k) {{\n\
                         float xv = float(x[k]);\n\
                         gate += float(gate_w[base + k]) * xv;\n\
                         up += float(up_w[base + k]) * xv;\n\
                     }}\n\
                     mid[slot * pc.inter + n] = _laminar_silu(gate) * up;"
            );
        }
        ContractGeometry::GroupedMoeDownCombine { .. } => {
            let _ = writeln!(
                out,
                "    int d = int(gl_GlobalInvocationID.x);\n\
                     if (d >= pc.hidden) return;\n\
                     float routed = 0.0;\n\
                     for (int slot = 0; slot < pc.top_k; ++slot) {{\n\
                         int e = topk_ids[slot];\n\
                         float acc = 0.0;\n\
                         int base = (e * pc.hidden + d) * pc.inter;\n\
                         for (int k = 0; k < pc.inter; ++k) {{\n\
                             acc += float(down_w[base + k]) * float(mid[slot * pc.inter + k]);\n\
                         }}\n\
                         routed += acc * topk_weights[slot];\n\
                     }}\n\
                     out[d] = routed;"
            );
        }
        ContractGeometry::GroupedMoeAbsVqW1 { .. }
        | ContractGeometry::GroupedMoeAbsVqW2Combine { .. } => {
            let _ = writeln!(
                out,
                "    // AbsVQ grouped MoE contracts are lowered for CUDA and Metal GPU targets."
            );
        }
        ContractGeometry::TiledGemm { .. } => {
            let _ = writeln!(
                out,
                "    int col = int(gl_GlobalInvocationID.x);\n\
                     int row = int(gl_GlobalInvocationID.y);\n\
                     if (row >= pc.M || col >= pc.N) return;\n\
                     float acc = 0.0;\n\
                     for (int k = 0; k < pc.K; ++k) {{\n\
                         acc += float(a[row * pc.K + k]) * float(b[col * pc.K + k]);\n\
                     }}\n\
                     c[row * pc.N + col] = acc;"
            );
        }
        ContractGeometry::Conv2d {
            kernel_h,
            kernel_w,
            stride,
            pad,
            ..
        } => {
            let _ = writeln!(
                out,
                "    int oc = int(gl_GlobalInvocationID.x);\n\
                     int row = int(gl_GlobalInvocationID.y);\n\
                     if (oc >= pc.out_ch || row >= pc.out_h * pc.out_w) return;\n\
                     int oh = row / pc.out_w;\n\
                     int ow = row - oh * pc.out_w;\n\
                     int K = {kernel_h} * {kernel_w} * pc.in_ch;\n\
                     float acc = 0.0;\n\
                     int w_off = 0;\n\
                     for (int ky = 0; ky < {kernel_h}; ++ky) {{\n\
                         int iy = oh * {stride} + ky - {pad};\n\
                         for (int kx = 0; kx < {kernel_w}; ++kx) {{\n\
                             int ix = ow * {stride} + kx - {pad};\n\
                             if (iy >= 0 && iy < pc.in_h && ix >= 0 && ix < pc.in_w) {{\n\
                                 int x_base = (iy * pc.in_w + ix) * pc.in_ch;\n\
                                 int w_base = oc * K + w_off;\n\
                                 for (int ic = 0; ic < pc.in_ch; ++ic) {{\n\
                                     acc += float(x[x_base + ic]) * float(w[w_base + ic]);\n\
                                 }}\n\
                             }}\n\
                             w_off += pc.in_ch;\n\
                         }}\n\
                     }}\n\
                     out[row * pc.out_ch + oc] = acc;"
            );
        }
    }
    let _ = writeln!(out, "}}");
    spec.default_grid(&program.schedule)
}

/// Lowers [`crate::dsl::tiled_gemm_ir::TiledGemmSpec`] into a Vulkan 1.3 GLSL 4.60 compute shader.
pub(super) fn emit_tiled_gemm_desc_vulkan(
    out: &mut String,
    spec: &crate::dsl::tiled_gemm_ir::TiledGemmSpec,
    program: &KernelProgram,
) -> [u32; 3] {
    use crate::dsl::tile_ir::TileParam;

    let threads = program.schedule.block_threads.clamp(32, 256);
    let _ = writeln!(
        out,
        "#version 460\nlayout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;"
    );
    let full = spec.full_cuda_params();
    let mut binding = 0u32;
    let mut push_fields = Vec::new();
    for p in &full {
        match p {
            TileParam::Buffer {
                name,
                encoding,
                read_only,
                ..
            } => {
                let ro = if *read_only { "readonly " } else { "" };
                let gty = match encoding {
                    QuantEncoding::I32 => "int",
                    QuantEncoding::F32 | QuantEncoding::Bf16 | QuantEncoding::F16 => "float",
                    _ => "uint",
                };
                let _ = writeln!(
                    out,
                    "layout(std430, set = 0, binding = {binding}) {ro}buffer Buf_{name} {{ {gty} buf_{name}[]; }};"
                );
                binding += 1;
            }
            TileParam::Scalar { name, encoding } => {
                let gty = match encoding {
                    QuantEncoding::F32 => "float",
                    QuantEncoding::U32 => "uint",
                    _ => "int",
                };
                push_fields.push(format!("    {gty} {name};"));
            }
        }
    }
    if !push_fields.is_empty() {
        let _ = writeln!(out, "layout(push_constant) uniform PushParams {{");
        for f in &push_fields {
            let _ = writeln!(out, "{f}");
        }
        let _ = writeln!(out, "}} pc;");
    }
    let (a_name, b_name, c_name, m_name, n_name, k_name) = if spec.interleaved_scales {
        ("x_q", "w_q", "out", "pc.m", "pc.n", "pc.k")
    } else {
        ("a", "b", "c", "pc.M", "pc.N", "pc.K")
    };
    let _ = writeln!(
        out,
        "void main() {{\n\
             // Composable TiledGemm IR ({}x{}x{}) | A={} B={} C={}\n\
             int col = int(gl_GlobalInvocationID.x);\n\
             int row = int(gl_GlobalInvocationID.y);\n\
             if (row >= {m_name} || col >= {n_name}) return;\n\
             float acc = 0.0;\n\
             for (int k = 0; k < {k_name}; ++k) {{\n\
                 acc += float(buf_{a_name}[row * {k_name} + k]) * float(buf_{b_name}[col * {k_name} + k]);\n\
             }}\n\
             buf_{c_name}[row * {n_name} + col] = acc;\n\
         }}",
        spec.bm, spec.bn, spec.bk, spec.act_enc, spec.weight_enc, spec.out_enc
    );
    let _ = threads;
    [
        (spec.n as u32).div_ceil(16).max(1),
        (spec.m as u32).div_ceil(16).max(1),
        1,
    ]
}

/// Lowers [`crate::dsl::scan_ir::ScanSpec`] into a Vulkan 1.3 GLSL 4.60 compute shader.
pub(super) fn emit_scan_vulkan(
    out: &mut String,
    spec: &crate::dsl::scan_ir::ScanSpec,
    program: &KernelProgram,
) -> [u32; 3] {
    use crate::dsl::tile_ir::TileParam;

    let threads = program.schedule.block_threads.clamp(32, 256);
    let _ = writeln!(
        out,
        "#version 460\nlayout(local_size_x = {threads}, local_size_y = 1, local_size_z = 1) in;"
    );
    let mut binding = 0u32;
    let mut push_fields = Vec::new();
    for p in &spec.params {
        match p {
            TileParam::Buffer {
                name,
                encoding,
                read_only,
                ..
            } => {
                let ro = if *read_only { "readonly " } else { "" };
                let gty = match encoding {
                    QuantEncoding::I32 => "int",
                    QuantEncoding::F32 | QuantEncoding::Bf16 | QuantEncoding::F16 => "float",
                    _ => "uint",
                };
                let _ = writeln!(
                    out,
                    "layout(std430, set = 0, binding = {binding}) {ro}buffer Buf_{name} {{ {gty} buf_{name}[]; }};"
                );
                binding += 1;
            }
            TileParam::Scalar { name, encoding } => {
                let gty = match encoding {
                    QuantEncoding::F32 => "float",
                    QuantEncoding::U32 => "uint",
                    _ => "int",
                };
                push_fields.push(format!("    {gty} {name};"));
            }
        }
    }
    if !push_fields.is_empty() {
        let _ = writeln!(out, "layout(push_constant) uniform PushParams {{");
        for f in &push_fields {
            let _ = writeln!(out, "{f}");
        }
        let _ = writeln!(out, "}} pc;");
    }
    let ch_p = format!("pc.{}", spec.channels_param);
    let _ = writeln!(
        out,
        "void main() {{\n\
             // Composable Scan IR ({}, mode={}) | K={} dilation={}\n\
             int c = int(gl_GlobalInvocationID.x);\n\
             if (c >= {ch_p}) return;\n\
         }}",
        spec.kind.keyword(),
        spec.mode.keyword(),
        spec.kernel_size,
        spec.dilation
    );
    [
        (spec.nominal_channels as u32).div_ceil(threads).max(1),
        1,
        1,
    ]
}
