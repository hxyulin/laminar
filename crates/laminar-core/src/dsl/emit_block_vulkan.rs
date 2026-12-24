//! Thin Vulkan 1.3 GLSL 4.60 compute shader printer for
//! [`crate::dsl::block_ir::BlockKernel`].
//!
//! Always pairs execution `barrier()` with Pass-2-synthesized `memoryBarrierShared()`,
//! `memoryBarrierBuffer()`, or `groupMemoryBarrier()`, making missing GLSL shared-memory
//! barriers impossible by construction.

use std::{
    collections::{BTreeMap, BTreeSet},
    fmt::Write as _,
};

use crate::dsl::{
    abi::KernelAbiParam,
    block_ir::{
        AsyncCopyOp, AtomicOp, BlockBinaryOp, BlockBuiltin, BlockExpr, BlockKernel,
        BlockQuantAccess, BlockReduceOp, BlockStmt, BlockType, BlockUnaryOp, CodecConvertOp,
        CopyTileOp, ForStep, FragStoreOp, LaneStmt, MemSpace, MmaAccumOp, MmaTailGuard, MmaTileOp,
        PdlOp, ScalarType, SwizzleMode, SyncKind, SyncOp, TileMmaCompute, VecLoadStore,
    },
    memory_model::VulkanMemoryBarrier,
    spec::QuantEncoding,
};

const GLSL_BLOCK_HELPERS: &str = r"
const float E2M1_LUT[16] = float[16](
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
   -0.0,-0.5,-1.0,-1.5,-2.0,-3.0,-4.0,-6.0
);

float bf16_to_f32(uint16_t b) {
    return uintBitsToFloat(uint(b) << 16u);
}

uint16_t f32_to_bf16(float v) {
    uint u = floatBitsToUint(v);
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) {
        return uint16_t((u >> 16u) | 0x0040u);
    }
    uint lsb = (u >> 16u) & 1u;
    uint r = u + 0x7FFFu + lsb;
    return uint16_t(r >> 16u);
}

float e4m3_to_f32(uint bits) {
    uint sign = (bits >> 7u) & 1u;
    uint exp_v = (bits >> 3u) & 0xFu;
    uint mant = bits & 0x7u;
    float val;
    if (exp_v == 0u) {
        val = float(mant) * (1.0 / 512.0);
    } else if (exp_v == 15u && mant == 7u) {
        val = uintBitsToFloat(0x7FC00000u);
    } else {
        val = uintBitsToFloat(((exp_v + 120u) << 23u) | (mant << 20u));
    }
    return (sign != 0u) ? -val : val;
}

uint f32_to_fp8_e4m3(float v) {
    uint sign = (v < 0.0) ? 0x80u : 0u;
    float a = clamp(abs(v), 0.0, 448.0);
    if (a == 0.0) return sign;
    if (a < 0.015625) {
        uint sm = uint(roundEven(a * 512.0));
        if (sm == 0u) return sign;
        if (sm >= 8u) return sign | (1u << 3u);
        return sign | sm;
    }
    uint u = floatBitsToUint(a);
    int exp_unbiased = int((u >> 23u) & 0xFFu) - 127;
    int exp_biased = exp_unbiased + 7;
    uint mant23 = u & 0x7FFFFFu;
    uint mant3 = mant23 >> 20u;
    uint rem = mant23 & 0xFFFFFu;
    if (rem > 0x80000u || (rem == 0x80000u && (mant3 & 1u) != 0u)) {
        mant3 += 1u;
        if (mant3 >= 8u) {
            mant3 = 0u;
            exp_biased += 1;
        }
    }
    if (exp_biased >= 15) {
        exp_biased = 15;
        if (mant3 > 6u) mant3 = 6u;
    }
    return sign | (uint(exp_biased) << 3u) | mant3;
}

uint f32_to_e2m1(float v) {
    uint sign = (v < 0.0) ? 8u : 0u;
    float a = min(abs(v), 6.0);
    uint code = (a < 0.25) ? 0u : (a < 0.75) ? 1u : (a < 1.25) ? 2u :
                (a < 1.75) ? 3u : (a < 2.50) ? 4u : (a < 3.50) ? 5u :
                (a < 5.00) ? 6u : 7u;
    return sign | code;
}

float ue8m0_to_f32(uint bits) {
    uint u = (bits == 0u) ? 0x00400000u : (bits << 23u);
    return uintBitsToFloat(u);
}

float sigmoid_f32(float x) {
    return 1.0 / (1.0 + exp(-x));
}

float silu_f32(float x) {
    return x * sigmoid_f32(x);
}

uint float_to_ordered_u32(float v) {
    uint u = floatBitsToUint(v);
    uint mask = ((u & 0x80000000u) != 0u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

int dot4_i8(int a, int b, int acc) {
    int s0 = bitfieldExtract(a, 0, 8) * bitfieldExtract(b, 0, 8);
    int s1 = bitfieldExtract(a, 8, 8) * bitfieldExtract(b, 8, 8);
    int s2 = bitfieldExtract(a, 16, 8) * bitfieldExtract(b, 16, 8);
    int s3 = bitfieldExtract(a, 24, 8) * bitfieldExtract(b, 24, 8);
    return acc + s0 + s1 + s2 + s3;
}
";

#[derive(Default)]
struct VulkanSubgroupNeeds {
    basic: bool,
    shuffle: bool,
    arithmetic: bool,
    atomic_f32_bufs: BTreeSet<String>,
}

#[expect(
    clippy::too_many_lines,
    reason = "Scans every BlockStmt variant for Vulkan subgroup capability requirements."
)]
fn scan_vk_block_stmts(stmts: &[BlockStmt], needs: &mut VulkanSubgroupNeeds) {
    for stmt in stmts {
        match stmt {
            BlockStmt::Let { expr, .. }
            | BlockStmt::Assign { expr, .. }
            | BlockStmt::UniformEarlyReturn { cond: expr } => scan_vk_expr(expr, needs),
            BlockStmt::BlockReduce { value, .. } => {
                needs.basic = true;
                needs.arithmetic = true;
                scan_vk_expr(value, needs);
            }
            BlockStmt::AtomicRmw {
                buf,
                elem_ty,
                index,
                value,
                ..
            } => {
                if *elem_ty == ScalarType::F32 {
                    needs.atomic_f32_bufs.insert(buf.clone());
                }
                scan_vk_expr(index, needs);
                scan_vk_expr(value, needs);
            }
            BlockStmt::Store { index, value, .. } => {
                scan_vk_expr(index, needs);
                scan_vk_expr(value, needs);
            }
            BlockStmt::VecStore(vs) => {
                scan_vk_expr(&vs.index, needs);
                if let Some(v) = &vs.value {
                    scan_vk_expr(v, needs);
                }
            }
            BlockStmt::UniformIf {
                cond,
                then_body,
                else_body,
            }
            | BlockStmt::ComptimeIf {
                cond,
                then_body,
                else_body,
            } => {
                scan_vk_expr(cond, needs);
                scan_vk_block_stmts(then_body, needs);
                scan_vk_block_stmts(else_body, needs);
            }
            BlockStmt::UniformFor {
                start,
                end,
                step,
                body,
                ..
            } => {
                scan_vk_expr(start, needs);
                scan_vk_expr(end, needs);
                if let ForStep::Add(s) = step {
                    scan_vk_expr(s, needs);
                }
                scan_vk_block_stmts(body, needs);
            }
            BlockStmt::LanePredicated { cond, body } => {
                scan_vk_expr(cond, needs);
                scan_vk_lane_stmts(body, needs);
            }
            BlockStmt::LaneIf {
                cond,
                then_body,
                else_body,
            } => {
                scan_vk_expr(cond, needs);
                scan_vk_lane_stmts(then_body, needs);
                scan_vk_lane_stmts(else_body, needs);
            }
            BlockStmt::LaneFor {
                start,
                end,
                step,
                body,
                ..
            } => {
                scan_vk_expr(start, needs);
                scan_vk_expr(end, needs);
                if let ForStep::Add(s) = step {
                    scan_vk_expr(s, needs);
                }
                scan_vk_lane_stmts(body, needs);
            }
            BlockStmt::AsyncCopy(AsyncCopyOp::Copy {
                dst_index,
                src_index,
                ..
            }) => {
                scan_vk_expr(dst_index, needs);
                scan_vk_expr(src_index, needs);
            }
            BlockStmt::MmaTile(mma) => {
                if let Some(comp) = &mma.compute {
                    scan_vk_expr(&comp.lda, needs);
                    scan_vk_expr(&comp.ldb, needs);
                    scan_vk_expr(&comp.a_offset, needs);
                    scan_vk_expr(&comp.b_offset, needs);
                    scan_vk_expr(&comp.m_valid, needs);
                    scan_vk_expr(&comp.n_valid, needs);
                }
                scan_vk_block_stmts(&mma.fast_body, needs);
                if let MmaTailGuard::UniformGuarded {
                    guard_cond,
                    tail_fallback,
                } = &mma.tail_guard
                {
                    scan_vk_expr(guard_cond, needs);
                    scan_vk_block_stmts(tail_fallback, needs);
                }
            }
            BlockStmt::CopyTile(ct) => {
                scan_vk_expr(&ct.src_offset, needs);
                scan_vk_expr(&ct.src_stride, needs);
                scan_vk_expr(&ct.dst_offset, needs);
                scan_vk_expr(&ct.dst_stride, needs);
                if let Some(rl) = &ct.row_limit {
                    scan_vk_expr(rl, needs);
                }
                if let Some(cl) = &ct.col_limit {
                    scan_vk_expr(cl, needs);
                }
            }
            BlockStmt::MmaAccum(ma) => {
                scan_vk_expr(&ma.a_offset, needs);
                scan_vk_expr(&ma.a_stride, needs);
                scan_vk_expr(&ma.b_offset, needs);
                scan_vk_expr(&ma.b_stride, needs);
            }
            BlockStmt::FragStore(fs) => {
                scan_vk_expr(&fs.dst_offset, needs);
                scan_vk_expr(&fs.dst_stride, needs);
                if let Some(rl) = &fs.row_limit {
                    scan_vk_expr(rl, needs);
                }
                if let Some(cl) = &fs.col_limit {
                    scan_vk_expr(cl, needs);
                }
                if let Some(MmaTailGuard::UniformGuarded {
                    guard_cond,
                    tail_fallback,
                }) = &fs.guard
                {
                    scan_vk_expr(guard_cond, needs);
                    scan_vk_block_stmts(tail_fallback, needs);
                }
            }
            BlockStmt::ComptimeFor { body, .. } => {
                scan_vk_block_stmts(body, needs);
            }
            BlockStmt::LocalArray { .. }
            | BlockStmt::FragZero { .. }
            | BlockStmt::Sync(_)
            | BlockStmt::AsyncCopy(AsyncCopyOp::CommitGroup | AsyncCopyOp::WaitGroup { .. })
            | BlockStmt::Pdl(_)
            | BlockStmt::Comment(_) => {}
        }
    }
}

fn scan_vk_lane_stmts(stmts: &[LaneStmt], needs: &mut VulkanSubgroupNeeds) {
    for stmt in stmts {
        match stmt {
            LaneStmt::Let { expr, .. } | LaneStmt::Assign { expr, .. } => {
                scan_vk_expr(expr, needs);
            }
            LaneStmt::AtomicRmw {
                buf,
                elem_ty,
                index,
                value,
                ..
            } => {
                if *elem_ty == ScalarType::F32 {
                    needs.atomic_f32_bufs.insert(buf.clone());
                }
                scan_vk_expr(index, needs);
                scan_vk_expr(value, needs);
            }
            LaneStmt::Store { index, value, .. } => {
                scan_vk_expr(index, needs);
                scan_vk_expr(value, needs);
            }
            LaneStmt::VecStore(vs) => {
                scan_vk_expr(&vs.index, needs);
                if let Some(v) = &vs.value {
                    scan_vk_expr(v, needs);
                }
            }
            LaneStmt::If {
                cond,
                then_body,
                else_body,
            }
            | LaneStmt::ComptimeIf {
                cond,
                then_body,
                else_body,
            } => {
                scan_vk_expr(cond, needs);
                scan_vk_lane_stmts(then_body, needs);
                scan_vk_lane_stmts(else_body, needs);
            }
            LaneStmt::For {
                start,
                end,
                step,
                body,
                ..
            } => {
                scan_vk_expr(start, needs);
                scan_vk_expr(end, needs);
                if let ForStep::Add(s) = step {
                    scan_vk_expr(s, needs);
                }
                scan_vk_lane_stmts(body, needs);
            }
            LaneStmt::ComptimeFor { body, .. } => {
                scan_vk_lane_stmts(body, needs);
            }
            LaneStmt::LocalArray { .. } | LaneStmt::Comment(_) => {}
        }
    }
}

fn scan_vk_expr(expr: &BlockExpr, needs: &mut VulkanSubgroupNeeds) {
    match expr {
        BlockExpr::Builtin(BlockBuiltin::WarpId | BlockBuiltin::LaneId) => {
            needs.basic = true;
        }
        BlockExpr::WarpShuffleXor { value, mask } => {
            needs.basic = true;
            needs.shuffle = true;
            scan_vk_expr(value, needs);
            scan_vk_expr(mask, needs);
        }
        BlockExpr::WarpReduce { value, .. } => {
            needs.basic = true;
            needs.arithmetic = true;
            scan_vk_expr(value, needs);
        }
        BlockExpr::Cast { expr, .. }
        | BlockExpr::CodecConvert { expr, .. }
        | BlockExpr::Unary { expr, .. } => scan_vk_expr(expr, needs),
        BlockExpr::Binary { lhs, rhs, .. } => {
            scan_vk_expr(lhs, needs);
            scan_vk_expr(rhs, needs);
        }
        BlockExpr::Fma { a, b, c } | BlockExpr::Dot4I8 { a, b, acc: c } => {
            scan_vk_expr(a, needs);
            scan_vk_expr(b, needs);
            scan_vk_expr(c, needs);
        }
        BlockExpr::Select {
            cond,
            then_val,
            else_val,
        } => {
            scan_vk_expr(cond, needs);
            scan_vk_expr(then_val, needs);
            scan_vk_expr(else_val, needs);
        }
        BlockExpr::Load { index, .. } => scan_vk_expr(index, needs),
        BlockExpr::VecLoad(vl) => scan_vk_expr(&vl.index, needs),
        BlockExpr::VecExtract { vec, .. } => scan_vk_expr(vec, needs),
        BlockExpr::QuantRead(q) => {
            scan_vk_expr(&q.data_base, needs);
            scan_vk_expr(&q.scale_base, needs);
            scan_vk_expr(&q.block_index, needs);
            scan_vk_expr(&q.n_blocks, needs);
            scan_vk_expr(&q.elem_in_block, needs);
            if let Some(o) = &q.outer_scale {
                scan_vk_expr(o, needs);
            }
        }
        BlockExpr::IntLit(..)
        | BlockExpr::UIntLit(..)
        | BlockExpr::FloatLit(..)
        | BlockExpr::BoolLit(_)
        | BlockExpr::Var(_)
        | BlockExpr::Builtin(_) => {}
    }
}

/// Emits a verified [`BlockKernel`] as a complete standalone Vulkan 1.3 GLSL 4.60 compute
/// shader into `out`.
///
/// Returns `kernel.launch.default_grid`.
#[expect(
    clippy::too_many_lines,
    reason = "Emits GLSL 4.60 extensions, storage/push bindings, shared LUT init, and main body."
)]
pub fn emit_block_kernel_vulkan(out: &mut String, kernel: &BlockKernel) -> [u32; 3] {
    let mut sg_needs = VulkanSubgroupNeeds::default();
    scan_vk_block_stmts(&kernel.body, &mut sg_needs);

    let _ = writeln!(out, "#version 460");
    let _ = writeln!(out, "#extension GL_EXT_shader_16bit_storage : require");
    let _ = writeln!(
        out,
        "#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require"
    );
    let _ = writeln!(out, "#extension GL_EXT_shader_8bit_storage : require");
    let _ = writeln!(
        out,
        "#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require"
    );
    if sg_needs.basic {
        let _ = writeln!(out, "#extension GL_KHR_shader_subgroup_basic : require");
    }
    if sg_needs.shuffle {
        let _ = writeln!(out, "#extension GL_KHR_shader_subgroup_shuffle : require");
    }
    if sg_needs.arithmetic {
        let _ = writeln!(
            out,
            "#extension GL_KHR_shader_subgroup_arithmetic : require"
        );
    }
    let _ = writeln!(
        out,
        "// Lowered via Laminar BlockIr (4-pass verified) — {}",
        kernel.name
    );
    let [lx, ly, lz] = kernel.launch.block_dim;
    let _ = writeln!(
        out,
        "layout(local_size_x = {lx}, local_size_y = {ly}, local_size_z = {lz}) in;"
    );

    let mut binding = 0u32;
    let mut push_fields = Vec::new();
    let mut scalar_names = BTreeSet::new();
    let mut buf_elem_tys = BTreeMap::new();
    let mut var_types = BTreeMap::new();

    for param in &kernel.abi.params {
        match param {
            KernelAbiParam::Buffer(arg) => {
                let ro = if arg.read_only { "readonly " } else { "" };
                let gty = if sg_needs.atomic_f32_bufs.contains(&arg.name) {
                    "uint"
                } else {
                    glsl_buf_type(arg.encoding)
                };
                let sname = glsl_safe_ident(&arg.name);
                let _ = writeln!(
                    out,
                    "layout(std430, set = 0, binding = {binding}) {ro}buffer Buf_{binding} {{ {gty} {sname}[]; }};"
                );
                buf_elem_tys.insert(
                    arg.name.clone(),
                    ScalarType::from_quant_encoding(arg.encoding),
                );
                binding += 1;
            }
            KernelAbiParam::Scalar(s) => {
                let gty = glsl_abi_scalar_type(s.encoding);
                let sname = glsl_safe_ident(&s.name);
                push_fields.push(format!("    {gty} {sname};"));
                scalar_names.insert(s.name.clone());
                var_types.insert(s.name.clone(), ScalarType::from_quant_encoding(s.encoding));
            }
        }
    }

    if !push_fields.is_empty() {
        let _ = writeln!(out, "layout(push_constant) uniform Params {{");
        for f in &push_fields {
            let _ = writeln!(out, "{f}");
        }
        let _ = writeln!(out, "}} pc;");
    }

    out.push_str(GLSL_BLOCK_HELPERS);

    let mut has_shared_inits = false;
    for alloc in &kernel.shared_allocs {
        let gty = if sg_needs.atomic_f32_bufs.contains(&alloc.name) {
            "uint"
        } else {
            glsl_scalar_type(alloc.elem_ty)
        };
        let sname = glsl_safe_ident(&alloc.name);
        let _ = writeln!(out, "shared {gty} {sname}[{}];", alloc.count);
        buf_elem_tys.insert(alloc.name.clone(), alloc.elem_ty);
        if alloc.init_values.is_some() {
            has_shared_inits = true;
        }
    }

    let _ = writeln!(out, "void main() {{");
    if has_shared_inits {
        let _ = writeln!(
            out,
            "    {{\n        uint _lam_nt = gl_WorkGroupSize.x * gl_WorkGroupSize.y * gl_WorkGroupSize.z;"
        );
        for alloc in &kernel.shared_allocs {
            if let Some(vals) = &alloc.init_values {
                let gty = glsl_scalar_type(alloc.elem_ty);
                let sname = glsl_safe_ident(&alloc.name);
                let lits: Vec<String> = vals
                    .iter()
                    .map(|&v| format_glsl_init_lit(v, alloc.elem_ty))
                    .collect();
                let _ = writeln!(
                    out,
                    "        const {gty} _lam_init_{sname}[{}] = {gty}[]({});\n\
                     \x20       for (uint _lam_i = gl_LocalInvocationIndex; _lam_i < {}u; _lam_i += _lam_nt) {{\n\
                     \x20           {sname}[_lam_i] = _lam_init_{sname}[_lam_i];\n\
                     \x20       }}",
                    vals.len(),
                    lits.join(", "),
                    vals.len()
                );
            }
        }
        let _ = writeln!(
            out,
            "        memoryBarrierShared();\n        barrier();\n    }}"
        );
    }
    let mut ctx = VulkanPrinter {
        scalar_names,
        buf_elem_tys,
        var_types,
        atomic_f32_bufs: sg_needs.atomic_f32_bufs,
        reduce_id: 0,
        block_x: lx,
        block_threads: lx.max(1) * ly.max(1) * lz.max(1),
        use_subgroups: sg_needs.basic,
    };
    ctx.emit_block_stmts(out, &kernel.body, 1);
    let _ = writeln!(out, "}}");

    kernel.launch.default_grid
}

struct VulkanPrinter {
    scalar_names: BTreeSet<String>,
    buf_elem_tys: BTreeMap<String, ScalarType>,
    var_types: BTreeMap<String, ScalarType>,
    atomic_f32_bufs: BTreeSet<String>,
    reduce_id: usize,
    block_x: u32,
    block_threads: u32,
    use_subgroups: bool,
}

impl VulkanPrinter {
    #[expect(
        clippy::too_many_lines,
        reason = "Directly prints every BlockStmt variant to Vulkan GLSL 4.60."
    )]
    fn emit_block_stmts(&mut self, out: &mut String, stmts: &[BlockStmt], indent: usize) {
        let pad = "    ".repeat(indent);
        for stmt in stmts {
            match stmt {
                BlockStmt::Let { name, ty, expr } => {
                    let sname = glsl_safe_ident(name);
                    if let BlockType::Scalar(st) = ty {
                        self.var_types.insert(name.clone(), *st);
                    }
                    let gty = glsl_block_type(*ty);
                    let rhs = self.emit_expr_as(expr, scalar_of(*ty));
                    let _ = writeln!(out, "{pad}{gty} {sname} = {rhs};");
                }
                BlockStmt::LocalArray { name, elem_ty, len } => {
                    let sname = glsl_safe_ident(name);
                    let gty = glsl_scalar_type(*elem_ty);
                    self.buf_elem_tys.insert(name.clone(), *elem_ty);
                    let _ = writeln!(out, "{pad}{gty} {sname}[{len}];");
                }
                BlockStmt::Assign { name, expr } => {
                    let sname = glsl_safe_ident(name);
                    let target = self.var_types.get(name).copied();
                    let rhs = self.emit_expr_as(expr, target);
                    let _ = writeln!(out, "{pad}{sname} = {rhs};");
                }
                BlockStmt::Store {
                    buf,
                    elem_ty,
                    index,
                    value,
                    ..
                } => {
                    self.emit_scalar_store(out, buf, *elem_ty, index, value, &pad);
                }
                BlockStmt::AtomicRmw {
                    dst,
                    buf,
                    elem_ty,
                    index,
                    value,
                    op,
                    ..
                } => {
                    self.emit_atomic_rmw(
                        out,
                        dst.as_deref(),
                        buf,
                        *elem_ty,
                        index,
                        value,
                        *op,
                        &pad,
                    );
                }
                BlockStmt::VecStore(vs) => {
                    self.emit_vec_store(out, vs, &pad);
                }
                BlockStmt::UniformEarlyReturn { cond } => {
                    let c = self.emit_expr(cond);
                    let _ = writeln!(out, "{pad}if ({c}) return;");
                }
                BlockStmt::UniformIf {
                    cond,
                    then_body,
                    else_body,
                } => {
                    let c = self.emit_expr(cond);
                    let _ = writeln!(out, "{pad}if ({c}) {{");
                    self.emit_block_stmts(out, then_body, indent + 1);
                    if !else_body.is_empty() {
                        let _ = writeln!(out, "{pad}}} else {{");
                        self.emit_block_stmts(out, else_body, indent + 1);
                    }
                    let _ = writeln!(out, "{pad}}}");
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
                    self.var_types.insert(var.clone(), *ty);
                    let svar = glsl_safe_ident(var);
                    let gty = glsl_scalar_type(*ty);
                    let s = self.emit_expr_as(start, Some(*ty));
                    let e = self.emit_expr_as(end, Some(*ty));
                    match step {
                        ForStep::Add(st) => {
                            let st_s = self.emit_expr_as(st, Some(*ty));
                            let _ = writeln!(
                                out,
                                "{pad}for ({gty} {svar} = {s}; {svar} < {e}; {svar} += {st_s}) {{"
                            );
                        }
                        ForStep::Shr(shift) => {
                            let _ = writeln!(
                                out,
                                "{pad}for ({gty} {svar} = {s}; {svar} > {e}; {svar} >>= {shift}u) {{"
                            );
                        }
                    }
                    self.emit_block_stmts(out, body, indent + 1);
                    let _ = writeln!(out, "{pad}}}");
                }
                BlockStmt::LanePredicated { cond, body } => {
                    let c = self.emit_expr(cond);
                    let _ = writeln!(out, "{pad}if ({c}) {{");
                    self.emit_lane_stmts(out, body, indent + 1);
                    let _ = writeln!(out, "{pad}}}");
                }
                BlockStmt::LaneIf {
                    cond,
                    then_body,
                    else_body,
                } => {
                    let c = self.emit_expr(cond);
                    let _ = writeln!(out, "{pad}if ({c}) {{");
                    self.emit_lane_stmts(out, then_body, indent + 1);
                    if !else_body.is_empty() {
                        let _ = writeln!(out, "{pad}}} else {{");
                        self.emit_lane_stmts(out, else_body, indent + 1);
                    }
                    let _ = writeln!(out, "{pad}}}");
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
                    self.var_types.insert(var.clone(), *ty);
                    let svar = glsl_safe_ident(var);
                    let gty = glsl_scalar_type(*ty);
                    let s = self.emit_expr_as(start, Some(*ty));
                    let e = self.emit_expr_as(end, Some(*ty));
                    match step {
                        ForStep::Add(st) => {
                            let st_s = self.emit_expr_as(st, Some(*ty));
                            let _ = writeln!(
                                out,
                                "{pad}for ({gty} {svar} = {s}; {svar} < {e}; {svar} += {st_s}) {{"
                            );
                        }
                        ForStep::Shr(shift) => {
                            let _ = writeln!(
                                out,
                                "{pad}for ({gty} {svar} = {s}; {svar} > {e}; {svar} >>= {shift}u) {{"
                            );
                        }
                    }
                    self.emit_lane_stmts(out, body, indent + 1);
                    let _ = writeln!(out, "{pad}}}");
                }
                BlockStmt::Sync(op) => {
                    emit_vulkan_sync(out, op, &pad);
                }
                BlockStmt::BlockReduce {
                    dst,
                    op,
                    value,
                    scratch,
                    width,
                    trailing_barrier,
                } => {
                    self.var_types.insert(dst.clone(), ScalarType::F32);
                    let sdst = glsl_safe_ident(dst);
                    let sscr = glsl_safe_ident(scratch);
                    let val = self.emit_expr(value);
                    let rid = self.reduce_id;
                    self.reduce_id += 1;
                    let (sg_fn, identity) = match op {
                        BlockReduceOp::Sum => ("subgroupAdd", "0.0"),
                        BlockReduceOp::Max => ("subgroupMax", "-3.402823466e38"),
                        BlockReduceOp::Min => ("subgroupMin", "3.402823466e38"),
                    };
                    let lane_val = if *width >= self.block_x {
                        val
                    } else {
                        format!("((gl_LocalInvocationID.x < {width}u) ? ({val}) : {identity})")
                    };
                    let comb = match op {
                        BlockReduceOp::Sum => format!("{sdst} += {sscr}[_rs_{rid}];"),
                        BlockReduceOp::Max => format!("{sdst} = max({sdst}, {sscr}[_rs_{rid}]);"),
                        BlockReduceOp::Min => format!("{sdst} = min({sdst}, {sscr}[_rs_{rid}]);"),
                    };
                    // 2-level subgroup + SMEM reduction (cuts barriers from log2(W)+1 to 1-2).
                    let _ = writeln!(out, "{pad}float _sg_{rid} = {sg_fn}({lane_val});");
                    let _ = writeln!(
                        out,
                        "{pad}if (gl_SubgroupInvocationID == 0u) {sscr}[gl_SubgroupID] = _sg_{rid};"
                    );
                    let _ = writeln!(out, "{pad}memoryBarrierShared(); barrier();");
                    let _ = writeln!(out, "{pad}float {sdst} = {identity};");
                    let _ = writeln!(
                        out,
                        "{pad}for (uint _rs_{rid} = 0u; _rs_{rid} < gl_NumSubgroups; ++_rs_{rid}) {{ {comb} }}"
                    );
                    if *trailing_barrier {
                        let _ = writeln!(out, "{pad}memoryBarrierShared(); barrier();");
                    }
                }
                BlockStmt::AsyncCopy(AsyncCopyOp::Copy {
                    dst_shared,
                    dst_index,
                    src_global,
                    src_index,
                    ..
                }) => {
                    let sd = glsl_safe_ident(dst_shared);
                    let sg = glsl_safe_ident(src_global);
                    let di = self.emit_expr(dst_index);
                    let si = self.emit_expr(src_index);
                    let _ = writeln!(out, "{pad}{sd}[uint({di})] = {sg}[uint({si})];");
                }
                BlockStmt::AsyncCopy(AsyncCopyOp::CommitGroup | AsyncCopyOp::WaitGroup { .. })
                | BlockStmt::Pdl(PdlOp::Wait | PdlOp::Trigger) => {}
                BlockStmt::MmaTile(mma) => match &mma.tail_guard {
                    MmaTailGuard::StaticallyFull => {
                        let _ = writeln!(
                            out,
                            "{pad}// MmaTile `{}` fast path ({}x{}x{}, A={}, B={})",
                            mma.label, mma.m, mma.n, mma.k, mma.a_buf, mma.b_buf
                        );
                        if let Some(comp) = &mma.compute {
                            self.emit_tile_mma_compute(out, mma, comp, indent);
                        }
                        if !mma.fast_body.is_empty() {
                            self.emit_block_stmts(out, &mma.fast_body, indent);
                        }
                    }
                    MmaTailGuard::UniformGuarded {
                        guard_cond,
                        tail_fallback,
                    } => {
                        let g = self.emit_expr(guard_cond);
                        let _ = writeln!(out, "{pad}if ({g}) {{");
                        let inner_pad = "    ".repeat(indent + 1);
                        let _ = writeln!(
                            out,
                            "{inner_pad}// MmaTile `{}` fast path ({}x{}x{}, A={}, B={})",
                            mma.label, mma.m, mma.n, mma.k, mma.a_buf, mma.b_buf
                        );
                        if let Some(comp) = &mma.compute {
                            self.emit_tile_mma_compute(out, mma, comp, indent + 1);
                        }
                        if !mma.fast_body.is_empty() {
                            self.emit_block_stmts(out, &mma.fast_body, indent + 1);
                        }
                        let _ = writeln!(out, "{pad}}} else {{");
                        self.emit_block_stmts(out, tail_fallback, indent + 1);
                        let _ = writeln!(out, "{pad}}}");
                    }
                },
                BlockStmt::CopyTile(ct) => {
                    self.emit_copy_tile(out, ct, indent);
                }
                BlockStmt::FragZero {
                    name,
                    rows,
                    cols,
                    elem_ty,
                } => {
                    self.emit_frag_zero(out, name, *rows, *cols, *elem_ty, indent);
                }
                BlockStmt::MmaAccum(ma) => {
                    self.emit_mma_accum(out, ma, indent);
                }
                BlockStmt::FragStore(fs) => {
                    self.emit_frag_store(out, fs, indent);
                }
                BlockStmt::ComptimeIf { .. } | BlockStmt::ComptimeFor { .. } => {
                    let _ = writeln!(out, "{pad}// [unreachable: comptime specialized by Pass 0]");
                }
                BlockStmt::Comment(c) => {
                    let _ = writeln!(out, "{pad}// {c}");
                }
            }
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Directly prints every LaneStmt variant to Vulkan GLSL 4.60."
    )]
    fn emit_lane_stmts(&mut self, out: &mut String, stmts: &[LaneStmt], indent: usize) {
        let pad = "    ".repeat(indent);
        for stmt in stmts {
            match stmt {
                LaneStmt::Let { name, ty, expr } => {
                    let sname = glsl_safe_ident(name);
                    if let BlockType::Scalar(st) = ty {
                        self.var_types.insert(name.clone(), *st);
                    }
                    let gty = glsl_block_type(*ty);
                    let rhs = self.emit_expr_as(expr, scalar_of(*ty));
                    let _ = writeln!(out, "{pad}{gty} {sname} = {rhs};");
                }
                LaneStmt::LocalArray { name, elem_ty, len } => {
                    let sname = glsl_safe_ident(name);
                    let gty = glsl_scalar_type(*elem_ty);
                    self.buf_elem_tys.insert(name.clone(), *elem_ty);
                    let _ = writeln!(out, "{pad}{gty} {sname}[{len}];");
                }
                LaneStmt::Assign { name, expr } => {
                    let sname = glsl_safe_ident(name);
                    let target = self.var_types.get(name).copied();
                    let rhs = self.emit_expr_as(expr, target);
                    let _ = writeln!(out, "{pad}{sname} = {rhs};");
                }
                LaneStmt::Store {
                    buf,
                    elem_ty,
                    index,
                    value,
                    ..
                } => {
                    self.emit_scalar_store(out, buf, *elem_ty, index, value, &pad);
                }
                LaneStmt::AtomicRmw {
                    dst,
                    buf,
                    elem_ty,
                    index,
                    value,
                    op,
                    ..
                } => {
                    self.emit_atomic_rmw(
                        out,
                        dst.as_deref(),
                        buf,
                        *elem_ty,
                        index,
                        value,
                        *op,
                        &pad,
                    );
                }
                LaneStmt::VecStore(vs) => {
                    self.emit_vec_store(out, vs, &pad);
                }
                LaneStmt::If {
                    cond,
                    then_body,
                    else_body,
                } => {
                    let c = self.emit_expr(cond);
                    let _ = writeln!(out, "{pad}if ({c}) {{");
                    self.emit_lane_stmts(out, then_body, indent + 1);
                    if !else_body.is_empty() {
                        let _ = writeln!(out, "{pad}}} else {{");
                        self.emit_lane_stmts(out, else_body, indent + 1);
                    }
                    let _ = writeln!(out, "{pad}}}");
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
                    self.var_types.insert(var.clone(), *ty);
                    let svar = glsl_safe_ident(var);
                    let gty = glsl_scalar_type(*ty);
                    let s = self.emit_expr_as(start, Some(*ty));
                    let e = self.emit_expr_as(end, Some(*ty));
                    match step {
                        ForStep::Add(st) => {
                            let st_s = self.emit_expr_as(st, Some(*ty));
                            let _ = writeln!(
                                out,
                                "{pad}for ({gty} {svar} = {s}; {svar} < {e}; {svar} += {st_s}) {{"
                            );
                        }
                        ForStep::Shr(shift) => {
                            let _ = writeln!(
                                out,
                                "{pad}for ({gty} {svar} = {s}; {svar} > {e}; {svar} >>= {shift}u) {{"
                            );
                        }
                    }
                    self.emit_lane_stmts(out, body, indent + 1);
                    let _ = writeln!(out, "{pad}}}");
                }
                LaneStmt::ComptimeIf { .. } | LaneStmt::ComptimeFor { .. } => {
                    let _ = writeln!(out, "{pad}// [unreachable: comptime specialized by Pass 0]");
                }
                LaneStmt::Comment(c) => {
                    let _ = writeln!(out, "{pad}// {c}");
                }
            }
        }
    }

    fn emit_copy_tile(&self, out: &mut String, ct: &CopyTileOp, indent: usize) {
        let pad = "    ".repeat(indent);
        let pad1 = "    ".repeat(indent + 1);
        let src_buf = glsl_safe_ident(&ct.src_buf);
        let dst_buf = glsl_safe_ident(&ct.dst_buf);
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
            glsl_swizzle_offset(ct.swizzle, "_r", "_c", "_src_st")
        } else {
            "(_r * _src_st + _c)".to_owned()
        };
        let dst_rel = if swizzle_dst {
            glsl_swizzle_offset(ct.swizzle, "_r", "_c", "_dst_st")
        } else {
            "(_r * _dst_st + _c)".to_owned()
        };
        let zero = format_glsl_init_lit(0.0, ct.elem_ty);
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
            "{pad}// CopyTile `{}` ({}x{}, {:?} -> {:?}, swizzle={:?})\n\
             {pad}{{\n\
             {pad1}uint _nt = gl_WorkGroupSize.x * gl_WorkGroupSize.y * gl_WorkGroupSize.z;\n\
             {pad1}uint _src_off = uint({src_off});\n\
             {pad1}uint _src_st = uint({src_st});\n\
             {pad1}uint _dst_off = uint({dst_off});\n\
             {pad1}uint _dst_st = uint({dst_st});\n\
             {pad1}uint _rlim = min(uint({rlim}), {}u);\n\
             {pad1}uint _clim = min(uint({clim}), {}u);\n\
             {pad1}for (uint _i = gl_LocalInvocationIndex; _i < {total}u; _i += _nt) {{\n\
             {pad1}    uint _r = _i / {}u;\n\
             {pad1}    uint _c = _i % {}u;\n\
             {pad1}    {assign_stmt}\n\
             {pad1}}}\n\
             {pad}}}",
            ct.label,
            ct.rows,
            ct.cols,
            ct.src_space,
            ct.dst_space,
            ct.swizzle,
            ct.rows,
            ct.cols,
            ct.cols,
            ct.cols
        );
    }

    fn emit_frag_zero(
        &self,
        out: &mut String,
        name: &str,
        rows: u8,
        cols: u8,
        elem_ty: ScalarType,
        indent: usize,
    ) {
        let pad = "    ".repeat(indent);
        let sname = glsl_safe_ident(name);
        let total_elems = u32::from(rows) * u32::from(cols);
        let elems_per_thread = total_elems.div_ceil(self.block_threads.max(1)).max(1);
        let _ = writeln!(
            out,
            "{pad}// FragZero `{name}` ({rows}x{cols} {elem_ty:?}, register-resident)\n\
             {pad}float {sname}[{elems_per_thread}];\n\
             {pad}for (uint _fi = 0u; _fi < {elems_per_thread}u; ++_fi) {{ {sname}[_fi] = 0.0; }}"
        );
    }

    fn emit_mma_accum(&self, out: &mut String, ma: &MmaAccumOp, indent: usize) {
        let pad = "    ".repeat(indent);
        let pad1 = "    ".repeat(indent + 1);
        let acc = glsl_safe_ident(&ma.acc);
        let a_buf = glsl_safe_ident(&ma.a_buf);
        let b_buf = glsl_safe_ident(&ma.b_buf);
        let a_off = self.emit_expr(&ma.a_offset);
        let a_st = self.emit_expr(&ma.a_stride);
        let b_off = self.emit_expr(&ma.b_offset);
        let b_st = self.emit_expr(&ma.b_stride);
        let m = u32::from(ma.m);
        let n = u32::from(ma.n);
        let k = u32::from(ma.k);
        let mn_total = m * n;
        let elems_per_thread = mn_total.div_ceil(self.block_threads.max(1)).max(1);
        let to_f32 = |expr: &str, ty: ScalarType| match ty {
            ScalarType::F16 => format!("unpackHalf2x16(uint({expr})).x"),
            ScalarType::Bf16 => format!("bf16_to_f32({expr})"),
            _ => format!("float({expr})"),
        };
        let a_rel = glsl_swizzle_offset(ma.a_swizzle, "_r", "_kk", "_a_st");
        let b_rel = if ma.b_transposed {
            glsl_swizzle_offset(ma.b_swizzle, "_c", "_kk", "_b_st")
        } else {
            glsl_swizzle_offset(ma.b_swizzle, "_kk", "_c", "_b_st")
        };
        let a_elem = to_f32(&format!("{a_buf}[_a_off + {a_rel}]"), ma.a_ty);
        let b_elem = to_f32(&format!("{b_buf}[_b_off + {b_rel}]"), ma.b_ty);
        let _ = writeln!(
            out,
            "{pad}// MmaAccum `{}` ({m}x{n}x{k}, acc={}, A={}, B={})\n\
             {pad}{{\n\
             {pad1}uint _nt = gl_WorkGroupSize.x * gl_WorkGroupSize.y * gl_WorkGroupSize.z;\n\
             {pad1}uint _a_off = uint({a_off});\n\
             {pad1}uint _a_st = uint({a_st});\n\
             {pad1}uint _b_off = uint({b_off});\n\
             {pad1}uint _b_st = uint({b_st});\n\
             {pad1}for (uint _ei = 0u; _ei < {elems_per_thread}u; ++_ei) {{\n\
             {pad1}    uint _mn = gl_LocalInvocationIndex + _ei * _nt;\n\
             {pad1}    if (_mn >= {mn_total}u) break;\n\
             {pad1}    uint _r = _mn / {n}u;\n\
             {pad1}    uint _c = _mn % {n}u;\n\
             {pad1}    float _sum = {acc}[_ei];\n\
             {pad1}    for (uint _kk = 0u; _kk < {k}u; ++_kk) {{\n\
             {pad1}        _sum = fma({a_elem}, {b_elem}, _sum);\n\
             {pad1}    }}\n\
             {pad1}    {acc}[_ei] = _sum;\n\
             {pad1}}}\n\
             {pad}}}",
            ma.label, ma.acc, ma.a_buf, ma.b_buf
        );
    }

    fn emit_frag_store(&mut self, out: &mut String, fs: &FragStoreOp, indent: usize) {
        let pad = "    ".repeat(indent);
        if let Some(MmaTailGuard::UniformGuarded {
            guard_cond,
            tail_fallback,
        }) = &fs.guard
        {
            let g = self.emit_expr(guard_cond);
            let _ = writeln!(out, "{pad}if ({g}) {{");
            self.emit_frag_store_body(out, fs, indent + 1);
            let _ = writeln!(out, "{pad}}} else {{");
            self.emit_block_stmts(out, tail_fallback, indent + 1);
            let _ = writeln!(out, "{pad}}}");
        } else {
            self.emit_frag_store_body(out, fs, indent);
        }
    }

    fn emit_frag_store_body(&self, out: &mut String, fs: &FragStoreOp, indent: usize) {
        let pad = "    ".repeat(indent);
        let pad1 = "    ".repeat(indent + 1);
        let src = glsl_safe_ident(&fs.src);
        let dst = glsl_safe_ident(&fs.dst_buf);
        let dst_off = self.emit_expr(&fs.dst_offset);
        let dst_st = self.emit_expr(&fs.dst_stride);
        let m = u32::from(fs.m);
        let n = u32::from(fs.n);
        let mn_total = m * n;
        let elems_per_thread = mn_total.div_ceil(self.block_threads.max(1)).max(1);
        let rlim = fs
            .row_limit
            .as_ref()
            .map_or_else(|| format!("{m}u"), |e| self.emit_expr(e));
        let clim = fs
            .col_limit
            .as_ref()
            .map_or_else(|| format!("{n}u"), |e| self.emit_expr(e));
        let store_val = match fs.dst_ty {
            ScalarType::F16 => format!("uint16_t(packHalf2x16(vec2({src}[_ei], 0.0)) & 0xFFFFu)"),
            ScalarType::Bf16 => format!("f32_to_bf16({src}[_ei])"),
            ScalarType::F32 => format!("{src}[_ei]"),
            other => format!("{}({src}[_ei])", glsl_scalar_type(other)),
        };
        let _ = writeln!(
            out,
            "{pad}// FragStore `{}` ({m}x{n}, src={} -> dst={})\n\
             {pad}{{\n\
             {pad1}uint _nt = gl_WorkGroupSize.x * gl_WorkGroupSize.y * gl_WorkGroupSize.z;\n\
             {pad1}uint _dst_off = uint({dst_off});\n\
             {pad1}uint _dst_st = uint({dst_st});\n\
             {pad1}uint _rlim = min(uint({rlim}), {m}u);\n\
             {pad1}uint _clim = min(uint({clim}), {n}u);\n\
             {pad1}for (uint _ei = 0u; _ei < {elems_per_thread}u; ++_ei) {{\n\
             {pad1}    uint _mn = gl_LocalInvocationIndex + _ei * _nt;\n\
             {pad1}    if (_mn >= {mn_total}u) break;\n\
             {pad1}    uint _r = _mn / {n}u;\n\
             {pad1}    uint _c = _mn % {n}u;\n\
             {pad1}    if (_r < _rlim && _c < _clim) {dst}[_dst_off + _r * _dst_st + _c] = {store_val};\n\
             {pad1}}}\n\
             {pad}}}",
            fs.label, fs.src, fs.dst_buf
        );
    }

    fn emit_tile_mma_compute(
        &self,
        out: &mut String,
        mma: &MmaTileOp,
        comp: &TileMmaCompute,
        indent: usize,
    ) {
        let pad = "    ".repeat(indent);
        let pad1 = "    ".repeat(indent + 1);
        let a_buf = glsl_safe_ident(&mma.a_buf);
        let b_buf = glsl_safe_ident(&mma.b_buf);
        let c_buf = glsl_safe_ident(&comp.c_shared);
        let lda = self.emit_expr(&comp.lda);
        let ldb = self.emit_expr(&comp.ldb);
        let a_off = self.emit_expr(&comp.a_offset);
        let b_off = self.emit_expr(&comp.b_offset);
        let mv = self.emit_expr(&comp.m_valid);
        let nv = self.emit_expr(&comp.n_valid);
        let m = mma.m;
        let n = mma.n;
        let k = mma.k;
        let glsl_to_f32 = |expr: &str, ty: ScalarType| match ty {
            ScalarType::F16 => format!("unpackHalf2x16(uint({expr})).x"),
            ScalarType::Bf16 => format!("bf16_to_f32({expr})"),
            _ => format!("float({expr})"),
        };
        let a_elem = glsl_to_f32(&format!("{a_buf}[_a_off + _r * _lda + _kk]"), comp.a_ty);
        let b_idx = if comp.transpose_b {
            "_b_off + _c * _ldb + _kk"
        } else {
            "_b_off + _kk * _ldb + _c"
        };
        let b_elem = glsl_to_f32(&format!("{b_buf}[{b_idx}]"), comp.b_ty);
        let init_acc = if comp.zero_init_c {
            "0.0".to_owned()
        } else {
            format!("{c_buf}[_mn]")
        };
        let oob_else = if comp.zero_init_c {
            format!(" else {{ {c_buf}[_mn] = 0.0; }}")
        } else {
            String::new()
        };
        let mn_total = m * n;
        let _ = writeln!(
            out,
            "{pad}{{\n\
             {pad1}uint _lda = uint({lda});\n\
             {pad1}uint _ldb = uint({ldb});\n\
             {pad1}uint _a_off = uint({a_off});\n\
             {pad1}uint _b_off = uint({b_off});\n\
             {pad1}uint _mv = min(uint({mv}), {m}u);\n\
             {pad1}uint _nv = min(uint({nv}), {n}u);\n\
             {pad1}uint _nt = gl_WorkGroupSize.x * gl_WorkGroupSize.y * gl_WorkGroupSize.z;\n\
             {pad1}for (uint _mn = gl_LocalInvocationIndex; _mn < {mn_total}u; _mn += _nt) {{\n\
             {pad1}    uint _r = _mn / {n}u;\n\
             {pad1}    uint _c = _mn % {n}u;\n\
             {pad1}    if (_r < _mv && _c < _nv) {{\n\
             {pad1}        float _acc = {init_acc};\n\
             {pad1}        for (uint _kk = 0u; _kk < {k}u; ++_kk) {{\n\
             {pad1}            _acc = fma({a_elem}, {b_elem}, _acc);\n\
             {pad1}        }}\n\
             {pad1}        {c_buf}[_mn] = _acc;\n\
             {pad1}    }}{oob_else}\n\
             {pad1}}}\n\
             {pad}}}"
        );
    }

    fn emit_vec_store(&self, out: &mut String, vs: &VecLoadStore, pad: &str) {
        let sbuf = glsl_safe_ident(&vs.buf);
        let idx = self.emit_expr(&vs.index);
        let val = vs
            .value
            .as_ref()
            .map_or_else(|| "0".to_owned(), |v| self.emit_expr(v));
        let actual = self
            .buf_elem_tys
            .get(&vs.buf)
            .copied()
            .unwrap_or(vs.elem_ty);
        if matches!(vs.lanes, 2 | 4) {
            let comps: &[&str] = if vs.lanes == 2 {
                &["x", "y"]
            } else {
                &["x", "y", "z", "w"]
            };
            let vty = glsl_vec_type(vs.elem_ty, vs.lanes);
            let _ = writeln!(out, "{pad}{{");
            let _ = writeln!(out, "{pad}    uint _vb = uint({idx});");
            let _ = writeln!(out, "{pad}    {vty} _vv = {val};");
            for (i, comp) in comps.iter().enumerate() {
                let elem_expr = format!("_vv.{comp}");
                let cast_elem = match actual {
                    ScalarType::U8 => format!("uint8_t({elem_expr})"),
                    ScalarType::I8 => format!("int8_t({elem_expr})"),
                    ScalarType::U16 | ScalarType::Bf16 | ScalarType::F16 => {
                        format!("uint16_t({elem_expr})")
                    }
                    ScalarType::I32 => format!("int({elem_expr})"),
                    ScalarType::U32 => format!("uint({elem_expr})"),
                    _ => elem_expr,
                };
                let _ = writeln!(out, "{pad}    {sbuf}[_vb + {i}u] = {cast_elem};");
            }
            let _ = writeln!(out, "{pad}}}");
        } else {
            let _ = writeln!(out, "{pad}{sbuf}[uint({idx})] = {val};");
        }
    }

    fn emit_store_value(&self, buf: &str, elem_ty: ScalarType, value: &BlockExpr) -> String {
        let actual = self.buf_elem_tys.get(buf).copied().unwrap_or(elem_ty);
        let raw = self.emit_expr(value);
        match actual {
            ScalarType::U8 => format!("uint8_t({raw})"),
            ScalarType::I8 => format!("int8_t({raw})"),
            ScalarType::U16 | ScalarType::Bf16 | ScalarType::F16 => format!("uint16_t({raw})"),
            ScalarType::I32 => format!("int({raw})"),
            ScalarType::U32 => format!("uint({raw})"),
            _ => raw,
        }
    }

    fn emit_scalar_store(
        &self,
        out: &mut String,
        buf: &str,
        elem_ty: ScalarType,
        index: &BlockExpr,
        value: &BlockExpr,
        pad: &str,
    ) {
        let sbuf = glsl_safe_ident(buf);
        let idx = self.emit_expr(index);
        if self.atomic_f32_bufs.contains(buf) {
            let val = self.emit_expr(value);
            let _ = writeln!(
                out,
                "{pad}{sbuf}[uint({idx})] = floatBitsToUint(float({val}));"
            );
        } else {
            let val = self.emit_store_value(buf, elem_ty, value);
            let _ = writeln!(out, "{pad}{sbuf}[uint({idx})] = {val};");
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Emits Vulkan GLSL 4.60 atomicAdd or atomicCompSwap CAS loop for BlockStmt/LaneStmt."
    )]
    fn emit_atomic_rmw(
        &self,
        out: &mut String,
        dst: Option<&str>,
        buf: &str,
        elem_ty: ScalarType,
        index: &BlockExpr,
        value: &BlockExpr,
        op: AtomicOp,
        pad: &str,
    ) {
        let sbuf = glsl_safe_ident(buf);
        let idx = self.emit_expr(index);
        let val = self.emit_expr(value);
        match (op, elem_ty) {
            (AtomicOp::Add, ScalarType::F32) => {
                let _ = writeln!(out, "{pad}{{");
                let _ = writeln!(out, "{pad}    uint _lam_aidx = uint({idx});");
                let _ = writeln!(out, "{pad}    float _lam_aval = float({val});");
                let _ = writeln!(out, "{pad}    uint _lam_exp = {sbuf}[_lam_aidx];");
                let _ = writeln!(out, "{pad}    while (true) {{");
                let _ = writeln!(
                    out,
                    "{pad}        uint _lam_des = floatBitsToUint(uintBitsToFloat(_lam_exp) + _lam_aval);"
                );
                let _ = writeln!(
                    out,
                    "{pad}        uint _lam_prev = atomicCompSwap({sbuf}[_lam_aidx], _lam_exp, _lam_des);"
                );
                let _ = writeln!(out, "{pad}        if (_lam_prev == _lam_exp) {{");
                if let Some(d) = dst {
                    let sd = glsl_safe_ident(d);
                    let _ = writeln!(out, "{pad}            {sd} = uintBitsToFloat(_lam_exp);");
                }
                let _ = writeln!(out, "{pad}            break;");
                let _ = writeln!(out, "{pad}        }}");
                let _ = writeln!(out, "{pad}        _lam_exp = _lam_prev;");
                let _ = writeln!(out, "{pad}    }}");
                let _ = writeln!(out, "{pad}}}");
            }
            (AtomicOp::Add, ScalarType::I32) => {
                let call = format!("atomicAdd({sbuf}[uint({idx})], int({val}))");
                if let Some(d) = dst {
                    let sd = glsl_safe_ident(d);
                    let _ = writeln!(out, "{pad}{sd} = {call};");
                } else {
                    let _ = writeln!(out, "{pad}{call};");
                }
            }
            (AtomicOp::Add, _) => {
                let call = format!("atomicAdd({sbuf}[uint({idx})], uint({val}))");
                if let Some(d) = dst {
                    let sd = glsl_safe_ident(d);
                    let _ = writeln!(out, "{pad}{sd} = {call};");
                } else {
                    let _ = writeln!(out, "{pad}{call};");
                }
            }
        }
    }

    fn emit_expr_as(&self, expr: &BlockExpr, target: Option<ScalarType>) -> String {
        let raw = self.emit_expr(expr);
        match target {
            Some(ScalarType::I32) => format!("int({raw})"),
            Some(ScalarType::U8 | ScalarType::U32 | ScalarType::U64) => format!("uint({raw})"),
            _ => raw,
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Directly prints every BlockExpr variant to Vulkan GLSL 4.60."
    )]
    fn emit_expr(&self, expr: &BlockExpr) -> String {
        match expr {
            BlockExpr::IntLit(v, _) => format!("{v}"),
            BlockExpr::UIntLit(v, _) => format!("{v}u"),
            BlockExpr::FloatLit(v, _) => format_glsl_f32(*v),
            BlockExpr::BoolLit(b) => if *b { "true" } else { "false" }.to_owned(),
            BlockExpr::Var(name) => {
                let sname = glsl_safe_ident(name);
                if self.scalar_names.contains(name) {
                    format!("pc.{sname}")
                } else {
                    sname
                }
            }
            BlockExpr::Builtin(b) => match b {
                BlockBuiltin::BlockIdxX => "gl_WorkGroupID.x".to_owned(),
                BlockBuiltin::BlockIdxY => "gl_WorkGroupID.y".to_owned(),
                BlockBuiltin::BlockIdxZ => "gl_WorkGroupID.z".to_owned(),
                BlockBuiltin::ThreadIdxX => "gl_LocalInvocationID.x".to_owned(),
                BlockBuiltin::ThreadIdxY => "gl_LocalInvocationID.y".to_owned(),
                BlockBuiltin::ThreadIdxZ => "gl_LocalInvocationID.z".to_owned(),
                BlockBuiltin::BlockDimX => "gl_WorkGroupSize.x".to_owned(),
                BlockBuiltin::GridDimX => "gl_NumWorkGroups.x".to_owned(),
                BlockBuiltin::GridDimY => "gl_NumWorkGroups.y".to_owned(),
                BlockBuiltin::WarpId => if self.use_subgroups {
                    "gl_SubgroupID"
                } else {
                    "(gl_LocalInvocationID.x >> 5u)"
                }
                .to_owned(),
                BlockBuiltin::LaneId => if self.use_subgroups {
                    "gl_SubgroupInvocationID"
                } else {
                    "(gl_LocalInvocationID.x & 31u)"
                }
                .to_owned(),
            },
            BlockExpr::Cast { expr, to } => {
                let x = self.emit_expr(expr);
                match to {
                    ScalarType::U8
                    | ScalarType::Fp8E4m3
                    | ScalarType::U16
                    | ScalarType::U32
                    | ScalarType::U64 => {
                        format!("uint({x})")
                    }
                    ScalarType::I8 | ScalarType::I16 | ScalarType::I32 | ScalarType::I64 => {
                        format!("int({x})")
                    }
                    ScalarType::F32 | ScalarType::F64 => format!("float({x})"),
                    ScalarType::Bf16 => format!("f32_to_bf16({x})"),
                    ScalarType::F16 => format!("uint16_t({x})"),
                    ScalarType::Bool => format!("bool({x})"),
                }
            }
            BlockExpr::CodecConvert { op, expr } => {
                let x = self.emit_expr(expr);
                match op {
                    CodecConvertOp::Bf16ToF32 => format!("bf16_to_f32({x})"),
                    CodecConvertOp::F32ToBf16 => format!("f32_to_bf16({x})"),
                    CodecConvertOp::F16ToF32 => format!("unpackHalf2x16(uint({x})).x"),
                    CodecConvertOp::F32ToF16 => {
                        format!("uint16_t(packHalf2x16(vec2({x}, 0.0)))")
                    }
                    CodecConvertOp::E4m3ToF32 => format!("e4m3_to_f32(uint({x}))"),
                    CodecConvertOp::F32ToE4m3 => format!("f32_to_fp8_e4m3({x})"),
                    CodecConvertOp::E2m1NibbleToF32 => format!("E2M1_LUT[uint({x}) & 0xFu]"),
                    CodecConvertOp::F32ToE2m1Nibble => format!("f32_to_e2m1({x})"),
                    CodecConvertOp::Ue8m0ToF32 => format!("ue8m0_to_f32(uint({x}))"),
                    CodecConvertOp::F32BitsToU32 => format!("floatBitsToUint(float({x}))"),
                    CodecConvertOp::U32BitsToF32 => format!("uintBitsToFloat(uint({x}))"),
                    CodecConvertOp::F32ToOrderedU32 => {
                        format!("float_to_ordered_u32(float({x}))")
                    }
                }
            }
            BlockExpr::Unary { op, expr } => {
                let x = self.emit_expr(expr);
                match op {
                    BlockUnaryOp::Neg => format!("(-({x}))"),
                    BlockUnaryOp::Not => format!("(!({x}))"),
                    BlockUnaryOp::Abs => format!("abs({x})"),
                    BlockUnaryOp::Sqrt => format!("sqrt({x})"),
                    BlockUnaryOp::Rsqrt => format!("inversesqrt({x})"),
                    BlockUnaryOp::Exp => format!("exp({x})"),
                    BlockUnaryOp::FastExp2 => format!("exp2({x})"),
                    BlockUnaryOp::Log => format!("log({x})"),
                    BlockUnaryOp::Tanh => format!("tanh({x})"),
                    BlockUnaryOp::Sigmoid => format!("sigmoid_f32({x})"),
                    BlockUnaryOp::Silu => format!("silu_f32({x})"),
                    BlockUnaryOp::Floor => format!("floor({x})"),
                    BlockUnaryOp::Ceil => format!("ceil({x})"),
                    BlockUnaryOp::RoundEven => format!("roundEven({x})"),
                    BlockUnaryOp::Sin => format!("sin({x})"),
                    BlockUnaryOp::Cos => format!("cos({x})"),
                }
            }
            BlockExpr::Binary { op, lhs, rhs } => {
                let l = self.emit_expr(lhs);
                let r = self.emit_expr(rhs);
                match op {
                    BlockBinaryOp::Min => format!("min({l}, {r})"),
                    BlockBinaryOp::Max => format!("max({l}, {r})"),
                    BlockBinaryOp::Pow => format!("pow({l}, {r})"),
                    other => format!("({l} {} {r})", binary_op_token(*other)),
                }
            }
            BlockExpr::Fma { a, b, c } => format!(
                "fma({}, {}, {})",
                self.emit_expr(a),
                self.emit_expr(b),
                self.emit_expr(c)
            ),
            BlockExpr::Dot4I8 { a, b, acc } => format!(
                "dot4_i8(int({}), int({}), int({}))",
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
            BlockExpr::Load {
                buf,
                elem_ty,
                index,
                ..
            } => {
                let sbuf = glsl_safe_ident(buf);
                let idx = self.emit_expr(index);
                if self.atomic_f32_bufs.contains(buf) {
                    format!("uintBitsToFloat({sbuf}[uint({idx})])")
                } else {
                    match elem_ty {
                        ScalarType::U8 => format!("uint({sbuf}[uint({idx})])"),
                        ScalarType::I8 => format!("int({sbuf}[uint({idx})])"),
                        _ => format!("{sbuf}[uint({idx})]"),
                    }
                }
            }
            BlockExpr::VecLoad(vl) => {
                let sbuf = glsl_safe_ident(&vl.buf);
                let idx = self.emit_expr(&vl.index);
                if matches!(vl.lanes, 2 | 4) {
                    let vty = glsl_vec_type(vl.elem_ty, vl.lanes);
                    let elem_cast = |e: String| match vl.elem_ty {
                        ScalarType::U8
                        | ScalarType::Fp8E4m3
                        | ScalarType::U16
                        | ScalarType::U32
                        | ScalarType::U64
                        | ScalarType::Bf16
                        | ScalarType::F16 => {
                            format!("uint({e})")
                        }
                        ScalarType::I8 | ScalarType::I16 | ScalarType::I32 | ScalarType::I64 => {
                            format!("int({e})")
                        }
                        ScalarType::F32 | ScalarType::F64 => format!("float({e})"),
                        ScalarType::Bool => e,
                    };
                    let elems: Vec<String> = (0..vl.lanes)
                        .map(|i| elem_cast(format!("{sbuf}[uint({idx}) + {i}u]")))
                        .collect();
                    format!("{vty}({})", elems.join(", "))
                } else {
                    format!("{sbuf}[uint({idx})]")
                }
            }
            BlockExpr::VecExtract { vec, elem_ty, lane } => {
                let v = self.emit_expr(vec);
                let comp = match *lane {
                    0 => "x",
                    1 => "y",
                    2 => "z",
                    _ => "w",
                };
                if matches!(elem_ty, ScalarType::Bf16 | ScalarType::F16) {
                    format!("uint16_t(({v}).{comp})")
                } else {
                    format!("(({v}).{comp})")
                }
            }
            BlockExpr::QuantRead(q) => self.emit_quant_read(q),
            BlockExpr::WarpShuffleXor { value, mask } => format!(
                "subgroupShuffleXor({}, uint({}))",
                self.emit_expr(value),
                self.emit_expr(mask)
            ),
            BlockExpr::WarpReduce { op, value } => {
                let fn_name = match op {
                    BlockReduceOp::Sum => "subgroupAdd",
                    BlockReduceOp::Max => "subgroupMax",
                    BlockReduceOp::Min => "subgroupMin",
                };
                format!("{fn_name}({})", self.emit_expr(value))
            }
        }
    }

    fn emit_quant_read(&self, q: &BlockQuantAccess) -> String {
        let sdata = glsl_safe_ident(&q.data_buf);
        let sscale = glsl_safe_ident(&q.scale_buf);
        let dbase = self.emit_expr(&q.data_base);
        let sbase = self.emit_expr(&q.scale_base);
        let bi = self.emit_expr(&q.block_index);
        let nb = self.emit_expr(&q.n_blocks);
        let eib = self.emit_expr(&q.elem_in_block);
        let byte_idx = format!("uint({dbase}) + uint({bi}) * 8u + (uint({eib}) >> 1u)");
        let shift = format!("((uint({eib}) & 1u) << 2u)");
        let nib = format!("((uint({sdata}[{byte_idx}]) >> {shift}) & 0xFu)");
        let sc = format!("e4m3_to_f32(uint({sscale}[uint({sbase}) + uint({bi})]))");
        let full_sc = match &q.outer_scale {
            Some(os) => format!("({sc} * ({}))", self.emit_expr(os)),
            None => sc,
        };
        let val = format!("(E2M1_LUT[{nib}] * {full_sc})");
        if q.predicated {
            format!("((uint({bi}) < uint({nb})) ? {val} : 0.0)")
        } else {
            val
        }
    }
}

fn emit_vulkan_sync(out: &mut String, op: &SyncOp, pad: &str) {
    let mem = match op.synthesized.vulkan_mem {
        VulkanMemoryBarrier::None => "",
        VulkanMemoryBarrier::Shared => "memoryBarrierShared(); ",
        VulkanMemoryBarrier::Buffer => "memoryBarrierBuffer(); ",
        VulkanMemoryBarrier::Group => "groupMemoryBarrier(); ",
    };
    let exec = if matches!(op.kind, SyncKind::MemOnly) {
        ""
    } else {
        "barrier();"
    };
    let line = format!("{mem}{exec}");
    if !line.is_empty() {
        let _ = writeln!(out, "{pad}{}", line.trim_end());
    }
}

fn glsl_swizzle_offset(swizzle: SwizzleMode, row: &str, col: &str, stride: &str) -> String {
    match swizzle {
        SwizzleMode::None => format!("({row} * {stride} + {col})"),
        SwizzleMode::Xor { bits, base, shift } => {
            let mask = (1u32 << bits) - 1;
            format!("(({row} * {stride} + {col}) ^ ((({row} >> {base}u) & {mask}u) << {shift}u))")
        }
    }
}

fn glsl_safe_ident(name: &str) -> String {
    match name {
        "packed" => "packed_buf".to_owned(),
        "out" => "out_buf".to_owned(),
        "in" => "in_buf".to_owned(),
        "input" => "input_buf".to_owned(),
        "output" => "output_buf".to_owned(),
        "filter" => "filter_buf".to_owned(),
        "shared" => "shared_buf".to_owned(),
        "buffer" => "buf_data".to_owned(),
        "sample" => "sample_buf".to_owned(),
        "active" => "active_v".to_owned(),
        "common" => "common_v".to_owned(),
        "half" => "half_v".to_owned(),
        "short" => "short_v".to_owned(),
        "long" => "long_v".to_owned(),
        "sampler" | "texture" | "patch" | "resource" | "superp" | "fixed" | "inout" | "uniform"
        | "varying" | "attribute" | "centroid" | "flat" | "smooth" | "noperspective"
        | "invariant" | "precision" | "lowp" | "mediump" | "highp" | "pc" => format!("{name}_v"),
        other => other.replace("__", "_t_"),
    }
}

const fn glsl_buf_type(enc: QuantEncoding) -> &'static str {
    match enc {
        QuantEncoding::Bf16 | QuantEncoding::F16 | QuantEncoding::U16 => "uint16_t",
        QuantEncoding::F32 => "float",
        QuantEncoding::I32 => "int",
        QuantEncoding::U32 => "uint",
        QuantEncoding::Int8 => "int8_t",
        _ => "uint8_t",
    }
}

const fn glsl_abi_scalar_type(enc: QuantEncoding) -> &'static str {
    match enc {
        QuantEncoding::F32 | QuantEncoding::F64 => "float",
        QuantEncoding::I32 => "int",
        _ => "uint",
    }
}

fn format_glsl_init_lit(v: f64, ty: ScalarType) -> String {
    match ty {
        ScalarType::Bool => if v == 0.0 { "false" } else { "true" }.to_owned(),
        ScalarType::F16 => format!("uint16_t({}u)", crate::dsl::scalar_codec::f64_to_f16(v)),
        ScalarType::Bf16 => format!("uint16_t({}u)", crate::dsl::scalar_codec::f64_to_bf16(v)),
        ScalarType::F32 | ScalarType::F64 => format!("{v:.9}"),
        ScalarType::I8 | ScalarType::I16 | ScalarType::I32 | ScalarType::I64 => {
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

const fn glsl_scalar_type(ty: ScalarType) -> &'static str {
    match ty {
        ScalarType::Bool => "bool",
        ScalarType::I8 | ScalarType::I16 | ScalarType::I32 | ScalarType::I64 => "int",
        ScalarType::U8
        | ScalarType::Fp8E4m3
        | ScalarType::U16
        | ScalarType::U32
        | ScalarType::U64 => "uint",
        ScalarType::Bf16 | ScalarType::F16 => "uint16_t",
        ScalarType::F32 | ScalarType::F64 => "float",
    }
}

const fn glsl_vec_type(elem: ScalarType, lanes: u8) -> &'static str {
    match (elem, lanes) {
        (ScalarType::F32 | ScalarType::F64, 2) => "vec2",
        (ScalarType::F32 | ScalarType::F64, 4) => "vec4",
        (ScalarType::I8 | ScalarType::I16 | ScalarType::I32 | ScalarType::I64, 2) => "ivec2",
        (ScalarType::I8 | ScalarType::I16 | ScalarType::I32 | ScalarType::I64, 4) => "ivec4",
        (
            ScalarType::U8
            | ScalarType::Fp8E4m3
            | ScalarType::U16
            | ScalarType::U32
            | ScalarType::U64
            | ScalarType::Bf16
            | ScalarType::F16,
            2,
        ) => "uvec2",
        (
            ScalarType::U8
            | ScalarType::Fp8E4m3
            | ScalarType::U16
            | ScalarType::U32
            | ScalarType::U64
            | ScalarType::Bf16
            | ScalarType::F16,
            4,
        ) => "uvec4",
        _ => glsl_scalar_type(elem),
    }
}

const fn glsl_block_type(ty: BlockType) -> &'static str {
    match ty {
        BlockType::Scalar(s)
        | BlockType::Array { elem: s, .. }
        | BlockType::TileFragment { elem: s, .. } => glsl_scalar_type(s),
        BlockType::Vector { elem, lanes } => glsl_vec_type(elem, lanes),
    }
}

const fn scalar_of(ty: BlockType) -> Option<ScalarType> {
    match ty {
        BlockType::Scalar(s) => Some(s),
        _ => None,
    }
}

const fn binary_op_token(op: BlockBinaryOp) -> &'static str {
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

fn format_glsl_f32(v: f64) -> String {
    if v.is_infinite() {
        return if v.is_sign_negative() {
            "-3.402823466e38".to_owned()
        } else {
            "3.402823466e38".to_owned()
        };
    }
    if v != 0.0 && (v.abs() >= 1e12 || v.abs() < 1e-6) {
        return format!("{v:e}");
    }
    let s = format!("{v}");
    if s.contains('.') || s.contains('e') || s.contains('E') {
        s
    } else {
        format!("{s}.0")
    }
}
