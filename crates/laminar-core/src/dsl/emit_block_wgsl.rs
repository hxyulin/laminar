//! WebGPU WGSL 1.0 compute shader printer for [`crate::dsl::block_ir::BlockKernel`].
//!
//! Lowers any 4-pass-verified `BlockIr` kernel into portable WebGPU WGSL 1.0 compute shaders
//! requiring **zero** optional WGSL extensions (`shader-f16` / `subgroups` not required), using
//! core `f32`/`u32`/`i32` arithmetic, `unpack2x16float`/`pack2x16float`, `@group(0)` storage &
//! uniform bindings, and portable `var<workgroup>` tree reductions.

use std::{collections::BTreeSet, fmt::Write as _};

use crate::dsl::{
    abi::KernelAbiParam,
    block_ir::{
        AtomicOp, BlockBinaryOp, BlockBuiltin, BlockExpr, BlockKernel, BlockReduceOp, BlockStmt,
        BlockType, BlockUnaryOp, CodecConvertOp, CopyTileOp, ForStep, FragStoreOp, LaneStmt,
        MemSpace, MmaAccumOp, MmaTailGuard, MmaTileOp, ScalarType, SwizzleMode, SyncScope,
        TileMmaCompute,
    },
    spec::QuantEncoding,
};

/// Canonical portable WGSL 1.0 codec & activation helpers (zero optional extensions).
pub const WGSL_CANONICAL_HELPERS: &str = r"
// BEGIN_WGSL_CANONICAL_HELPERS
const LAM_E2M1_LUT: array<f32, 16> = array<f32, 16>(
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
   -0.0,-0.5,-1.0,-1.5,-2.0,-3.0,-4.0,-6.0
);

fn wgsl_bf16_to_f32(b: u32) -> f32 {
    return bitcast<f32>((b & 0xFFFFu) << 16u);
}

fn wgsl_f32_to_bf16(v: f32) -> u32 {
    let u: u32 = bitcast<u32>(v);
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) {
        return ((u >> 16u) | 0x0040u) & 0xFFFFu;
    }
    let lsb: u32 = (u >> 16u) & 1u;
    return ((u + 0x7FFFu + lsb) >> 16u) & 0xFFFFu;
}

fn wgsl_f16_bits_to_f32(bits: u32) -> f32 {
    return unpack2x16float(bits & 0xFFFFu).x;
}

fn wgsl_f32_to_f16_bits(v: f32) -> u32 {
    return pack2x16float(vec2<f32>(v, 0.0)) & 0xFFFFu;
}

fn wgsl_e4m3_to_f32(bits: u32) -> f32 {
    let sign: u32 = (bits >> 7u) & 1u;
    let exp_v: u32 = (bits >> 3u) & 0xFu;
    let mant: u32 = bits & 0x7u;
    var val: f32;
    if (exp_v == 0u) {
        val = f32(mant) * (1.0 / 512.0);
    } else if (exp_v == 15u && mant == 7u) {
        val = bitcast<f32>(0x7FC00000u);
    } else {
        val = bitcast<f32>(((exp_v + 120u) << 23u) | (mant << 20u));
    }
    return select(val, -val, sign != 0u);
}

fn wgsl_f32_to_e4m3(v: f32) -> u32 {
    let sign: u32 = select(0u, 0x80u, v < 0.0);
    let a: f32 = clamp(abs(v), 0.0, 448.0);
    if (a == 0.0) { return sign; }
    if (a < 0.015625) {
        let sm: u32 = u32(round(a * 512.0));
        if (sm == 0u) { return sign; }
        if (sm >= 8u) { return sign | (1u << 3u); }
        return sign | sm;
    }
    let u: u32 = bitcast<u32>(a);
    let exp_unbiased: i32 = i32((u >> 23u) & 0xFFu) - 127;
    var exp_biased: i32 = exp_unbiased + 7;
    let mant23: u32 = u & 0x7FFFFFu;
    var mant3: u32 = mant23 >> 20u;
    let rem: u32 = mant23 & 0xFFFFFu;
    if (rem > 0x80000u || (rem == 0x80000u && (mant3 & 1u) != 0u)) {
        mant3 += 1u;
        if (mant3 >= 8u) {
            mant3 = 0u;
            exp_biased += 1;
        }
    }
    if (exp_biased >= 15) {
        exp_biased = 15;
        if (mant3 > 6u) { mant3 = 6u; }
    }
    return sign | (u32(exp_biased) << 3u) | mant3;
}

fn wgsl_e2m1_decode(code: u32) -> f32 {
    return LAM_E2M1_LUT[code & 0xFu];
}

fn wgsl_f32_to_e2m1(v: f32) -> u32 {
    let sign: u32 = select(0u, 8u, v < 0.0);
    let a: f32 = min(abs(v), 6.0);
    var code: u32 = 7u;
    if (a < 0.25) { code = 0u; }
    else if (a < 0.75) { code = 1u; }
    else if (a < 1.25) { code = 2u; }
    else if (a < 1.75) { code = 3u; }
    else if (a < 2.50) { code = 4u; }
    else if (a < 3.50) { code = 5u; }
    else if (a < 5.00) { code = 6u; }
    return sign | code;
}

fn wgsl_ue8m0_to_f32(bits: u32) -> f32 {
    let u: u32 = select((bits & 0xFFu) << 23u, 0x00400000u, (bits & 0xFFu) == 0u);
    return bitcast<f32>(u);
}

fn wgsl_sigmoid(x: f32) -> f32 {
    return 1.0 / (1.0 + exp(-x));
}

fn wgsl_silu(x: f32) -> f32 {
    return x * wgsl_sigmoid(x);
}

fn wgsl_float_to_ordered_u32(v: f32) -> u32 {
    let u: u32 = bitcast<u32>(v);
    let mask: u32 = select(0x80000000u, 0xFFFFFFFFu, (u & 0x80000000u) != 0u);
    return u ^ mask;
}

fn wgsl_dot4_i8(a: i32, b: i32, acc: i32) -> i32 {
    let s0: i32 = extractBits(a, 0u, 8u) * extractBits(b, 0u, 8u);
    let s1: i32 = extractBits(a, 8u, 8u) * extractBits(b, 8u, 8u);
    let s2: i32 = extractBits(a, 16u, 8u) * extractBits(b, 16u, 8u);
    let s3: i32 = extractBits(a, 24u, 8u) * extractBits(b, 24u, 8u);
    return acc + s0 + s1 + s2 + s3;
}
// END_WGSL_CANONICAL_HELPERS
";

/// Emits a verified [`BlockKernel`] as a complete WebGPU WGSL 1.0 `@compute` module into `out`.
///
/// Buffer parameters bind sequentially to `@group(0) @binding(0..N-1)`; scalar parameters pack
/// into a 16-byte-aligned `@group(0) @binding(N) var<uniform> params: Params` struct.
///
/// Returns `(launch_grid, launch_block)`.
#[expect(
    clippy::too_many_lines,
    reason = "Emits WGSL 1.0 bindings, workgroup arrays, static LUT init, and compute entry point."
)]
pub fn emit_block_kernel_wgsl(out: &mut String, kernel: &BlockKernel) -> ([u32; 3], [u32; 3]) {
    let threads = kernel.launch.block_dim[0].clamp(1, 256);
    let mut atomic_int_bufs = BTreeSet::new();
    let mut atomic_float_bufs = BTreeSet::new();
    scan_wgsl_atomic_block_stmts(&kernel.body, &mut atomic_int_bufs, &mut atomic_float_bufs);

    let _ = writeln!(
        out,
        "// Lowered via Laminar BlockIr -> WebGPU WGSL 1.0 (4-pass verified, zero extensions)\n"
    );

    let mut binding_idx: u32 = 0;
    let mut scalar_params: Vec<(String, &'static str)> = Vec::new();
    let mut scalar_names: Vec<String> = Vec::new();

    for param in &kernel.abi.params {
        match param {
            KernelAbiParam::Buffer(arg) => {
                let is_atomic =
                    atomic_int_bufs.contains(&arg.name) || atomic_float_bufs.contains(&arg.name);
                let access = if arg.read_only && !is_atomic {
                    "read"
                } else {
                    "read_write"
                };
                let sname = wgsl_safe_ident(&arg.name);
                let ty = if is_atomic {
                    "atomic<u32>"
                } else {
                    wgsl_storage_ty(arg.encoding)
                };
                let _ = writeln!(
                    out,
                    "@group(0) @binding({binding_idx}) var<storage, {access}> {sname}: array<{ty}>;"
                );
                binding_idx += 1;
            }
            KernelAbiParam::Scalar(s) => {
                let sname = wgsl_safe_ident(&s.name);
                let ty = wgsl_uniform_ty(s.encoding);
                scalar_params.push((sname.clone(), ty));
                scalar_names.push(s.name.clone());
            }
        }
    }

    if !scalar_params.is_empty() {
        out.push_str("\nstruct Params {\n");
        for (sname, ty) in &scalar_params {
            let _ = writeln!(out, "    {sname}: {ty},");
        }
        // Pad uniform struct to a multiple of 16 bytes for WebGPU minUniformBufferOffsetAlignment.
        let rem = scalar_params.len() % 4;
        if rem != 0 {
            for p in 0..(4 - rem) {
                let _ = writeln!(out, "    _pad{p}: u32,");
            }
        }
        out.push_str("};\n");
        let _ = writeln!(
            out,
            "@group(0) @binding({binding_idx}) var<uniform> params: Params;"
        );
    }

    let mut has_shared_inits = false;
    for sh in &kernel.shared_allocs {
        let ty = if atomic_int_bufs.contains(&sh.name) || atomic_float_bufs.contains(&sh.name) {
            "atomic<u32>"
        } else {
            wgsl_block_scalar_ty(sh.elem_ty)
        };
        let _ = writeln!(
            out,
            "var<workgroup> {}: array<{ty}, {}>;",
            wgsl_safe_ident(&sh.name),
            sh.count
        );
        if sh.init_values.is_some() {
            has_shared_inits = true;
        }
    }

    let _ = writeln!(
        out,
        "\n@compute @workgroup_size({threads}, 1, 1)\n\
         fn {}(\n\
         \x20   @builtin(workgroup_id) _wg_id: vec3<u32>,\n\
         \x20   @builtin(local_invocation_id) _lid: vec3<u32>,\n\
         \x20   @builtin(num_workgroups) _num_wg: vec3<u32>,\n\
         ) {{",
        wgsl_safe_ident(&kernel.name)
    );

    if has_shared_inits {
        for sh in &kernel.shared_allocs {
            if let Some(vals) = &sh.init_values {
                let sname = wgsl_safe_ident(&sh.name);
                let wty = wgsl_block_scalar_ty(sh.elem_ty);
                let lits: Vec<String> = vals
                    .iter()
                    .map(|&v| format_wgsl_init_lit(v, sh.elem_ty))
                    .collect();
                let _ = writeln!(
                    out,
                    "    {{\n        let _lam_init_{sname} = array<{wty}, {}>({});\n\
                     \x20       for (var _lam_i: u32 = _lid.x; _lam_i < {}u; _lam_i += {threads}u) {{\n\
                     \x20           {sname}[_lam_i] = _lam_init_{sname}[_lam_i];\n\
                     \x20       }}\n    }}",
                    vals.len(),
                    lits.join(", "),
                    vals.len()
                );
            }
        }
        let _ = writeln!(out, "    workgroupBarrier();");
    }

    let ctx = WgslPrinter {
        threads,
        scalar_names,
        atomic_u32_bufs: atomic_int_bufs,
        atomic_f32_bufs: atomic_float_bufs,
    };
    for stmt in &kernel.body {
        ctx.emit_block_stmt(out, stmt, "    ");
    }
    out.push_str("}\n");

    (kernel.launch.default_grid, [threads, 1, 1])
}

fn scan_wgsl_atomic_block_stmts(
    stmts: &[BlockStmt],
    u32_bufs: &mut BTreeSet<String>,
    f32_bufs: &mut BTreeSet<String>,
) {
    for stmt in stmts {
        match stmt {
            BlockStmt::AtomicRmw { buf, elem_ty, .. } => {
                if *elem_ty == ScalarType::F32 {
                    f32_bufs.insert(buf.clone());
                } else {
                    u32_bufs.insert(buf.clone());
                }
            }
            BlockStmt::UniformIf {
                then_body,
                else_body,
                ..
            }
            | BlockStmt::ComptimeIf {
                then_body,
                else_body,
                ..
            } => {
                scan_wgsl_atomic_block_stmts(then_body, u32_bufs, f32_bufs);
                scan_wgsl_atomic_block_stmts(else_body, u32_bufs, f32_bufs);
            }
            BlockStmt::UniformFor { body, .. } | BlockStmt::ComptimeFor { body, .. } => {
                scan_wgsl_atomic_block_stmts(body, u32_bufs, f32_bufs);
            }
            BlockStmt::LanePredicated { body, .. } | BlockStmt::LaneFor { body, .. } => {
                scan_wgsl_atomic_lane_stmts(body, u32_bufs, f32_bufs);
            }
            BlockStmt::LaneIf {
                then_body,
                else_body,
                ..
            } => {
                scan_wgsl_atomic_lane_stmts(then_body, u32_bufs, f32_bufs);
                scan_wgsl_atomic_lane_stmts(else_body, u32_bufs, f32_bufs);
            }
            BlockStmt::MmaTile(mma) => {
                scan_wgsl_atomic_block_stmts(&mma.fast_body, u32_bufs, f32_bufs);
                if let MmaTailGuard::UniformGuarded { tail_fallback, .. } = &mma.tail_guard {
                    scan_wgsl_atomic_block_stmts(tail_fallback, u32_bufs, f32_bufs);
                }
            }
            BlockStmt::FragStore(fs) => {
                if let Some(MmaTailGuard::UniformGuarded { tail_fallback, .. }) = &fs.guard {
                    scan_wgsl_atomic_block_stmts(tail_fallback, u32_bufs, f32_bufs);
                }
            }
            _ => {}
        }
    }
}

fn scan_wgsl_atomic_lane_stmts(
    stmts: &[LaneStmt],
    u32_bufs: &mut BTreeSet<String>,
    f32_bufs: &mut BTreeSet<String>,
) {
    for stmt in stmts {
        match stmt {
            LaneStmt::AtomicRmw { buf, elem_ty, .. } => {
                if *elem_ty == ScalarType::F32 {
                    f32_bufs.insert(buf.clone());
                } else {
                    u32_bufs.insert(buf.clone());
                }
            }
            LaneStmt::If {
                then_body,
                else_body,
                ..
            }
            | LaneStmt::ComptimeIf {
                then_body,
                else_body,
                ..
            } => {
                scan_wgsl_atomic_lane_stmts(then_body, u32_bufs, f32_bufs);
                scan_wgsl_atomic_lane_stmts(else_body, u32_bufs, f32_bufs);
            }
            LaneStmt::For { body, .. } | LaneStmt::ComptimeFor { body, .. } => {
                scan_wgsl_atomic_lane_stmts(body, u32_bufs, f32_bufs);
            }
            _ => {}
        }
    }
}

struct WgslPrinter {
    threads: u32,
    scalar_names: Vec<String>,
    atomic_u32_bufs: BTreeSet<String>,
    atomic_f32_bufs: BTreeSet<String>,
}

impl WgslPrinter {
    fn is_uniform_param(&self, name: &str) -> bool {
        self.scalar_names.iter().any(|s| s == name)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Formats all BlockIr scalar expressions into portable WGSL 1.0."
    )]
    fn emit_expr(&self, expr: &BlockExpr) -> String {
        match expr {
            BlockExpr::BoolLit(b) => if *b { "true" } else { "false" }.to_owned(),
            BlockExpr::IntLit(v, _) => format!("{v}i"),
            BlockExpr::UIntLit(v, _) => format!("{v}u"),
            BlockExpr::FloatLit(v, _) => format!("f32({:.9e})", *v as f32),
            BlockExpr::Var(n) => {
                let safe = wgsl_safe_ident(n);
                if self.is_uniform_param(n) {
                    format!("params.{safe}")
                } else {
                    safe
                }
            }
            BlockExpr::Builtin(b) => match b {
                BlockBuiltin::BlockIdxX => "_wg_id.x".to_owned(),
                BlockBuiltin::BlockIdxY => "_wg_id.y".to_owned(),
                BlockBuiltin::BlockIdxZ => "_wg_id.z".to_owned(),
                BlockBuiltin::ThreadIdxX => "_lid.x".to_owned(),
                BlockBuiltin::ThreadIdxY => "_lid.y".to_owned(),
                BlockBuiltin::ThreadIdxZ => "_lid.z".to_owned(),
                BlockBuiltin::BlockDimX => format!("{}u", self.threads),
                BlockBuiltin::GridDimX => "_num_wg.x".to_owned(),
                BlockBuiltin::GridDimY => "_num_wg.y".to_owned(),
                BlockBuiltin::WarpId => "(_lid.x >> 5u)".to_owned(),
                BlockBuiltin::LaneId => "(_lid.x & 31u)".to_owned(),
            },
            BlockExpr::Load { buf, index, .. } => {
                let sbuf = wgsl_safe_ident(buf);
                let idx = self.emit_expr(index);
                if self.atomic_f32_bufs.contains(buf) {
                    format!("bitcast<f32>(atomicLoad(&{sbuf}[u32({idx})]))")
                } else if self.atomic_u32_bufs.contains(buf) {
                    format!("atomicLoad(&{sbuf}[u32({idx})])")
                } else {
                    format!("{sbuf}[u32({idx})]")
                }
            }
            // Storage buffers hold one element per word, so a vector load is `lanes` reads.
            BlockExpr::VecLoad(vl) => {
                let ty = wgsl_block_scalar_ty(vl.elem_ty);
                let buf = wgsl_safe_ident(&vl.buf);
                let index = self.emit_expr(&vl.index);
                let lanes: Vec<String> = (0..vl.lanes)
                    .map(|i| format!("{ty}({buf}[u32({index}) + {i}u])"))
                    .collect();
                format!("vec{}<{ty}>({})", vl.lanes, lanes.join(", "))
            }
            BlockExpr::VecExtract { vec, lane, .. } => {
                format!("({})[{lane}]", self.emit_expr(vec))
            }
            BlockExpr::Unary { op, expr } => {
                let x = self.emit_expr(expr);
                match op {
                    BlockUnaryOp::Neg => format!("(-({x}))"),
                    BlockUnaryOp::Not => format!("(!({x}))"),
                    BlockUnaryOp::Abs => format!("abs(f32({x}))"),
                    BlockUnaryOp::Sqrt => format!("sqrt(f32({x}))"),
                    BlockUnaryOp::Rsqrt => format!("inverseSqrt(f32({x}))"),
                    BlockUnaryOp::Exp => format!("exp(f32({x}))"),
                    BlockUnaryOp::FastExp2 => format!("exp2(f32({x}))"),
                    BlockUnaryOp::Log => format!("log(f32({x}))"),
                    BlockUnaryOp::Tanh => format!("tanh(f32({x}))"),
                    BlockUnaryOp::Sigmoid => format!("wgsl_sigmoid(f32({x}))"),
                    BlockUnaryOp::Silu => format!("wgsl_silu(f32({x}))"),
                    BlockUnaryOp::Floor => format!("floor(f32({x}))"),
                    BlockUnaryOp::Ceil => format!("ceil(f32({x}))"),
                    BlockUnaryOp::RoundEven => format!("round(f32({x}))"),
                    BlockUnaryOp::Sin => format!("sin(f32({x}))"),
                    BlockUnaryOp::Cos => format!("cos(f32({x}))"),
                }
            }
            BlockExpr::Binary { op, lhs, rhs } => {
                let l = self.emit_expr(lhs);
                let r = self.emit_expr(rhs);
                match op {
                    BlockBinaryOp::Min => format!("min(f32({l}), f32({r}))"),
                    BlockBinaryOp::Max => format!("max(f32({l}), f32({r}))"),
                    BlockBinaryOp::Pow => format!("pow(f32({l}), f32({r}))"),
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
                "fma(f32({}), f32({}), f32({}))",
                self.emit_expr(a),
                self.emit_expr(b),
                self.emit_expr(c)
            ),
            BlockExpr::Dot4I8 { a, b, acc } => format!(
                "wgsl_dot4_i8(i32({}), i32({}), i32({}))",
                self.emit_expr(a),
                self.emit_expr(b),
                self.emit_expr(acc)
            ),
            BlockExpr::Select {
                cond,
                then_val,
                else_val,
            } => format!(
                "select(({}), ({}), ({}))",
                self.emit_expr(else_val),
                self.emit_expr(then_val),
                self.emit_expr(cond)
            ),
            BlockExpr::Cast { expr, to } => {
                format!("{}({})", wgsl_block_scalar_ty(*to), self.emit_expr(expr))
            }
            BlockExpr::CodecConvert { op, expr } => {
                let x = self.emit_expr(expr);
                match op {
                    CodecConvertOp::Bf16ToF32 => format!("wgsl_bf16_to_f32(u32({x}))"),
                    CodecConvertOp::F32ToBf16 => format!("wgsl_f32_to_bf16(f32({x}))"),
                    CodecConvertOp::F16ToF32 => format!("wgsl_f16_bits_to_f32(u32({x}))"),
                    CodecConvertOp::F32ToF16 => format!("wgsl_f32_to_f16_bits(f32({x}))"),
                    CodecConvertOp::E4m3ToF32 => format!("wgsl_e4m3_to_f32(u32({x}))"),
                    CodecConvertOp::F32ToE4m3 => format!("wgsl_f32_to_e4m3(f32({x}))"),
                    CodecConvertOp::E2m1NibbleToF32 => format!("wgsl_e2m1_decode(u32({x}))"),
                    CodecConvertOp::F32ToE2m1Nibble => format!("wgsl_f32_to_e2m1(f32({x}))"),
                    CodecConvertOp::Ue8m0ToF32 => format!("wgsl_ue8m0_to_f32(u32({x}))"),
                    CodecConvertOp::F32BitsToU32 => format!("bitcast<u32>(f32({x}))"),
                    CodecConvertOp::U32BitsToF32 => format!("bitcast<f32>(u32({x}))"),
                    CodecConvertOp::F32ToOrderedU32 => {
                        format!("wgsl_float_to_ordered_u32(f32({x}))")
                    }
                }
            }
            _ => "0.0".to_owned(),
        }
    }

    fn emit_lane_stmt(&self, out: &mut String, stmt: &LaneStmt, ind: &str) {
        match stmt {
            LaneStmt::Let { name, ty, expr } => {
                let ty_s = match ty {
                    BlockType::Scalar(s) => wgsl_block_scalar_ty(*s).to_owned(),
                    BlockType::Vector { elem, lanes } => {
                        format!("vec{lanes}<{}>", wgsl_block_scalar_ty(*elem))
                    }
                    BlockType::Array { .. } | BlockType::TileFragment { .. } => "f32".to_owned(),
                };
                let _ = writeln!(
                    out,
                    "{ind}var {}: {ty_s} = {};",
                    wgsl_safe_ident(name),
                    self.emit_expr(expr)
                );
            }
            LaneStmt::LocalArray { name, elem_ty, len } => {
                let _ = writeln!(
                    out,
                    "{ind}var {}: array<{}, {len}>;",
                    wgsl_safe_ident(name),
                    wgsl_block_scalar_ty(*elem_ty)
                );
            }
            LaneStmt::Assign { name, expr } => {
                let _ = writeln!(
                    out,
                    "{ind}{} = {};",
                    wgsl_safe_ident(name),
                    self.emit_expr(expr)
                );
            }
            LaneStmt::Store {
                buf, index, value, ..
            } => {
                self.emit_scalar_store(out, buf, index, value, ind);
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
                self.emit_atomic_rmw(out, dst.as_deref(), buf, *elem_ty, index, value, *op, ind);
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
                let ty_s = wgsl_block_scalar_ty(*ty);
                let svar = wgsl_safe_ident(var);
                let (cmp, inc) = match step {
                    ForStep::Add(s) => ("<", format!("{svar} += {}", self.emit_expr(s))),
                    ForStep::Shr(sh) => (">", format!("{svar} >>= {sh}u")),
                };
                let _ = writeln!(
                    out,
                    "{ind}for (var {svar}: {ty_s} = {}; {svar} {cmp} {}; {inc}) {{",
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

    fn emit_scalar_store(
        &self,
        out: &mut String,
        buf: &str,
        index: &BlockExpr,
        value: &BlockExpr,
        ind: &str,
    ) {
        let sbuf = wgsl_safe_ident(buf);
        let idx = self.emit_expr(index);
        let val = self.emit_expr(value);
        if self.atomic_f32_bufs.contains(buf) {
            let _ = writeln!(
                out,
                "{ind}atomicStore(&{sbuf}[u32({idx})], bitcast<u32>(f32({val})));"
            );
        } else if self.atomic_u32_bufs.contains(buf) {
            let _ = writeln!(out, "{ind}atomicStore(&{sbuf}[u32({idx})], u32({val}));");
        } else {
            let _ = writeln!(out, "{ind}{sbuf}[u32({idx})] = {val};");
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Emits WGSL 1.0 atomicAdd or atomicCompareExchangeWeak CAS loop for BlockStmt/LaneStmt."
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
        ind: &str,
    ) {
        let sbuf = wgsl_safe_ident(buf);
        let idx = self.emit_expr(index);
        let val = self.emit_expr(value);
        match (op, elem_ty) {
            (AtomicOp::Add, ScalarType::F32) => {
                let _ = writeln!(out, "{ind}{{");
                let _ = writeln!(out, "{ind}    let _lam_aidx: u32 = u32({idx});");
                let _ = writeln!(out, "{ind}    let _lam_aval: f32 = f32({val});");
                let _ = writeln!(
                    out,
                    "{ind}    var _lam_exp: u32 = atomicLoad(&{sbuf}[_lam_aidx]);"
                );
                let _ = writeln!(out, "{ind}    loop {{");
                let _ = writeln!(
                    out,
                    "{ind}        let _lam_des: u32 = bitcast<u32>(bitcast<f32>(_lam_exp) + _lam_aval);"
                );
                let _ = writeln!(
                    out,
                    "{ind}        let _lam_res = atomicCompareExchangeWeak(&{sbuf}[_lam_aidx], _lam_exp, _lam_des);"
                );
                let _ = writeln!(out, "{ind}        if (_lam_res.exchanged) {{");
                if let Some(d) = dst {
                    let sd = wgsl_safe_ident(d);
                    let _ = writeln!(out, "{ind}            {sd} = bitcast<f32>(_lam_exp);");
                }
                let _ = writeln!(out, "{ind}            break;");
                let _ = writeln!(out, "{ind}        }}");
                let _ = writeln!(out, "{ind}        _lam_exp = _lam_res.old_value;");
                let _ = writeln!(out, "{ind}    }}");
                let _ = writeln!(out, "{ind}}}");
            }
            (AtomicOp::Add, _) => {
                let call = format!("atomicAdd(&{sbuf}[u32({idx})], u32({val}))");
                if let Some(d) = dst {
                    let sd = wgsl_safe_ident(d);
                    let _ = writeln!(out, "{ind}{sd} = {call};");
                } else {
                    let _ = writeln!(out, "{ind}_ = {call};");
                }
            }
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Formats all CTA-level BlockIr statements including workgroup reductions into WGSL 1.0."
    )]
    fn emit_block_stmt(&self, out: &mut String, stmt: &BlockStmt, ind: &str) {
        match stmt {
            BlockStmt::Let { name, ty, expr } => {
                let ty_s = match ty {
                    BlockType::Scalar(s) => wgsl_block_scalar_ty(*s).to_owned(),
                    BlockType::Vector { elem, lanes } => {
                        format!("vec{lanes}<{}>", wgsl_block_scalar_ty(*elem))
                    }
                    BlockType::Array { .. } | BlockType::TileFragment { .. } => "f32".to_owned(),
                };
                let _ = writeln!(
                    out,
                    "{ind}var {}: {ty_s} = {};",
                    wgsl_safe_ident(name),
                    self.emit_expr(expr)
                );
            }
            BlockStmt::LocalArray { name, elem_ty, len } => {
                let _ = writeln!(
                    out,
                    "{ind}var {}: array<{}, {len}>;",
                    wgsl_safe_ident(name),
                    wgsl_block_scalar_ty(*elem_ty)
                );
            }
            BlockStmt::Assign { name, expr } => {
                let _ = writeln!(
                    out,
                    "{ind}{} = {};",
                    wgsl_safe_ident(name),
                    self.emit_expr(expr)
                );
            }
            BlockStmt::Store {
                buf, index, value, ..
            } => {
                self.emit_scalar_store(out, buf, index, value, ind);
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
                self.emit_atomic_rmw(out, dst.as_deref(), buf, *elem_ty, index, value, *op, ind);
            }
            BlockStmt::UniformEarlyReturn { cond } => {
                let _ = writeln!(out, "{ind}if ({}) {{ return; }}", self.emit_expr(cond));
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
                let ty_s = wgsl_block_scalar_ty(*ty);
                let svar = wgsl_safe_ident(var);
                let (cmp, inc) = match step {
                    ForStep::Add(s) => ("<", format!("{svar} += {}", self.emit_expr(s))),
                    ForStep::Shr(sh) => (">", format!("{svar} >>= {sh}u")),
                };
                let _ = writeln!(
                    out,
                    "{ind}for (var {svar}: {ty_s} = {}; {svar} {cmp} {}; {inc}) {{",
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
                let ty_s = wgsl_block_scalar_ty(*ty);
                let svar = wgsl_safe_ident(var);
                let (cmp, inc) = match step {
                    ForStep::Add(s) => ("<", format!("{svar} += {}", self.emit_expr(s))),
                    ForStep::Shr(sh) => (">", format!("{svar} >>= {sh}u")),
                };
                let _ = writeln!(
                    out,
                    "{ind}for (var {svar}: {ty_s} = {}; {svar} {cmp} {}; {inc}) {{",
                    self.emit_expr(start),
                    self.emit_expr(end)
                );
                let inner = format!("{ind}    ");
                for s in body {
                    self.emit_lane_stmt(out, s, &inner);
                }
                let _ = writeln!(out, "{ind}}}");
            }
            BlockStmt::Sync(sync) => match sync.scope {
                SyncScope::Device => {
                    let _ = writeln!(out, "{ind}storageBarrier();");
                }
                _ => {
                    let _ = writeln!(out, "{ind}workgroupBarrier();");
                }
            },
            BlockStmt::BlockReduce {
                dst,
                op,
                value,
                scratch,
                width,
                trailing_barrier,
            } => {
                let sscratch = wgsl_safe_ident(scratch);
                let sdst = wgsl_safe_ident(dst);
                let _ = writeln!(out, "{ind}{sscratch}[_lid.x] = {};", self.emit_expr(value));
                let _ = writeln!(out, "{ind}workgroupBarrier();");
                let combine = match op {
                    BlockReduceOp::Sum => {
                        format!("{sscratch}[_lid.x] += {sscratch}[_lid.x + _lam_s];")
                    }
                    BlockReduceOp::Max => {
                        format!(
                            "{sscratch}[_lid.x] = max({sscratch}[_lid.x], {sscratch}[_lid.x + _lam_s]);"
                        )
                    }
                    BlockReduceOp::Min => {
                        format!(
                            "{sscratch}[_lid.x] = min({sscratch}[_lid.x], {sscratch}[_lid.x + _lam_s]);"
                        )
                    }
                };
                let half = width / 2;
                let _ = writeln!(
                    out,
                    "{ind}for (var _lam_s: u32 = {half}u; _lam_s > 0u; _lam_s >>= 1u) {{\n\
                     {ind}    if (_lid.x < _lam_s) {{ {combine} }}\n\
                     {ind}    workgroupBarrier();\n\
                     {ind}}}"
                );
                let _ = writeln!(out, "{ind}let {sdst}: f32 = {sscratch}[0];");
                if *trailing_barrier {
                    let _ = writeln!(out, "{ind}workgroupBarrier();");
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
        let src_buf = wgsl_safe_ident(&ct.src_buf);
        let dst_buf = wgsl_safe_ident(&ct.dst_buf);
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
        let threads = self.threads.max(1);
        let swizzle_src = ct.src_space == MemSpace::Shared && ct.dst_space != MemSpace::Shared;
        let swizzle_dst = ct.dst_space == MemSpace::Shared;
        let src_rel = if swizzle_src {
            wgsl_swizzle_offset(ct.swizzle, "_r", "_c", "_src_st")
        } else {
            "(_r * _src_st + _c)".to_owned()
        };
        let dst_rel = if swizzle_dst {
            wgsl_swizzle_offset(ct.swizzle, "_r", "_c", "_dst_st")
        } else {
            "(_r * _dst_st + _c)".to_owned()
        };
        let zero = format_wgsl_init_lit(0.0, ct.elem_ty);
        let body = if ct.dst_space == MemSpace::Shared {
            format!(
                "if (_r < _rlim && _c < _clim) {{ {dst_buf}[_dst_off + {dst_rel}] = {src_buf}[_src_off + {src_rel}]; }} else {{ {dst_buf}[_dst_off + {dst_rel}] = {zero}; }}"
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
             {ind}    let _src_off: u32 = u32({src_off});\n\
             {ind}    let _src_st: u32 = u32({src_st});\n\
             {ind}    let _dst_off: u32 = u32({dst_off});\n\
             {ind}    let _dst_st: u32 = u32({dst_st});\n\
             {ind}    let _rlim: u32 = min(u32({rlim}), {}u);\n\
             {ind}    let _clim: u32 = min(u32({clim}), {}u);\n\
             {ind}    for (var _i: u32 = _lid.x; _i < {total}u; _i += {threads}u) {{\n\
             {ind}        let _r: u32 = _i / {}u;\n\
             {ind}        let _c: u32 = _i % {}u;\n\
             {ind}        {body}\n\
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
        let sname = wgsl_safe_ident(name);
        let total_elems = u32::from(rows) * u32::from(cols);
        let elems_per_thread = total_elems.div_ceil(self.threads.max(1)).max(1);
        let _ = writeln!(
            out,
            "{ind}// FragZero `{name}` ({rows}x{cols} {elem_ty:?}, register-resident)\n\
             {ind}var {sname}: array<f32, {elems_per_thread}>;\n\
             {ind}for (var _fi: u32 = 0u; _fi < {elems_per_thread}u; _fi += 1u) {{ {sname}[_fi] = 0.0f; }}"
        );
    }

    fn emit_mma_accum(&self, out: &mut String, ma: &MmaAccumOp, ind: &str) {
        let acc = wgsl_safe_ident(&ma.acc);
        let a_buf = wgsl_safe_ident(&ma.a_buf);
        let b_buf = wgsl_safe_ident(&ma.b_buf);
        let a_off = self.emit_expr(&ma.a_offset);
        let a_st = self.emit_expr(&ma.a_stride);
        let b_off = self.emit_expr(&ma.b_offset);
        let b_st = self.emit_expr(&ma.b_stride);
        let m = u32::from(ma.m);
        let n = u32::from(ma.n);
        let k = u32::from(ma.k);
        let mn_total = m * n;
        let threads = self.threads.max(1);
        let elems_per_thread = mn_total.div_ceil(threads).max(1);
        let to_f32 = |expr: &str, ty: ScalarType| match ty {
            ScalarType::F16 => format!("wgsl_f16_bits_to_f32(u32({expr}))"),
            ScalarType::Bf16 => format!("wgsl_bf16_to_f32(u32({expr}))"),
            _ => format!("f32({expr})"),
        };
        let a_rel = wgsl_swizzle_offset(ma.a_swizzle, "_r", "_kk", "_a_st");
        let b_rel = if ma.b_transposed {
            wgsl_swizzle_offset(ma.b_swizzle, "_c", "_kk", "_b_st")
        } else {
            wgsl_swizzle_offset(ma.b_swizzle, "_kk", "_c", "_b_st")
        };
        let a_elem = to_f32(&format!("{a_buf}[_a_off + {a_rel}]"), ma.a_ty);
        let b_elem = to_f32(&format!("{b_buf}[_b_off + {b_rel}]"), ma.b_ty);
        let _ = writeln!(
            out,
            "{ind}// MmaAccum `{}` ({m}x{n}x{k}, acc={}, A={}, B={})\n\
             {ind}{{\n\
             {ind}    let _a_off: u32 = u32({a_off});\n\
             {ind}    let _a_st: u32 = u32({a_st});\n\
             {ind}    let _b_off: u32 = u32({b_off});\n\
             {ind}    let _b_st: u32 = u32({b_st});\n\
             {ind}    for (var _ei: u32 = 0u; _ei < {elems_per_thread}u; _ei += 1u) {{\n\
             {ind}        let _mn: u32 = _lid.x + _ei * {threads}u;\n\
             {ind}        if (_mn >= {mn_total}u) {{ break; }}\n\
             {ind}        let _r: u32 = _mn / {n}u;\n\
             {ind}        let _c: u32 = _mn % {n}u;\n\
             {ind}        var _sum: f32 = {acc}[_ei];\n\
             {ind}        for (var _kk: u32 = 0u; _kk < {k}u; _kk += 1u) {{\n\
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
        let src = wgsl_safe_ident(&fs.src);
        let dst = wgsl_safe_ident(&fs.dst_buf);
        let dst_off = self.emit_expr(&fs.dst_offset);
        let dst_st = self.emit_expr(&fs.dst_stride);
        let m = u32::from(fs.m);
        let n = u32::from(fs.n);
        let mn_total = m * n;
        let threads = self.threads.max(1);
        let elems_per_thread = mn_total.div_ceil(threads).max(1);
        let rlim = fs
            .row_limit
            .as_ref()
            .map_or_else(|| format!("{m}u"), |e| self.emit_expr(e));
        let clim = fs
            .col_limit
            .as_ref()
            .map_or_else(|| format!("{n}u"), |e| self.emit_expr(e));
        let store_val = match fs.dst_ty {
            ScalarType::Bf16 => format!("wgsl_f32_to_bf16({src}[_ei])"),
            ScalarType::F16 => format!("wgsl_f32_to_f16_bits({src}[_ei])"),
            ScalarType::F32 => format!("{src}[_ei]"),
            other => format!("{}({src}[_ei])", wgsl_block_scalar_ty(other)),
        };
        let _ = writeln!(
            out,
            "{ind}// FragStore `{}` ({m}x{n}, src={} -> dst={})\n\
             {ind}{{\n\
             {ind}    let _dst_off: u32 = u32({dst_off});\n\
             {ind}    let _dst_st: u32 = u32({dst_st});\n\
             {ind}    let _rlim: u32 = min(u32({rlim}), {m}u);\n\
             {ind}    let _clim: u32 = min(u32({clim}), {n}u);\n\
             {ind}    for (var _ei: u32 = 0u; _ei < {elems_per_thread}u; _ei += 1u) {{\n\
             {ind}        let _mn: u32 = _lid.x + _ei * {threads}u;\n\
             {ind}        if (_mn >= {mn_total}u) {{ break; }}\n\
             {ind}        let _r: u32 = _mn / {n}u;\n\
             {ind}        let _c: u32 = _mn % {n}u;\n\
             {ind}        if (_r < _rlim && _c < _clim) {{ {dst}[_dst_off + _r * _dst_st + _c] = {store_val}; }}\n\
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
        let a_buf = wgsl_safe_ident(&mma.a_buf);
        let b_buf = wgsl_safe_ident(&mma.b_buf);
        let c_buf = wgsl_safe_ident(&comp.c_shared);
        let lda = self.emit_expr(&comp.lda);
        let ldb = self.emit_expr(&comp.ldb);
        let a_off = self.emit_expr(&comp.a_offset);
        let b_off = self.emit_expr(&comp.b_offset);
        let mv = self.emit_expr(&comp.m_valid);
        let nv = self.emit_expr(&comp.n_valid);
        let m = mma.m;
        let n = mma.n;
        let k = mma.k;
        let threads = self.threads;
        let to_f32 = |expr: &str, ty: ScalarType| match ty {
            ScalarType::F16 => format!("wgsl_f16_bits_to_f32(u32({expr}))"),
            ScalarType::Bf16 => format!("wgsl_bf16_to_f32(u32({expr}))"),
            _ => format!("f32({expr})"),
        };
        let a_elem = to_f32(&format!("{a_buf}[_a_off + _r * _lda + _kk]"), comp.a_ty);
        let b_idx = if comp.transpose_b {
            "_b_off + _c * _ldb + _kk"
        } else {
            "_b_off + _kk * _ldb + _c"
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
             {ind}    let _lda: u32 = u32({lda});\n\
             {ind}    let _ldb: u32 = u32({ldb});\n\
             {ind}    let _a_off: u32 = u32({a_off});\n\
             {ind}    let _b_off: u32 = u32({b_off});\n\
             {ind}    let _mv: u32 = min(u32({mv}), {m}u);\n\
             {ind}    let _nv: u32 = min(u32({nv}), {n}u);\n\
             {ind}    for (var _mn: u32 = _lid.x; _mn < {mn_total}u; _mn += {threads}u) {{\n\
             {ind}        let _r: u32 = _mn / {n}u;\n\
             {ind}        let _c: u32 = _mn % {n}u;\n\
             {ind}        if (_r < _mv && _c < _nv) {{\n\
             {ind}            var _acc: f32 = {init_acc};\n\
             {ind}            for (var _kk: u32 = 0u; _kk < {k}u; _kk += 1u) {{\n\
             {ind}                _acc = fma({a_elem}, {b_elem}, _acc);\n\
             {ind}            }}\n\
             {ind}            {c_buf}[_mn] = _acc;\n\
             {ind}        }}{oob_else}\n\
             {ind}    }}\n\
             {ind}}}"
        );
    }
}

fn wgsl_swizzle_offset(swizzle: SwizzleMode, row: &str, col: &str, stride: &str) -> String {
    match swizzle {
        SwizzleMode::None => format!("({row} * {stride} + {col})"),
        SwizzleMode::Xor { bits, base, shift } => {
            let mask = (1u32 << bits) - 1;
            format!("(({row} * {stride} + {col}) ^ ((({row} >> {base}u) & {mask}u) << {shift}u))")
        }
    }
}

fn format_wgsl_init_lit(v: f64, ty: ScalarType) -> String {
    match ty {
        ScalarType::Bool => if v == 0.0 { "false" } else { "true" }.to_owned(),
        ScalarType::F16 => format!("{}u", crate::dsl::scalar_codec::f64_to_f16(v)),
        ScalarType::Bf16 => format!("{}u", crate::dsl::scalar_codec::f64_to_bf16(v)),
        ScalarType::F32 | ScalarType::F64 => format!("{v:.9}f"),
        ScalarType::I8 | ScalarType::I16 | ScalarType::I32 | ScalarType::I64 => {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "Static LUT integer literal"
            )]
            let iv = v as i64;
            format!("{iv}i")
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

const fn wgsl_storage_ty(enc: QuantEncoding) -> &'static str {
    match enc {
        QuantEncoding::F32 | QuantEncoding::F64 => "f32",
        QuantEncoding::I32 | QuantEncoding::I64 => "i32",
        _ => "u32",
    }
}

const fn wgsl_uniform_ty(enc: QuantEncoding) -> &'static str {
    match enc {
        QuantEncoding::F32 | QuantEncoding::F64 => "f32",
        QuantEncoding::I32 | QuantEncoding::I64 => "i32",
        _ => "u32",
    }
}

const fn wgsl_block_scalar_ty(ty: ScalarType) -> &'static str {
    match ty {
        ScalarType::Bool => "bool",
        ScalarType::I8 | ScalarType::I16 | ScalarType::I32 | ScalarType::I64 => "i32",
        ScalarType::U8
        | ScalarType::Fp8E4m3
        | ScalarType::U16
        | ScalarType::Bf16
        | ScalarType::F16
        | ScalarType::U32
        | ScalarType::U64 => "u32",
        ScalarType::F32 | ScalarType::F64 => "f32",
    }
}

/// Escapes WGSL 1.0 reserved keywords and context-sensitive built-in identifiers.
#[must_use]
pub fn wgsl_safe_ident(name: &str) -> String {
    match name {
        "alias" | "break" | "case" | "const" | "const_assert" | "continue" | "continuing"
        | "default" | "diagnostic" | "discard" | "else" | "enable" | "false" | "fn" | "for"
        | "if" | "let" | "loop" | "override" | "requires" | "return" | "struct" | "switch"
        | "true" | "var" | "while" | "in" | "out" | "ref" | "target" | "type" | "storage"
        | "uniform" | "workgroup" | "private" | "function" | "read" | "write" | "read_write"
        | "select" | "filter" | "input" | "output" | "params" | "half" | "mod" | "self"
        | "super" | "where" | "yield" | "async" | "await" => format!("w_{name}"),
        _ => name.to_owned(),
    }
}
