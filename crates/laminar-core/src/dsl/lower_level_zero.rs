//! Intel Level Zero (`libze_loader.so.1`) OpenCL-C 2.0 → SPIR-V lowerer for declarative
//! `.lam` [`KernelProgram`]s (`Contract(Conv2d)`, `ScalarKernel`, and canonical descriptors).
//!
//! Lowers portable `stdlib/vision.lam` kernels natively onto Intel Gen12.2 Iris Xe (`96 EU`,
//! `intel_reqd_sub_group_size(16)`, `cl_intel_subgroups`, hardware `dot_4x8packed_us_int` `dp4a`,
//! and `sub_group_reduce_*`), sharing the exact same `oc16_ic4` (`[ceil(OC/16), kh*kw, ceil(IC/4), 16, 4]`)
//! pre-packed weight buffer layout as [`crate::dsl::lower_cpu`] AVX-VNNI so a single packed
//! weight tensor executes with coalesced `intel_sub_group_block_read` on Iris Xe and `vmovdqu`
//! on Raptor Lake-P CPU with zero layout conversion.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use anyhow::bail;

use crate::{
    dsl::{
        EmittedKernelSource, TargetArch,
        contract_ir::{ContractGeometry, ContractSpec},
        epilogue_expr::{
            IndexCmpOp, IndexCond, IndexExpr, TileBinaryOp, TileExpr, TileParam, TileUnaryOp,
        },
        spec::{KernelBody, KernelProgram, QuantEncoding},
    },
    target::TargetSpec,
};

/// Returns `(sg_y, reg_w)` tile dimensions for `fsv16` Level Zero Conv2D lowering.
#[must_use]
pub const fn level_zero_conv2d_fsv16_tile(out_height: usize, out_width: usize) -> (u32, u32) {
    let sg_y = if out_height >= 4 {
        4
    } else {
        out_height as u32
    };
    if out_width >= 8 && out_width.is_multiple_of(8) {
        (sg_y, 8)
    } else if out_width >= 4 && out_width.is_multiple_of(4) {
        (sg_y, 4)
    } else {
        (sg_y, 1)
    }
}

/// Returns `(group_count [gx, gy, gz], group_size [lx, ly, lz])` for dispatching a Level Zero
/// `fsv16` `ContractGeometry::Conv2d` kernel at runtime `batch`.
#[must_use]
pub fn level_zero_conv2d_fsv16_dispatch(
    out_height: usize,
    out_width: usize,
    out_channels: usize,
    batch: u32,
) -> ([u32; 3], [u32; 3]) {
    let batch = batch.max(1);
    let (sg_y, reg_w) = level_zero_conv2d_fsv16_tile(out_height, out_width);
    let oc16 = out_channels.div_ceil(16) as u32;
    let gx = (out_width.max(1) as u32).div_ceil(reg_w);
    let gy = (out_height.max(1) as u32).div_ceil(sg_y);
    ([gx, gy, batch * oc16], [16, sg_y, 1])
}

fn match_fsv16_conv_epilogue(epilogue: Option<&TileExpr>) -> (bool, bool) {
    fn contains_residual(e: &TileExpr) -> bool {
        match e {
            TileExpr::LoadScalar { buf, .. }
            | TileExpr::LoadTile { buf, .. }
            | TileExpr::LoadScalarOpt { buf, .. } => buf == "res" || buf == "residual",
            TileExpr::Unary { operand, .. } | TileExpr::Mean(operand) => contains_residual(operand),
            TileExpr::Binary { lhs, rhs, .. } => contains_residual(lhs) || contains_residual(rhs),
            TileExpr::Fma { a, b, c } => {
                contains_residual(a) || contains_residual(b) || contains_residual(c)
            }
            TileExpr::Select {
                cond,
                then_val,
                else_val,
            } => {
                contains_residual(cond)
                    || contains_residual(then_val)
                    || contains_residual(else_val)
            }
            TileExpr::Macro { .. } => contains_residual(&e.desugar()),
            _ => false,
        }
    }
    let Some(expr) = epilogue else {
        return (false, false);
    };
    let expanded = expr.desugar();
    let has_relu = matches!(
        &expanded,
        TileExpr::Binary {
            op: TileBinaryOp::Max,
            rhs,
            ..
        } if matches!(rhs.as_ref(), TileExpr::ConstF32(v) if *v == 0.0)
    );
    (has_relu, contains_residual(&expanded))
}

/// Lowers a declarative `.lam` `ContractGeometry::Conv2d` [`KernelProgram`] into Intel Level Zero
/// OpenCL-C 2.0 `fsv16` layout (`intel_reqd_sub_group_size(16)`, `K4`-vectorized weights,
/// `sub_group_broadcast`, zero register spills on Gen12 Iris Xe).
#[expect(
    clippy::too_many_lines,
    clippy::similar_names,
    reason = "Lowers declarative Contract(Conv2d) into K4-vectorized fsv16 sub_group_broadcast OpenCL-C"
)]
pub fn emit_level_zero_conv2d_fsv16(
    program: &KernelProgram,
    target: &TargetSpec,
    accumulate_f32: bool,
) -> anyhow::Result<EmittedKernelSource> {
    let KernelBody::Contract(spec) = &program.body else {
        bail!(
            "emit_level_zero_conv2d_fsv16 requires a Contract(Conv2d) program, got {:?}",
            program.body
        );
    };
    let ContractGeometry::Conv2d {
        in_ch,
        out_ch,
        in_h,
        in_w,
        kernel_h,
        kernel_w,
        stride,
        pad,
        ..
    } = spec.geometry
    else {
        bail!(
            "emit_level_zero_conv2d_fsv16 requires ContractGeometry::Conv2d, got {}",
            spec.geometry.keyword()
        );
    };
    anyhow::ensure!(
        kernel_h == kernel_w && (kernel_h == 1 || kernel_h == 3),
        "emit_level_zero_conv2d_fsv16 supports 1x1 or 3x3 kernels, got {kernel_h}x{kernel_w}"
    );
    let kernel_size = kernel_h;
    let entry_symbol = program
        .entry_symbol
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or(&program.name)
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect::<String>();

    let (relu, has_residual) = match_fsv16_conv_epilogue(spec.epilogue.as_ref());
    let in_c16 = in_ch.div_ceil(16);
    let out_c16 = out_ch.div_ceil(16);
    let out_h = (in_h + 2 * pad - kernel_size) / stride + 1;
    let out_w = (in_w + 2 * pad - kernel_size) / stride + 1;
    let (sg_y, reg_w) = level_zero_conv2d_fsv16_tile(out_h, out_w);
    let (launch_grid, launch_block) = level_zero_conv2d_fsv16_dispatch(out_h, out_w, out_ch, 1);
    let rw = reg_w as usize;

    let need_f16 = spec.act_enc == QuantEncoding::F16;
    let use_f16_acc = need_f16 && !accumulate_f32;
    let s_ty = if need_f16 { "half" } else { "float" };
    let v4_ty = if need_f16 { "half4" } else { "float4" };
    let acc_s = if use_f16_acc { "half" } else { "float" };
    let acc_v4 = if use_f16_acc { "half4" } else { "float4" };
    let cast_s = if use_f16_acc {
        "(half)"
    } else if need_f16 {
        "(float)"
    } else {
        ""
    };
    let cast_v4 = if use_f16_acc {
        ""
    } else if need_f16 {
        "convert_float4"
    } else {
        ""
    };
    let k_per_blk = if in_c16 == 1 { in_ch } else { 16 };
    let k4_per_blk = k_per_blk.div_ceil(4);

    let mut out = String::with_capacity(4096);
    emit_opencl_preamble(&mut out, target, &entry_symbol, need_f16);

    let res_arg = if has_residual {
        format!("    global const {s_ty}* restrict res_data,\n")
    } else {
        String::new()
    };

    let _ = writeln!(
        out,
        "__attribute__((intel_reqd_sub_group_size(16)))\n\
         __attribute__((reqd_work_group_size(16, {sg_y}, 1)))\n\
         kernel void {entry_symbol}(\n\
             global const {s_ty}* restrict in_data,\n\
             global const {v4_ty}* restrict w_v4,\n\
             global const {s_ty}* restrict b_data,\n\
         {res_arg}\
             global {s_ty}* restrict out_data,\n\
             uint batch\n\
         ) {{\n\
             const uint IN_C16 = {in_c16}u;\n\
             const uint OUT_C16 = {out_c16}u;\n\
             const uint IN_H = {in_h}u;\n\
             const uint IN_W = {in_w}u;\n\
             const uint IN_ROW = {}u;\n\
             const uint IN_PLANE = {}u;\n\
             const uint IN_IMG = {}u;\n\
             const uint OUT_H = {out_h}u;\n\
             const uint OUT_W = {out_w}u;\n\
             const uint OUT_ROW = {}u;\n\
             const uint OUT_PLANE = {}u;\n\
             const uint OUT_IMG = {}u;\n\
             \n\
             uint lane = get_local_id(0);\n\
             uint ox0 = get_group_id(0) * {reg_w}u;\n\
             uint oy = get_group_id(1) * {sg_y}u + get_local_id(1);\n\
             uint gz = get_group_id(2);\n\
             uint b = gz / OUT_C16;\n\
             uint oc16 = gz - b * OUT_C16;\n\
             if (b >= batch || oy >= OUT_H || ox0 >= OUT_W) return;\n\
             {acc_s} bias_v = {cast_s}b_data[oc16 * 16u + lane];",
        in_w * 16,
        in_h * in_w * 16,
        in_c16 * in_h * in_w * 16,
        out_w * 16,
        out_h * out_w * 16,
        out_c16 * out_h * out_w * 16,
    );

    for p in 0..rw {
        let _ = writeln!(out, "    {acc_s} acc_{p} = bias_v;");
    }
    let _ = writeln!(out, "    uint in_b = b * IN_IMG;");

    if kernel_size == 3 {
        let patch_w = (rw - 1) * stride + 3;
        let _ = writeln!(out, "    int ix0 = (int)(ox0 * {stride}u) - {pad};");
        for px in 0..patch_w {
            let _ = writeln!(
                out,
                "    int ix_{px} = ix0 + {px};\n\
                     bool xok_{px} = (ix_{px} >= 0 && ix_{px} < (int)IN_W);\n\
                     uint xoff_{px} = xok_{px} ? (uint)ix_{px} * 16u + lane : 0u;"
            );
        }
        let _ = writeln!(
            out,
            "    uint w_base = oc16 * (IN_C16 * 9u * 64u) + lane;\n\
                 for (uint ic16 = 0u; ic16 < IN_C16; ++ic16) {{\n\
                     uint in_c = in_b + ic16 * IN_PLANE;\n\
                     for (uint ky = 0u; ky < 3u; ++ky) {{\n\
                         int iy = (int)(oy * {stride}u + ky) - {pad};\n\
                         if (iy >= 0 && iy < (int)IN_H) {{\n\
                             uint row = in_c + (uint)iy * IN_ROW;"
        );
        for px in 0..patch_w {
            let _ = writeln!(
                out,
                "                {acc_s} r{px} = xok_{px} ? {cast_s}in_data[row + xoff_{px}] : ({acc_s})0.0f;"
            );
        }
        let _ = writeln!(out, "                uint wk = w_base + ky * (3u * 64u);");
        for kx in 0..3 {
            for k4 in 0..k4_per_blk {
                let w_off = kx * 64 + k4 * 16;
                let _ = writeln!(
                    out,
                    "                {{ {acc_v4} wv = {cast_v4}(w_v4[wk + {w_off}u]);"
                );
                for (sub, comp) in ["x", "y", "z", "w"].iter().enumerate() {
                    let k = k4 * 4 + sub;
                    if k >= k_per_blk {
                        break;
                    }
                    for p in 0..rw {
                        let px = p * stride + kx;
                        let _ = writeln!(
                            out,
                            "                    acc_{p} = fma(sub_group_broadcast(r{px}, {k}u), wv.{comp}, acc_{p});"
                        );
                    }
                }
                let _ = writeln!(out, "                }}");
            }
        }
        let _ = writeln!(
            out,
            "            }}\n\
                     }}\n\
                     w_base += 9u * 64u;\n\
                 }}"
        );
    } else {
        let _ = writeln!(
            out,
            "    uint in_row_off = (oy * {stride}u) * IN_ROW;\n\
                 uint w_base = oc16 * (IN_C16 * 64u) + lane;\n\
                 for (uint ic16 = 0u; ic16 < IN_C16; ++ic16) {{\n\
                     uint row = in_b + ic16 * IN_PLANE + in_row_off;"
        );
        for p in 0..rw {
            let _ = writeln!(
                out,
                "        {acc_s} r{p} = {cast_s}in_data[row + ((ox0 + {p}u) * {stride}u) * 16u + lane];"
            );
        }
        for k4 in 0..k4_per_blk {
            let w_off = k4 * 16;
            let _ = writeln!(
                out,
                "        {{ {acc_v4} wv = {cast_v4}(w_v4[w_base + {w_off}u]);"
            );
            for (sub, comp) in ["x", "y", "z", "w"].iter().enumerate() {
                let k = k4 * 4 + sub;
                if k >= k_per_blk {
                    break;
                }
                for p in 0..rw {
                    let _ = writeln!(
                        out,
                        "            acc_{p} = fma(sub_group_broadcast(r{p}, {k}u), wv.{comp}, acc_{p});"
                    );
                }
            }
            let _ = writeln!(out, "        }}");
        }
        let _ = writeln!(
            out,
            "        w_base += 64u;\n\
                 }}"
        );
    }

    let _ = writeln!(
        out,
        "    uint out_row = b * OUT_IMG + oc16 * OUT_PLANE + oy * OUT_ROW + ox0 * 16u + lane;"
    );
    for p in 0..rw {
        let pix_off = p * 16;
        if has_residual {
            let _ = writeln!(
                out,
                "    acc_{p} += {cast_s}res_data[out_row + {pix_off}u];"
            );
        }
        if relu {
            let _ = writeln!(out, "    acc_{p} = fmax(acc_{p}, ({acc_s})0.0f);");
        }
        let _ = writeln!(out, "    out_data[out_row + {pix_off}u] = ({s_ty})acc_{p};");
    }
    let _ = writeln!(out, "}}");

    Ok(EmittedKernelSource {
        program_name: program.name.clone(),
        arch: TargetArch::VulkanCoopMat,
        file_ext: "cl".to_owned(),
        entry_symbol,
        source: out,
        compile_flags: vec![
            "-cl-std=CL2.0".to_owned(),
            "-cl-ext=+cl_khr_fp16,+cl_intel_subgroups,+cl_intel_subgroups_short".to_owned(),
        ],
        launch_grid,
        launch_block,
        dynamic_smem_bytes: 0,
        pdl_safe: true,
    })
}

/// Returns `(group_count [gx, gy, gz], group_size [lx, ly, lz])` for dispatching a Level Zero
/// `ContractGeometry::Conv2d` kernel at runtime `(out_height, out_width, out_channels)`.
#[must_use]
pub fn level_zero_contract_conv2d_dispatch(
    out_height: usize,
    out_width: usize,
    out_channels: usize,
) -> ([u32; 3], [u32; 3]) {
    let reg_w = 8u32;
    let sg_y = if out_height >= 4 { 4u32 } else { 2u32 };
    let gx = (out_width.max(1) as u32).div_ceil(reg_w);
    let gy = (out_height.max(1) as u32).div_ceil(sg_y);
    let gz = (out_channels.max(1) as u32).div_ceil(16);
    ([gx, gy, gz], [16, sg_y, 1])
}

/// Lowers a declarative [`KernelProgram`] (`Contract(Conv2d)`, `ScalarKernel`, or canonical descriptor) into Intel Level
/// Zero OpenCL-C 2.0 source targeting `target` (e.g. `nuc-iris-xe`), ready for
/// `compile_opencl_to_spirv` / `LevelZeroRuntime::compile_opencl_module`.
pub fn emit_level_zero(
    program: &KernelProgram,
    target: &TargetSpec,
) -> anyhow::Result<EmittedKernelSource> {
    let entry_symbol = program
        .entry_symbol
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or(&program.name)
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect::<String>();

    let mut src = String::with_capacity(4096);
    let (launch_grid, launch_block) = match &program.body {
        KernelBody::Contract(spec) => emit_l0_contract(&mut src, &entry_symbol, spec, target)?,
        KernelBody::ScalarKernel(spec) => {
            emit_l0_scalar_kernel(&mut src, &entry_symbol, spec, program, target)?
        }
        KernelBody::BlockKernel(_) => {
            emit_l0_block_program(&mut src, &entry_symbol, program, target)?
        }
        KernelBody::TiledGemmDesc(spec) => {
            if crate::dsl::try_lower_to_block_ir(program).is_some() {
                emit_l0_block_program(&mut src, &entry_symbol, program, target)?
            } else {
                emit_l0_tiled_gemm_desc(&mut src, &entry_symbol, spec, target)
            }
        }
        KernelBody::AttentionDesc(spec) => {
            if crate::dsl::try_lower_to_block_ir(program).is_some() {
                emit_l0_block_program(&mut src, &entry_symbol, program, target)?
            } else {
                emit_l0_attention_desc(&mut src, &entry_symbol, spec, target)
            }
        }
        KernelBody::MoeDesc(spec) => {
            if crate::dsl::try_lower_to_block_ir(program).is_some() {
                emit_l0_block_program(&mut src, &entry_symbol, program, target)?
            } else {
                emit_l0_moe_desc(&mut src, &entry_symbol, spec, target)
            }
        }
        KernelBody::UtilityDesc(spec)
            if matches!(
                spec.op,
                crate::dsl::utility_ir::UtilityOp::Fwht256Bf16ToF32
                    | crate::dsl::utility_ir::UtilityOp::Fwht256Bf16
            ) =>
        {
            emit_l0_block_program(&mut src, &entry_symbol, program, target)?
        }
        KernelBody::UtilityDesc(spec) => {
            emit_l0_utility_desc(&mut src, &entry_symbol, spec, target)
        }
        KernelBody::DflashDesc(spec) => emit_l0_dflash_desc(&mut src, &entry_symbol, spec, target),
        KernelBody::Scan(spec) => emit_l0_scan(&mut src, &entry_symbol, spec, target),
        KernelBody::Custom(custom) => {
            if let Some(fallback) = &custom.fallback_op {
                let mut fb = program.clone();
                fb.entry_symbol = Some(entry_symbol.clone());
                fb.body = (**fallback).clone();
                return emit_level_zero(&fb, target);
            }
            emit_l0_generic_baseline(&mut src, &entry_symbol, program, target)
        }
        _ => emit_l0_generic_baseline(&mut src, &entry_symbol, program, target),
    };

    Ok(EmittedKernelSource {
        program_name: program.name.clone(),
        arch: TargetArch::LevelZero,
        file_ext: "cl".to_owned(),
        entry_symbol,
        source: src,
        compile_flags: vec!["-cl-std=CL2.0".to_owned(), "-cl-mad-enable".to_owned()],
        launch_grid,
        launch_block,
        dynamic_smem_bytes: 0,
        pdl_safe: true,
    })
}

/// Emits a single OpenCL-C 2.0 source bundle containing all selected canonical [`KernelProgram`]s
/// targeting Intel Level Zero (`TargetSpec::nuc_iris_xe()`).
pub fn emit_level_zero_bundle(
    programs: &[KernelProgram],
    target: &TargetSpec,
) -> anyhow::Result<String> {
    let mut out = String::with_capacity(programs.len() * 2048);
    let _ = writeln!(
        out,
        "// Auto-generated by Laminar Level Zero OpenCL-C 2.0 Bundle Emitter\n\
         // Target: {} | Kernels: {}\n\
         #pragma OPENCL EXTENSION cl_intel_subgroups : enable\n",
        target.id,
        programs.len()
    );
    out.push_str(L0_CANONICAL_HELPERS);
    for prog in programs {
        let emitted = emit_level_zero(prog, target)?;
        // Strip duplicate pragmas & helper definitions when concatenating into one TU.
        let mut skipping_helpers = false;
        for line in emitted.source.lines() {
            if line.contains("// BEGIN_L0_CANONICAL_HELPERS") {
                skipping_helpers = true;
                continue;
            }
            if line.contains("// END_L0_CANONICAL_HELPERS") {
                skipping_helpers = false;
                continue;
            }
            if skipping_helpers || line.starts_with("#pragma OPENCL EXTENSION") {
                continue;
            }
            let _ = writeln!(out, "{line}");
        }
        out.push('\n');
    }
    Ok(out)
}

const L0_CANONICAL_HELPERS: &str = r"
// BEGIN_L0_CANONICAL_HELPERS
static inline float l0_bf16_to_f32(ushort b) {
    return as_float(((uint)b) << 16u);
}

static inline ushort l0_f32_to_bf16(float v) {
    uint u = as_uint(v);
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) {
        return (ushort)((u >> 16u) | 0x0040u);
    }
    uint lsb = (u >> 16u) & 1u;
    return (ushort)((u + 0x7FFFu + lsb) >> 16u);
}

static inline float l0_e2m1_decode(uint nib) {
    const float lut[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
       -0.0f,-0.5f,-1.0f,-1.5f,-2.0f,-3.0f,-4.0f,-6.0f
    };
    return lut[nib & 0xFu];
}

static inline float l0_e4m3_to_f32(uchar bits) {
    uint b = (uint)bits;
    uint sign = (b >> 7u) & 1u;
    uint exp_v = (b >> 3u) & 0xFu;
    uint mant = b & 0x7u;
    float val;
    if (exp_v == 0u) {
        val = (float)mant * (1.0f / 512.0f);
    } else if (exp_v == 15u && mant == 7u) {
        val = as_float(0x7FC00000u);
    } else {
        val = as_float(((exp_v + 120u) << 23u) | (mant << 20u));
    }
    return sign ? -val : val;
}

static inline float l0_ue8m0_to_f32(uchar bits) {
    uint u = (bits == 0) ? 0x00400000u : (((uint)bits) << 23u);
    return as_float(u);
}

static inline uchar l0_f32_to_e4m3(float v) {
    uint sign = (v < 0.0f) ? 0x80u : 0u;
    float a = clamp(fabs(v), 0.0f, 448.0f);
    if (a < 0.015625f) {
        int sm = (int)rint(a * 512.0f);
        return (uchar)(sign | (uint)clamp(sm, 0, 7));
    }
    uint bits = as_uint(a);
    int exp_v = (int)((bits >> 23u) & 0xFFu) - 120;
    uint mant = bits & 0x7FFFFFu;
    int rounded = (int)((mant + 0x80000u) >> 20u);
    if (rounded >= 8) {
        rounded = 0;
        exp_v += 1;
    }
    if (exp_v >= 15 && rounded >= 7) {
        exp_v = 15;
        rounded = 6;
    }
    return (uchar)(sign | ((uint)clamp(exp_v, 1, 15) << 3u) | (uint)(rounded & 7));
}

static inline float l0_sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }
static inline float l0_silu(float x) { return x * l0_sigmoid(x); }

static inline uint l0_float_to_ordered_u32(float f) {
    uint u = as_uint(f);
    uint mask = ((u & 0x80000000u) != 0u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

static inline int l0_dot4_i8(int a, int b, int acc) {
    char4 va = as_char4(a);
    char4 vb = as_char4(b);
    return acc + (int)va.x * (int)vb.x + (int)va.y * (int)vb.y
               + (int)va.z * (int)vb.z + (int)va.w * (int)vb.w;
}

static inline float l0_atomic_add_f32_local(volatile local uint* addr, float val) {
    uint expected = *addr;
    for (;;) {
        float old_f = as_float(expected);
        uint desired = as_uint(old_f + val);
        uint prev = atomic_cmpxchg(addr, expected, desired);
        if (prev == expected) return old_f;
        expected = prev;
    }
}

static inline float l0_atomic_add_f32_global(volatile global uint* addr, float val) {
    uint expected = *addr;
    for (;;) {
        float old_f = as_float(expected);
        uint desired = as_uint(old_f + val);
        uint prev = atomic_cmpxchg(addr, expected, desired);
        if (prev == expected) return old_f;
        expected = prev;
    }
}
// END_L0_CANONICAL_HELPERS
";

fn emit_opencl_preamble(out: &mut String, target: &TargetSpec, entry: &str, need_f16: bool) {
    let _ = writeln!(
        out,
        "// Auto-generated by Laminar Declarative Level Zero Lowerer\n\
         // Kernel: {entry}\n\
         // Target: {} (subgroup={}, smem={}B)",
        target.id, target.subgroup_size, target.max_smem_per_block
    );
    if need_f16 {
        let _ = writeln!(out, "#pragma OPENCL EXTENSION cl_khr_fp16 : enable");
        let _ = writeln!(
            out,
            "#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable"
        );
    }
    let _ = writeln!(
        out,
        "#pragma OPENCL EXTENSION cl_intel_subgroups : enable\n"
    );
}

fn ocl_storage_ty(enc: QuantEncoding) -> &'static str {
    match enc {
        QuantEncoding::F32 => "float",
        QuantEncoding::F64 => "double",
        QuantEncoding::F16 => "half",
        QuantEncoding::Bf16 | QuantEncoding::U16 => "ushort",
        QuantEncoding::Int8 => "char",
        QuantEncoding::I32 => "int",
        QuantEncoding::U32 => "uint",
        QuantEncoding::I64 => "long",
        QuantEncoding::U64 => "ulong",
        _ => "uchar",
    }
}

#[expect(
    clippy::too_many_lines,
    clippy::similar_names,
    reason = "Lowers declarative ContractGeometry::Conv2d (both U8xI8 dp4a and FP32/FP16) into SIMD16 OpenCL-C 2.0"
)]
fn emit_l0_contract(
    out: &mut String,
    sym: &str,
    spec: &ContractSpec,
    target: &TargetSpec,
) -> anyhow::Result<([u32; 3], [u32; 3])> {
    let ContractGeometry::Conv2d {
        out_ch,
        in_h,
        in_w,
        kernel_h,
        kernel_w,
        stride,
        pad,
        packed_weights,
        ..
    } = spec.geometry
    else {
        bail!(
            "emit_level_zero currently supports ContractGeometry::Conv2d, got {}",
            spec.geometry.keyword()
        );
    };

    let need_f16 = matches!(spec.act_enc, QuantEncoding::F16)
        || matches!(spec.weight_enc, QuantEncoding::F16)
        || matches!(spec.out_enc, QuantEncoding::F16);
    emit_opencl_preamble(out, target, sym, need_f16);

    let full = spec.full_cuda_params();
    let mut sig = Vec::with_capacity(full.len());
    let mut buf_encs: BTreeMap<&str, QuantEncoding> = BTreeMap::new();
    for p in &full {
        match p {
            TileParam::Buffer {
                name,
                encoding,
                read_only,
                ..
            } => {
                buf_encs.insert(name.as_str(), *encoding);
                let cq = if *read_only { "const " } else { "" };
                sig.push(format!(
                    "global {cq}{}* restrict {name}",
                    ocl_storage_ty(*encoding)
                ));
            }
            TileParam::Scalar { name, encoding } => {
                let ty = match encoding {
                    QuantEncoding::I32 => "int",
                    other => ocl_storage_ty(*other),
                };
                sig.push(format!("{ty} {name}"));
            }
        }
    }

    let out_h_def = (in_h + 2 * pad).saturating_sub(kernel_h) / stride + 1;
    let out_w_def = (in_w + 2 * pad).saturating_sub(kernel_w) / stride + 1;
    let (grid, block) = level_zero_contract_conv2d_dispatch(out_h_def, out_w_def, out_ch);
    let reg_w = 8usize;
    let sg_y = block[1];

    let mut acc_map = BTreeMap::new();
    acc_map.insert("acc", "acc");
    let epi = spec.epilogue.as_ref().map_or_else(
        || "acc".to_owned(),
        |e| emit_ocl_contract_expr(e, &acc_map, &buf_encs, "row", "0", "oc"),
    );
    let store_expr = match spec.out_enc {
        QuantEncoding::U8 => format!("convert_uchar_sat_rte({epi})"),
        QuantEncoding::Int8 => format!("convert_char_sat_rte({epi})"),
        QuantEncoding::F16 => format!("(half)({epi})"),
        QuantEncoding::F32 => epi,
        other => format!("({})({epi})", ocl_storage_ty(other)),
    };

    let use_dp4a = spec.act_enc == QuantEncoding::U8 && spec.weight_enc == QuantEncoding::Int8;

    let _ = writeln!(
        out,
        "__attribute__((intel_reqd_sub_group_size(16)))\n\
         __attribute__((reqd_work_group_size(16, {sg_y}, 1)))\n\
         kernel void {sym}(\n    {}\n) {{\n\
             const int kKh = {kernel_h};\n\
             const int kKw = {kernel_w};\n\
             const int kStride = {stride};\n\
             const int kPad = {pad};\n\
             const int lane = (int)get_local_id(0);\n\
             const int ox0 = (int)get_group_id(0) * {reg_w};\n\
             const int oy = (int)get_group_id(1) * {sg_y} + (int)get_local_id(1);\n\
             const int oc16 = (int)get_group_id(2);\n\
             const int oc = oc16 * 16 + lane;\n\
             if (oy >= out_h || ox0 >= out_w) return;\n\
             const int K = kKh * kKw * in_ch;",
        sig.join(",\n    ")
    );

    if use_dp4a {
        for p in 0..reg_w {
            let _ = writeln!(out, "    int acc_{p} = 0;");
        }
        let _ = writeln!(
            out,
            "    if ((in_ch & 3) == 0) {{\n\
                 global const uint* restrict x_u32 = (global const uint*)x;\n\
                 global const uint* restrict w_u32 = (global const uint*)w;\n\
                 const uint ic4 = (uint)(in_ch >> 2);\n\
                 const uint k_u32 = (uint)(K >> 2);\n\
                 const uint x_row_u32 = (uint)in_w * ic4;"
        );
        if packed_weights {
            // Byte-exact match with CPU AVX-VNNI `pack_weights_oihw_to_cpu_vnni_oc16_ic4`:
            // `[ob, k_sp, ig, lane=0..15, sub=0..3]` = 16 consecutive uint32 words per (ob, k_sp, ig).
            // Fast path A (3x3, ic4==8, interior tile): load ALL 16..17 row pixels ONCE per `ky` via
            // `intel_sub_group_block_read8` (512B coalesced send) + zero-cycle `sub_group_broadcast`
            // directly into `dot_4x8packed_us_int` (12x fewer activation SENDs, zero kx overlap!).
            if kernel_h == 3 && kernel_w == 3 && (stride == 1 || stride == 2) {
                let patch_px = (reg_w - 1) * stride + 3; // 10 for s=1, 17 for s=2
                let _ = writeln!(
                    out,
                    "    if (ic4 == 8u && (ox0 + {reg_w}) <= out_w && (ox0 * {stride} - {pad}) >= 0 && ((ox0 + {last_p}) * {stride} + 2 - {pad}) < in_w) {{\n\
                         const uint ix0_row = (uint)(ox0 * {stride} - {pad});\n\
                         for (int ky = 0; ky < 3; ++ky) {{\n\
                             const int iy = oy * {stride} + ky - {pad};\n\
                             if ((uint)iy >= (uint)in_h) continue;\n\
                             const uint x_row_base = (uint)iy * x_row_u32 + ix0_row * 8u;",
                    last_p = reg_w - 1,
                );
                if stride == 2 {
                    // 17 pixels = 136 uint32s: pixels 0..15 via ONE 512B block_read8 + pixel 16 safely via lane<8
                    let _ = writeln!(
                        out,
                        "            uint8 xr = intel_sub_group_block_read8(x_u32 + x_row_base);\n\
                             uint xr8 = (lane < 8) ? x_u32[x_row_base + 128u + (uint)lane] : 0u;"
                    );
                } else {
                    // 10 pixels = 80 uint32s: pixels 0..7 via ONE 256B block_read4 + pixels 8..9 via ONE 64B block_read
                    let _ = writeln!(
                        out,
                        "            uint4 xr = intel_sub_group_block_read4(x_u32 + x_row_base);\n\
                             uint xr4 = intel_sub_group_block_read(x_u32 + x_row_base + 64u);"
                    );
                }
                let _ = writeln!(
                    out,
                    "            const uint w_ky = ((uint)oc16 * 9u + (uint)(ky * 3)) * 128u;"
                );
                for kx in 0..3usize {
                    let _ = writeln!(
                        out,
                        "            {{\n\
                             uint8 wv = intel_sub_group_block_read8(w_u32 + w_ky + {}u);",
                        kx * 128
                    );
                    for p in 0..reg_w {
                        let px = p * stride + kx;
                        debug_assert!(px < patch_px);
                        let (src_reg, lane_off) = if stride == 2 {
                            if px < 16 {
                                (format!("xr.s{}", px / 2), (px & 1) * 8)
                            } else {
                                ("xr8".to_owned(), 0usize)
                            }
                        } else if px < 8 {
                            (format!("xr.s{}", px / 2), (px & 1) * 8)
                        } else {
                            ("xr4".to_owned(), (px - 8) * 8)
                        };
                        for k in 0..8usize {
                            let _ = writeln!(
                                out,
                                "                acc_{p} += dot_4x8packed_us_int(sub_group_broadcast({src_reg}, {}u), wv.s{k});",
                                lane_off + k
                            );
                        }
                    }
                    let _ = writeln!(out, "            }}");
                }
                let _ = writeln!(
                    out,
                    "        }}\n\
                     }} else if (ic4 == 4u && (ox0 + {reg_w}) <= out_w && (ox0 * {stride} - {pad}) >= 0 && ((ox0 + {last_p}) * {stride} + 2 - {pad}) < in_w) {{\n\
                         const uint ix0_row = (uint)(ox0 * {stride} - {pad});\n\
                         for (int ky = 0; ky < 3; ++ky) {{\n\
                             const int iy = oy * {stride} + ky - {pad};\n\
                             if ((uint)iy >= (uint)in_h) continue;\n\
                             const uint x_row_base = (uint)iy * x_row_u32 + ix0_row * 4u;",
                    last_p = reg_w - 1,
                );
                if stride == 2 {
                    // 17 pixels = 68 uint32s: pixels 0..15 via ONE 256B block_read4 + pixel 16 via lane<4
                    let _ = writeln!(
                        out,
                        "            uint4 xr = intel_sub_group_block_read4(x_u32 + x_row_base);\n\
                             uint xr4 = (lane < 4) ? x_u32[x_row_base + 64u + (uint)lane] : 0u;"
                    );
                } else {
                    // 10 pixels = 40 uint32s: pixels 0..7 via ONE 128B block_read2 + pixels 8..9 via lane<8
                    let _ = writeln!(
                        out,
                        "            uint2 xr = intel_sub_group_block_read2(x_u32 + x_row_base);\n\
                             uint xr2 = (lane < 8) ? x_u32[x_row_base + 32u + (uint)lane] : 0u;"
                    );
                }
                let _ = writeln!(
                    out,
                    "            const uint w_ky = ((uint)oc16 * 9u + (uint)(ky * 3)) * 64u;"
                );
                for kx in 0..3usize {
                    let _ = writeln!(
                        out,
                        "            {{\n\
                             uint4 wv = intel_sub_group_block_read4(w_u32 + w_ky + {}u);",
                        kx * 64
                    );
                    for p in 0..reg_w {
                        let px = p * stride + kx;
                        let (src_reg, lane_off) = if stride == 2 {
                            if px < 16 {
                                (format!("xr.s{}", px / 4), (px & 3) * 4)
                            } else {
                                ("xr4".to_owned(), 0usize)
                            }
                        } else if px < 8 {
                            (format!("xr.s{}", px / 4), (px & 3) * 4)
                        } else {
                            ("xr2".to_owned(), (px - 8) * 4)
                        };
                        for (k, comp) in ["x", "y", "z", "w"].iter().enumerate() {
                            let _ = writeln!(
                                out,
                                "                acc_{p} += dot_4x8packed_us_int(sub_group_broadcast({src_reg}, {}u), wv.{comp});",
                                lane_off + k
                            );
                        }
                    }
                    let _ = writeln!(out, "            }}");
                }
                let _ = writeln!(
                    out,
                    "        }}\n\
                     }} else {{"
                );
            } else if kernel_h == 1 && kernel_w == 1 && stride == 1 && pad == 0 {
                // Fast path B (1x1 s=1, ic4==8 or ic4==12, full 8-pixel tile):
                // Load ALL 8 contiguous pixels via coalesced block_read + zero-cycle sub_group_broadcast!
                let _ = writeln!(
                    out,
                    "    if (ic4 == 12u && (ox0 + {reg_w}) <= out_w) {{\n\
                         const uint x_row_base = (uint)oy * x_row_u32 + (uint)ox0 * 12u;\n\
                         uint4 xr0 = intel_sub_group_block_read4(x_u32 + x_row_base);\n\
                         uint2 xr1 = intel_sub_group_block_read2(x_u32 + x_row_base + 64u);\n\
                         const uint w_base = (uint)oc16 * (12u * 16u);\n\
                         uint8 w0 = intel_sub_group_block_read8(w_u32 + w_base);\n\
                         uint4 w1 = intel_sub_group_block_read4(w_u32 + w_base + 128u);"
                );
                for p in 0..reg_w {
                    for k in 0..12usize {
                        let flat = p * 12 + k;
                        let reg_idx = flat / 16;
                        let lane_idx = flat % 16;
                        let src_reg = if reg_idx < 4 {
                            format!("xr0.s{reg_idx}")
                        } else {
                            format!("xr1.s{}", reg_idx - 4)
                        };
                        let w_expr = if k < 8 {
                            format!("w0.s{k}")
                        } else {
                            format!("w1.s{}", k - 8)
                        };
                        let _ = writeln!(
                            out,
                            "        acc_{p} += dot_4x8packed_us_int(sub_group_broadcast({src_reg}, {lane_idx}u), {w_expr});"
                        );
                    }
                }
                let _ = writeln!(
                    out,
                    "    }} else if (ic4 == 8u && (ox0 + {reg_w}) <= out_w) {{\n\
                         const uint x_row_base = (uint)oy * x_row_u32 + (uint)ox0 * 8u;\n\
                         uint4 xr = intel_sub_group_block_read4(x_u32 + x_row_base);\n\
                         uint8 wv = intel_sub_group_block_read8(w_u32 + (uint)oc16 * 128u);"
                );
                for p in 0..reg_w {
                    let src_reg = format!("xr.s{}", p / 2);
                    let lane_off = (p & 1) * 8;
                    for k in 0..8usize {
                        let _ = writeln!(
                            out,
                            "        acc_{p} += dot_4x8packed_us_int(sub_group_broadcast({src_reg}, {}u), wv.s{k});",
                            lane_off + k
                        );
                    }
                }
                let _ = writeln!(out, "    }} else {{");
            }
            // General packed path: 8x ig-unrolled with `intel_sub_group_block_read8` (512B coalesced send)
            // + `vload8` on x, with branchless interior fast path!
            let _ = writeln!(
                out,
                "        for (int ky = 0; ky < kKh; ++ky) {{\n\
                     const int iy = oy * kStride + ky - kPad;\n\
                     if ((uint)iy >= (uint)in_h) continue;\n\
                     const uint y_off = (uint)iy * x_row_u32;\n\
                     for (int kx = 0; kx < kKw; ++kx) {{\n\
                         const uint k_sp = (uint)(ky * kKw + kx);"
            );
            for p in 0..reg_w {
                let _ = writeln!(
                    out,
                    "                const int ix_{p} = (ox0 + {p}) * kStride + kx - kPad;\n\
                     const int valid_{p} = ((ox0 + {p}) < out_w) && ((uint)ix_{p} < (uint)in_w);\n\
                     const uint x_off_{p} = valid_{p} ? (y_off + (uint)ix_{p} * ic4) : 0u;"
                );
            }
            let _ = writeln!(
                out,
                "                const uint w_base = ((uint)oc16 * (uint)(kKh * kKw) + k_sp) * ic4 * 16u;\n\
                 const int all_valid = ((ox0 + {reg_w}) <= out_w) && (ix_0 >= 0) && (ix_{last_p} < in_w);\n\
                 uint ig = 0u;\n\
                 if (all_valid) {{\n\
                     for (; ig + 8u <= ic4; ig += 8u) {{\n\
                         uint8 wv = intel_sub_group_block_read8(w_u32 + w_base + ig * 16u);",
                last_p = reg_w - 1,
            );
            for p in 0..reg_w {
                let _ = writeln!(
                    out,
                    "                        {{\n\
                         uint8 xv = vload8(0, x_u32 + x_off_{p} + ig);\n\
                         acc_{p} += dot_4x8packed_us_int(xv.s0, wv.s0);\n\
                         acc_{p} += dot_4x8packed_us_int(xv.s1, wv.s1);\n\
                         acc_{p} += dot_4x8packed_us_int(xv.s2, wv.s2);\n\
                         acc_{p} += dot_4x8packed_us_int(xv.s3, wv.s3);\n\
                         acc_{p} += dot_4x8packed_us_int(xv.s4, wv.s4);\n\
                         acc_{p} += dot_4x8packed_us_int(xv.s5, wv.s5);\n\
                         acc_{p} += dot_4x8packed_us_int(xv.s6, wv.s6);\n\
                         acc_{p} += dot_4x8packed_us_int(xv.s7, wv.s7);\n\
                     }}"
                );
            }
            let _ = writeln!(
                out,
                "                    }}\n\
                     for (; ig + 4u <= ic4; ig += 4u) {{\n\
                         uint4 wv = intel_sub_group_block_read4(w_u32 + w_base + ig * 16u);"
            );
            for p in 0..reg_w {
                let _ = writeln!(
                    out,
                    "                        {{\n\
                         uint4 xv = vload4(0, x_u32 + x_off_{p} + ig);\n\
                         acc_{p} += dot_4x8packed_us_int(xv.x, wv.x);\n\
                         acc_{p} += dot_4x8packed_us_int(xv.y, wv.y);\n\
                         acc_{p} += dot_4x8packed_us_int(xv.z, wv.z);\n\
                         acc_{p} += dot_4x8packed_us_int(xv.w, wv.w);\n\
                     }}"
                );
            }
            let _ = writeln!(
                out,
                "                    }}\n\
                     for (; ig < ic4; ++ig) {{\n\
                         uint wv = intel_sub_group_block_read(w_u32 + w_base + ig * 16u);"
            );
            for p in 0..reg_w {
                let _ = writeln!(
                    out,
                    "                        acc_{p} += dot_4x8packed_us_int(x_u32[x_off_{p} + ig], wv);"
                );
            }
            let _ = writeln!(
                out,
                "                    }}\n\
                 }} else {{\n\
                     for (; ig + 8u <= ic4; ig += 8u) {{\n\
                         uint8 wv = intel_sub_group_block_read8(w_u32 + w_base + ig * 16u);"
            );
            for p in 0..reg_w {
                let _ = writeln!(
                    out,
                    "                        if (valid_{p}) {{\n\
                         uint8 xv = vload8(0, x_u32 + x_off_{p} + ig);\n\
                         acc_{p} += dot_4x8packed_us_int(xv.s0, wv.s0);\n\
                         acc_{p} += dot_4x8packed_us_int(xv.s1, wv.s1);\n\
                         acc_{p} += dot_4x8packed_us_int(xv.s2, wv.s2);\n\
                         acc_{p} += dot_4x8packed_us_int(xv.s3, wv.s3);\n\
                         acc_{p} += dot_4x8packed_us_int(xv.s4, wv.s4);\n\
                         acc_{p} += dot_4x8packed_us_int(xv.s5, wv.s5);\n\
                         acc_{p} += dot_4x8packed_us_int(xv.s6, wv.s6);\n\
                         acc_{p} += dot_4x8packed_us_int(xv.s7, wv.s7);\n\
                     }}"
                );
            }
            let _ = writeln!(
                out,
                "                    }}\n\
                     for (; ig + 4u <= ic4; ig += 4u) {{\n\
                         uint4 wv = intel_sub_group_block_read4(w_u32 + w_base + ig * 16u);"
            );
            for p in 0..reg_w {
                let _ = writeln!(
                    out,
                    "                        if (valid_{p}) {{\n\
                         uint4 xv = vload4(0, x_u32 + x_off_{p} + ig);\n\
                         acc_{p} += dot_4x8packed_us_int(xv.x, wv.x);\n\
                         acc_{p} += dot_4x8packed_us_int(xv.y, wv.y);\n\
                         acc_{p} += dot_4x8packed_us_int(xv.z, wv.z);\n\
                         acc_{p} += dot_4x8packed_us_int(xv.w, wv.w);\n\
                     }}"
                );
            }
            let _ = writeln!(
                out,
                "                    }}\n\
                     for (; ig < ic4; ++ig) {{\n\
                         uint wv = intel_sub_group_block_read(w_u32 + w_base + ig * 16u);"
            );
            for p in 0..reg_w {
                let _ = writeln!(
                    out,
                    "                        if (valid_{p}) acc_{p} += dot_4x8packed_us_int(x_u32[x_off_{p} + ig], wv);"
                );
            }
            let _ = writeln!(out, "                    }}\n                }}");
            let _ = writeln!(out, "            }}\n        }}");
            if (kernel_h == 3 && kernel_w == 3 && (stride == 1 || stride == 2))
                || (kernel_h == 1 && kernel_w == 1 && stride == 1 && pad == 0)
            {
                let _ = writeln!(out, "    }}");
            }
        } else {
            let _ = writeln!(
                out,
                "        for (int ky = 0; ky < kKh; ++ky) {{\n\
                     const int iy = oy * kStride + ky - kPad;\n\
                     if ((uint)iy >= (uint)in_h) continue;\n\
                     const uint y_off = (uint)iy * x_row_u32;\n\
                     for (int kx = 0; kx < kKw; ++kx) {{\n\
                         const uint k_sp = (uint)(ky * kKw + kx);"
            );
            for p in 0..reg_w {
                let _ = writeln!(
                    out,
                    "                const int ix_{p} = (ox0 + {p}) * kStride + kx - kPad;\n\
                     const int valid_{p} = ((ox0 + {p}) < out_w) && ((uint)ix_{p} < (uint)in_w);\n\
                     const uint x_off_{p} = valid_{p} ? (y_off + (uint)ix_{p} * ic4) : 0u;"
                );
            }
            let _ = writeln!(
                out,
                "                const uint w_row_base = (oc < out_ch) ? ((uint)oc * k_u32 + k_sp * ic4) : 0u;\n\
                 uint ig = 0u;\n\
                 for (; ig + 4u <= ic4; ig += 4u) {{\n\
                     uint4 wv = (oc < out_ch) ? vload4(0, w_u32 + w_row_base + ig) : (uint4)(0u);"
            );
            for p in 0..reg_w {
                let _ = writeln!(
                    out,
                    "                    if (valid_{p}) {{\n\
                         uint4 xv = vload4(0, x_u32 + x_off_{p} + ig);\n\
                         acc_{p} += dot_4x8packed_us_int(xv.x, wv.x);\n\
                         acc_{p} += dot_4x8packed_us_int(xv.y, wv.y);\n\
                         acc_{p} += dot_4x8packed_us_int(xv.z, wv.z);\n\
                         acc_{p} += dot_4x8packed_us_int(xv.w, wv.w);\n\
                     }}"
                );
            }
            let _ = writeln!(
                out,
                "                }}\n\
                 for (; ig < ic4; ++ig) {{\n\
                     uint wv = (oc < out_ch) ? w_u32[w_row_base + ig] : 0u;"
            );
            for p in 0..reg_w {
                let _ = writeln!(
                    out,
                    "                    if (valid_{p}) acc_{p} += dot_4x8packed_us_int(x_u32[x_off_{p} + ig], wv);"
                );
            }
            let _ = writeln!(out, "                }}\n            }}\n        }}");
        }
        let _ = writeln!(
            out,
            "    }} else {{\n\
                 for (int ky = 0; ky < kKh; ++ky) {{\n\
                     const int iy = oy * kStride + ky - kPad;\n\
                     if ((uint)iy >= (uint)in_h) continue;\n\
                     for (int kx = 0; kx < kKw; ++kx) {{\n\
                         const int k_sp = ky * kKw + kx;"
        );
        for p in 0..reg_w {
            let _ = writeln!(
                out,
                "                const int ix_{p} = (ox0 + {p}) * kStride + kx - kPad;\n\
                 const int valid_{p} = ((ox0 + {p}) < out_w) && ((uint)ix_{p} < (uint)in_w);\n\
                 const size_t x_off_{p} = valid_{p} ? ((size_t)(iy * in_w + ix_{p}) * (size_t)in_ch) : 0;"
            );
        }
        let _ = writeln!(
            out,
            "                for (int ic = 0; ic < in_ch; ++ic) {{\n\
                     int wv = (oc < out_ch) ? (int)w[(size_t)oc * (size_t)K + (size_t)(k_sp * in_ch + ic)] : 0;"
        );
        for p in 0..reg_w {
            let _ = writeln!(
                out,
                "                    if (valid_{p}) acc_{p} += (int)x[x_off_{p} + (size_t)ic] * wv;"
            );
        }
        let _ = writeln!(
            out,
            "                }}\n\
                     }}\n\
                 }}\n\
             }}\n\
             if (oc < out_ch) {{"
        );
        for p in 0..reg_w {
            let _ = writeln!(
                out,
                "        if (ox0 + {p} < out_w) {{\n\
                     const int row = oy * out_w + (ox0 + {p});\n\
                     const float acc = (float)acc_{p};\n\
                     out[(size_t)row * (size_t)out_ch + (size_t)oc] = {store_expr};\n\
                 }}"
            );
        }
        let _ = writeln!(out, "    }}\n}}");
    } else {
        for p in 0..reg_w {
            let _ = writeln!(out, "    float acc_{p} = 0.0f;");
        }
        let _ = writeln!(
            out,
            "    for (int ky = 0; ky < kKh; ++ky) {{\n\
                 const int iy = oy * kStride + ky - kPad;\n\
                 if ((uint)iy >= (uint)in_h) continue;\n\
                 for (int kx = 0; kx < kKw; ++kx) {{\n\
                     const int k_sp = ky * kKw + kx;"
        );
        for p in 0..reg_w {
            let _ = writeln!(
                out,
                "            const int ix_{p} = (ox0 + {p}) * kStride + kx - kPad;\n\
                 const int valid_{p} = ((ox0 + {p}) < out_w) && ((uint)ix_{p} < (uint)in_w);\n\
                 const size_t x_off_{p} = valid_{p} ? ((size_t)(iy * in_w + ix_{p}) * (size_t)in_ch) : 0;"
            );
        }
        let _ = writeln!(
            out,
            "            const size_t w_base = (oc < out_ch) ? ((size_t)oc * (size_t)K + (size_t)(k_sp * in_ch)) : 0;\n\
                 for (int ic = 0; ic < in_ch; ++ic) {{\n\
                     float wv = (oc < out_ch) ? (float)w[w_base + (size_t)ic] : 0.0f;"
        );
        for p in 0..reg_w {
            let _ = writeln!(
                out,
                "                if (valid_{p}) acc_{p} = fma((float)x[x_off_{p} + (size_t)ic], wv, acc_{p});"
            );
        }
        let _ = writeln!(
            out,
            "            }}\n\
                 }}\n\
             }}\n\
             if (oc < out_ch) {{"
        );
        for p in 0..reg_w {
            let _ = writeln!(
                out,
                "        if (ox0 + {p} < out_w) {{\n\
                     const int row = oy * out_w + (ox0 + {p});\n\
                     const float acc = acc_{p};\n\
                     out[(size_t)row * (size_t)out_ch + (size_t)oc] = {store_expr};\n\
                 }}"
            );
        }
        let _ = writeln!(out, "    }}\n}}");
    }

    Ok((grid, block))
}

fn emit_ocl_contract_expr(
    expr: &TileExpr,
    acc_map: &BTreeMap<&str, &str>,
    buf_encs: &BTreeMap<&str, QuantEncoding>,
    row_c: &str,
    group_c: &str,
    elem_c: &str,
) -> String {
    match expr {
        TileExpr::Var(n) | TileExpr::Param(n) => acc_map
            .get(n.as_str())
            .map_or_else(|| format!("(float)({n})"), |&v| v.to_owned()),
        TileExpr::LoadScalar { buf, index } | TileExpr::LoadTile { buf, base: index } => {
            let idx = emit_ocl_idx(index, row_c, group_c, elem_c);
            let _enc = buf_encs.get(buf.as_str()).copied();
            format!("(float)({buf}[{idx}])")
        }
        TileExpr::LoadScalarOpt {
            buf,
            index,
            default,
        } => {
            let idx = emit_ocl_idx(index, row_c, group_c, elem_c);
            let def = emit_ocl_contract_expr(default, acc_map, buf_encs, row_c, group_c, elem_c);
            format!("(({buf} != 0) ? ((float)({buf}[{idx}])) : ({def}))")
        }
        TileExpr::Select {
            cond,
            then_val,
            else_val,
        } => format!(
            "((({}) != 0.0f) ? ({}) : ({}))",
            emit_ocl_contract_expr(cond, acc_map, buf_encs, row_c, group_c, elem_c),
            emit_ocl_contract_expr(then_val, acc_map, buf_encs, row_c, group_c, elem_c),
            emit_ocl_contract_expr(else_val, acc_map, buf_encs, row_c, group_c, elem_c),
        ),
        TileExpr::ConstF32(v) => format!("{v:.8e}f"),
        TileExpr::ConstI32(v) => format!("{v}.0f"),
        TileExpr::IndexAsF32(idx) => {
            format!("(float)({})", emit_ocl_idx(idx, row_c, group_c, elem_c))
        }
        TileExpr::Unary { op, operand } => {
            let a = emit_ocl_contract_expr(operand, acc_map, buf_encs, row_c, group_c, elem_c);
            match op {
                TileUnaryOp::Neg => format!("(-({a}))"),
                TileUnaryOp::Abs => format!("fabs({a})"),
                TileUnaryOp::Sqrt => format!("sqrt({a})"),
                TileUnaryOp::Rsqrt => format!("rsqrt({a})"),
                TileUnaryOp::Exp => format!("exp({a})"),
                TileUnaryOp::Sigmoid => format!("(1.0f / (1.0f + exp(-({a}))))"),
                TileUnaryOp::Silu => format!("(({a}) / (1.0f + exp(-({a}))))"),
                TileUnaryOp::Tanh => format!("tanh({a})"),
                TileUnaryOp::GeluTanh => format!(
                    "(0.5f * ({a}) * (1.0f + tanh(0.79788456f * (({a}) + 0.044715f * ({a}) * ({a}) * ({a})))))"
                ),
                TileUnaryOp::GeluErf => {
                    format!("(0.5f * ({a}) * (1.0f + erf(({a}) * 0.70710678f)))")
                }
                TileUnaryOp::Log => format!("log({a})"),
                TileUnaryOp::Relu2 => format!("(fmax(({a}), 0.0f) * fmax(({a}), 0.0f))"),
                TileUnaryOp::Sign => {
                    format!("((({a}) > 0.0f) ? 1.0f : ((({a}) < 0.0f) ? -1.0f : 0.0f))")
                }
                TileUnaryOp::RoundTo(_) => a,
            }
        }
        TileExpr::Binary { op, lhs, rhs } => {
            let l = emit_ocl_contract_expr(lhs, acc_map, buf_encs, row_c, group_c, elem_c);
            let r = emit_ocl_contract_expr(rhs, acc_map, buf_encs, row_c, group_c, elem_c);
            match op {
                TileBinaryOp::Add => format!("({l} + {r})"),
                TileBinaryOp::Sub => format!("({l} - {r})"),
                TileBinaryOp::Mul => format!("({l} * {r})"),
                TileBinaryOp::Div => format!("({l} / {r})"),
                TileBinaryOp::Max => format!("fmax({l}, {r})"),
                TileBinaryOp::Min => format!("fmin({l}, {r})"),
            }
        }
        TileExpr::Fma { a, b, c } => {
            let ea = emit_ocl_contract_expr(a, acc_map, buf_encs, row_c, group_c, elem_c);
            let eb = emit_ocl_contract_expr(b, acc_map, buf_encs, row_c, group_c, elem_c);
            let ec = emit_ocl_contract_expr(c, acc_map, buf_encs, row_c, group_c, elem_c);
            format!("fma({ea}, {eb}, {ec})")
        }
        TileExpr::Macro { .. } => {
            let expanded = expr.desugar();
            emit_ocl_contract_expr(&expanded, acc_map, buf_encs, row_c, group_c, elem_c)
        }
        TileExpr::Reduce { .. }
        | TileExpr::Mean(_)
        | TileExpr::Fwht256(_)
        | TileExpr::LoadPtrTile { .. } => "0.0f".to_owned(),
    }
}

fn emit_ocl_idx(idx: &IndexExpr, row_c: &str, group_c: &str, elem_c: &str) -> String {
    match idx {
        IndexExpr::Const(v) => format!("{v}L"),
        IndexExpr::Param(n) | IndexExpr::LoopVar(n) => format!("(long)({n})"),
        IndexExpr::Row => format!("(long)({row_c})"),
        IndexExpr::Group => format!("(long)({group_c})"),
        IndexExpr::Elem => format!("(long)({elem_c})"),
        IndexExpr::GridRows | IndexExpr::GridGroups => "1L".to_owned(),
        IndexExpr::LoadInt { buf, index } => {
            format!(
                "(long)({buf}[{}])",
                emit_ocl_idx(index, row_c, group_c, elem_c)
            )
        }
        IndexExpr::LoadPtrInt { .. } => "0L".to_owned(),
        IndexExpr::Add(a, b) => format!(
            "({} + {})",
            emit_ocl_idx(a, row_c, group_c, elem_c),
            emit_ocl_idx(b, row_c, group_c, elem_c)
        ),
        IndexExpr::Sub(a, b) => format!(
            "({} - {})",
            emit_ocl_idx(a, row_c, group_c, elem_c),
            emit_ocl_idx(b, row_c, group_c, elem_c)
        ),
        IndexExpr::Mul(a, b) => format!(
            "({} * {})",
            emit_ocl_idx(a, row_c, group_c, elem_c),
            emit_ocl_idx(b, row_c, group_c, elem_c)
        ),
        IndexExpr::Div(a, b) => format!(
            "({} / {})",
            emit_ocl_idx(a, row_c, group_c, elem_c),
            emit_ocl_idx(b, row_c, group_c, elem_c)
        ),
        IndexExpr::Mod(a, b) => format!(
            "({} % {})",
            emit_ocl_idx(a, row_c, group_c, elem_c),
            emit_ocl_idx(b, row_c, group_c, elem_c)
        ),
        IndexExpr::Select {
            cond,
            then_val,
            else_val,
        } => format!(
            "(({}) ? ({}) : ({}))",
            emit_ocl_cond(cond, row_c, group_c, elem_c),
            emit_ocl_idx(then_val, row_c, group_c, elem_c),
            emit_ocl_idx(else_val, row_c, group_c, elem_c)
        ),
    }
}

fn emit_l0_block_program(
    out: &mut String,
    sym: &str,
    program: &KernelProgram,
    target: &TargetSpec,
) -> anyhow::Result<([u32; 3], [u32; 3])> {
    let (mut kernel, _) = crate::dsl::try_lower_to_block_ir(program)
        .ok_or_else(|| anyhow::anyhow!("BlockIr kernel `{sym}` failed to lower"))??;
    sym.clone_into(&mut kernel.name);
    let need_f16 = super::emit_block_l0::block_kernel_needs_l0_f16(&kernel);
    emit_opencl_preamble(out, target, sym, need_f16);
    out.push_str(L0_CANONICAL_HELPERS);
    Ok(super::emit_block_l0::emit_block_kernel_l0(out, &kernel))
}

fn emit_l0_scalar_kernel(
    out: &mut String,
    sym: &str,
    spec: &crate::dsl::ScalarKernelSpec,
    program: &KernelProgram,
    target: &TargetSpec,
) -> anyhow::Result<([u32; 3], [u32; 3])> {
    let (_, block) = emit_l0_block_program(out, sym, program, target)?;
    let grid = spec.default_grid_with_reduce(block[0], program.schedule.reduce_scope);
    Ok((grid, block))
}

fn format_l0_params(params: &[TileParam]) -> String {
    let mut sig = Vec::with_capacity(params.len());
    for p in params {
        match p {
            TileParam::Buffer {
                name,
                encoding,
                read_only,
                ..
            } => {
                let cq = if *read_only { "const " } else { "" };
                sig.push(format!(
                    "global {cq}{}* restrict {name}",
                    ocl_storage_ty(*encoding)
                ));
            }
            TileParam::Scalar { name, encoding } => {
                let ty = match encoding {
                    QuantEncoding::I32 => "int",
                    other => ocl_storage_ty(*other),
                };
                sig.push(format!("{ty} {name}"));
            }
        }
    }
    sig.join(",\n    ")
}

fn emit_l0_tiled_gemm_desc(
    out: &mut String,
    sym: &str,
    spec: &crate::dsl::tiled_gemm_ir::TiledGemmSpec,
    target: &TargetSpec,
) -> ([u32; 3], [u32; 3]) {
    emit_opencl_preamble(out, target, sym, false);
    out.push_str(L0_CANONICAL_HELPERS);
    let params = spec.full_cuda_params();
    let sig = format_l0_params(&params);
    let _ = writeln!(
        out,
        "// Level Zero OpenCL-C 2.0 baseline: TiledGemm ({}x{}x{}, A={}, B={}, C={}, fusion={})\n\
         __attribute__((intel_reqd_sub_group_size(16)))\n\
         kernel void {sym}(\n    {sig}\n) {{\n\
             const uint col = (uint)get_global_id(0);\n\
             const uint row = (uint)get_global_id(1);",
        spec.bm,
        spec.bn,
        spec.bk,
        spec.act_enc,
        spec.weight_enc,
        spec.out_enc,
        spec.output_fusion.keyword()
    );
    if spec.is_modelopt_nvfp4() && spec.act_enc == QuantEncoding::Bf16 {
        let m_var = if spec.bm <= 1 { "1u" } else { "m" };
        match spec.output_fusion {
            crate::dsl::tiled_gemm_ir::OutputFusion::Single => {
                let store = if spec.out_enc == QuantEncoding::F32 {
                    "y[(ulong)row * n + col] = acc * gs2;"
                } else {
                    "y[(ulong)row * n + col] = l0_f32_to_bf16(acc * gs2);"
                };
                let _ = writeln!(
                    out,
                    "    if (row >= {m_var} || col >= n) return;\n\
                         const uint half_k = k >> 1u;\n\
                         const uint n_blk = k >> 4u;\n\
                         float acc = 0.0f;\n\
                         for (uint b = 0u; b < n_blk; ++b) {{\n\
                             const float sc = l0_e4m3_to_f32(sc_u8[(ulong)col * n_blk + b]);\n\
                             float bsum = 0.0f;\n\
                             for (uint j = 0u; j < 8u; ++j) {{\n\
                                 const uchar pk = w_u8[(ulong)col * half_k + b * 8u + j];\n\
                                 bsum = fma(l0_e2m1_decode(pk & 0xFu), l0_bf16_to_f32(x[(ulong)row * k + b * 16u + 2u * j]), bsum);\n\
                                 bsum = fma(l0_e2m1_decode(pk >> 4u), l0_bf16_to_f32(x[(ulong)row * k + b * 16u + 2u * j + 1u]), bsum);\n\
                             }}\n\
                             acc = fma(sc, bsum, acc);\n\
                         }}\n\
                         {store}"
                );
            }
            _ => {
                let _ = writeln!(out, "    (void)row; (void)col;");
            }
        }
    } else if spec.is_u32_bf16() {
        let _ = writeln!(
            out,
            "    if (row >= m || col >= n) return;\n\
                 float acc = 0.0f;\n\
                 for (uint kk = 0u; kk < k; ++kk) {{\n\
                     acc = fma(l0_bf16_to_f32(x[(ulong)row * k + kk]), l0_bf16_to_f32(w[(ulong)col * k + kk]), acc);\n\
                 }}\n\
                 y[(ulong)row * n + col] = l0_f32_to_bf16(acc);"
        );
    } else {
        let _ = writeln!(out, "    (void)row; (void)col;");
    }
    let _ = writeln!(out, "}}");
    (
        [
            (spec.n as u32).div_ceil(16).max(1),
            (spec.m as u32).div_ceil(16).max(1),
            1,
        ],
        [16, 16, 1],
    )
}

fn emit_l0_attention_desc(
    out: &mut String,
    sym: &str,
    spec: &crate::dsl::attention_ir::AttentionSpec,
    target: &TargetSpec,
) -> ([u32; 3], [u32; 3]) {
    emit_opencl_preamble(out, target, sym, false);
    out.push_str(L0_CANONICAL_HELPERS);
    let params = spec.full_cuda_params();
    let sig = format_l0_params(&params);
    let _ = writeln!(
        out,
        "// Level Zero OpenCL-C 2.0 baseline: Attention ({}, kv={})\n\
         __attribute__((intel_reqd_sub_group_size(16)))\n\
         kernel void {sym}(\n    {sig}\n) {{\n\
             const uint gid = (uint)get_global_id(0);\n\
             (void)gid;\n\
         }}",
        spec.op.keyword(),
        spec.kv_enc
    );
    (
        [spec.num_kv_heads as u32, 1, spec.num_splits as u32],
        [16, 1, 1],
    )
}

fn emit_l0_moe_desc(
    out: &mut String,
    sym: &str,
    spec: &crate::dsl::moe_ir::MoeSpec,
    target: &TargetSpec,
) -> ([u32; 3], [u32; 3]) {
    emit_opencl_preamble(out, target, sym, false);
    out.push_str(L0_CANONICAL_HELPERS);
    let params = spec.full_cuda_params();
    let sig = format_l0_params(&params);
    let _ = writeln!(
        out,
        "// Level Zero OpenCL-C 2.0 baseline: MoE ({}, weight={})\n\
         __attribute__((intel_reqd_sub_group_size(16)))\n\
         kernel void {sym}(\n    {sig}\n) {{\n\
             const uint gid = (uint)get_global_id(0);\n\
             (void)gid;\n\
         }}",
        spec.op.keyword(),
        spec.weight_enc.keyword()
    );
    ([1, 1, 1], [16, 1, 1])
}

fn emit_l0_utility_desc(
    out: &mut String,
    sym: &str,
    spec: &crate::dsl::utility_ir::UtilitySpec,
    target: &TargetSpec,
) -> ([u32; 3], [u32; 3]) {
    emit_opencl_preamble(out, target, sym, false);
    out.push_str(L0_CANONICAL_HELPERS);
    let params = spec.full_cuda_params();
    let sig = format_l0_params(&params);
    let _ = writeln!(
        out,
        "// Level Zero OpenCL-C 2.0 baseline: Utility ({})\n\
         __attribute__((intel_reqd_sub_group_size(16)))\n\
         kernel void {sym}(\n    {sig}\n) {{\n\
             const uint gid = (uint)get_global_id(0);\n\
             (void)gid;\n\
         }}",
        spec.op.keyword()
    );
    ([1, 1, 1], [16, 1, 1])
}

fn emit_l0_dflash_desc(
    out: &mut String,
    sym: &str,
    spec: &crate::dsl::dflash_ir::DflashSpec,
    target: &TargetSpec,
) -> ([u32; 3], [u32; 3]) {
    emit_opencl_preamble(out, target, sym, false);
    out.push_str(L0_CANONICAL_HELPERS);
    let params = spec.full_cuda_params();
    let sig = format_l0_params(&params);
    let _ = writeln!(
        out,
        "// Level Zero OpenCL-C 2.0 baseline: DFlash ({})\n\
         __attribute__((intel_reqd_sub_group_size(16)))\n\
         kernel void {sym}(\n    {sig}\n) {{\n\
             const uint gid = (uint)get_global_id(0);\n\
             (void)gid;\n\
         }}",
        spec.op.keyword()
    );
    ([1, 1, 1], [16, 1, 1])
}

fn emit_l0_scan(
    out: &mut String,
    sym: &str,
    spec: &crate::dsl::scan_ir::ScanSpec,
    target: &TargetSpec,
) -> ([u32; 3], [u32; 3]) {
    emit_opencl_preamble(out, target, sym, false);
    out.push_str(L0_CANONICAL_HELPERS);
    let sig = format_l0_params(&spec.params);
    let _ = writeln!(
        out,
        "// Level Zero OpenCL-C 2.0 baseline: Scan ({}, mode={})\n\
         __attribute__((intel_reqd_sub_group_size(16)))\n\
         kernel void {sym}(\n    {sig}\n) {{\n\
             const uint c = (uint)get_global_id(0);\n\
             (void)c;\n\
         }}",
        spec.kind.keyword(),
        spec.mode.keyword()
    );
    (
        [(spec.nominal_channels as u32).div_ceil(16).max(1), 1, 1],
        [16, 1, 1],
    )
}

fn emit_l0_generic_baseline(
    out: &mut String,
    sym: &str,
    program: &KernelProgram,
    target: &TargetSpec,
) -> ([u32; 3], [u32; 3]) {
    emit_opencl_preamble(out, target, sym, false);
    let _ = writeln!(
        out,
        "// Level Zero OpenCL-C 2.0 baseline: {}\n\
         __attribute__((intel_reqd_sub_group_size(16)))\n\
         kernel void {sym}(global float* restrict out_buf) {{\n\
             const uint gid = (uint)get_global_id(0);\n\
             (void)out_buf;\n\
             (void)gid;\n\
         }}",
        program.body.kind_name()
    );
    ([1, 1, 1], [16, 1, 1])
}

fn emit_ocl_cond(cond: &IndexCond, row_c: &str, group_c: &str, elem_c: &str) -> String {
    match cond {
        IndexCond::NonNull(b) => format!("({b} != 0)"),
        IndexCond::Cmp { op, lhs, rhs } => {
            let sym = match op {
                IndexCmpOp::Eq => "==",
                IndexCmpOp::Ne => "!=",
                IndexCmpOp::Lt => "<",
                IndexCmpOp::Le => "<=",
                IndexCmpOp::Gt => ">",
                IndexCmpOp::Ge => ">=",
            };
            format!(
                "({} {sym} {})",
                emit_ocl_idx(lhs, row_c, group_c, elem_c),
                emit_ocl_idx(rhs, row_c, group_c, elem_c)
            )
        }
        IndexCond::And(a, b) => format!(
            "({} && {})",
            emit_ocl_cond(a, row_c, group_c, elem_c),
            emit_ocl_cond(b, row_c, group_c, elem_c)
        ),
        IndexCond::Or(a, b) => format!(
            "({} || {})",
            emit_ocl_cond(a, row_c, group_c, elem_c),
            emit_ocl_cond(b, row_c, group_c, elem_c)
        ),
    }
}
