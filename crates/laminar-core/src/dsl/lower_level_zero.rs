//! Intel Level Zero (`libze_loader.so.1`) OpenCL-C 2.0 → SPIR-V lowerer for declarative
//! `.lam` [`KernelProgram`]s (`Contract(Conv2d)` and `TileProgram`).
//!
//! Lowers portable `stdlib/vision.lam` kernels natively onto Intel Gen12.2 Iris Xe (`96 EU`,
//! `intel_reqd_sub_group_size(16)`, `cl_intel_subgroups`, hardware `dot_4x8packed_us_int` `dp4a`,
//! and `sub_group_reduce_*`), sharing the exact same `oc16_ic4` (`[ceil(OC/16), kh*kw, ceil(IC/4), 16, 4]`)
//! pre-packed weight buffer layout as [`crate::dsl::lower_cpu`] AVX-VNNI so a single packed
//! weight tensor executes with coalesced `intel_sub_group_block_read` on Iris Xe and `vmovdqu`
//! on Raptor Lake-P CPU with zero layout conversion.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use anyhow::bail;

use crate::{
    dsl::{
        EmittedKernelSource, TargetArch,
        contract_ir::{ContractGeometry, ContractSpec},
        spec::{KernelBody, KernelProgram, QuantEncoding},
        tile_ir::{
            IndexCmpOp, IndexCond, IndexExpr, TileBinaryOp, TileDomain, TileExpr, TileParam,
            TileProgramSpec, TileReduceKind, TileStmt, TileStoreOp, TileUnaryOp, ValueKind,
        },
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

/// Returns `(group_count [gx, gy, gz], group_size [lx, ly, lz])` for dispatching a Level Zero
/// `TileProgram` kernel across `rows` rows (1 SIMD16 subgroup per row).
#[must_use]
pub fn level_zero_tile_program_dispatch(rows: usize) -> ([u32; 3], [u32; 3]) {
    ([rows.max(1) as u32, 1, 1], [16, 1, 1])
}

/// Lowers a declarative [`KernelProgram`] (`Contract(Conv2d)` or `TileProgram`) into Intel Level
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
        KernelBody::TileProgram(spec) => {
            emit_l0_tile_program(&mut src, &entry_symbol, spec, target)?
        }
        KernelBody::ScalarKernel(spec) => {
            emit_l0_scalar_kernel(&mut src, &entry_symbol, spec, program, target)?
        }
        KernelBody::TiledGemmDesc(spec) => {
            emit_l0_tiled_gemm_desc(&mut src, &entry_symbol, spec, target)
        }
        KernelBody::AttentionDesc(spec) => {
            emit_l0_attention_desc(&mut src, &entry_symbol, spec, target)
        }
        KernelBody::MoeDesc(spec) => emit_l0_moe_desc(&mut src, &entry_symbol, spec, target),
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

static inline float l0_sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }
static inline float l0_silu(float x) { return x * l0_sigmoid(x); }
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

fn emit_l0_scalar_kernel(
    out: &mut String,
    sym: &str,
    spec: &crate::dsl::ScalarKernelSpec,
    program: &KernelProgram,
    target: &TargetSpec,
) -> anyhow::Result<([u32; 3], [u32; 3])> {
    let (kernel, _) = crate::dsl::try_lower_to_block_ir(program)
        .ok_or_else(|| anyhow::anyhow!("ScalarKernel `{sym}` failed to lower to BlockIr"))??;

    let need_f16 = spec.params.iter().any(|p| {
        matches!(
            p,
            TileParam::Buffer {
                encoding: QuantEncoding::F16,
                ..
            }
        )
    });
    let has_bf16_buf = spec.params.iter().any(|p| {
        matches!(
            p,
            TileParam::Buffer {
                encoding: QuantEncoding::Bf16,
                ..
            }
        )
    });
    emit_opencl_preamble(out, target, sym, need_f16);
    if has_bf16_buf {
        out.push_str(L0_CANONICAL_HELPERS);
    }

    let mut sig = Vec::with_capacity(spec.params.len());
    for p in &spec.params {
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

    let threads = kernel.launch.block_dim[0].max(16);
    let _ = writeln!(
        out,
        "__attribute__((reqd_work_group_size({threads}, 1, 1)))\n\
         kernel void {sym}(\n    {}\n) {{",
        sig.join(",\n    ")
    );
    for sh in &kernel.shared_allocs {
        let _ = writeln!(
            out,
            "    local {} {}[{}];",
            ocl_block_scalar_ty(sh.elem_ty),
            sh.name,
            sh.count
        );
    }
    for stmt in &kernel.body {
        emit_l0_block_stmt(out, stmt, "    ");
    }
    out.push_str("}\n");

    Ok((spec.default_grid(threads), [threads, 1, 1]))
}

const fn ocl_block_scalar_ty(ty: crate::dsl::ScalarType) -> &'static str {
    use crate::dsl::ScalarType;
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

#[expect(
    clippy::too_many_lines,
    reason = "Formats all BlockIr scalar expressions into OpenCL-C 2.0."
)]
fn emit_l0_block_expr(expr: &crate::dsl::BlockExpr) -> String {
    use crate::dsl::{
        BlockBinaryOp, BlockBuiltin, BlockExpr, BlockUnaryOp, CodecConvertOp, ScalarType,
    };
    match expr {
        BlockExpr::BoolLit(b) => if *b { "1" } else { "0" }.to_owned(),
        BlockExpr::IntLit(v, ScalarType::I64) => format!("{v}L"),
        BlockExpr::IntLit(v, _) => format!("{v}"),
        BlockExpr::UIntLit(v, ScalarType::U64) => format!("{v}UL"),
        BlockExpr::UIntLit(v, _) => format!("{v}u"),
        BlockExpr::FloatLit(v, ScalarType::F64) => format!("({v:.17e})"),
        BlockExpr::FloatLit(v, _) => format!("({:.9e}f)", *v as f32),
        BlockExpr::Var(n) => n.clone(),
        BlockExpr::Builtin(b) => match b {
            BlockBuiltin::BlockIdxX => "((uint)get_group_id(0))".to_owned(),
            BlockBuiltin::BlockIdxY => "((uint)get_group_id(1))".to_owned(),
            BlockBuiltin::BlockIdxZ => "((uint)get_group_id(2))".to_owned(),
            BlockBuiltin::ThreadIdxX => "((uint)get_local_id(0))".to_owned(),
            BlockBuiltin::ThreadIdxY => "((uint)get_local_id(1))".to_owned(),
            BlockBuiltin::ThreadIdxZ => "((uint)get_local_id(2))".to_owned(),
            BlockBuiltin::BlockDimX => "((uint)get_local_size(0))".to_owned(),
            BlockBuiltin::GridDimX => "((uint)get_num_groups(0))".to_owned(),
            BlockBuiltin::WarpId => "((uint)(get_local_id(0) >> 4))".to_owned(),
            BlockBuiltin::LaneId => "((uint)(get_local_id(0) & 15))".to_owned(),
        },
        BlockExpr::Load { buf, index, .. } => format!("{buf}[{}]", emit_l0_block_expr(index)),
        BlockExpr::Unary { op, expr } => {
            let x = emit_l0_block_expr(expr);
            match op {
                BlockUnaryOp::Neg => format!("(-({x}))"),
                BlockUnaryOp::Not => format!("(!({x}))"),
                BlockUnaryOp::Abs => format!("fabs({x})"),
                BlockUnaryOp::Sqrt => format!("sqrt({x})"),
                BlockUnaryOp::Rsqrt => format!("rsqrt({x})"),
                BlockUnaryOp::Exp => format!("exp({x})"),
                BlockUnaryOp::Log => format!("log({x})"),
                BlockUnaryOp::Tanh => format!("tanh({x})"),
                BlockUnaryOp::Sigmoid => format!("(1.0f / (1.0f + exp(-({x}))))"),
                BlockUnaryOp::Silu => format!("(({x}) / (1.0f + exp(-({x}))))"),
                BlockUnaryOp::Floor => format!("floor({x})"),
                BlockUnaryOp::Ceil => format!("ceil({x})"),
                BlockUnaryOp::RoundEven => format!("rint({x})"),
                BlockUnaryOp::Sin => format!("sin({x})"),
                BlockUnaryOp::Cos => format!("cos({x})"),
            }
        }
        BlockExpr::Binary { op, lhs, rhs } => {
            let l = emit_l0_block_expr(lhs);
            let r = emit_l0_block_expr(rhs);
            match op {
                BlockBinaryOp::Min => format!("fmin({l}, {r})"),
                BlockBinaryOp::Max => format!("fmax({l}, {r})"),
                BlockBinaryOp::Pow => format!("pow({l}, {r})"),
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
            "fma({}, {}, {})",
            emit_l0_block_expr(a),
            emit_l0_block_expr(b),
            emit_l0_block_expr(c)
        ),
        BlockExpr::Select {
            cond,
            then_val,
            else_val,
        } => format!(
            "(({}) ? ({}) : ({}))",
            emit_l0_block_expr(cond),
            emit_l0_block_expr(then_val),
            emit_l0_block_expr(else_val)
        ),
        BlockExpr::Cast { expr, to } => {
            format!(
                "(({})({}))",
                ocl_block_scalar_ty(*to),
                emit_l0_block_expr(expr)
            )
        }
        BlockExpr::CodecConvert { op, expr } => {
            let x = emit_l0_block_expr(expr);
            match op {
                CodecConvertOp::Bf16ToF32 => format!("l0_bf16_to_f32({x})"),
                CodecConvertOp::F32ToBf16 => format!("l0_f32_to_bf16({x})"),
                CodecConvertOp::F16ToF32 => format!("((float)({x}))"),
                CodecConvertOp::F32ToF16 => format!("((half)({x}))"),
                _ => x,
            }
        }
        _ => "0.0f".to_owned(),
    }
}

fn emit_l0_lane_stmt(out: &mut String, stmt: &crate::dsl::LaneStmt, ind: &str) {
    use crate::dsl::{BlockType, ForStep, LaneStmt};
    match stmt {
        LaneStmt::Let { name, ty, expr } => {
            let ty_s = match ty {
                BlockType::Scalar(s) => ocl_block_scalar_ty(*s),
                _ => "float",
            };
            let _ = writeln!(out, "{ind}{ty_s} {name} = {};", emit_l0_block_expr(expr));
        }
        LaneStmt::Assign { name, expr } => {
            let _ = writeln!(out, "{ind}{name} = {};", emit_l0_block_expr(expr));
        }
        LaneStmt::Store {
            buf, index, value, ..
        } => {
            let _ = writeln!(
                out,
                "{ind}{buf}[{}] = {};",
                emit_l0_block_expr(index),
                emit_l0_block_expr(value)
            );
        }
        LaneStmt::If {
            cond,
            then_body,
            else_body,
        } => {
            let _ = writeln!(out, "{ind}if ({}) {{", emit_l0_block_expr(cond));
            let inner = format!("{ind}    ");
            for s in then_body {
                emit_l0_lane_stmt(out, s, &inner);
            }
            if !else_body.is_empty() {
                let _ = writeln!(out, "{ind}}} else {{");
                for s in else_body {
                    emit_l0_lane_stmt(out, s, &inner);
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
            let (cmp, inc) = match step {
                ForStep::Add(s) => ("<", format!("{var} += {}", emit_l0_block_expr(s))),
                ForStep::Shr(sh) => (">", format!("{var} >>= {sh}u")),
            };
            let _ = writeln!(
                out,
                "{ind}for ({ty_s} {var} = {}; {var} {cmp} {}; {inc}) {{",
                emit_l0_block_expr(start),
                emit_l0_block_expr(end)
            );
            let inner = format!("{ind}    ");
            for s in body {
                emit_l0_lane_stmt(out, s, &inner);
            }
            let _ = writeln!(out, "{ind}}}");
        }
        _ => {}
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "Formats CTA-level BlockIr statements including tree reductions into OpenCL-C 2.0."
)]
fn emit_l0_block_stmt(out: &mut String, stmt: &crate::dsl::BlockStmt, ind: &str) {
    use crate::dsl::{BlockReduceOp, BlockStmt, BlockType, ForStep};
    match stmt {
        BlockStmt::Let { name, ty, expr } => {
            let ty_s = match ty {
                BlockType::Scalar(s) => ocl_block_scalar_ty(*s),
                _ => "float",
            };
            let _ = writeln!(out, "{ind}{ty_s} {name} = {};", emit_l0_block_expr(expr));
        }
        BlockStmt::Assign { name, expr } => {
            let _ = writeln!(out, "{ind}{name} = {};", emit_l0_block_expr(expr));
        }
        BlockStmt::Store {
            buf, index, value, ..
        } => {
            let _ = writeln!(
                out,
                "{ind}{buf}[{}] = {};",
                emit_l0_block_expr(index),
                emit_l0_block_expr(value)
            );
        }
        BlockStmt::UniformEarlyReturn { cond } => {
            let _ = writeln!(out, "{ind}if ({}) return;", emit_l0_block_expr(cond));
        }
        BlockStmt::LanePredicated { cond, body } => {
            let _ = writeln!(out, "{ind}if ({}) {{", emit_l0_block_expr(cond));
            let inner = format!("{ind}    ");
            for s in body {
                emit_l0_lane_stmt(out, s, &inner);
            }
            let _ = writeln!(out, "{ind}}}");
        }
        BlockStmt::LaneIf {
            cond,
            then_body,
            else_body,
        } => {
            let _ = writeln!(out, "{ind}if ({}) {{", emit_l0_block_expr(cond));
            let inner = format!("{ind}    ");
            for s in then_body {
                emit_l0_lane_stmt(out, s, &inner);
            }
            if !else_body.is_empty() {
                let _ = writeln!(out, "{ind}}} else {{");
                for s in else_body {
                    emit_l0_lane_stmt(out, s, &inner);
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
            let (cmp, inc) = match step {
                ForStep::Add(s) => ("<", format!("{var} += {}", emit_l0_block_expr(s))),
                ForStep::Shr(sh) => (">", format!("{var} >>= {sh}u")),
            };
            let _ = writeln!(
                out,
                "{ind}for ({ty_s} {var} = {}; {var} {cmp} {}; {inc}) {{",
                emit_l0_block_expr(start),
                emit_l0_block_expr(end)
            );
            let inner = format!("{ind}    ");
            for s in body {
                emit_l0_lane_stmt(out, s, &inner);
            }
            let _ = writeln!(out, "{ind}}}");
        }
        BlockStmt::BlockReduce {
            dst,
            op,
            value,
            scratch,
            width,
            trailing_barrier,
        } => {
            let _ = writeln!(
                out,
                "{ind}{scratch}[get_local_id(0)] = {};",
                emit_l0_block_expr(value)
            );
            let _ = writeln!(out, "{ind}barrier(CLK_LOCAL_MEM_FENCE);");
            let combine = match op {
                BlockReduceOp::Sum => {
                    format!("{scratch}[get_local_id(0)] += {scratch}[get_local_id(0) + __s];")
                }
                BlockReduceOp::Max => format!(
                    "{scratch}[get_local_id(0)] = fmax({scratch}[get_local_id(0)], {scratch}[get_local_id(0) + __s]);"
                ),
                BlockReduceOp::Min => format!(
                    "{scratch}[get_local_id(0)] = fmin({scratch}[get_local_id(0)], {scratch}[get_local_id(0) + __s]);"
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
            let _ = writeln!(out, "{ind}float {dst} = {scratch}[0];");
            if *trailing_barrier {
                let _ = writeln!(out, "{ind}barrier(CLK_LOCAL_MEM_FENCE);");
            }
        }
        _ => {}
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "Handles ElementParallel, RowParallel, WarpRowParallel, and GroupRowParallel TileProgram domains."
)]
fn emit_l0_tile_program(
    out: &mut String,
    sym: &str,
    spec: &TileProgramSpec,
    target: &TargetSpec,
) -> anyhow::Result<([u32; 3], [u32; 3])> {
    let lowered = spec.lowered_form();
    let spec = &lowered;
    let need_f16 = spec.params.iter().any(|p| {
        matches!(
            p,
            TileParam::Buffer {
                encoding: QuantEncoding::F16,
                ..
            }
        )
    });
    let has_bf16_buf = spec.params.iter().any(|p| {
        matches!(
            p,
            TileParam::Buffer {
                encoding: QuantEncoding::Bf16,
                ..
            }
        )
    });
    emit_opencl_preamble(out, target, sym, need_f16);
    if has_bf16_buf {
        out.push_str(L0_CANONICAL_HELPERS);
    }

    let mut sig = Vec::with_capacity(spec.params.len());
    for p in &spec.params {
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

    if let TileDomain::ElementParallel { count } = &spec.domain {
        let count_c = emit_ocl_idx(count, "0", "0", "0");
        let _ = writeln!(
            out,
            "__attribute__((intel_reqd_sub_group_size(16)))\n\
             __attribute__((reqd_work_group_size(16, 1, 1)))\n\
             kernel void {sym}(\n    {}\n) {{\n\
                 const long _width = {count_c};\n\
                 const long _gid = (long)get_global_id(0);\n\
                 const long row = 0L;\n\
                 const long _lane = _gid;\n\
                 if (_gid >= _width) return;",
            sig.join(",\n    ")
        );
        let mut tile_exprs: BTreeMap<String, TileExpr> = BTreeMap::new();
        let mat_tiles: BTreeSet<String> = BTreeSet::new();
        let mut scalar_vars: BTreeMap<String, String> = BTreeMap::new();
        for stmt in &spec.stmts {
            match stmt {
                TileStmt::Let { name, expr, .. } => {
                    let inlined = inline_tile_expr(expr, &tile_exprs);
                    let rhs =
                        emit_ocl_tile_expr_typed(&inlined, spec, &mat_tiles, &scalar_vars, "_gid");
                    let _ = writeln!(out, "    const float {name} = {rhs};");
                    scalar_vars.insert(name.clone(), name.clone());
                    tile_exprs.insert(name.clone(), TileExpr::Var(name.clone()));
                }
                TileStmt::Store {
                    buf,
                    base,
                    value,
                    op,
                } => {
                    let (_, enc, _, _) = spec
                        .buffer_param(buf)
                        .ok_or_else(|| anyhow::anyhow!("unknown TileProgram buffer `{buf}`"))?;
                    let idx = format!("({}) + _gid", emit_ocl_idx(base, "0", "0", "_gid"));
                    let inlined = inline_tile_expr(value, &tile_exprs);
                    let rhs =
                        emit_ocl_tile_expr_typed(&inlined, spec, &mat_tiles, &scalar_vars, "_gid");
                    let val = match op {
                        TileStoreOp::Assign => ocl_cast_store(&rhs, enc),
                        TileStoreOp::AddAssign => {
                            let cur = ocl_load_buf(buf, enc, &idx);
                            ocl_cast_store(&format!("({cur} + ({rhs}))"), enc)
                        }
                    };
                    let _ = writeln!(out, "    {buf}[{idx}] = {val};");
                }
                _ => {}
            }
        }
        let _ = writeln!(out, "}}");
        return Ok(([1, 1, 1], [16, 1, 1]));
    }

    let (rows_idx, width_idx, is_grouped) = match &spec.domain {
        TileDomain::RowParallel { rows, width } | TileDomain::WarpRowParallel { rows, width } => {
            (rows, width, false)
        }
        TileDomain::GroupRowParallel {
            rows, group_width, ..
        } => (rows, group_width, true),
        TileDomain::ElementParallel { .. } => unreachable!(),
    };

    let rows_c = emit_ocl_idx(rows_idx, "0", "0", "0");
    let width_c = emit_ocl_idx(width_idx, "0", "0", "0");
    let static_width = width_idx.eval_const().and_then(|v| usize::try_from(v).ok());
    let group_decl = if is_grouped {
        "\n    const long group = (long)get_group_id(1);"
    } else {
        ""
    };

    let _ = writeln!(
        out,
        "__attribute__((intel_reqd_sub_group_size(16)))\n\
         __attribute__((reqd_work_group_size(16, 1, 1)))\n\
         kernel void {sym}(\n    {}\n) {{\n\
             const long _rows = {rows_c};\n\
             const long _width = {width_c};\n\
             const long row = (long)get_group_id(0);{group_decl}\n\
             const long _lane = (long)get_local_id(0);\n\
             if (row >= _rows) return;",
        sig.join(",\n    ")
    );

    // Track immutable tile expressions symbolically and materialize mutable tile variables into
    // private per-lane registers (`float _t_<name>[ceil(W/16)]`), hoisting every `Reduce`/`Mean`
    // into a hardware `sub_group_reduce_*` scalar pass (zero SLM, zero workgroup barriers!).
    let mut tile_exprs: BTreeMap<String, TileExpr> = BTreeMap::new();
    let mut mat_tiles: BTreeSet<String> = BTreeSet::new();
    let mut scalar_vars: BTreeMap<String, String> = BTreeMap::new();
    let mut red_id = 0usize;

    let kinds = spec.infer_value_kinds();
    emit_ocl_tile_stmts(
        out,
        "    ",
        &spec.stmts,
        spec,
        static_width,
        &kinds,
        &mut tile_exprs,
        &mut mat_tiles,
        &mut scalar_vars,
        &mut red_id,
    )?;

    let _ = writeln!(out, "}}");

    let default_rows = match rows_idx {
        IndexExpr::Const(v) => usize::try_from(*v).unwrap_or(1),
        _ => 1,
    };
    Ok(level_zero_tile_program_dispatch(default_rows))
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Recursive TileProgram -> OpenCL-C statement emitter tracking symbolic/materialized tiles and hoisted subgroup reductions"
)]
fn emit_ocl_tile_stmts(
    out: &mut String,
    indent: &str,
    stmts: &[TileStmt],
    spec: &TileProgramSpec,
    static_width: Option<usize>,
    kinds: &BTreeMap<String, ValueKind>,
    tile_exprs: &mut BTreeMap<String, TileExpr>,
    mat_tiles: &mut BTreeSet<String>,
    scalar_vars: &mut BTreeMap<String, String>,
    red_id: &mut usize,
) -> anyhow::Result<()> {
    for stmt in stmts {
        match stmt {
            TileStmt::LetInt {
                name,
                mutable,
                expr,
            } => {
                let cq = if *mutable { "" } else { "const " };
                let rhs = emit_ocl_idx(expr, "row", "0", "0");
                let _ = writeln!(out, "{indent}{cq}long {name} = {rhs};");
            }
            TileStmt::AssignInt { name, expr } => {
                let rhs = emit_ocl_idx(expr, "row", "0", "0");
                let _ = writeln!(out, "{indent}{name} = {rhs};");
            }
            TileStmt::Let {
                name,
                mutable,
                expr,
            } => {
                let desugared = inline_tile_expr(&expr.desugar(), tile_exprs);
                let rewritten = hoist_ocl_reductions(
                    out,
                    indent,
                    &desugared,
                    static_width,
                    mat_tiles,
                    scalar_vars,
                    red_id,
                );
                if kinds.get(name).copied() == Some(ValueKind::Tile) {
                    if *mutable {
                        let Some(w) = static_width.filter(|&w| w > 0 && w <= 512) else {
                            bail!(
                                "emit_level_zero mutable tile `{name}` requires compile-time width in 1..=512, got {static_width:?}"
                            );
                        };
                        let slots = w.div_ceil(16);
                        let val_c = emit_ocl_tile_expr(&rewritten, mat_tiles, scalar_vars, "_e");
                        if w == 16 {
                            let _ = writeln!(
                                out,
                                "{indent}float _t_{name}[1];\n\
                                 {indent}{{ const long _e = _lane; _t_{name}[0] = {val_c}; }}"
                            );
                        } else if w.is_multiple_of(16) {
                            let _ = writeln!(
                                out,
                                "{indent}float _t_{name}[{slots}];\n\
                                 {indent}for (long _s = 0L; _s < {slots}L; ++_s) {{\n\
                                 {indent}    const long _e = (_s << 4L) + _lane;\n\
                                 {indent}    _t_{name}[_s] = {val_c};\n\
                                 {indent}}}"
                            );
                        } else {
                            let _ = writeln!(
                                out,
                                "{indent}float _t_{name}[{slots}];\n\
                                 {indent}for (long _s = 0L; _s < {slots}L; ++_s) {{\n\
                                 {indent}    const long _e = (_s << 4L) + _lane;\n\
                                 {indent}    if (_e < _width) _t_{name}[_s] = {val_c};\n\
                                 {indent}}}"
                            );
                        }
                        tile_exprs.remove(name);
                        mat_tiles.insert(name.clone());
                    } else {
                        tile_exprs.insert(name.clone(), rewritten);
                    }
                } else {
                    let cq = if *mutable { "" } else { "const " };
                    let rhs = emit_ocl_tile_expr(&rewritten, mat_tiles, scalar_vars, "0");
                    let _ = writeln!(out, "{indent}{cq}float {name} = {rhs};");
                    scalar_vars.insert(name.clone(), name.clone());
                }
            }
            TileStmt::Assign { name, expr, op } => {
                let desugared = inline_tile_expr(&expr.desugar(), tile_exprs);
                let rewritten = hoist_ocl_reductions(
                    out,
                    indent,
                    &desugared,
                    static_width,
                    mat_tiles,
                    scalar_vars,
                    red_id,
                );
                let sym_op = match op {
                    TileStoreOp::Assign => "=",
                    TileStoreOp::AddAssign => "+=",
                };
                if mat_tiles.contains(name) {
                    let w = static_width.unwrap_or(16);
                    let slots = w.div_ceil(16);
                    let val_c = emit_ocl_tile_expr(&rewritten, mat_tiles, scalar_vars, "_e");
                    if w == 16 {
                        let _ = writeln!(
                            out,
                            "{indent}{{ const long _e = _lane; _t_{name}[0] {sym_op} {val_c}; }}"
                        );
                    } else if w.is_multiple_of(16) {
                        let _ = writeln!(
                            out,
                            "{indent}for (long _s = 0L; _s < {slots}L; ++_s) {{\n\
                             {indent}    const long _e = (_s << 4L) + _lane;\n\
                             {indent}    _t_{name}[_s] {sym_op} {val_c};\n\
                             {indent}}}"
                        );
                    } else {
                        let _ = writeln!(
                            out,
                            "{indent}for (long _s = 0L; _s < {slots}L; ++_s) {{\n\
                             {indent}    const long _e = (_s << 4L) + _lane;\n\
                             {indent}    if (_e < _width) _t_{name}[_s] {sym_op} {val_c};\n\
                             {indent}}}"
                        );
                    }
                } else if kinds.get(name).copied() == Some(ValueKind::Tile) {
                    let next = match op {
                        TileStoreOp::Assign => rewritten,
                        TileStoreOp::AddAssign => {
                            let prev = tile_exprs
                                .get(name)
                                .cloned()
                                .unwrap_or(TileExpr::ConstF32(0.0));
                            TileExpr::Binary {
                                op: TileBinaryOp::Add,
                                lhs: Box::new(prev),
                                rhs: Box::new(rewritten),
                            }
                        }
                    };
                    tile_exprs.insert(name.clone(), next);
                } else {
                    let rhs = emit_ocl_tile_expr(&rewritten, mat_tiles, scalar_vars, "0");
                    let _ = writeln!(out, "{indent}{name} {sym_op} {rhs};");
                }
            }
            TileStmt::Store {
                buf,
                base,
                value,
                op,
            } => {
                let Some((_, enc, _, _)) = spec.buffer_param(buf) else {
                    continue;
                };
                let desugared = inline_tile_expr(&value.desugar(), tile_exprs);
                let rewritten = hoist_ocl_reductions(
                    out,
                    indent,
                    &desugared,
                    static_width,
                    mat_tiles,
                    scalar_vars,
                    red_id,
                );
                let idx_c = format!("({}) + _e", emit_ocl_idx(base, "row", "0", "_e"));
                let val_c = emit_ocl_tile_expr(&rewritten, mat_tiles, scalar_vars, "_e");
                let final_v = match op {
                    TileStoreOp::Assign => val_c,
                    TileStoreOp::AddAssign => format!("((float)({buf}[{idx_c}]) + ({val_c}))"),
                };
                let st = ocl_cast_store(&final_v, enc);
                if static_width == Some(16) {
                    let _ = writeln!(
                        out,
                        "{indent}{{ const long _e = _lane; {buf}[{idx_c}] = {st}; }}"
                    );
                } else {
                    let _ = writeln!(
                        out,
                        "{indent}for (long _e = _lane; _e < _width; _e += 16L) {{\n\
                         {indent}    {buf}[{idx_c}] = {st};\n\
                         {indent}}}"
                    );
                }
            }
            TileStmt::StoreScalar {
                buf,
                index,
                value,
                op,
            } => {
                let Some((_, enc, _, _)) = spec.buffer_param(buf) else {
                    continue;
                };
                let desugared = inline_tile_expr(&value.desugar(), tile_exprs);
                let rewritten = hoist_ocl_reductions(
                    out,
                    indent,
                    &desugared,
                    static_width,
                    mat_tiles,
                    scalar_vars,
                    red_id,
                );
                let idx_c = emit_ocl_idx(index, "row", "0", "0");
                let val_c = emit_ocl_tile_expr(&rewritten, mat_tiles, scalar_vars, "0");
                let final_v = match op {
                    TileStoreOp::Assign => val_c,
                    TileStoreOp::AddAssign => format!("((float)({buf}[{idx_c}]) + ({val_c}))"),
                };
                let st = ocl_cast_store(&final_v, enc);
                let _ = writeln!(
                    out,
                    "{indent}if (_lane == 0L) {{\n\
                     {indent}    {buf}[{idx_c}] = {st};\n\
                     {indent}}}"
                );
            }
            TileStmt::ForUnroll {
                var,
                start,
                bound,
                body,
            } => {
                let start_c = start
                    .as_ref()
                    .map_or_else(|| "0L".to_owned(), |s| emit_ocl_idx(s, "row", "0", "0"));
                let bound_c = emit_ocl_idx(bound, "row", "0", "0");
                let _ = writeln!(
                    out,
                    "{indent}for (long {var} = {start_c}; {var} < {bound_c}; ++{var}) {{"
                );
                let inner = format!("{indent}    ");
                let mut inner_tiles = tile_exprs.clone();
                let mut inner_scalars = scalar_vars.clone();
                emit_ocl_tile_stmts(
                    out,
                    &inner,
                    body,
                    spec,
                    static_width,
                    kinds,
                    &mut inner_tiles,
                    mat_tiles,
                    &mut inner_scalars,
                    red_id,
                )?;
                let _ = writeln!(out, "{indent}}}");
            }
            TileStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                let cond_c = emit_ocl_cond(cond, "row", "0", "0");
                let _ = writeln!(out, "{indent}if ({cond_c}) {{");
                let inner = format!("{indent}    ");
                let mut then_tiles = tile_exprs.clone();
                let mut then_scalars = scalar_vars.clone();
                emit_ocl_tile_stmts(
                    out,
                    &inner,
                    then_body,
                    spec,
                    static_width,
                    kinds,
                    &mut then_tiles,
                    mat_tiles,
                    &mut then_scalars,
                    red_id,
                )?;
                if !else_body.is_empty() {
                    let _ = writeln!(out, "{indent}}} else {{");
                    let mut else_tiles = tile_exprs.clone();
                    let mut else_scalars = scalar_vars.clone();
                    emit_ocl_tile_stmts(
                        out,
                        &inner,
                        else_body,
                        spec,
                        static_width,
                        kinds,
                        &mut else_tiles,
                        mat_tiles,
                        &mut else_scalars,
                        red_id,
                    )?;
                }
                let _ = writeln!(out, "{indent}}}");
            }
            other => {
                bail!("emit_level_zero TileProgram does not yet support statement {other:?}");
            }
        }
    }
    Ok(())
}

fn ocl_load_buf(buf: &str, enc: QuantEncoding, idx: &str) -> String {
    match enc {
        QuantEncoding::Bf16 => format!("l0_bf16_to_f32({buf}[{idx}])"),
        _ => format!("(float)({buf}[{idx}])"),
    }
}

fn ocl_cast_store(val: &str, enc: QuantEncoding) -> String {
    match enc {
        QuantEncoding::F32 => val.to_owned(),
        QuantEncoding::F16 => format!("(half)({val})"),
        QuantEncoding::Bf16 => format!("l0_f32_to_bf16({val})"),
        QuantEncoding::U8 => format!("convert_uchar_sat_rte({val})"),
        QuantEncoding::Int8 => format!("convert_char_sat_rte({val})"),
        other => format!("({})({val})", ocl_storage_ty(other)),
    }
}

fn emit_ocl_tile_expr_typed(
    expr: &TileExpr,
    spec: &TileProgramSpec,
    mat_tiles: &BTreeSet<String>,
    scalar_vars: &BTreeMap<String, String>,
    elem_c: &str,
) -> String {
    match expr {
        TileExpr::LoadTile { buf, base } => {
            let enc = spec
                .buffer_param(buf)
                .map_or(QuantEncoding::F32, |(_, e, _, _)| e);
            let idx = format!("({}) + {elem_c}", emit_ocl_idx(base, "row", "0", elem_c));
            ocl_load_buf(buf, enc, &idx)
        }
        TileExpr::LoadScalar { buf, index } => {
            let enc = spec
                .buffer_param(buf)
                .map_or(QuantEncoding::F32, |(_, e, _, _)| e);
            let idx = emit_ocl_idx(index, "row", "0", elem_c);
            ocl_load_buf(buf, enc, &idx)
        }
        TileExpr::Unary { op, operand } => {
            let a = emit_ocl_tile_expr_typed(operand, spec, mat_tiles, scalar_vars, elem_c);
            match op {
                TileUnaryOp::RoundTo(QuantEncoding::Bf16) => {
                    format!("l0_bf16_to_f32(l0_f32_to_bf16({a}))")
                }
                _ => emit_ocl_tile_expr(expr, mat_tiles, scalar_vars, elem_c),
            }
        }
        TileExpr::Binary { op, lhs, rhs } => {
            let l = emit_ocl_tile_expr_typed(lhs, spec, mat_tiles, scalar_vars, elem_c);
            let r = emit_ocl_tile_expr_typed(rhs, spec, mat_tiles, scalar_vars, elem_c);
            match op {
                TileBinaryOp::Add => format!("({l} + {r})"),
                TileBinaryOp::Sub => format!("({l} - {r})"),
                TileBinaryOp::Mul => format!("({l} * {r})"),
                TileBinaryOp::Div => format!("({l} / {r})"),
                TileBinaryOp::Max => format!("fmax({l}, {r})"),
                TileBinaryOp::Min => format!("fmin({l}, {r})"),
            }
        }
        TileExpr::Fma { a, b, c } => format!(
            "fma({}, {}, {})",
            emit_ocl_tile_expr_typed(a, spec, mat_tiles, scalar_vars, elem_c),
            emit_ocl_tile_expr_typed(b, spec, mat_tiles, scalar_vars, elem_c),
            emit_ocl_tile_expr_typed(c, spec, mat_tiles, scalar_vars, elem_c),
        ),
        TileExpr::Select {
            cond,
            then_val,
            else_val,
        } => format!(
            "((({}) != 0.0f) ? ({}) : ({}))",
            emit_ocl_tile_expr_typed(cond, spec, mat_tiles, scalar_vars, elem_c),
            emit_ocl_tile_expr_typed(then_val, spec, mat_tiles, scalar_vars, elem_c),
            emit_ocl_tile_expr_typed(else_val, spec, mat_tiles, scalar_vars, elem_c),
        ),
        TileExpr::Macro { .. } => {
            emit_ocl_tile_expr_typed(&expr.desugar(), spec, mat_tiles, scalar_vars, elem_c)
        }
        _ => emit_ocl_tile_expr(expr, mat_tiles, scalar_vars, elem_c),
    }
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

fn inline_tile_expr(expr: &TileExpr, tile_exprs: &BTreeMap<String, TileExpr>) -> TileExpr {
    match expr {
        TileExpr::Var(n) => tile_exprs
            .get(n)
            .cloned()
            .unwrap_or_else(|| TileExpr::Var(n.clone())),
        TileExpr::Unary { op, operand } => TileExpr::Unary {
            op: *op,
            operand: Box::new(inline_tile_expr(operand, tile_exprs)),
        },
        TileExpr::Binary { op, lhs, rhs } => TileExpr::Binary {
            op: *op,
            lhs: Box::new(inline_tile_expr(lhs, tile_exprs)),
            rhs: Box::new(inline_tile_expr(rhs, tile_exprs)),
        },
        TileExpr::Fma { a, b, c } => TileExpr::Fma {
            a: Box::new(inline_tile_expr(a, tile_exprs)),
            b: Box::new(inline_tile_expr(b, tile_exprs)),
            c: Box::new(inline_tile_expr(c, tile_exprs)),
        },
        TileExpr::Select {
            cond,
            then_val,
            else_val,
        } => TileExpr::Select {
            cond: Box::new(inline_tile_expr(cond, tile_exprs)),
            then_val: Box::new(inline_tile_expr(then_val, tile_exprs)),
            else_val: Box::new(inline_tile_expr(else_val, tile_exprs)),
        },
        TileExpr::Reduce { kind, expr } => TileExpr::Reduce {
            kind: *kind,
            expr: Box::new(inline_tile_expr(expr, tile_exprs)),
        },
        TileExpr::Mean(operand) => TileExpr::Mean(Box::new(inline_tile_expr(operand, tile_exprs))),
        TileExpr::Macro { .. } => inline_tile_expr(&expr.desugar(), tile_exprs),
        other => other.clone(),
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "Hoists nested TileExpr reductions into hardware sub_group_reduce_* passes"
)]
fn hoist_ocl_reductions(
    out: &mut String,
    indent: &str,
    expr: &TileExpr,
    static_width: Option<usize>,
    mat_tiles: &BTreeSet<String>,
    scalar_vars: &mut BTreeMap<String, String>,
    red_id: &mut usize,
) -> TileExpr {
    match expr {
        TileExpr::Reduce { kind, expr } => {
            let inner = hoist_ocl_reductions(
                out,
                indent,
                expr,
                static_width,
                mat_tiles,
                scalar_vars,
                red_id,
            );
            let id = *red_id;
            *red_id += 1;
            let var_name = format!("_sg_red_{id}");
            let body_c = emit_ocl_tile_expr(&inner, mat_tiles, scalar_vars, "_e");
            let (init_v, comb_stmt, sg_fn) = match kind {
                TileReduceKind::Sum => (
                    "0.0f",
                    format!("_part_{id} += ({body_c});"),
                    "sub_group_reduce_add",
                ),
                TileReduceKind::Max => (
                    "-3.40282347e+38f",
                    format!("_part_{id} = fmax(_part_{id}, ({body_c}));"),
                    "sub_group_reduce_max",
                ),
                TileReduceKind::Min => (
                    "3.40282347e+38f",
                    format!("_part_{id} = fmin(_part_{id}, ({body_c}));"),
                    "sub_group_reduce_min",
                ),
            };
            if static_width == Some(16) {
                let _ = writeln!(
                    out,
                    "{indent}float _part_{id} = {init_v};\n\
                     {indent}{{ const long _e = _lane; {comb_stmt} }}\n\
                     {indent}const float {var_name} = {sg_fn}(_part_{id});"
                );
            } else if let Some(w) = static_width.filter(|&w| w > 0 && w.is_multiple_of(16)) {
                let slots = w / 16;
                let _ = writeln!(
                    out,
                    "{indent}float _part_{id} = {init_v};\n\
                     {indent}for (long _s = 0L; _s < {slots}L; ++_s) {{\n\
                     {indent}    const long _e = (_s << 4L) + _lane;\n\
                     {indent}    {comb_stmt}\n\
                     {indent}}}\n\
                     {indent}const float {var_name} = {sg_fn}(_part_{id});"
                );
            } else {
                let _ = writeln!(
                    out,
                    "{indent}float _part_{id} = {init_v};\n\
                     {indent}for (long _e = _lane; _e < _width; _e += 16L) {{\n\
                     {indent}    {comb_stmt}\n\
                     {indent}}}\n\
                     {indent}const float {var_name} = {sg_fn}(_part_{id});"
                );
            }
            scalar_vars.insert(var_name.clone(), var_name.clone());
            TileExpr::Var(var_name)
        }
        TileExpr::Mean(operand) => {
            let sum_e = hoist_ocl_reductions(
                out,
                indent,
                &TileExpr::Reduce {
                    kind: TileReduceKind::Sum,
                    expr: operand.clone(),
                },
                static_width,
                mat_tiles,
                scalar_vars,
                red_id,
            );
            let id = *red_id;
            *red_id += 1;
            let var_name = format!("_sg_mean_{id}");
            let sum_c = emit_ocl_tile_expr(&sum_e, mat_tiles, scalar_vars, "0");
            let _ = writeln!(
                out,
                "{indent}const float {var_name} = ({sum_c}) / (float)_width;"
            );
            scalar_vars.insert(var_name.clone(), var_name.clone());
            TileExpr::Var(var_name)
        }
        TileExpr::Unary { op, operand } => TileExpr::Unary {
            op: *op,
            operand: Box::new(hoist_ocl_reductions(
                out,
                indent,
                operand,
                static_width,
                mat_tiles,
                scalar_vars,
                red_id,
            )),
        },
        TileExpr::Binary { op, lhs, rhs } => TileExpr::Binary {
            op: *op,
            lhs: Box::new(hoist_ocl_reductions(
                out,
                indent,
                lhs,
                static_width,
                mat_tiles,
                scalar_vars,
                red_id,
            )),
            rhs: Box::new(hoist_ocl_reductions(
                out,
                indent,
                rhs,
                static_width,
                mat_tiles,
                scalar_vars,
                red_id,
            )),
        },
        TileExpr::Fma { a, b, c } => TileExpr::Fma {
            a: Box::new(hoist_ocl_reductions(
                out,
                indent,
                a,
                static_width,
                mat_tiles,
                scalar_vars,
                red_id,
            )),
            b: Box::new(hoist_ocl_reductions(
                out,
                indent,
                b,
                static_width,
                mat_tiles,
                scalar_vars,
                red_id,
            )),
            c: Box::new(hoist_ocl_reductions(
                out,
                indent,
                c,
                static_width,
                mat_tiles,
                scalar_vars,
                red_id,
            )),
        },
        TileExpr::Select {
            cond,
            then_val,
            else_val,
        } => TileExpr::Select {
            cond: Box::new(hoist_ocl_reductions(
                out,
                indent,
                cond,
                static_width,
                mat_tiles,
                scalar_vars,
                red_id,
            )),
            then_val: Box::new(hoist_ocl_reductions(
                out,
                indent,
                then_val,
                static_width,
                mat_tiles,
                scalar_vars,
                red_id,
            )),
            else_val: Box::new(hoist_ocl_reductions(
                out,
                indent,
                else_val,
                static_width,
                mat_tiles,
                scalar_vars,
                red_id,
            )),
        },
        TileExpr::Macro { .. } => hoist_ocl_reductions(
            out,
            indent,
            &expr.desugar(),
            static_width,
            mat_tiles,
            scalar_vars,
            red_id,
        ),
        other => other.clone(),
    }
}

fn emit_ocl_tile_expr(
    expr: &TileExpr,
    mat_tiles: &BTreeSet<String>,
    scalar_vars: &BTreeMap<String, String>,
    elem_c: &str,
) -> String {
    match expr {
        TileExpr::Var(n) => {
            if mat_tiles.contains(n) {
                format!("_t_{n}[({elem_c}) >> 4L]")
            } else {
                scalar_vars
                    .get(n)
                    .cloned()
                    .unwrap_or_else(|| format!("(float)({n})"))
            }
        }
        TileExpr::Param(n) => format!("(float)({n})"),
        TileExpr::LoadTile { buf, base } => {
            let idx = format!("({}) + {elem_c}", emit_ocl_idx(base, "row", "0", elem_c));
            format!("(float)({buf}[{idx}])")
        }
        TileExpr::LoadScalar { buf, index } => {
            let idx = emit_ocl_idx(index, "row", "0", elem_c);
            format!("(float)({buf}[{idx}])")
        }
        TileExpr::LoadScalarOpt {
            buf,
            index,
            default,
        } => {
            let idx = emit_ocl_idx(index, "row", "0", elem_c);
            let def = emit_ocl_tile_expr(default, mat_tiles, scalar_vars, elem_c);
            format!("(({buf} != 0) ? ((float)({buf}[{idx}])) : ({def}))")
        }
        TileExpr::ConstF32(v) => format!("{v:.8e}f"),
        TileExpr::ConstI32(v) => format!("{v}.0f"),
        TileExpr::IndexAsF32(idx) => {
            format!("(float)({})", emit_ocl_idx(idx, "row", "0", elem_c))
        }
        TileExpr::Unary { op, operand } => {
            let a = emit_ocl_tile_expr(operand, mat_tiles, scalar_vars, elem_c);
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
            let l = emit_ocl_tile_expr(lhs, mat_tiles, scalar_vars, elem_c);
            let r = emit_ocl_tile_expr(rhs, mat_tiles, scalar_vars, elem_c);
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
            let ea = emit_ocl_tile_expr(a, mat_tiles, scalar_vars, elem_c);
            let eb = emit_ocl_tile_expr(b, mat_tiles, scalar_vars, elem_c);
            let ec = emit_ocl_tile_expr(c, mat_tiles, scalar_vars, elem_c);
            format!("fma({ea}, {eb}, {ec})")
        }
        TileExpr::Select {
            cond,
            then_val,
            else_val,
        } => format!(
            "((({}) != 0.0f) ? ({}) : ({}))",
            emit_ocl_tile_expr(cond, mat_tiles, scalar_vars, elem_c),
            emit_ocl_tile_expr(then_val, mat_tiles, scalar_vars, elem_c),
            emit_ocl_tile_expr(else_val, mat_tiles, scalar_vars, elem_c),
        ),
        TileExpr::Macro { .. } => {
            emit_ocl_tile_expr(&expr.desugar(), mat_tiles, scalar_vars, elem_c)
        }
        _ => "0.0f".to_owned(),
    }
}
