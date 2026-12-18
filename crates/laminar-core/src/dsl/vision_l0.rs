//! OpenCL-C 2.0 → SPIR-V lowering for Intel Level Zero (`libze_loader.so.1`) targeting
//! Intel Iris Xe (Gen12 Xe-LP, `cl_intel_subgroups`, `cl_khr_fp16`, `intel_reqd_sub_group_size(16)`).
//!
//! Shares the exact same [`VisionKernelSpec`], `fsv16` tensor/weight layouts, and FP64 reference
//! oracles as [`crate::dsl::vision`] so Vulkan and Level Zero can be compared bit-for-bit on
//! identical weights and inputs.

use std::fmt::Write as _;

use crate::{
    dsl::{
        EmittedKernelSource, TargetArch,
        vision::{VisionDType, VisionKernelSpec},
    },
    target::TargetSpec,
};

/// Returns `(group_count [gx, gy, gz], group_size [lx, ly, lz])` for dispatching a Level Zero
/// `fsv16` vision kernel at runtime batch size `batch`.
#[must_use]
pub fn level_zero_dispatch_dims(spec: &VisionKernelSpec, batch: u32) -> ([u32; 3], [u32; 3]) {
    let batch = batch.max(1);
    match spec {
        VisionKernelSpec::Conv2d3x3Fused {
            out_ch,
            kernel_size,
            stride,
            ..
        } => {
            let (out_h, out_w) = spec.output_hw();
            let (sg_y, reg_w) = l0_conv_fsv16_tile(out_h, out_w, *stride, *kernel_size);
            let oc16 = out_ch.div_ceil(16) as u32;
            let gx = (out_w as u32).div_ceil(reg_w);
            let gy = (out_h as u32).div_ceil(sg_y);
            ([gx, gy, batch * oc16], [16, sg_y, 1])
        }
        VisionKernelSpec::BilinearUpsampleAdd { channels, .. } => {
            let (out_h, out_w) = spec.output_hw();
            let c16 = channels.div_ceil(16) as u32;
            let sg_y = (out_h as u32).min(4);
            (
                [out_w as u32, (out_h as u32).div_ceil(sg_y), batch * c16],
                [16, sg_y, 1],
            )
        }
        VisionKernelSpec::Dsnt2dSoftArgmax {
            num_keypoints,
            height,
            width,
            ..
        } => {
            let wg = (height * width).next_power_of_two().clamp(32, 256) as u32;
            ([batch * (*num_keypoints as u32), 1, 1], [wg, 1, 1])
        }
        VisionKernelSpec::WarpProjectiveCrop { out_h, out_w, .. } => (
            [
                (*out_w as u32).div_ceil(8),
                (*out_h as u32).div_ceil(8),
                batch,
            ],
            [8, 8, 1],
        ),
        VisionKernelSpec::GapGmpMlp {
            in_ch,
            hidden,
            out_dim,
            ..
        } => {
            let wg = in_ch
                .max(hidden)
                .max(out_dim)
                .next_power_of_two()
                .clamp(32, 256) as u32;
            ([batch, 1, 1], [wg, 1, 1])
        }
        VisionKernelSpec::BgrToNv12 { width, height } => {
            let blocks_x = (*width as u32) / 4;
            let blocks_y = (*height as u32) / 2;
            ([blocks_x.div_ceil(16), blocks_y.div_ceil(8), 1], [16, 8, 1])
        }
    }
}

const fn l0_conv_fsv16_tile(
    out_height: usize,
    out_width: usize,
    _stride: usize,
    _kernel_size: usize,
) -> (u32, u32) {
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

/// Lowers a [`VisionKernelSpec`] into an Intel Level Zero OpenCL-C 2.0 compute kernel
/// (`cl_intel_subgroups` + `cl_khr_fp16` + `fsv16` layout) ready for `clang-18` + `llvm-spirv-18`.
#[expect(
    clippy::too_many_lines,
    reason = "dispatches all six VisionKernelSpec variants to their OpenCL-C fsv16 emitters"
)]
pub fn emit_level_zero_vision(
    spec: &VisionKernelSpec,
    target: &TargetSpec,
) -> anyhow::Result<EmittedKernelSource> {
    spec.validate()?;

    let mut src = String::with_capacity(4096);
    let entry_symbol = format!("l0_{}", spec.kernel_name());
    let (launch_grid, launch_block) = level_zero_dispatch_dims(spec, 1);

    let smem_bytes = match spec {
        VisionKernelSpec::Conv2d3x3Fused {
            in_ch,
            out_ch,
            in_h,
            in_w,
            kernel_size,
            stride,
            pad,
            relu,
            has_residual,
            dtype,
            accumulate_f32,
            ..
        } => emit_l0_conv2d_fsv16(
            &mut src,
            target,
            &entry_symbol,
            *in_ch,
            *out_ch,
            *in_h,
            *in_w,
            *kernel_size,
            *stride,
            *pad,
            *relu,
            *has_residual,
            *dtype,
            *accumulate_f32,
        ),
        VisionKernelSpec::BilinearUpsampleAdd {
            channels,
            in_h,
            in_w,
            dtype,
        } => emit_l0_bilinear_upsample_add_fsv16(
            &mut src,
            target,
            &entry_symbol,
            *channels,
            *in_h,
            *in_w,
            *dtype,
        ),
        VisionKernelSpec::Dsnt2dSoftArgmax {
            num_keypoints,
            height,
            width,
            dtype,
        } => emit_l0_dsnt2d_fsv16(
            &mut src,
            target,
            &entry_symbol,
            *num_keypoints,
            *height,
            *width,
            *dtype,
        ),
        VisionKernelSpec::WarpProjectiveCrop {
            out_h,
            out_w,
            dtype,
        } => emit_l0_warp_projective_crop_fsv16(
            &mut src,
            target,
            &entry_symbol,
            *out_h,
            *out_w,
            *dtype,
        ),
        VisionKernelSpec::GapGmpMlp {
            in_ch,
            height,
            width,
            hidden,
            out_dim,
            dtype,
        } => emit_l0_gap_gmp_mlp_fsv16(
            &mut src,
            target,
            &entry_symbol,
            *in_ch,
            *height,
            *width,
            *hidden,
            *out_dim,
            *dtype,
        ),
        VisionKernelSpec::BgrToNv12 { width, height } => {
            emit_l0_bgr_to_nv12(&mut src, target, &entry_symbol, *width, *height)
        }
    };

    Ok(EmittedKernelSource {
        program_name: format!("{}_l0", spec.kernel_name()),
        arch: TargetArch::VulkanCoopMat,
        file_ext: "cl".to_owned(),
        entry_symbol,
        source: src,
        compile_flags: vec![
            "-cl-std=CL2.0".to_owned(),
            "-cl-ext=+cl_khr_fp16,+cl_intel_subgroups,+cl_intel_subgroups_short".to_owned(),
        ],
        launch_grid,
        launch_block,
        dynamic_smem_bytes: smem_bytes,
        pdl_safe: true,
    })
}

fn emit_l0_preamble(out: &mut String, target: &TargetSpec, entry: &str, need_f16: bool) {
    let _ = writeln!(
        out,
        "// Auto-generated by Laminar Level Zero OpenCL-C Lowerer\n\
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

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::similar_names,
    reason = "OpenCL-C fsv16 Conv2D emitter uses intel_reqd_sub_group_size(16), K4-vectorized weights, and sub_group_broadcast"
)]
fn emit_l0_conv2d_fsv16(
    out: &mut String,
    target: &TargetSpec,
    entry: &str,
    in_ch: usize,
    out_ch: usize,
    in_h: usize,
    in_w: usize,
    kernel_size: usize,
    stride: usize,
    pad: usize,
    relu: bool,
    has_residual: bool,
    dtype: VisionDType,
    accumulate_f32: bool,
) -> usize {
    let in_c16 = in_ch.div_ceil(16);
    let out_c16 = out_ch.div_ceil(16);
    let out_h = (in_h + 2 * pad - kernel_size) / stride + 1;
    let out_w = (in_w + 2 * pad - kernel_size) / stride + 1;
    let (sg_y, reg_w) = l0_conv_fsv16_tile(out_h, out_w, stride, kernel_size);
    let rw = reg_w as usize;

    let need_f16 = dtype == VisionDType::F16;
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

    emit_l0_preamble(out, target, entry, need_f16);

    let res_arg = if has_residual {
        format!("    global const {s_ty}* restrict res_data,\n")
    } else {
        String::new()
    };

    let _ = writeln!(
        out,
        "__attribute__((intel_reqd_sub_group_size(16)))\n\
         __attribute__((reqd_work_group_size(16, {sg_y}, 1)))\n\
         kernel void {entry}(\n\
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
    0
}

fn emit_l0_bilinear_upsample_add_fsv16(
    out: &mut String,
    target: &TargetSpec,
    entry: &str,
    channels: usize,
    in_h: usize,
    in_w: usize,
    dtype: VisionDType,
) -> usize {
    let c16 = channels.div_ceil(16);
    let out_h = in_h * 2;
    let out_w = in_w * 2;
    let sg_y = (out_h as u32).min(4);
    let need_f16 = dtype == VisionDType::F16;
    let s_ty = if need_f16 { "half" } else { "float" };

    emit_l0_preamble(out, target, entry, need_f16);
    let _ = writeln!(
        out,
        "__attribute__((intel_reqd_sub_group_size(16)))\n\
         __attribute__((reqd_work_group_size(16, {sg_y}, 1)))\n\
         kernel void {entry}(\n\
             global const {s_ty}* restrict low_data,\n\
             global const {s_ty}* restrict lat_data,\n\
             global {s_ty}* restrict out_data,\n\
             uint batch\n\
         ) {{\n\
             const uint C16 = {c16}u;\n\
             const uint IN_H = {in_h}u;\n\
             const uint IN_W = {in_w}u;\n\
             const uint OUT_H = {out_h}u;\n\
             const uint OUT_W = {out_w}u;\n\
             uint lane = get_local_id(0);\n\
             uint ox = get_group_id(0);\n\
             uint oy = get_group_id(1) * {sg_y}u + get_local_id(1);\n\
             uint bc16 = get_group_id(2);\n\
             if (ox >= OUT_W || oy >= OUT_H || bc16 >= batch * C16) return;\n\
             float sy = clamp(((float)oy + 0.5f) * 0.5f - 0.5f, 0.0f, (float)(IN_H - 1u));\n\
             float sx = clamp(((float)ox + 0.5f) * 0.5f - 0.5f, 0.0f, (float)(IN_W - 1u));\n\
             uint y0 = (uint)floor(sy);\n\
             uint x0 = (uint)floor(sx);\n\
             uint y1 = min(y0 + 1u, IN_H - 1u);\n\
             uint x1 = min(x0 + 1u, IN_W - 1u);\n\
             float wy = sy - (float)y0;\n\
             float wx = sx - (float)x0;\n\
             uint low_b = bc16 * (IN_H * IN_W * 16u) + lane;\n\
             float v00 = (float)low_data[low_b + (y0 * IN_W + x0) * 16u];\n\
             float v01 = (float)low_data[low_b + (y0 * IN_W + x1) * 16u];\n\
             float v10 = (float)low_data[low_b + (y1 * IN_W + x0) * 16u];\n\
             float v11 = (float)low_data[low_b + (y1 * IN_W + x1) * 16u];\n\
             float up = mix(mix(v00, v01, wx), mix(v10, v11, wx), wy);\n\
             uint oidx = bc16 * (OUT_H * OUT_W * 16u) + (oy * OUT_W + ox) * 16u + lane;\n\
             out_data[oidx] = ({s_ty})(up + (float)lat_data[oidx]);\n\
         }}"
    );
    0
}

#[expect(
    clippy::too_many_lines,
    reason = "OpenCL-C 3-pass FP32 2D DSNT soft-argmax kernel with sub_group reductions"
)]
fn emit_l0_dsnt2d_fsv16(
    out: &mut String,
    target: &TargetSpec,
    entry: &str,
    num_keypoints: usize,
    height: usize,
    width: usize,
    dtype: VisionDType,
) -> usize {
    let hw = height * width;
    let wg = hw.next_power_of_two().clamp(32, 256) as u32;
    let kp_c16 = num_keypoints.div_ceil(16);
    let need_f16 = dtype == VisionDType::F16;
    let s_ty = if need_f16 { "half" } else { "float" };

    emit_l0_preamble(out, target, entry, need_f16);
    let _ = writeln!(
        out,
        "__attribute__((intel_reqd_sub_group_size(16)))\n\
         __attribute__((reqd_work_group_size({wg}, 1, 1)))\n\
         kernel void {entry}(\n\
             global const {s_ty}* restrict logits,\n\
             global float* restrict corners,\n\
             global float* restrict vars,\n\
             uint batch\n\
         ) {{\n\
             const uint NUM_KP = {num_keypoints}u;\n\
             const uint KP_C16 = {kp_c16}u;\n\
             const uint H = {height}u;\n\
             const uint W = {width}u;\n\
             const uint HW = {hw}u;\n\
             const uint WG = {wg}u;\n\
             local float s_max[16];\n\
             local float s_sum[16];\n\
             local float s_x[16];\n\
             local float s_y[16];\n\
             \n\
             uint kp_idx = get_group_id(0);\n\
             if (kp_idx >= batch * NUM_KP) return;\n\
             uint b = kp_idx / NUM_KP;\n\
             uint kp = kp_idx - b * NUM_KP;\n\
             uint c16 = kp >> 4u;\n\
             uint lane = kp & 15u;\n\
             uint base = (b * KP_C16 + c16) * (HW * 16u) + lane;\n\
             uint tid = get_local_id(0);\n\
             uint sg_id = get_sub_group_id();\n\
             uint sg_lid = get_sub_group_local_id();\n\
             uint num_sg = get_num_sub_groups();\n\
             float inv_w = 1.0f / (float)W;\n\
             float inv_h = 1.0f / (float)H;\n\
             \n\
             float lmax = -3.402823466e+38f;\n\
             for (uint i = tid; i < HW; i += WG) {{\n\
                 lmax = fmax(lmax, (float)logits[base + i * 16u]);\n\
             }}\n\
             float sm = sub_group_reduce_max(lmax);\n\
             if (sg_lid == 0u) s_max[sg_id] = sm;\n\
             barrier(CLK_LOCAL_MEM_FENCE);\n\
             if (sg_id == 0u) {{\n\
                 float lv = (sg_lid < num_sg) ? s_max[sg_lid] : -3.402823466e+38f;\n\
                 float r = sub_group_reduce_max(lv);\n\
                 if (sg_lid == 0u) s_max[0] = r;\n\
             }}\n\
             barrier(CLK_LOCAL_MEM_FENCE);\n\
             float gmax = s_max[0];\n\
             \n\
             float lw = 0.0f, lwx = 0.0f, lwy = 0.0f;\n\
             for (uint i = tid; i < HW; i += WG) {{\n\
                 float w = exp((float)logits[base + i * 16u] - gmax);\n\
                 uint y = i / W;\n\
                 uint x = i - y * W;\n\
                 lw += w;\n\
                 lwx += w * (((float)x + 0.5f) * inv_w);\n\
                 lwy += w * (((float)y + 0.5f) * inv_h);\n\
             }}\n\
             float sw = sub_group_reduce_add(lw);\n\
             float swx = sub_group_reduce_add(lwx);\n\
             float swy = sub_group_reduce_add(lwy);\n\
             if (sg_lid == 0u) {{ s_sum[sg_id] = sw; s_x[sg_id] = swx; s_y[sg_id] = swy; }}\n\
             barrier(CLK_LOCAL_MEM_FENCE);\n\
             if (sg_id == 0u) {{\n\
                 bool ok = sg_lid < num_sg;\n\
                 float tw = sub_group_reduce_add(ok ? s_sum[sg_lid] : 0.0f);\n\
                 float tx = sub_group_reduce_add(ok ? s_x[sg_lid] : 0.0f);\n\
                 float ty = sub_group_reduce_add(ok ? s_y[sg_lid] : 0.0f);\n\
                 if (sg_lid == 0u) {{\n\
                     float inv_t = 1.0f / fmax(tw, 1e-30f);\n\
                     s_sum[0] = inv_t;\n\
                     s_x[0] = tx * inv_t;\n\
                     s_y[0] = ty * inv_t;\n\
                 }}\n\
             }}\n\
             barrier(CLK_LOCAL_MEM_FENCE);\n\
             float inv_tot = s_sum[0];\n\
             float ex = s_x[0];\n\
             float ey = s_y[0];\n\
             \n\
             float lvx = 0.0f, lvy = 0.0f;\n\
             for (uint i = tid; i < HW; i += WG) {{\n\
                 float p = exp((float)logits[base + i * 16u] - gmax) * inv_tot;\n\
                 uint y = i / W;\n\
                 uint x = i - y * W;\n\
                 float dx = ((float)x + 0.5f) * inv_w - ex;\n\
                 float dy = ((float)y + 0.5f) * inv_h - ey;\n\
                 lvx += p * dx * dx;\n\
                 lvy += p * dy * dy;\n\
             }}\n\
             float svx = sub_group_reduce_add(lvx);\n\
             float svy = sub_group_reduce_add(lvy);\n\
             if (sg_lid == 0u) {{ s_x[sg_id] = svx; s_y[sg_id] = svy; }}\n\
             barrier(CLK_LOCAL_MEM_FENCE);\n\
             if (sg_id == 0u) {{\n\
                 bool ok = sg_lid < num_sg;\n\
                 float rx = sub_group_reduce_add(ok ? s_x[sg_lid] : 0.0f);\n\
                 float ry = sub_group_reduce_add(ok ? s_y[sg_lid] : 0.0f);\n\
                 if (sg_lid == 0u) {{\n\
                     corners[kp_idx * 2u + 0u] = ex;\n\
                     corners[kp_idx * 2u + 1u] = ey;\n\
                     vars[kp_idx * 2u + 0u] = rx;\n\
                     vars[kp_idx * 2u + 1u] = ry;\n\
                 }}\n\
             }}\n\
         }}"
    );
    4 * 16 * 4
}

fn emit_l0_warp_projective_crop_fsv16(
    out: &mut String,
    target: &TargetSpec,
    entry: &str,
    out_h: usize,
    out_w: usize,
    dtype: VisionDType,
) -> usize {
    let need_f16 = dtype == VisionDType::F16;
    let s_ty = if need_f16 { "half" } else { "float" };

    emit_l0_preamble(out, target, entry, need_f16);
    let _ = writeln!(
        out,
        "static inline float3 sample_bgr_to_rgb(global const uchar* frame, int x, int y, uint src_w, uint src_h, uint stride) {{\n\
             if (x < 0 || y < 0 || x >= (int)src_w || y >= (int)src_h) return (float3)(0.0f);\n\
             uint base = (uint)y * stride + (uint)x * 3u;\n\
             const float inv255 = 1.0f / 255.0f;\n\
             return (float3)((float)frame[base + 2u], (float)frame[base + 1u], (float)frame[base]) * inv255;\n\
         }}\n\
         \n\
         __attribute__((reqd_work_group_size(8, 8, 1)))\n\
         kernel void {entry}(\n\
             global const uchar* restrict frame_t,\n\
             global const uchar* restrict frame_prev,\n\
             global const float* restrict h_inv,\n\
             global {s_ty}* restrict out_data,\n\
             uint batch,\n\
             uint src_w,\n\
             uint src_h,\n\
             uint src_stride\n\
         ) {{\n\
             const uint OUT_H = {out_h}u;\n\
             const uint OUT_W = {out_w}u;\n\
             uint ox = get_global_id(0);\n\
             uint oy = get_global_id(1);\n\
             uint k = get_global_id(2);\n\
             if (ox >= OUT_W || oy >= OUT_H || k >= batch) return;\n\
             float u = (float)ox;\n\
             float v = (float)oy;\n\
             uint h0 = k * 18u;\n\
             float inv_w0 = 1.0f / (h_inv[h0 + 6u] * u + h_inv[h0 + 7u] * v + h_inv[h0 + 8u]);\n\
             float sx0 = (h_inv[h0 + 0u] * u + h_inv[h0 + 1u] * v + h_inv[h0 + 2u]) * inv_w0;\n\
             float sy0 = (h_inv[h0 + 3u] * u + h_inv[h0 + 4u] * v + h_inv[h0 + 5u]) * inv_w0;\n\
             int ix0 = (int)floor(sx0); int iy0 = (int)floor(sy0);\n\
             float fx0 = sx0 - (float)ix0; float fy0 = sy0 - (float)iy0;\n\
             float3 rgb_t = mix(\n\
                 mix(sample_bgr_to_rgb(frame_t, ix0, iy0, src_w, src_h, src_stride),\n\
                     sample_bgr_to_rgb(frame_t, ix0 + 1, iy0, src_w, src_h, src_stride), fx0),\n\
                 mix(sample_bgr_to_rgb(frame_t, ix0, iy0 + 1, src_w, src_h, src_stride),\n\
                     sample_bgr_to_rgb(frame_t, ix0 + 1, iy0 + 1, src_w, src_h, src_stride), fx0), fy0);\n\
             \n\
             uint h1 = h0 + 9u;\n\
             float inv_w1 = 1.0f / (h_inv[h1 + 6u] * u + h_inv[h1 + 7u] * v + h_inv[h1 + 8u]);\n\
             float sx1 = (h_inv[h1 + 0u] * u + h_inv[h1 + 1u] * v + h_inv[h1 + 2u]) * inv_w1;\n\
             float sy1 = (h_inv[h1 + 3u] * u + h_inv[h1 + 4u] * v + h_inv[h1 + 5u]) * inv_w1;\n\
             int ix1 = (int)floor(sx1); int iy1 = (int)floor(sy1);\n\
             float fx1 = sx1 - (float)ix1; float fy1 = sy1 - (float)iy1;\n\
             float3 rgb_p = mix(\n\
                 mix(sample_bgr_to_rgb(frame_prev, ix1, iy1, src_w, src_h, src_stride),\n\
                     sample_bgr_to_rgb(frame_prev, ix1 + 1, iy1, src_w, src_h, src_stride), fx1),\n\
                 mix(sample_bgr_to_rgb(frame_prev, ix1, iy1 + 1, src_w, src_h, src_stride),\n\
                     sample_bgr_to_rgb(frame_prev, ix1 + 1, iy1 + 1, src_w, src_h, src_stride), fx1), fy1);\n\
             \n\
             uint ob = (k * (OUT_H * OUT_W) + oy * OUT_W + ox) * 16u;\n\
             out_data[ob + 0u] = ({s_ty})rgb_t.x;\n\
             out_data[ob + 1u] = ({s_ty})rgb_t.y;\n\
             out_data[ob + 2u] = ({s_ty})rgb_t.z;\n\
             out_data[ob + 3u] = ({s_ty})rgb_p.x;\n\
             out_data[ob + 4u] = ({s_ty})rgb_p.y;\n\
             out_data[ob + 5u] = ({s_ty})rgb_p.z;\n\
         }}"
    );
    0
}

#[expect(
    clippy::too_many_arguments,
    reason = "OpenCL-C fsv16 GapGmpMlp emitter takes explicit bottleneck and MLP dims"
)]
fn emit_l0_gap_gmp_mlp_fsv16(
    out: &mut String,
    target: &TargetSpec,
    entry: &str,
    in_ch: usize,
    height: usize,
    width: usize,
    hidden: usize,
    out_dim: usize,
    dtype: VisionDType,
) -> usize {
    let c16_groups = in_ch.div_ceil(16);
    let wg = in_ch
        .max(hidden)
        .max(out_dim)
        .next_power_of_two()
        .clamp(32, 256) as u32;
    let feat_dim = in_ch * 2;
    let hw = height * width;
    let need_f16 = dtype == VisionDType::F16;
    let s_ty = if need_f16 { "half" } else { "float" };

    emit_l0_preamble(out, target, entry, need_f16);
    let _ = writeln!(
        out,
        "__attribute__((reqd_work_group_size({wg}, 1, 1)))\n\
         kernel void {entry}(\n\
             global const {s_ty}* restrict in_data,\n\
             global const {s_ty}* restrict w1_data,\n\
             global const {s_ty}* restrict b1_data,\n\
             global const {s_ty}* restrict w2_data,\n\
             global const {s_ty}* restrict b2_data,\n\
             global float* restrict out_data,\n\
             uint batch\n\
         ) {{\n\
             const uint IN_CH = {in_ch}u;\n\
             const uint IN_C16 = {c16_groups}u;\n\
             const uint HW = {hw}u;\n\
             const uint FEAT_DIM = {feat_dim}u;\n\
             const uint HIDDEN = {hidden}u;\n\
             const uint OUT_DIM = {out_dim}u;\n\
             local float s_feat[{feat_dim}];\n\
             local float s_hid[{hidden}];\n\
             \n\
             uint b = get_group_id(0);\n\
             if (b >= batch) return;\n\
             uint tid = get_local_id(0);\n\
             if (tid < IN_CH) {{\n\
                 uint c16 = tid >> 4u;\n\
                 uint lane = tid & 15u;\n\
                 uint base = (b * IN_C16 + c16) * (HW * 16u) + lane;\n\
                 float sum_v = 0.0f;\n\
                 float max_v = -3.402823466e+38f;\n\
                 for (uint i = 0u; i < HW; ++i) {{\n\
                     float v = (float)in_data[base + i * 16u];\n\
                     sum_v += v;\n\
                     max_v = fmax(max_v, v);\n\
                 }}\n\
                 s_feat[tid] = sum_v / (float)HW;\n\
                 s_feat[IN_CH + tid] = max_v;\n\
             }}\n\
             barrier(CLK_LOCAL_MEM_FENCE);\n\
             if (tid < HIDDEN) {{\n\
                 float acc = (float)b1_data[tid];\n\
                 uint row = tid * FEAT_DIM;\n\
                 for (uint i = 0u; i < FEAT_DIM; ++i) {{\n\
                     acc = fma((float)w1_data[row + i], s_feat[i], acc);\n\
                 }}\n\
                 s_hid[tid] = fmax(acc, 0.0f);\n\
             }}\n\
             barrier(CLK_LOCAL_MEM_FENCE);\n\
             if (tid < OUT_DIM) {{\n\
                 float acc = (float)b2_data[tid];\n\
                 uint row = tid * HIDDEN;\n\
                 for (uint i = 0u; i < HIDDEN; ++i) {{\n\
                     acc = fma((float)w2_data[row + i], s_hid[i], acc);\n\
                 }}\n\
                 out_data[b * OUT_DIM + tid] = acc;\n\
             }}\n\
         }}"
    );
    (feat_dim + hidden) * 4
}

fn emit_l0_bgr_to_nv12(
    out: &mut String,
    target: &TargetSpec,
    entry: &str,
    _width: usize,
    _height: usize,
) -> usize {
    emit_l0_preamble(out, target, entry, false);
    let _ = writeln!(
        out,
        "static inline float3 load_rgb(global const uchar* bgr, uint x, uint y, uint stride) {{\n\
             uint base = y * stride + x * 3u;\n\
             return (float3)((float)bgr[base + 2u], (float)bgr[base + 1u], (float)bgr[base]);\n\
         }}\n\
         static inline uint rgb_to_y(float3 rgb) {{\n\
             return (uint)clamp(floor(0.257f * rgb.x + 0.504f * rgb.y + 0.098f * rgb.z + 16.5f), 16.0f, 235.0f);\n\
         }}\n\
         static inline uint rgb_to_u(float3 rgb) {{\n\
             return (uint)clamp(floor(-0.148f * rgb.x - 0.291f * rgb.y + 0.439f * rgb.z + 128.5f), 16.0f, 240.0f);\n\
         }}\n\
         static inline uint rgb_to_v(float3 rgb) {{\n\
             return (uint)clamp(floor(0.439f * rgb.x - 0.368f * rgb.y - 0.071f * rgb.z + 128.5f), 16.0f, 240.0f);\n\
         }}\n\
         \n\
         __attribute__((reqd_work_group_size(16, 8, 1)))\n\
         kernel void {entry}(\n\
             global const uchar* restrict bgr_data,\n\
             global uint* restrict y_plane,\n\
             global uint* restrict uv_plane,\n\
             uint width,\n\
             uint height,\n\
             uint bgr_stride,\n\
             uint nv12_stride\n\
         ) {{\n\
             uint bx = get_global_id(0);\n\
             uint by = get_global_id(1);\n\
             uint x0 = bx * 4u;\n\
             uint y0 = by * 2u;\n\
             if (x0 >= width || y0 >= height) return;\n\
             float3 p00 = load_rgb(bgr_data, x0 + 0u, y0, bgr_stride);\n\
             float3 p01 = load_rgb(bgr_data, x0 + 1u, y0, bgr_stride);\n\
             float3 p02 = load_rgb(bgr_data, x0 + 2u, y0, bgr_stride);\n\
             float3 p03 = load_rgb(bgr_data, x0 + 3u, y0, bgr_stride);\n\
             float3 p10 = load_rgb(bgr_data, x0 + 0u, y0 + 1u, bgr_stride);\n\
             float3 p11 = load_rgb(bgr_data, x0 + 1u, y0 + 1u, bgr_stride);\n\
             float3 p12 = load_rgb(bgr_data, x0 + 2u, y0 + 1u, bgr_stride);\n\
             float3 p13 = load_rgb(bgr_data, x0 + 3u, y0 + 1u, bgr_stride);\n\
             uint s32 = nv12_stride >> 2u;\n\
             y_plane[y0 * s32 + bx] = rgb_to_y(p00) | (rgb_to_y(p01) << 8u) | (rgb_to_y(p02) << 16u) | (rgb_to_y(p03) << 24u);\n\
             y_plane[(y0 + 1u) * s32 + bx] = rgb_to_y(p10) | (rgb_to_y(p11) << 8u) | (rgb_to_y(p12) << 16u) | (rgb_to_y(p13) << 24u);\n\
             float3 avg0 = 0.25f * (p00 + p01 + p10 + p11);\n\
             float3 avg1 = 0.25f * (p02 + p03 + p12 + p13);\n\
             uv_plane[by * s32 + bx] = rgb_to_u(avg0) | (rgb_to_v(avg0) << 8u) | (rgb_to_u(avg1) << 16u) | (rgb_to_v(avg1) << 24u);\n\
         }}"
    );
    0
}

const BAYER_RG8_DEMOSAIC_HELPER_CL: &str = "\
static inline float3 demosaic_bayer_rg8_u8(\n\
    global const uchar* bayer,\n\
    int x,\n\
    int y,\n\
    uint w,\n\
    uint h,\n\
    uint stride\n\
) {\n\
    int cx = clamp(x, 1, (int)w - 2);\n\
    int cy = clamp(y, 1, (int)h - 2);\n\
    uint row_m = (uint)(cy - 1) * stride;\n\
    uint row_0 = (uint)cy * stride;\n\
    uint row_p = (uint)(cy + 1) * stride;\n\
    uint xm = (uint)(cx - 1);\n\
    uint x0 = (uint)cx;\n\
    uint xp = (uint)(cx + 1);\n\
    uint c = (uint)bayer[row_0 + x0];\n\
    uint py = (uint)cy & 1u;\n\
    uint px = (uint)cx & 1u;\n\
    uint r, g, b;\n\
    if (py == 0u) {\n\
        if (px == 0u) {\n\
            r = c;\n\
            g = ((uint)bayer[row_m + x0] + (uint)bayer[row_p + x0] + (uint)bayer[row_0 + xm] + (uint)bayer[row_0 + xp] + 2u) >> 2u;\n\
            b = ((uint)bayer[row_m + xm] + (uint)bayer[row_m + xp] + (uint)bayer[row_p + xm] + (uint)bayer[row_p + xp] + 2u) >> 2u;\n\
        } else {\n\
            r = ((uint)bayer[row_0 + xm] + (uint)bayer[row_0 + xp] + 1u) >> 1u;\n\
            g = c;\n\
            b = ((uint)bayer[row_m + x0] + (uint)bayer[row_p + x0] + 1u) >> 1u;\n\
        }\n\
    } else {\n\
        if (px == 0u) {\n\
            r = ((uint)bayer[row_m + x0] + (uint)bayer[row_p + x0] + 1u) >> 1u;\n\
            g = c;\n\
            b = ((uint)bayer[row_0 + xm] + (uint)bayer[row_0 + xp] + 1u) >> 1u;\n\
        } else {\n\
            r = ((uint)bayer[row_m + xm] + (uint)bayer[row_m + xp] + (uint)bayer[row_p + xm] + (uint)bayer[row_p + xp] + 2u) >> 2u;\n\
            g = ((uint)bayer[row_m + x0] + (uint)bayer[row_p + x0] + (uint)bayer[row_0 + xm] + (uint)bayer[row_0 + xp] + 2u) >> 2u;\n\
            b = c;\n\
        }\n\
    }\n\
    return (float3)((float)r, (float)g, (float)b);\n\
}\n";

/// Returns `(group_count, group_size)` for dispatching [`emit_l0_bayer_rg8_to_nv12`].
#[must_use]
pub fn l0_bayer_rg8_to_nv12_dispatch_dims(width: usize, height: usize) -> ([u32; 3], [u32; 3]) {
    let blocks_x = (width as u32) / 4;
    let blocks_y = (height as u32) / 2;
    ([blocks_x.div_ceil(16), blocks_y.div_ceil(8), 1], [16, 8, 1])
}

/// Emits a fused Intel Level Zero OpenCL-C kernel converting raw `u8` `BayerRG8` (`W×H`) via
/// exact `3×3` bilinear RGGB demosaicing directly into limited-range BT.601 NV12 (`Y`, `UV`)
/// planes with parameterized `stride_y`, `stride_uv`, and optional Intel Gen12 `TileY` addressing
/// (`tile_y = 1`) for zero-copy VA-API DMA-BUF interop.
#[expect(
    clippy::too_many_lines,
    reason = "emits fast branchless 6x4 interior tile + exact border fallback for BayerRg8ToNv12"
)]
pub fn emit_l0_bayer_rg8_to_nv12(
    width: usize,
    height: usize,
    target: &TargetSpec,
) -> anyhow::Result<EmittedKernelSource> {
    anyhow::ensure!(
        width >= 4 && width.is_multiple_of(4) && height >= 4 && height.is_multiple_of(2),
        "BayerRg8ToNv12 requires width >= 4 (multiple of 4) and height >= 4 (even), got {width}x{height}"
    );
    let mut src = String::with_capacity(4096);
    let entry_symbol = format!("l0_bayer_rg8_to_nv12_{width}x{height}");
    let (launch_grid, launch_block) = l0_bayer_rg8_to_nv12_dispatch_dims(width, height);
    emit_l0_preamble(&mut src, target, &entry_symbol, false);
    let _ = writeln!(
        src,
        "{BAYER_RG8_DEMOSAIC_HELPER_CL}\
         static inline uint rgb_to_y(float3 rgb) {{\n\
             return (uint)clamp(floor(0.257f * rgb.x + 0.504f * rgb.y + 0.098f * rgb.z + 16.5f), 16.0f, 235.0f);\n\
         }}\n\
         static inline uint rgb_to_u(float3 rgb) {{\n\
             return (uint)clamp(floor(-0.148f * rgb.x - 0.291f * rgb.y + 0.439f * rgb.z + 128.5f), 16.0f, 240.0f);\n\
         }}\n\
         static inline uint rgb_to_v(float3 rgb) {{\n\
             return (uint)clamp(floor(0.439f * rgb.x - 0.368f * rgb.y - 0.071f * rgb.z + 128.5f), 16.0f, 240.0f);\n\
         }}\n\
         static inline uint nv12_u32_idx(uint bx, uint y, uint stride_bytes, uint tile_y) {{\n\
             if (tile_y != 0u) {{\n\
                 uint x = bx << 2u;\n\
                 uint byte_off = ((y >> 5u) * (stride_bytes >> 7u) + (x >> 7u)) * 4096u\n\
                               + (((x & 127u) >> 4u) << 9u)\n\
                               + ((y & 31u) << 4u)\n\
                               + (x & 15u);\n\
                 return byte_off >> 2u;\n\
             }}\n\
             return y * (stride_bytes >> 2u) + bx;\n\
         }}\n\
         \n\
         __attribute__((reqd_work_group_size(16, 8, 1)))\n\
         kernel void {entry_symbol}(\n\
             global const uchar* restrict bayer_data,\n\
             global uint* restrict y_plane,\n\
             global uint* restrict uv_plane,\n\
             uint width,\n\
             uint height,\n\
             uint bayer_stride,\n\
             uint stride_y,\n\
             uint stride_uv,\n\
             uint tile_y\n\
         ) {{\n\
             uint bx = get_global_id(0);\n\
             uint by = get_global_id(1);\n\
             uint x0 = bx * 4u;\n\
             uint y0 = by * 2u;\n\
             if (x0 >= width || y0 >= height) return;\n\
             float3 p00, p01, p02, p03, p10, p11, p12, p13;\n\
             if (x0 >= 4u && (x0 + 4u) < width && y0 >= 2u && (y0 + 2u) < height) {{\n\
                 // Interior 4x2 block: x0 and y0 are even, so Bayer sites are statically known.\n\
                 uint rm = (y0 - 1u) * bayer_stride + (x0 - 1u);\n\
                 uint r0 = y0 * bayer_stride + (x0 - 1u);\n\
                 uint r1 = (y0 + 1u) * bayer_stride + (x0 - 1u);\n\
                 uint rp = (y0 + 2u) * bayer_stride + (x0 - 1u);\n\
                 uint a0 = bayer_data[rm + 0u], a1 = bayer_data[rm + 1u], a2 = bayer_data[rm + 2u], a3 = bayer_data[rm + 3u], a4 = bayer_data[rm + 4u], a5 = bayer_data[rm + 5u];\n\
                 uint b0 = bayer_data[r0 + 0u], b1 = bayer_data[r0 + 1u], b2 = bayer_data[r0 + 2u], b3 = bayer_data[r0 + 3u], b4 = bayer_data[r0 + 4u], b5 = bayer_data[r0 + 5u];\n\
                 uint c0 = bayer_data[r1 + 0u], c1 = bayer_data[r1 + 1u], c2 = bayer_data[r1 + 2u], c3 = bayer_data[r1 + 3u], c4 = bayer_data[r1 + 4u], c5 = bayer_data[r1 + 5u];\n\
                 uint d0 = bayer_data[rp + 0u], d1 = bayer_data[rp + 1u], d2 = bayer_data[rp + 2u], d3 = bayer_data[rp + 3u], d4 = bayer_data[rp + 4u], d5 = bayer_data[rp + 5u];\n\
                 p00 = (float3)((float)b1, (float)((a1 + c1 + b0 + b2 + 2u) >> 2u), (float)((a0 + a2 + c0 + c2 + 2u) >> 2u));\n\
                 p01 = (float3)((float)((b1 + b3 + 1u) >> 1u), (float)b2, (float)((a2 + c2 + 1u) >> 1u));\n\
                 p02 = (float3)((float)b3, (float)((a3 + c3 + b2 + b4 + 2u) >> 2u), (float)((a2 + a4 + c2 + c4 + 2u) >> 2u));\n\
                 p03 = (float3)((float)((b3 + b5 + 1u) >> 1u), (float)b4, (float)((a4 + c4 + 1u) >> 1u));\n\
                 p10 = (float3)((float)((b1 + d1 + 1u) >> 1u), (float)c1, (float)((c0 + c2 + 1u) >> 1u));\n\
                 p11 = (float3)((float)((b1 + b3 + d1 + d3 + 2u) >> 2u), (float)((b2 + d2 + c1 + c3 + 2u) >> 2u), (float)c2);\n\
                 p12 = (float3)((float)((b3 + d3 + 1u) >> 1u), (float)c3, (float)((c2 + c4 + 1u) >> 1u));\n\
                 p13 = (float3)((float)((b3 + b5 + d3 + d5 + 2u) >> 2u), (float)((b4 + d4 + c3 + c5 + 2u) >> 2u), (float)c4);\n\
             }} else {{\n\
                 int ix = (int)x0;\n\
                 int iy = (int)y0;\n\
                 p00 = demosaic_bayer_rg8_u8(bayer_data, ix + 0, iy, width, height, bayer_stride);\n\
                 p01 = demosaic_bayer_rg8_u8(bayer_data, ix + 1, iy, width, height, bayer_stride);\n\
                 p02 = demosaic_bayer_rg8_u8(bayer_data, ix + 2, iy, width, height, bayer_stride);\n\
                 p03 = demosaic_bayer_rg8_u8(bayer_data, ix + 3, iy, width, height, bayer_stride);\n\
                 p10 = demosaic_bayer_rg8_u8(bayer_data, ix + 0, iy + 1, width, height, bayer_stride);\n\
                 p11 = demosaic_bayer_rg8_u8(bayer_data, ix + 1, iy + 1, width, height, bayer_stride);\n\
                 p12 = demosaic_bayer_rg8_u8(bayer_data, ix + 2, iy + 1, width, height, bayer_stride);\n\
                 p13 = demosaic_bayer_rg8_u8(bayer_data, ix + 3, iy + 1, width, height, bayer_stride);\n\
             }}\n\
             y_plane[nv12_u32_idx(bx, y0, stride_y, tile_y)] =\n\
                 rgb_to_y(p00) | (rgb_to_y(p01) << 8u) | (rgb_to_y(p02) << 16u) | (rgb_to_y(p03) << 24u);\n\
             y_plane[nv12_u32_idx(bx, y0 + 1u, stride_y, tile_y)] =\n\
                 rgb_to_y(p10) | (rgb_to_y(p11) << 8u) | (rgb_to_y(p12) << 16u) | (rgb_to_y(p13) << 24u);\n\
             float3 avg0 = 0.25f * (p00 + p01 + p10 + p11);\n\
             float3 avg1 = 0.25f * (p02 + p03 + p12 + p13);\n\
             uv_plane[nv12_u32_idx(bx, by, stride_uv, tile_y)] =\n\
                 rgb_to_u(avg0) | (rgb_to_v(avg0) << 8u) | (rgb_to_u(avg1) << 16u) | (rgb_to_v(avg1) << 24u);\n\
         }}"
    );
    Ok(EmittedKernelSource {
        program_name: format!("bayer_rg8_to_nv12_{width}x{height}_l0"),
        arch: TargetArch::VulkanCoopMat,
        file_ext: "cl".to_owned(),
        entry_symbol,
        source: src,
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

/// Returns `(group_count, group_size)` for dispatching [`emit_l0_warp_projective_crop_bayer_rg8`].
#[must_use]
pub fn l0_warp_projective_crop_bayer_rg8_dispatch_dims(
    out_h: usize,
    out_w: usize,
    batch: u32,
) -> ([u32; 3], [u32; 3]) {
    let batch = batch.max(1);
    (
        [
            (out_w as u32).div_ceil(8),
            (out_h as u32).div_ceil(8),
            batch,
        ],
        [8, 8, 1],
    )
}

/// Emits a fused Intel Level Zero OpenCL-C kernel reading two consecutive raw `u8` `BayerRG8`
/// frames (`frame_t`, `frame_prev`) + `[K, 18]` inverse homographies, performing inline `3×3`
/// bilinear RGGB demosaic + projective bilinear warp directly into `fsv16` `[K, 6, out_h, out_w]`.
pub fn emit_l0_warp_projective_crop_bayer_rg8(
    out_h: usize,
    out_w: usize,
    dtype: VisionDType,
    target: &TargetSpec,
) -> anyhow::Result<EmittedKernelSource> {
    anyhow::ensure!(
        out_h > 0 && out_w > 0,
        "WarpProjectiveCropBayerRg8 requires positive output dims, got {out_h}x{out_w}"
    );
    let need_f16 = dtype == VisionDType::F16;
    let s_ty = if need_f16 { "half" } else { "float" };
    let entry_symbol = format!(
        "l0_warp_projective_crop_bayer_rg8_{out_h}x{out_w}_{}",
        dtype.label()
    );
    let (launch_grid, launch_block) =
        l0_warp_projective_crop_bayer_rg8_dispatch_dims(out_h, out_w, 1);
    let mut src = String::with_capacity(4096);
    emit_l0_preamble(&mut src, target, &entry_symbol, need_f16);
    let _ = writeln!(
        src,
        "{BAYER_RG8_DEMOSAIC_HELPER_CL}\
         static inline float3 sample_bayer_to_rgb(global const uchar* frame, int x, int y, uint src_w, uint src_h, uint stride) {{\n\
             if (x < 0 || y < 0 || x >= (int)src_w || y >= (int)src_h) return (float3)(0.0f);\n\
             const float inv255 = 1.0f / 255.0f;\n\
             return demosaic_bayer_rg8_u8(frame, x, y, src_w, src_h, stride) * inv255;\n\
         }}\n\
         \n\
         __attribute__((reqd_work_group_size(8, 8, 1)))\n\
         kernel void {entry_symbol}(\n\
             global const uchar* restrict frame_t,\n\
             global const uchar* restrict frame_prev,\n\
             global const float* restrict h_inv,\n\
             global {s_ty}* restrict out_data,\n\
             uint batch,\n\
             uint src_w,\n\
             uint src_h,\n\
             uint src_stride\n\
         ) {{\n\
             const uint OUT_H = {out_h}u;\n\
             const uint OUT_W = {out_w}u;\n\
             uint ox = get_global_id(0);\n\
             uint oy = get_global_id(1);\n\
             uint k = get_global_id(2);\n\
             if (ox >= OUT_W || oy >= OUT_H || k >= batch) return;\n\
             float u = (float)ox;\n\
             float v = (float)oy;\n\
             uint h0 = k * 18u;\n\
             float inv_w0 = 1.0f / (h_inv[h0 + 6u] * u + h_inv[h0 + 7u] * v + h_inv[h0 + 8u]);\n\
             float sx0 = (h_inv[h0 + 0u] * u + h_inv[h0 + 1u] * v + h_inv[h0 + 2u]) * inv_w0;\n\
             float sy0 = (h_inv[h0 + 3u] * u + h_inv[h0 + 4u] * v + h_inv[h0 + 5u]) * inv_w0;\n\
             int ix0 = (int)floor(sx0); int iy0 = (int)floor(sy0);\n\
             float fx0 = sx0 - (float)ix0; float fy0 = sy0 - (float)iy0;\n\
             float3 rgb_t = mix(\n\
                 mix(sample_bayer_to_rgb(frame_t, ix0, iy0, src_w, src_h, src_stride),\n\
                     sample_bayer_to_rgb(frame_t, ix0 + 1, iy0, src_w, src_h, src_stride), fx0),\n\
                 mix(sample_bayer_to_rgb(frame_t, ix0, iy0 + 1, src_w, src_h, src_stride),\n\
                     sample_bayer_to_rgb(frame_t, ix0 + 1, iy0 + 1, src_w, src_h, src_stride), fx0), fy0);\n\
             \n\
             uint h1 = h0 + 9u;\n\
             float inv_w1 = 1.0f / (h_inv[h1 + 6u] * u + h_inv[h1 + 7u] * v + h_inv[h1 + 8u]);\n\
             float sx1 = (h_inv[h1 + 0u] * u + h_inv[h1 + 1u] * v + h_inv[h1 + 2u]) * inv_w1;\n\
             float sy1 = (h_inv[h1 + 3u] * u + h_inv[h1 + 4u] * v + h_inv[h1 + 5u]) * inv_w1;\n\
             int ix1 = (int)floor(sx1); int iy1 = (int)floor(sy1);\n\
             float fx1 = sx1 - (float)ix1; float fy1 = sy1 - (float)iy1;\n\
             float3 rgb_p = mix(\n\
                 mix(sample_bayer_to_rgb(frame_prev, ix1, iy1, src_w, src_h, src_stride),\n\
                     sample_bayer_to_rgb(frame_prev, ix1 + 1, iy1, src_w, src_h, src_stride), fx1),\n\
                 mix(sample_bayer_to_rgb(frame_prev, ix1, iy1 + 1, src_w, src_h, src_stride),\n\
                     sample_bayer_to_rgb(frame_prev, ix1 + 1, iy1 + 1, src_w, src_h, src_stride), fx1), fy1);\n\
             \n\
             uint ob = (k * (OUT_H * OUT_W) + oy * OUT_W + ox) * 16u;\n\
             out_data[ob + 0u] = ({s_ty})rgb_t.x;\n\
             out_data[ob + 1u] = ({s_ty})rgb_t.y;\n\
             out_data[ob + 2u] = ({s_ty})rgb_t.z;\n\
             out_data[ob + 3u] = ({s_ty})rgb_p.x;\n\
             out_data[ob + 4u] = ({s_ty})rgb_p.y;\n\
             out_data[ob + 5u] = ({s_ty})rgb_p.z;\n\
         }}"
    );
    Ok(EmittedKernelSource {
        program_name: format!("{entry_symbol}_l0"),
        arch: TargetArch::VulkanCoopMat,
        file_ext: "cl".to_owned(),
        entry_symbol,
        source: src,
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

/// Exact CPU reference for `3×3` bilinear `BayerRG8` (`(0,0)=R`, `(0,1)=G`, `(1,0)=G`, `(1,1)=B`)
/// demosaicing to packed `u8` BGR (`[H, W, 3]`), matching OpenCV `COLOR_BayerRGGB2BGR`.
#[must_use]
pub fn reference_bayer_rg8_to_bgr(bayer: &[u8], width: usize, height: usize) -> Vec<u8> {
    assert!(width >= 4 && height >= 4 && bayer.len() == width * height);
    let mut bgr = vec![0u8; width * height * 3];
    for y in 0..height {
        let cy = y.clamp(1, height - 2);
        let rm = (cy - 1) * width;
        let r0 = cy * width;
        let rp = (cy + 1) * width;
        for x in 0..width {
            let cx = x.clamp(1, width - 2);
            let xm = cx - 1;
            let xp = cx + 1;
            let center = u32::from(bayer[r0 + cx]);
            let (red, green, blue) = match (cy & 1, cx & 1) {
                (0, 0) => (
                    center,
                    (u32::from(bayer[rm + cx])
                        + u32::from(bayer[rp + cx])
                        + u32::from(bayer[r0 + xm])
                        + u32::from(bayer[r0 + xp])
                        + 2)
                        >> 2,
                    (u32::from(bayer[rm + xm])
                        + u32::from(bayer[rm + xp])
                        + u32::from(bayer[rp + xm])
                        + u32::from(bayer[rp + xp])
                        + 2)
                        >> 2,
                ),
                (0, 1) => (
                    (u32::from(bayer[r0 + xm]) + u32::from(bayer[r0 + xp]) + 1) >> 1,
                    center,
                    (u32::from(bayer[rm + cx]) + u32::from(bayer[rp + cx]) + 1) >> 1,
                ),
                (1, 0) => (
                    (u32::from(bayer[rm + cx]) + u32::from(bayer[rp + cx]) + 1) >> 1,
                    center,
                    (u32::from(bayer[r0 + xm]) + u32::from(bayer[r0 + xp]) + 1) >> 1,
                ),
                _ => (
                    (u32::from(bayer[rm + xm])
                        + u32::from(bayer[rm + xp])
                        + u32::from(bayer[rp + xm])
                        + u32::from(bayer[rp + xp])
                        + 2)
                        >> 2,
                    (u32::from(bayer[rm + cx])
                        + u32::from(bayer[rp + cx])
                        + u32::from(bayer[r0 + xm])
                        + u32::from(bayer[r0 + xp])
                        + 2)
                        >> 2,
                    center,
                ),
            };
            let out_off = (y * width + x) * 3;
            bgr[out_off] = blue as u8;
            bgr[out_off + 1] = green as u8;
            bgr[out_off + 2] = red as u8;
        }
    }
    bgr
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn level_zero_lowering_emits_valid_opencl_c_with_intel_subgroups() {
        let nuc = TargetSpec::from_preset("nuc-iris-xe").expect("nuc-iris-xe");
        let specs = [
            VisionKernelSpec::Conv2d3x3Fused {
                in_ch: 48,
                out_ch: 48,
                in_h: 16,
                in_w: 16,
                kernel_size: 3,
                stride: 1,
                pad: 1,
                relu: true,
                has_residual: true,
                packed_oc4: true,
                dtype: VisionDType::F16,
                accumulate_f32: false,
            },
            VisionKernelSpec::BilinearUpsampleAdd {
                channels: 48,
                in_h: 8,
                in_w: 8,
                dtype: VisionDType::F16,
            },
            VisionKernelSpec::Dsnt2dSoftArgmax {
                num_keypoints: 4,
                height: 16,
                width: 16,
                dtype: VisionDType::F16,
            },
            VisionKernelSpec::WarpProjectiveCrop {
                out_h: 64,
                out_w: 64,
                dtype: VisionDType::F16,
            },
            VisionKernelSpec::GapGmpMlp {
                in_ch: 96,
                height: 4,
                width: 4,
                hidden: 96,
                out_dim: 15,
                dtype: VisionDType::F16,
            },
            VisionKernelSpec::BgrToNv12 {
                width: 1280,
                height: 1024,
            },
        ];

        for spec in &specs {
            let emitted = emit_level_zero_vision(spec, &nuc).expect("emit L0 OpenCL-C");
            assert!(emitted.source.contains("cl_intel_subgroups"));
            assert!(emitted.source.contains(&emitted.entry_symbol));
            assert_eq!(emitted.file_ext, "cl");
        }

        let bayer_nv12 = emit_l0_bayer_rg8_to_nv12(1440, 1080, &nuc).expect("BayerRg8ToNv12");
        assert!(bayer_nv12.source.contains("nv12_u32_idx"));
        assert!(bayer_nv12.source.contains(&bayer_nv12.entry_symbol));

        let bayer_warp = emit_l0_warp_projective_crop_bayer_rg8(64, 64, VisionDType::F16, &nuc)
            .expect("WarpProjectiveCropBayerRg8");
        assert!(bayer_warp.source.contains("demosaic_bayer_rg8_u8"));
        assert!(bayer_warp.source.contains(&bayer_warp.entry_symbol));

        // Verify constant RGGB pattern produces uniform BGR = (20, 100, 200)
        let raw: Vec<u8> = (0..6)
            .flat_map(|y| {
                (0..8).map(move |x| match (y & 1, x & 1) {
                    (0, 0) => 200,
                    (1, 1) => 20,
                    _ => 100,
                })
            })
            .collect();
        let bgr = reference_bayer_rg8_to_bgr(&raw, 8, 6);
        for px in bgr.as_chunks::<3>().0 {
            assert_eq!(px, &[20, 100, 200]);
        }
    }
}
