//! OpenCL-C 2.0 → SPIR-V lowering for Intel Level Zero (`libze_loader.so.1`) targeting
//! Intel Iris Xe (Gen12 Xe-LP, `cl_intel_subgroups`, `cl_khr_fp16`, `intel_reqd_sub_group_size(16)`).
//!
//! Shares the exact same [`VisionKernelSpec`], `fsv16` tensor/weight layouts, and FP64 reference
//! oracles as [`crate::dsl::vision`] so Vulkan and Level Zero can be compared bit-for-bit on
//! identical weights and inputs.

use std::fmt::Write as _;

use laminar_core::{
    dsl::{
        EmittedKernelSource, TargetArch, emit_level_zero, emit_level_zero_conv2d_fsv16,
        level_zero_conv2d_fsv16_dispatch,
    },
    target::TargetSpec,
};

use crate::vision::{VisionDType, VisionKernelSpec};

/// Returns `(group_count [gx, gy, gz], group_size [lx, ly, lz])` for dispatching a Level Zero
/// `fsv16` vision kernel at runtime batch size `batch`.
#[must_use]
pub fn level_zero_dispatch_dims(spec: &VisionKernelSpec, batch: u32) -> ([u32; 3], [u32; 3]) {
    let batch = batch.max(1);
    match spec {
        VisionKernelSpec::Conv2d3x3Fused { out_ch, .. } => {
            let (out_h, out_w) = spec.output_hw();
            level_zero_conv2d_fsv16_dispatch(out_h, out_w, *out_ch, batch)
        }
        VisionKernelSpec::BilinearUpsampleAdd { channels, .. } => {
            let (out_h, out_w) = spec.output_hw();
            let c16 = channels.div_ceil(16) as u32;
            ([batch * c16 * (out_h * out_w) as u32, 1, 1], [16, 1, 1])
        }
        VisionKernelSpec::Dsnt2dSoftArgmax { num_keypoints, .. } => {
            ([batch * (*num_keypoints as u32), 1, 1], [16, 1, 1])
        }
        VisionKernelSpec::WarpProjectiveCrop { out_h, out_w, .. } => (
            [
                (*out_w as u32).div_ceil(8),
                (*out_h as u32).div_ceil(8),
                batch,
            ],
            [8, 8, 1],
        ),
        VisionKernelSpec::GapGmpMlp { .. } => ([batch, 1, 1], [16, 1, 1]),
        VisionKernelSpec::BgrToNv12 { width, height } => {
            let blocks_x = (*width as u32) / 4;
            let blocks_y = (*height as u32) / 2;
            ([blocks_x.div_ceil(16), blocks_y.div_ceil(8), 1], [16, 8, 1])
        }
    }
}

/// Lowers a [`VisionKernelSpec`] into an Intel Level Zero OpenCL-C 2.0 compute kernel
/// (`cl_intel_subgroups` + `cl_khr_fp16` + `fsv16` layout) ready for `clang-18` + `llvm-spirv-18`.
#[expect(
    clippy::too_many_lines,
    reason = "Dispatches all six VisionKernelSpec variants to their Level Zero emitters"
)]
pub fn emit_level_zero_vision(
    spec: &VisionKernelSpec,
    target: &TargetSpec,
) -> anyhow::Result<EmittedKernelSource> {
    spec.validate()?;

    let entry_symbol = format!("l0_{}", spec.kernel_name());
    let (launch_grid, launch_block) = level_zero_dispatch_dims(spec, 1);

    match spec {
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
        } => {
            return emit_l0_conv2d_fsv16_via_contract(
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
            );
        }
        VisionKernelSpec::BilinearUpsampleAdd {
            channels,
            in_h,
            in_w,
            dtype,
        } => {
            return emit_l0_bilinear_upsample_add_fsv16_via_scalar_kernel(
                target,
                &entry_symbol,
                *channels,
                *in_h,
                *in_w,
                *dtype,
            );
        }
        VisionKernelSpec::Dsnt2dSoftArgmax {
            num_keypoints,
            height,
            width,
            dtype,
        } => {
            return emit_l0_dsnt2d_fsv16_via_scalar_kernel(
                target,
                &entry_symbol,
                *num_keypoints,
                *height,
                *width,
                *dtype,
            );
        }
        VisionKernelSpec::GapGmpMlp {
            in_ch,
            height,
            width,
            hidden,
            out_dim,
            dtype,
        } => {
            return Ok(emit_l0_gap_gmp_mlp_fsv16(
                target,
                &entry_symbol,
                *in_ch,
                *height,
                *width,
                *hidden,
                *out_dim,
                *dtype,
            ));
        }
        _ => {}
    }

    let mut src = String::with_capacity(4096);
    let smem_bytes = match spec {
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
        VisionKernelSpec::BgrToNv12 { width, height } => {
            emit_l0_bgr_to_nv12(&mut src, target, &entry_symbol, *width, *height)
        }
        _ => unreachable!(),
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

/// Lowers `Conv2d3x3Fused` (`fsv16`) from declarative `.lam` `contract conv2d` via
/// [`emit_level_zero_conv2d_fsv16`].
#[expect(
    clippy::too_many_arguments,
    clippy::similar_names,
    reason = "Maps VisionKernelSpec::Conv2d3x3Fused fields into a declarative .lam contract conv2d program"
)]
fn emit_l0_conv2d_fsv16_via_contract(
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
) -> anyhow::Result<EmittedKernelSource> {
    let ty = match dtype {
        VisionDType::F16 => "f16",
        VisionDType::F32 => "f32",
    };
    let extra_params = if has_residual {
        format!("    act bias: {ty},\n    act res: {ty},\n    param batch: u32,\n")
    } else {
        format!("    act bias: {ty},\n    param batch: u32,\n")
    };
    let core_expr = if has_residual {
        "acc + load_scalar(bias, elem) + load_scalar(res, row * out_ch + elem)"
    } else {
        "acc + load_scalar(bias, elem)"
    };
    let epilogue = if relu {
        format!("relu({core_expr})")
    } else {
        core_expr.to_owned()
    };
    let lam = format!(
        "kernel {entry}(\n{extra_params}) {{\n\
             contract conv2d(\n\
                 in_ch = {in_ch}, out_ch = {out_ch}, in_h = {in_h}, in_w = {in_w},\n\
                 kernel_h = {kernel_size}, kernel_w = {kernel_size}, stride = {stride}, pad = {pad},\n\
                 packed_weights = true, weight = {ty}, act = {ty}, out = {ty},\n\
             ) {{\n\
                 epilogue {{\n\
                     {epilogue}\n\
                 }}\n\
             }}\n\
         }}"
    );
    let prog = laminar_core::lang::parse_lam_single(&lam)?;
    emit_level_zero_conv2d_fsv16(&prog, target, accumulate_f32)
}

/// Lowers 2× bilinear upsample + residual add over `fsv16` tensors from declarative `.lam`
/// `ScalarKernel` via [`emit_level_zero`] (zero SLM, zero workgroup barriers, straight-line SIMD16).
fn emit_l0_bilinear_upsample_add_fsv16_via_scalar_kernel(
    target: &TargetSpec,
    entry: &str,
    channels: usize,
    in_h: usize,
    in_w: usize,
    dtype: VisionDType,
) -> anyhow::Result<EmittedKernelSource> {
    let c16 = channels.div_ceil(16);
    let out_h = in_h * 2;
    let out_w = in_w * 2;
    let in_hw16 = in_h * in_w * 16;
    let out_spatial = out_h * out_w;
    let rows_per_batch = c16 * out_spatial;
    let ty = match dtype {
        VisionDType::F16 => "f16",
        VisionDType::F32 => "f32",
    };
    let lam = format!(
        "kernel {entry}(\n\
             act low_data: {ty},\n\
             act lat_data: {ty},\n\
             out out_data: {ty},\n\
             param batch: u32,\n\
         ) {{\n\
             reduce_rows r in 0..batch * {rows_per_batch}, c in 0..16 {{\n\
                 let bc16 = r / {out_spatial};\n\
                 let rem = r % {out_spatial};\n\
                 let oy = rem / {out_w};\n\
                 let ox = rem % {out_w};\n\
                 let y0 = select(oy == 0, 0, select(oy >= {}, {}, (oy - 1) / 2));\n\
                 let y1 = select(y0 + 1 < {in_h}, y0 + 1, {});\n\
                 let wy4 = select(oy == 0, 0, select(oy >= {}, 0, select((oy % 2) == 1, 1, 3)));\n\
                 let x0 = select(ox == 0, 0, select(ox >= {}, {}, (ox - 1) / 2));\n\
                 let x1 = select(x0 + 1 < {in_w}, x0 + 1, {});\n\
                 let wx4 = select(ox == 0, 0, select(ox >= {}, 0, select((ox % 2) == 1, 1, 3)));\n\
                 let wy = f32(wy4) * 0.25;\n\
                 let wx = f32(wx4) * 0.25;\n\
                 let iwy = 1.0 - wy;\n\
                 let iwx = 1.0 - wx;\n\
                 let low_b = bc16 * {in_hw16};\n\
                 let out_b = r * 16;\n\
                 out_data[out_b + c] = fma(\n\
                     iwy * iwx,\n\
                     low_data[low_b + (y0 * {in_w} + x0) * 16 + c],\n\
                     fma(\n\
                         iwy * wx,\n\
                         low_data[low_b + (y0 * {in_w} + x1) * 16 + c],\n\
                         fma(\n\
                             wy * iwx,\n\
                             low_data[low_b + (y1 * {in_w} + x0) * 16 + c],\n\
                             fma(\n\
                                 wy * wx,\n\
                                 low_data[low_b + (y1 * {in_w} + x1) * 16 + c],\n\
                                 lat_data[out_b + c],\n\
                             ),\n\
                         ),\n\
                     ),\n\
                 );\n\
             }}\n\
             schedule {{\n\
                 threads: 16,\n\
                 reduce: block,\n\
             }}\n\
         }}",
        out_h - 1,
        in_h - 1,
        in_h - 1,
        out_h - 1,
        out_w - 1,
        in_w - 1,
        in_w - 1,
        out_w - 1,
    );
    let prog = laminar_core::lang::parse_lam_single(&lam)?;
    let mut emitted = emit_level_zero(&prog, target)?;
    emitted.launch_grid = [rows_per_batch as u32, 1, 1];
    emitted.launch_block = [16, 1, 1];
    Ok(emitted)
}

/// Lowers 2D DSNT soft-argmax over `fsv16` heatmaps from declarative `.lam` `ScalarKernel` via
/// [`laminar_core::dsl::emit_level_zero`] (hardware `sub_group_reduce_*`).
fn emit_l0_dsnt2d_fsv16_via_scalar_kernel(
    target: &TargetSpec,
    entry: &str,
    num_keypoints: usize,
    height: usize,
    width: usize,
    dtype: VisionDType,
) -> anyhow::Result<EmittedKernelSource> {
    let hw = height * width;
    let hw16 = hw * 16;
    let kp_c16 = num_keypoints.div_ceil(16);
    let inv_w = 1.0_f32 / (width as f32);
    let inv_h = 1.0_f32 / (height as f32);
    let ty = match dtype {
        VisionDType::F16 => "f16",
        VisionDType::F32 => "f32",
    };
    let lam = format!(
        "kernel {entry}(\n\
             act logits: {ty},\n\
             out corners: f32,\n\
             out vars: f32,\n\
             param batch: u32,\n\
         ) {{\n\
             reduce_rows r in 0..batch * {num_keypoints}, c in 0..{hw} {{\n\
                 let base = ((r / {num_keypoints}) * {kp_c16} + (r % {num_keypoints}) / 16) * {hw16} + (r % {num_keypoints}) % 16;\n\
                 let v = logits[base + c * 16];\n\
                 let m = max(v);\n\
                 let e = exp(v - m);\n\
                 let inv_s = 1.0 / sum(e);\n\
                 let p = e * inv_s;\n\
                 let gx = (f32(c % {width}) + 0.5) * {inv_w:.8e};\n\
                 let gy = (f32(c / {width}) + 0.5) * {inv_h:.8e};\n\
                 let ex = sum(p * gx);\n\
                 let ey = sum(p * gy);\n\
                 let dx = gx - ex;\n\
                 let dy = gy - ey;\n\
                 let vx = sum(p * dx * dx);\n\
                 let vy = sum(p * dy * dy);\n\
                 once {{\n\
                     corners[r * 2] = ex;\n\
                     corners[r * 2 + 1] = ey;\n\
                     vars[r * 2] = vx;\n\
                     vars[r * 2 + 1] = vy;\n\
                 }}\n\
             }}\n\
             schedule {{\n\
                 threads: 16,\n\
                 reduce: block,\n\
             }}\n\
         }}"
    );
    let prog = laminar_core::lang::parse_lam_single(&lam)?;
    let mut emitted = laminar_core::dsl::emit_level_zero(&prog, target)?;
    emitted.launch_grid = [num_keypoints as u32, 1, 1];
    emitted.launch_block = [16, 1, 1];
    Ok(emitted)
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

/// Emits fused `GAP + GMP + 2-layer ReLU MLP` over `fsv16` tensors in OpenCL-C 2.0
/// (private lane registers, hardware `sub_group_reduce_add`, zero SLM, zero workgroup barriers).
#[expect(
    clippy::too_many_arguments,
    reason = "Maps VisionKernelSpec::GapGmpMlp fields into specialized SIMD16 OpenCL-C 2.0."
)]
fn emit_l0_gap_gmp_mlp_fsv16(
    target: &TargetSpec,
    entry: &str,
    in_ch: usize,
    height: usize,
    width: usize,
    hidden: usize,
    out_dim: usize,
    dtype: VisionDType,
) -> EmittedKernelSource {
    let c16_groups = in_ch.div_ceil(16);
    let feat_dim = in_ch * 2;
    let hw = height * width;
    let hw16 = hw * 16;
    let inv_hw = 1.0_f32 / (hw as f32);
    let need_f16 = dtype == VisionDType::F16;
    let s_ty = if need_f16 { "half" } else { "float" };
    let iters = in_ch.div_ceil(16);

    let mut out = String::with_capacity(4096);
    emit_l0_preamble(&mut out, target, entry, need_f16);
    let _ = writeln!(
        out,
        "__attribute__((intel_reqd_sub_group_size(16)))\n\
         __attribute__((reqd_work_group_size(16, 1, 1)))\n\
         kernel void {entry}(\n\
             global const {s_ty}* restrict in_data,\n\
             global const {s_ty}* restrict w1_data,\n\
             global const {s_ty}* restrict b1_data,\n\
             global const {s_ty}* restrict w2_data,\n\
             global const {s_ty}* restrict b2_data,\n\
             global float* restrict out_data,\n\
             uint batch\n\
         ) {{\n\
             const uint row = get_group_id(0);\n\
             const uint lane = get_local_id(0);\n\
             if (row >= batch) return;\n\
             float gap[{iters}];\n\
             float gmp[{iters}];\n\
             #pragma unroll\n\
             for (uint it = 0u; it < {iters}u; ++it) {{\n\
                 uint elem = it * 16u + lane;\n\
                 if (elem < {in_ch}u) {{\n\
                     uint base = (row * {c16_groups}u + (elem >> 4)) * {hw16}u + (elem & 15u);\n\
                     float acc = (float)in_data[base];\n\
                     float mx = acc;\n\
                     for (uint i = 1u; i < {hw}u; ++i) {{\n\
                         float v = (float)in_data[base + i * 16u];\n\
                         acc += v;\n\
                         mx = fmax(mx, v);\n\
                     }}\n\
                     gap[it] = acc * {inv_hw:.8e}f;\n\
                     gmp[it] = mx;\n\
                 }} else {{\n\
                     gap[it] = 0.0f;\n\
                     gmp[it] = 0.0f;\n\
                 }}\n\
             }}"
    );

    let chunk = if out_dim <= 32 { out_dim } else { 16 };
    let mut o_start = 0usize;
    while o_start < out_dim {
        let o_end = (o_start + chunk).min(out_dim);
        for o in o_start..o_end {
            let _ = writeln!(out, "    float acc_{o} = (float)b2_data[{o}u];");
        }
        let _ = writeln!(
            out,
            "    for (uint h = 0u; h < {hidden}u; ++h) {{\n\
                 float partial = 0.0f;\n\
                 #pragma unroll\n\
                 for (uint it = 0u; it < {iters}u; ++it) {{\n\
                     uint elem = it * 16u + lane;\n\
                     if (elem < {in_ch}u) {{\n\
                         uint w1_off = h * {feat_dim}u + elem;\n\
                         partial = fma(gap[it], (float)w1_data[w1_off], partial);\n\
                         partial = fma(gmp[it], (float)w1_data[w1_off + {in_ch}u], partial);\n\
                     }}\n\
                 }}\n\
                 float hv = fmax(0.0f, (float)b1_data[h] + sub_group_reduce_add(partial));"
        );
        for o in o_start..o_end {
            let _ = writeln!(
                out,
                "        acc_{o} = fma((float)w2_data[{}u + h], hv, acc_{o});",
                o * hidden
            );
        }
        let _ = writeln!(out, "    }}");
        let _ = writeln!(out, "    if (lane == 0u) {{");
        for o in o_start..o_end {
            let _ = writeln!(out, "        out_data[row * {out_dim}u + {o}u] = acc_{o};");
        }
        let _ = writeln!(out, "    }}");
        o_start = o_end;
    }

    let _ = writeln!(out, "}}");
    EmittedKernelSource {
        program_name: entry.to_owned(),
        arch: TargetArch::LevelZero,
        file_ext: "cl".to_owned(),
        entry_symbol: entry.to_owned(),
        source: out,
        compile_flags: vec!["-cl-std=CL2.0".to_owned(), "-cl-mad-enable".to_owned()],
        launch_grid: [1, 1, 1],
        launch_block: [16, 1, 1],
        dynamic_smem_bytes: 0,
        pdl_safe: true,
    }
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
    #[expect(
        clippy::too_many_lines,
        reason = "Verifies all six VisionKernelSpec variants plus Bayer NV12/warp lowering and workgroup invariants."
    )]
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
            let (_, expected_wg) = level_zero_dispatch_dims(spec, 1);
            assert_eq!(
                emitted.launch_block, expected_wg,
                "launch_block mismatch for {}",
                emitted.entry_symbol
            );
            let reqd = format!(
                "reqd_work_group_size({}, {}, {})",
                expected_wg[0], expected_wg[1], expected_wg[2]
            );
            assert!(
                emitted.source.contains(&reqd),
                "emitted OpenCL-C for {} missing `{reqd}`",
                emitted.entry_symbol
            );
            if matches!(
                spec,
                VisionKernelSpec::BilinearUpsampleAdd { .. }
                    | VisionKernelSpec::Dsnt2dSoftArgmax { .. }
            ) {
                assert!(
                    !emitted.source.contains("barrier(") && !emitted.source.contains("local float"),
                    "SIMD16 {} should use zero-SLM subgroup ops without barriers",
                    emitted.entry_symbol
                );
            }
            if matches!(spec, VisionKernelSpec::Dsnt2dSoftArgmax { .. }) {
                assert!(
                    emitted.source.contains("sub_group_reduce_max")
                        && emitted.source.contains("sub_group_reduce_add"),
                    "Dsnt2dSoftArgmax should lower to hardware sub_group_reduce_*"
                );
            }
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
