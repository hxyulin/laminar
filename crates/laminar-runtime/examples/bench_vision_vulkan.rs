//! Live Intel NUC Iris Xe (Vulkan Compute) parity & latency benchmark for Laminar vision
//! kernels and the full folded `PatchKeypointNet` (474k params, 64x64 batched `[K, 6, 64, 64]`),
//! including subgroup-tiled `fsv16`, fused Winograd `F(2x2, 3x3)`, and the combined 250 FPS
//! `BgrToNv12 + WarpProjectiveCrop + PatchKeypointNet` single-`VkCommandBuffer` graph.
//!
//! Run on an Intel NUC Iris Xe host under exclusive lock:
//! ```sh
//!     cargo run --release -p laminar-runtime --example bench_vision_vulkan
//! ```

use std::time::Instant;

use anyhow::Result;
use laminar_core::{
    dsl::{
        VisionDType, VisionKernelSpec, VisionLayout, emit_vision_vulkan_with_layout,
        f16_bits_to_f32, f32_to_f16_bits, fsv16_to_nchw, is_winograd_fsv16_eligible, nchw_to_fsv16,
        nchw_to_nhwc_pad4, nhwc_pad4_to_nchw, pack_weights_oihw_to_fsv16,
        pack_weights_oihw_to_nhwc_v4, pack_weights_oihw_to_oc4,
        pack_weights_oihw_to_winograd_fsv16, reference_bgr_to_nv12_f64,
        reference_bilinear_upsample_add_f64, reference_conv2d_fused_f64,
        reference_dsnt2d_soft_argmax_f64, reference_gap_gmp_mlp_f64,
    },
    target::TargetSpec,
};
use laminar_runtime::{
    VulkanBuffer, VulkanPipeline, VulkanRuntime, compile_glsl_to_spirv, validate_spirv,
};

fn det_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    (0..len)
        .map(|_| {
            s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let u = ((s >> 40) as f32) / ((1u32 << 24) as f32);
            (u * 2.0 - 1.0) * scale
        })
        .collect()
}

fn max_abs_err(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0_f32, f32::max)
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    #[expect(clippy::cast_sign_loss, reason = "p is clamped to [0.0, 1.0]")]
    let idx = (((sorted.len() - 1) as f64) * p.clamp(0.0, 1.0)).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn alloc_tensor(rt: &VulkanRuntime, data: &[f32], dtype: VisionDType) -> Result<VulkanBuffer> {
    match dtype {
        VisionDType::F32 => rt.alloc_f32(data),
        VisionDType::F16 => {
            let f16: Vec<u16> = data.iter().map(|&v| f32_to_f16_bits(v)).collect();
            rt.alloc_u16(&f16)
        }
    }
}

fn read_tensor(buf: &VulkanBuffer, len: usize, dtype: VisionDType) -> Result<Vec<f32>> {
    match dtype {
        VisionDType::F32 => buf.read_f32(len),
        VisionDType::F16 => Ok(buf
            .read_u16(len)?
            .into_iter()
            .map(f16_bits_to_f32)
            .collect()),
    }
}

fn compile_spec(
    rt: &VulkanRuntime,
    target: &TargetSpec,
    spec: &VisionKernelSpec,
    layout: VisionLayout,
    verify_spv: bool,
) -> Result<VulkanPipeline> {
    let emitted = emit_vision_vulkan_with_layout(spec, target, layout)?;
    let spv = compile_glsl_to_spirv(&emitted.source)?;
    if verify_spv {
        validate_spirv(&spv)?;
    }
    let req_sg = match spec {
        VisionKernelSpec::Conv2d3x3Fused { .. } => layout.required_subgroup_size(),
        _ => None,
    };
    rt.create_pipeline_from_spirv_with_subgroup(
        &spv,
        spec.num_bindings(),
        spec.push_constant_bytes(),
        req_sg,
    )
}

fn read_gpu_freq_mhz() -> String {
    std::fs::read_to_string("/sys/class/drm/card0/gt_act_freq_mhz")
        .ok()
        .map_or_else(|| "?".to_owned(), |s| s.trim().to_owned())
}

struct ConvWeights {
    w_oihw: Vec<f32>,
    b: Vec<f32>,
}

struct ConvGpu {
    spec: VisionKernelSpec,
    pipe: VulkanPipeline,
    w_buf: VulkanBuffer,
    b_buf: VulkanBuffer,
}

impl ConvGpu {
    #[expect(
        clippy::too_many_arguments,
        clippy::similar_names,
        reason = "builder takes explicit conv geometry, layout, fusion flags, and weight seed"
    )]
    fn new(
        rt: &VulkanRuntime,
        target: &TargetSpec,
        layout: VisionLayout,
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
        seed: u64,
    ) -> Result<(Self, ConvWeights)> {
        let packed_oc4 = out_ch.is_multiple_of(4);
        let spec = VisionKernelSpec::Conv2d3x3Fused {
            in_ch,
            out_ch,
            in_h,
            in_w,
            kernel_size,
            stride,
            pad,
            relu,
            has_residual,
            packed_oc4,
            dtype,
            accumulate_f32,
        };
        let (out_h, out_w) = spec.output_hw();
        let fan_in = (in_ch * kernel_size * kernel_size) as f32;
        let scale = (1.5 / fan_in).sqrt();
        let w_oihw = det_vec(out_ch * in_ch * kernel_size * kernel_size, seed, scale);
        let b = det_vec(out_ch, seed + 1, 0.05);
        let w_upload = match layout {
            VisionLayout::Fsv16Winograd
                if is_winograd_fsv16_eligible(
                    kernel_size,
                    stride,
                    pad,
                    in_ch,
                    out_ch,
                    out_h,
                    out_w,
                ) =>
            {
                pack_weights_oihw_to_winograd_fsv16(&w_oihw, out_ch, in_ch)?
            }
            VisionLayout::Fsv16 | VisionLayout::Fsv16Winograd => {
                pack_weights_oihw_to_fsv16(&w_oihw, out_ch, in_ch, kernel_size)?
            }
            VisionLayout::Nhwc => {
                pack_weights_oihw_to_nhwc_v4(&w_oihw, out_ch, in_ch, kernel_size)?
            }
            VisionLayout::Nchw => {
                if packed_oc4 {
                    pack_weights_oihw_to_oc4(&w_oihw, out_ch, in_ch, kernel_size)?
                } else {
                    w_oihw.clone()
                }
            }
        };
        let b_upload = if layout.is_fsv16() {
            let mut pad_b = vec![0.0_f32; out_ch.next_multiple_of(16)];
            pad_b[..out_ch].copy_from_slice(&b);
            pad_b
        } else {
            b.clone()
        };
        let pipe = compile_spec(rt, target, &spec, layout, false)?;
        let w_buf = alloc_tensor(rt, &w_upload, dtype)?;
        let b_buf = alloc_tensor(rt, &b_upload, dtype)?;
        Ok((
            Self {
                spec,
                pipe,
                w_buf,
                b_buf,
            },
            ConvWeights { w_oihw, b },
        ))
    }

    fn param_count(&self) -> usize {
        if let VisionKernelSpec::Conv2d3x3Fused {
            in_ch,
            out_ch,
            kernel_size,
            ..
        } = self.spec
        {
            out_ch * in_ch * kernel_size * kernel_size + out_ch
        } else {
            0
        }
    }
}

fn act_elems(batch: usize, ch: usize, h: usize, w: usize, layout: VisionLayout) -> usize {
    let c_pad = match layout {
        VisionLayout::Nchw => ch,
        VisionLayout::Nhwc => ch.next_multiple_of(4),
        VisionLayout::Fsv16 | VisionLayout::Fsv16Winograd => ch.next_multiple_of(16),
    };
    batch * c_pad * h * w
}

#[expect(
    clippy::too_many_lines,
    clippy::too_many_arguments,
    clippy::similar_names,
    reason = "end-to-end PatchKeypointNet benchmark constructs all folded layers + optional projective homography warp + BgrToNv12 + FP64 reference"
)]
fn benchmark_patch_keypoint_net(
    rt: &VulkanRuntime,
    target: &TargetSpec,
    layout: VisionLayout,
    batch: usize,
    dtype: VisionDType,
    accumulate_f32: bool,
    include_warp: bool,
    include_nv12: bool,
    iters: usize,
) -> Result<()> {
    let lay_str = match layout {
        VisionLayout::Nchw => "NCHW",
        VisionLayout::Nhwc => "NHWC",
        VisionLayout::Fsv16 => "FSV16",
        VisionLayout::Fsv16Winograd => "WINO16",
    };
    let suffix = match (include_nv12, include_warp) {
        (true, true) => "+nv12+warp",
        (false, true) => "+warp",
        (true, false) => "+nv12",
        (false, false) => "",
    };
    let label = format!(
        "K={batch:2} {lay_str:6} {} {}{suffix}",
        dtype.label().to_uppercase(),
        if dtype == VisionDType::F16 {
            if accumulate_f32 { "acc32" } else { "fp16 " }
        } else {
            "acc32"
        },
    );

    let (s2_c0, s2_w0) = ConvGpu::new(
        rt,
        target,
        layout,
        6,
        32,
        64,
        64,
        3,
        2,
        1,
        true,
        false,
        dtype,
        accumulate_f32,
        100,
    )?;
    let (s4_c0, s4_w0) = ConvGpu::new(
        rt,
        target,
        layout,
        32,
        48,
        32,
        32,
        3,
        2,
        1,
        true,
        false,
        dtype,
        accumulate_f32,
        110,
    )?;
    let (s4_c1, s4_w1) = ConvGpu::new(
        rt,
        target,
        layout,
        48,
        48,
        16,
        16,
        3,
        1,
        1,
        true,
        false,
        dtype,
        accumulate_f32,
        120,
    )?;
    let (s8_c0, s8_w0) = ConvGpu::new(
        rt,
        target,
        layout,
        48,
        64,
        16,
        16,
        3,
        2,
        1,
        true,
        false,
        dtype,
        accumulate_f32,
        130,
    )?;
    let (s8_r0, s8_wr0) = ConvGpu::new(
        rt,
        target,
        layout,
        64,
        64,
        8,
        8,
        3,
        1,
        1,
        true,
        false,
        dtype,
        accumulate_f32,
        140,
    )?;
    let (s8_r1, s8_wr1) = ConvGpu::new(
        rt,
        target,
        layout,
        64,
        64,
        8,
        8,
        3,
        1,
        1,
        true,
        true,
        dtype,
        accumulate_f32,
        150,
    )?;
    let (s16_c0, s16_w0) = ConvGpu::new(
        rt,
        target,
        layout,
        64,
        96,
        8,
        8,
        3,
        2,
        1,
        true,
        false,
        dtype,
        accumulate_f32,
        160,
    )?;
    let (s16_r0, s16_wr0) = ConvGpu::new(
        rt,
        target,
        layout,
        96,
        96,
        4,
        4,
        3,
        1,
        1,
        true,
        false,
        dtype,
        accumulate_f32,
        170,
    )?;
    let (s16_r1, s16_wr1) = ConvGpu::new(
        rt,
        target,
        layout,
        96,
        96,
        4,
        4,
        3,
        1,
        1,
        true,
        true,
        dtype,
        accumulate_f32,
        180,
    )?;

    let (lat8, w_lat8) = ConvGpu::new(
        rt,
        target,
        layout,
        64,
        64,
        8,
        8,
        1,
        1,
        0,
        true,
        false,
        dtype,
        accumulate_f32,
        190,
    )?;
    let (up16, w_up16) = ConvGpu::new(
        rt,
        target,
        layout,
        96,
        64,
        4,
        4,
        1,
        1,
        0,
        true,
        false,
        dtype,
        accumulate_f32,
        200,
    )?;
    let up_add_8_spec = VisionKernelSpec::BilinearUpsampleAdd {
        channels: 64,
        in_h: 4,
        in_w: 4,
        dtype,
    };
    let up_add_8_pipe = compile_spec(rt, target, &up_add_8_spec, layout, false)?;
    let (fuse8, w_fuse8) = ConvGpu::new(
        rt,
        target,
        layout,
        64,
        64,
        8,
        8,
        3,
        1,
        1,
        true,
        false,
        dtype,
        accumulate_f32,
        210,
    )?;

    let (lat4, w_lat4) = ConvGpu::new(
        rt,
        target,
        layout,
        48,
        48,
        16,
        16,
        1,
        1,
        0,
        true,
        false,
        dtype,
        accumulate_f32,
        220,
    )?;
    let (up8, w_up8) = ConvGpu::new(
        rt,
        target,
        layout,
        64,
        48,
        8,
        8,
        1,
        1,
        0,
        true,
        false,
        dtype,
        accumulate_f32,
        230,
    )?;
    let up_add_4_spec = VisionKernelSpec::BilinearUpsampleAdd {
        channels: 48,
        in_h: 8,
        in_w: 8,
        dtype,
    };
    let up_add_4_pipe = compile_spec(rt, target, &up_add_4_spec, layout, false)?;
    let (fuse4_0, w_fuse4_0) = ConvGpu::new(
        rt,
        target,
        layout,
        48,
        48,
        16,
        16,
        3,
        1,
        1,
        true,
        false,
        dtype,
        accumulate_f32,
        240,
    )?;
    let (fuse4_1, w_fuse4_1) = ConvGpu::new(
        rt,
        target,
        layout,
        48,
        48,
        16,
        16,
        3,
        1,
        1,
        true,
        false,
        dtype,
        accumulate_f32,
        250,
    )?;
    let (logits_c, w_logits) = ConvGpu::new(
        rt, target, layout, 48, 4, 16, 16, 1, 1, 0, false, false, dtype, true, 260,
    )?;

    let dsnt_spec = VisionKernelSpec::Dsnt2dSoftArgmax {
        num_keypoints: 4,
        height: 16,
        width: 16,
        dtype,
    };
    let dsnt_pipe = compile_spec(rt, target, &dsnt_spec, layout, false)?;

    let sem_spec = VisionKernelSpec::GapGmpMlp {
        in_ch: 96,
        height: 4,
        width: 4,
        hidden: 96,
        out_dim: 15,
        dtype,
    };
    let sem_pipe = compile_spec(rt, target, &sem_spec, layout, false)?;
    let sem_w1 = det_vec(96 * 192, 270, 0.1);
    let sem_b1 = det_vec(96, 271, 0.05);
    let sem_w2 = det_vec(15 * 96, 272, 0.1);
    let sem_b2 = det_vec(15, 273, 0.05);
    let b_sem_w1 = alloc_tensor(rt, &sem_w1, dtype)?;
    let b_sem_b1 = alloc_tensor(rt, &sem_b1, dtype)?;
    let b_sem_w2 = alloc_tensor(rt, &sem_w2, dtype)?;
    let b_sem_b2 = alloc_tensor(rt, &sem_b2, dtype)?;

    let total_params = s2_c0.param_count()
        + s4_c0.param_count()
        + s4_c1.param_count()
        + s8_c0.param_count()
        + s8_r0.param_count()
        + s8_r1.param_count()
        + s16_c0.param_count()
        + s16_r0.param_count()
        + s16_r1.param_count()
        + lat8.param_count()
        + up16.param_count()
        + fuse8.param_count()
        + lat4.param_count()
        + up8.param_count()
        + fuse4_0.param_count()
        + fuse4_1.param_count()
        + logits_c.param_count()
        + sem_w1.len()
        + sem_b1.len()
        + sem_w2.len()
        + sem_b2.len();

    let (src_w, src_h) = (1280usize, 1024usize);
    let src_stride = src_w * 3;
    let frame_t: Vec<u8> = if include_warp || include_nv12 {
        (0..src_h * src_stride)
            .map(|i| ((i * 19 + 7) & 0xFF) as u8)
            .collect()
    } else {
        vec![0u8; 4]
    };
    let frame_p: Vec<u8> = if include_warp {
        (0..src_h * src_stride)
            .map(|i| ((i * 31 + 11) & 0xFF) as u8)
            .collect()
    } else {
        vec![0u8; 4]
    };
    let mut h_inv = Vec::with_capacity(batch * 18);
    for k in 0..batch {
        let ox = 120.0 + (k as f32) * 80.0;
        let oy = 180.0 + (k as f32) * 45.0;
        h_inv.extend_from_slice(&[1.25, 0.05, ox, -0.04, 1.20, oy, 0.0002, -0.0001, 1.0]);
        h_inv.extend_from_slice(&[
            1.25,
            0.05,
            ox + 2.0,
            -0.04,
            1.20,
            oy - 1.0,
            0.0002,
            -0.0001,
            1.0,
        ]);
    }
    let warp_spec = VisionKernelSpec::WarpProjectiveCrop {
        out_h: 64,
        out_w: 64,
        dtype,
    };
    let warp_pipe = compile_spec(rt, target, &warp_spec, layout, false)?;
    let nv12_spec = VisionKernelSpec::BgrToNv12 {
        width: src_w,
        height: src_h,
    };
    let nv12_pipe = compile_spec(rt, target, &nv12_spec, VisionLayout::Nchw, false)?;
    let b_frame_t = rt.alloc_bytes(&frame_t)?;
    let b_frame_p = rt.alloc_bytes(&frame_p)?;
    let b_h_inv = rt.alloc_f32(&h_inv)?;
    let b_nv12_y = rt.alloc_buffer(if include_nv12 { src_h * src_w } else { 4 })?;
    let b_nv12_uv = rt.alloc_buffer(if include_nv12 { (src_h / 2) * src_w } else { 4 })?;

    let input_nchw = det_vec(batch * 6 * 64 * 64, 999, 0.5)
        .into_iter()
        .map(|v| (v + 0.5).clamp(0.0, 1.0))
        .collect::<Vec<_>>();
    let input_upload = match layout {
        VisionLayout::Nchw => input_nchw.clone(),
        VisionLayout::Nhwc => nchw_to_nhwc_pad4(&input_nchw, batch, 6, 64, 64)?,
        VisionLayout::Fsv16 | VisionLayout::Fsv16Winograd => {
            nchw_to_fsv16(&input_nchw, batch, 6, 64, 64)?
        }
    };
    let eb = dtype.elem_bytes();
    let alloc_act = |ch: usize, h: usize, w: usize| -> Result<VulkanBuffer> {
        rt.alloc_buffer(act_elems(batch, ch, h, w, layout) * eb)
    };
    let b_in = alloc_tensor(rt, &input_upload, dtype)?;
    let b_f2 = alloc_act(32, 32, 32)?;
    let b_f4_0 = alloc_act(48, 16, 16)?;
    let b_f4 = alloc_act(48, 16, 16)?;
    let b_f8_0 = alloc_act(64, 8, 8)?;
    let b_f8_r0 = alloc_act(64, 8, 8)?;
    let b_f8 = alloc_act(64, 8, 8)?;
    let b_f16_0 = alloc_act(96, 4, 4)?;
    let b_f16_r0 = alloc_act(96, 4, 4)?;
    let b_f16 = alloc_act(96, 4, 4)?;
    let b_lat8 = alloc_act(64, 8, 8)?;
    let b_up16 = alloc_act(64, 4, 4)?;
    let b_u8_in = alloc_act(64, 8, 8)?;
    let b_u8 = alloc_act(64, 8, 8)?;
    let b_lat4 = alloc_act(48, 16, 16)?;
    let b_up8 = alloc_act(48, 8, 8)?;
    let b_u4_in = alloc_act(48, 16, 16)?;
    let b_u4_0 = alloc_act(48, 16, 16)?;
    let b_u4 = alloc_act(48, 16, 16)?;
    let b_logits = alloc_act(4, 16, 16)?;
    let b_corners = rt.alloc_buffer(batch * 4 * 2 * 4)?;
    let b_vars = rt.alloc_buffer(batch * 4 * 2 * 4)?;
    let b_sem = rt.alloc_buffer(batch * 15 * 4)?;

    let pc_b = (batch as u32).to_le_bytes();
    let mut pc_warp = Vec::with_capacity(16);
    for v in [batch as u32, src_w as u32, src_h as u32, src_stride as u32] {
        pc_warp.extend_from_slice(&v.to_le_bytes());
    }
    let mut pc_nv12 = Vec::with_capacity(16);
    for v in [src_w as u32, src_h as u32, src_stride as u32, src_w as u32] {
        pc_nv12.extend_from_slice(&v.to_le_bytes());
    }

    let wg = |spec: &VisionKernelSpec| spec.workgroups_for_batch_with_layout(batch as u32, layout);
    let mut gb = rt.begin_graph(true)?;
    if include_nv12 {
        // Independent from warp & PatchKeypointNet (reads raw BGR frame_t, writes VA-API NV12 planes).
        gb.add_dispatch(
            &nv12_pipe,
            &[&b_frame_t, &b_nv12_y, &b_nv12_uv],
            &pc_nv12,
            nv12_spec.workgroups_for_batch(1),
            false,
        )?;
    }
    if include_warp {
        gb.add_dispatch(
            &warp_pipe,
            &[&b_frame_t, &b_frame_p, &b_h_inv, &b_in],
            &pc_warp,
            wg(&warp_spec),
            true,
        )?;
    }
    gb.add_dispatch(
        &s2_c0.pipe,
        &[&b_in, &s2_c0.w_buf, &s2_c0.b_buf, &b_f2],
        &pc_b,
        wg(&s2_c0.spec),
        true,
    )?;
    gb.add_dispatch(
        &s4_c0.pipe,
        &[&b_f2, &s4_c0.w_buf, &s4_c0.b_buf, &b_f4_0],
        &pc_b,
        wg(&s4_c0.spec),
        true,
    )?;
    gb.add_dispatch(
        &s4_c1.pipe,
        &[&b_f4_0, &s4_c1.w_buf, &s4_c1.b_buf, &b_f4],
        &pc_b,
        wg(&s4_c1.spec),
        true,
    )?;
    gb.add_dispatch(
        &lat4.pipe,
        &[&b_f4, &lat4.w_buf, &lat4.b_buf, &b_lat4],
        &pc_b,
        wg(&lat4.spec),
        false,
    )?;
    gb.add_dispatch(
        &s8_c0.pipe,
        &[&b_f4, &s8_c0.w_buf, &s8_c0.b_buf, &b_f8_0],
        &pc_b,
        wg(&s8_c0.spec),
        true,
    )?;
    gb.add_dispatch(
        &s8_r0.pipe,
        &[&b_f8_0, &s8_r0.w_buf, &s8_r0.b_buf, &b_f8_r0],
        &pc_b,
        wg(&s8_r0.spec),
        true,
    )?;
    gb.add_dispatch(
        &s8_r1.pipe,
        &[&b_f8_r0, &s8_r1.w_buf, &s8_r1.b_buf, &b_f8_0, &b_f8],
        &pc_b,
        wg(&s8_r1.spec),
        true,
    )?;
    gb.add_dispatch(
        &lat8.pipe,
        &[&b_f8, &lat8.w_buf, &lat8.b_buf, &b_lat8],
        &pc_b,
        wg(&lat8.spec),
        false,
    )?;
    gb.add_dispatch(
        &s16_c0.pipe,
        &[&b_f8, &s16_c0.w_buf, &s16_c0.b_buf, &b_f16_0],
        &pc_b,
        wg(&s16_c0.spec),
        true,
    )?;
    gb.add_dispatch(
        &s16_r0.pipe,
        &[&b_f16_0, &s16_r0.w_buf, &s16_r0.b_buf, &b_f16_r0],
        &pc_b,
        wg(&s16_r0.spec),
        true,
    )?;
    gb.add_dispatch(
        &s16_r1.pipe,
        &[&b_f16_r0, &s16_r1.w_buf, &s16_r1.b_buf, &b_f16_0, &b_f16],
        &pc_b,
        wg(&s16_r1.spec),
        true,
    )?;
    gb.add_dispatch(
        &sem_pipe,
        &[&b_f16, &b_sem_w1, &b_sem_b1, &b_sem_w2, &b_sem_b2, &b_sem],
        &pc_b,
        wg(&sem_spec),
        false,
    )?;
    gb.add_dispatch(
        &up16.pipe,
        &[&b_f16, &up16.w_buf, &up16.b_buf, &b_up16],
        &pc_b,
        wg(&up16.spec),
        true,
    )?;
    gb.add_dispatch(
        &up_add_8_pipe,
        &[&b_up16, &b_lat8, &b_u8_in],
        &pc_b,
        wg(&up_add_8_spec),
        true,
    )?;
    gb.add_dispatch(
        &fuse8.pipe,
        &[&b_u8_in, &fuse8.w_buf, &fuse8.b_buf, &b_u8],
        &pc_b,
        wg(&fuse8.spec),
        true,
    )?;
    gb.add_dispatch(
        &up8.pipe,
        &[&b_u8, &up8.w_buf, &up8.b_buf, &b_up8],
        &pc_b,
        wg(&up8.spec),
        true,
    )?;
    gb.add_dispatch(
        &up_add_4_pipe,
        &[&b_up8, &b_lat4, &b_u4_in],
        &pc_b,
        wg(&up_add_4_spec),
        true,
    )?;
    gb.add_dispatch(
        &fuse4_0.pipe,
        &[&b_u4_in, &fuse4_0.w_buf, &fuse4_0.b_buf, &b_u4_0],
        &pc_b,
        wg(&fuse4_0.spec),
        true,
    )?;
    gb.add_dispatch(
        &fuse4_1.pipe,
        &[&b_u4_0, &fuse4_1.w_buf, &fuse4_1.b_buf, &b_u4],
        &pc_b,
        wg(&fuse4_1.spec),
        true,
    )?;
    gb.add_dispatch(
        &logits_c.pipe,
        &[&b_u4, &logits_c.w_buf, &logits_c.b_buf, &b_logits],
        &pc_b,
        wg(&logits_c.spec),
        true,
    )?;
    gb.add_dispatch(
        &dsnt_pipe,
        &[&b_logits, &b_corners, &b_vars],
        &pc_b,
        wg(&dsnt_spec),
        false,
    )?;
    let graph = gb.build()?;

    // Spin continuously for ~1.0s to bring i915 RPS up to steady-state match turbo clock (~1.45-1.50 GHz).
    let warm_t0 = Instant::now();
    for i in 0..2000 {
        graph.replay()?;
        if i >= 60 && warm_t0.elapsed().as_millis() >= 900 {
            break;
        }
    }

    let mut wall_ms = Vec::with_capacity(iters);
    let mut gpu_ms = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        let g_ns = graph.replay_timed_gpu_ns()?;
        wall_ms.push(t0.elapsed().as_secs_f64() * 1e3);
        gpu_ms.push(g_ns * 1e-6);
    }
    let freq_mhz = read_gpu_freq_mhz();
    wall_ms.sort_by(f64::total_cmp);
    gpu_ms.sort_by(f64::total_cmp);

    let parity_note = if batch == 4 && !include_warp && !include_nv12 {
        let f2 = reference_conv2d_fused_f64(
            &input_nchw,
            &s2_w0.w_oihw,
            &s2_w0.b,
            None,
            batch,
            6,
            32,
            64,
            64,
            3,
            2,
            1,
            true,
        )?;
        let f4_0 = reference_conv2d_fused_f64(
            &f2,
            &s4_w0.w_oihw,
            &s4_w0.b,
            None,
            batch,
            32,
            48,
            32,
            32,
            3,
            2,
            1,
            true,
        )?;
        let f4 = reference_conv2d_fused_f64(
            &f4_0,
            &s4_w1.w_oihw,
            &s4_w1.b,
            None,
            batch,
            48,
            48,
            16,
            16,
            3,
            1,
            1,
            true,
        )?;
        let f8_0 = reference_conv2d_fused_f64(
            &f4,
            &s8_w0.w_oihw,
            &s8_w0.b,
            None,
            batch,
            48,
            64,
            16,
            16,
            3,
            2,
            1,
            true,
        )?;
        let f8_r0 = reference_conv2d_fused_f64(
            &f8_0,
            &s8_wr0.w_oihw,
            &s8_wr0.b,
            None,
            batch,
            64,
            64,
            8,
            8,
            3,
            1,
            1,
            true,
        )?;
        let f8 = reference_conv2d_fused_f64(
            &f8_r0,
            &s8_wr1.w_oihw,
            &s8_wr1.b,
            Some(&f8_0),
            batch,
            64,
            64,
            8,
            8,
            3,
            1,
            1,
            true,
        )?;
        let f16_0 = reference_conv2d_fused_f64(
            &f8,
            &s16_w0.w_oihw,
            &s16_w0.b,
            None,
            batch,
            64,
            96,
            8,
            8,
            3,
            2,
            1,
            true,
        )?;
        let f16_r0 = reference_conv2d_fused_f64(
            &f16_0,
            &s16_wr0.w_oihw,
            &s16_wr0.b,
            None,
            batch,
            96,
            96,
            4,
            4,
            3,
            1,
            1,
            true,
        )?;
        let f16 = reference_conv2d_fused_f64(
            &f16_r0,
            &s16_wr1.w_oihw,
            &s16_wr1.b,
            Some(&f16_0),
            batch,
            96,
            96,
            4,
            4,
            3,
            1,
            1,
            true,
        )?;
        let l8 = reference_conv2d_fused_f64(
            &f8,
            &w_lat8.w_oihw,
            &w_lat8.b,
            None,
            batch,
            64,
            64,
            8,
            8,
            1,
            1,
            0,
            true,
        )?;
        let u16 = reference_conv2d_fused_f64(
            &f16,
            &w_up16.w_oihw,
            &w_up16.b,
            None,
            batch,
            96,
            64,
            4,
            4,
            1,
            1,
            0,
            true,
        )?;
        let u8_in = reference_bilinear_upsample_add_f64(&u16, &l8, batch, 64, 4, 4)?;
        let u8 = reference_conv2d_fused_f64(
            &u8_in,
            &w_fuse8.w_oihw,
            &w_fuse8.b,
            None,
            batch,
            64,
            64,
            8,
            8,
            3,
            1,
            1,
            true,
        )?;
        let l4 = reference_conv2d_fused_f64(
            &f4,
            &w_lat4.w_oihw,
            &w_lat4.b,
            None,
            batch,
            48,
            48,
            16,
            16,
            1,
            1,
            0,
            true,
        )?;
        let u8p = reference_conv2d_fused_f64(
            &u8,
            &w_up8.w_oihw,
            &w_up8.b,
            None,
            batch,
            64,
            48,
            8,
            8,
            1,
            1,
            0,
            true,
        )?;
        let u4_in = reference_bilinear_upsample_add_f64(&u8p, &l4, batch, 48, 8, 8)?;
        let u4_0 = reference_conv2d_fused_f64(
            &u4_in,
            &w_fuse4_0.w_oihw,
            &w_fuse4_0.b,
            None,
            batch,
            48,
            48,
            16,
            16,
            3,
            1,
            1,
            true,
        )?;
        let u4 = reference_conv2d_fused_f64(
            &u4_0,
            &w_fuse4_1.w_oihw,
            &w_fuse4_1.b,
            None,
            batch,
            48,
            48,
            16,
            16,
            3,
            1,
            1,
            true,
        )?;
        let ref_logits = reference_conv2d_fused_f64(
            &u4,
            &w_logits.w_oihw,
            &w_logits.b,
            None,
            batch,
            48,
            4,
            16,
            16,
            1,
            1,
            0,
            false,
        )?;
        let (ref_c, ref_v) = reference_dsnt2d_soft_argmax_f64(&ref_logits, batch, 4, 16, 16)?;
        let ref_sem = reference_gap_gmp_mlp_f64(
            &f16, &sem_w1, &sem_b1, &sem_w2, &sem_b2, batch, 96, 4, 4, 96, 15,
        )?;

        let got_c = b_corners.read_f32(ref_c.len())?;
        let got_v = b_vars.read_f32(ref_v.len())?;
        let got_sem = b_sem.read_f32(ref_sem.len())?;
        let ec = max_abs_err(&got_c, &ref_c);
        let ev = max_abs_err(&got_v, &ref_v);
        let es = max_abs_err(&got_sem, &ref_sem);
        format!(
            " | err: c={ec:.2e}({:.3}px) v={ev:.2e} s={es:.2e}",
            ec * 64.0
        )
    } else {
        String::new()
    };

    println!(
        "{label:32} | p={total_params} d={:2} | wall p50={:.3}ms p95={:.3}ms min={:.3}ms | gpu={:.3}ms @{freq_mhz}MHz{parity_note}",
        graph.dispatch_count(),
        percentile(&wall_ms, 0.50),
        percentile(&wall_ms, 0.95),
        wall_ms[0],
        percentile(&gpu_ms, 0.50),
    );
    Ok(())
}

#[expect(
    clippy::too_many_lines,
    clippy::many_single_char_names,
    reason = "top-level benchmark driver runs device probe, per-op parity+microbench, and PatchKeypointNet graph bench"
)]
fn main() -> Result<()> {
    let target = TargetSpec::from_preset("nuc-iris-xe").expect("nuc-iris-xe preset");
    let rt = VulkanRuntime::new()?;
    let info = rt.device_info();
    println!("=== Laminar Vulkan Compute Vision Benchmark (fsv16 + Winograd) ===");
    println!(
        "Device: {} (vendor=0x{:04x}, device=0x{:04x}, api={}.{}.{})",
        info.device_name,
        info.vendor_id,
        info.device_id,
        info.api_version.0,
        info.api_version.1,
        info.api_version.2
    );
    println!(
        "Limits: smem={}B, push={}B, sg={}, sg_ctrl={}, fp16={}, 16b_ssbo={}, unified={}, ts={:.3}ns\n",
        info.max_compute_smem_bytes,
        info.max_push_constants_size,
        info.subgroup_size,
        info.supports_subgroup_size_control,
        info.supports_fp16,
        info.supports_16bit_storage,
        info.unified_memory,
        info.timestamp_period_ns
    );

    println!("--- 1. Single-Kernel spirv-val + FP64 Parity + Latency (K=4, warmed) ---");
    let bench_graph = |graph: &laminar_runtime::VulkanGraph| -> Result<(f64, f64, f64, String)> {
        let t_w = Instant::now();
        for i in 0..1000 {
            graph.replay()?;
            if i >= 60 && t_w.elapsed().as_millis() >= 250 {
                break;
            }
        }
        let mut wall = Vec::with_capacity(150);
        let mut gpu = Vec::with_capacity(150);
        for _ in 0..150 {
            let t0 = Instant::now();
            let g_ns = graph.replay_timed_gpu_ns()?;
            wall.push(t0.elapsed().as_secs_f64() * 1e6);
            gpu.push(g_ns * 1e-3);
        }
        let freq = read_gpu_freq_mhz();
        wall.sort_by(f64::total_cmp);
        gpu.sort_by(f64::total_cmp);
        Ok((
            percentile(&wall, 0.50),
            percentile(&wall, 0.95),
            percentile(&gpu, 0.50),
            freq,
        ))
    };

    // 1a. Conv2d3x3Fused (48->48 16x16 res): NHWC vs Fsv16 vs Fsv16Winograd
    for (layout, dtype, acc32) in [
        (VisionLayout::Nhwc, VisionDType::F32, true),
        (VisionLayout::Fsv16, VisionDType::F32, true),
        (VisionLayout::Fsv16, VisionDType::F16, false),
        (VisionLayout::Fsv16, VisionDType::F16, true),
        (VisionLayout::Fsv16Winograd, VisionDType::F32, true),
        (VisionLayout::Fsv16Winograd, VisionDType::F16, false),
        (VisionLayout::Fsv16Winograd, VisionDType::F16, true),
    ] {
        if dtype == VisionDType::F16 && !(info.supports_fp16 && info.supports_16bit_storage) {
            continue;
        }
        let (batch, c, h, w) = (4, 48, 16, 16);
        let spec = VisionKernelSpec::Conv2d3x3Fused {
            in_ch: c,
            out_ch: c,
            in_h: h,
            in_w: w,
            kernel_size: 3,
            stride: 1,
            pad: 1,
            relu: true,
            has_residual: true,
            packed_oc4: true,
            dtype,
            accumulate_f32: acc32,
        };
        let pipe = compile_spec(&rt, &target, &spec, layout, true)?;
        let x = det_vec(batch * c * h * w, 1, 1.0);
        let w_oihw = det_vec(c * c * 9, 2, 0.1);
        let b = det_vec(c, 3, 0.05);
        let res = det_vec(batch * c * h * w, 4, 0.5);
        let ref_y = reference_conv2d_fused_f64(
            &x,
            &w_oihw,
            &b,
            Some(&res),
            batch,
            c,
            c,
            h,
            w,
            3,
            1,
            1,
            true,
        )?;
        let (x_up, w_up, r_up) = match layout {
            VisionLayout::Nchw => (
                x.clone(),
                pack_weights_oihw_to_oc4(&w_oihw, c, c, 3)?,
                res.clone(),
            ),
            VisionLayout::Nhwc => (
                nchw_to_nhwc_pad4(&x, batch, c, h, w)?,
                pack_weights_oihw_to_nhwc_v4(&w_oihw, c, c, 3)?,
                nchw_to_nhwc_pad4(&res, batch, c, h, w)?,
            ),
            VisionLayout::Fsv16 => (
                nchw_to_fsv16(&x, batch, c, h, w)?,
                pack_weights_oihw_to_fsv16(&w_oihw, c, c, 3)?,
                nchw_to_fsv16(&res, batch, c, h, w)?,
            ),
            VisionLayout::Fsv16Winograd => (
                nchw_to_fsv16(&x, batch, c, h, w)?,
                pack_weights_oihw_to_winograd_fsv16(&w_oihw, c, c)?,
                nchw_to_fsv16(&res, batch, c, h, w)?,
            ),
        };
        let b_x = alloc_tensor(&rt, &x_up, dtype)?;
        let b_w = alloc_tensor(&rt, &w_up, dtype)?;
        let b_b = alloc_tensor(&rt, &b, dtype)?;
        let b_r = alloc_tensor(&rt, &r_up, dtype)?;
        let b_y = rt.alloc_buffer(x_up.len() * dtype.elem_bytes())?;
        let mut gb = rt.begin_graph(true)?;
        gb.add_dispatch(
            &pipe,
            &[&b_x, &b_w, &b_b, &b_r, &b_y],
            &(batch as u32).to_le_bytes(),
            spec.workgroups_for_batch_with_layout(batch as u32, layout),
            false,
        )?;
        let g = gb.build()?;
        let (wp50, wp95, gp50, freq) = bench_graph(&g)?;
        let got_raw = read_tensor(&b_y, x_up.len(), dtype)?;
        let got = match layout {
            VisionLayout::Nchw => got_raw,
            VisionLayout::Nhwc => nhwc_pad4_to_nchw(&got_raw, batch, c, h, w)?,
            VisionLayout::Fsv16 | VisionLayout::Fsv16Winograd => {
                fsv16_to_nchw(&got_raw, batch, c, h, w)?
            }
        };
        println!(
            "  Conv3x3 48->48 16x16 {:13} {:9} | spv=OK | err={:.2e} | wall={wp50:5.1}us(p95 {wp95:5.1}) | gpu={gp50:5.1}us @{freq}MHz",
            format!("{layout:?}"),
            format!(
                "{}{}",
                dtype.label(),
                if dtype == VisionDType::F16 && acc32 {
                    "-acc32"
                } else {
                    ""
                }
            ),
            max_abs_err(&got, &ref_y),
        );
    }

    // 1b. Quick sanity & latency for BilinearUpsampleAdd / Dsnt2d / Warp / BgrToNv12
    {
        let (w, h) = (1280, 1024);
        let bgr_stride = w * 3;
        let bgr: Vec<u8> = (0..h * bgr_stride)
            .map(|i| ((i * 17 + 3) & 0xFF) as u8)
            .collect();
        let (ref_y, ref_uv) = reference_bgr_to_nv12_f64(&bgr, w, h, bgr_stride, w)?;
        let spec = VisionKernelSpec::BgrToNv12 {
            width: w,
            height: h,
        };
        let pipe = compile_spec(&rt, &target, &spec, VisionLayout::Nchw, true)?;
        let b_bgr = rt.alloc_bytes(&bgr)?;
        let b_y = rt.alloc_buffer(ref_y.len())?;
        let b_uv = rt.alloc_buffer(ref_uv.len())?;
        let mut pc = Vec::with_capacity(16);
        for v in [w as u32, h as u32, bgr_stride as u32, w as u32] {
            pc.extend_from_slice(&v.to_le_bytes());
        }
        let mut gb = rt.begin_graph(true)?;
        gb.add_dispatch(
            &pipe,
            &[&b_bgr, &b_y, &b_uv],
            &pc,
            spec.workgroups_for_batch(1),
            false,
        )?;
        let g = gb.build()?;
        let (wp50, wp95, gp50, freq) = bench_graph(&g)?;
        let dy = b_y.as_slice()[..ref_y.len()]
            .iter()
            .zip(&ref_y)
            .map(|(&a, &b)| a.abs_diff(b))
            .max()
            .unwrap_or(0);
        let duv = b_uv.as_slice()[..ref_uv.len()]
            .iter()
            .zip(&ref_uv)
            .map(|(&a, &b)| a.abs_diff(b))
            .max()
            .unwrap_or(0);
        println!(
            "  BgrToNv12 1280x1024 VA-API               | spv=OK | diff=Y:{dy},UV:{duv} | wall={wp50:5.1}us(p95 {wp95:5.1}) | gpu={gp50:5.1}us @{freq}MHz\n",
        );
    }

    println!(
        "--- 2. Full Folded PatchKeypointNet + Combined 250 FPS Pipeline (Single VkCommandBuffer) ---"
    );
    println!(
        "Baselines on Intel NUC Iris Xe: OpenVINO GPU = 1.18-1.30 ms (K=4), 1.56-1.83 ms (K=12) | OpenVINO CPU = 0.81 ms (K=4), 2.04 ms (K=12)"
    );
    for batch in [4, 12] {
        if info.supports_fp16 && info.supports_16bit_storage {
            benchmark_patch_keypoint_net(
                &rt,
                &target,
                VisionLayout::Fsv16,
                batch,
                VisionDType::F16,
                false,
                false,
                false,
                200,
            )?;
            benchmark_patch_keypoint_net(
                &rt,
                &target,
                VisionLayout::Fsv16,
                batch,
                VisionDType::F16,
                true,
                false,
                false,
                200,
            )?;
            benchmark_patch_keypoint_net(
                &rt,
                &target,
                VisionLayout::Fsv16Winograd,
                batch,
                VisionDType::F16,
                false,
                false,
                false,
                200,
            )?;
            benchmark_patch_keypoint_net(
                &rt,
                &target,
                VisionLayout::Fsv16Winograd,
                batch,
                VisionDType::F16,
                true,
                false,
                false,
                200,
            )?;
            // Realistic 250 FPS combined pipeline: BgrToNv12 (1280x1024) + projective homography Warp + PatchKeypointNet in ONE VkCommandBuffer!
            benchmark_patch_keypoint_net(
                &rt,
                &target,
                VisionLayout::Fsv16,
                batch,
                VisionDType::F16,
                false,
                true,
                true,
                200,
            )?;
        }
        benchmark_patch_keypoint_net(
            &rt,
            &target,
            VisionLayout::Fsv16,
            batch,
            VisionDType::F32,
            true,
            false,
            false,
            150,
        )?;
        benchmark_patch_keypoint_net(
            &rt,
            &target,
            VisionLayout::Fsv16Winograd,
            batch,
            VisionDType::F32,
            true,
            false,
            false,
            150,
        )?;
    }

    Ok(())
}
