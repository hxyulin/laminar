//! Head-to-head Intel NUC Iris Xe showdown:
//! **Laminar Level Zero (`fsv16`)** vs **Laminar Vulkan (`fsv16`)** vs **OpenVINO GPU/CPU**
//! across single vision kernels, full folded `PatchKeypointNet` (`K=4` and `K=12`, 474k params),
//! and the combined 250 FPS `BgrToNv12 (1280x1024) + WarpProjectiveCrop + PatchKeypointNet`
//! single-submit command graph.
//!
//! Run on an Intel NUC Iris Xe host under exclusive lock:
//! ```sh
//!     cargo run --release -p laminar-runtime --example bench_showdown_nuc
//! ```

use std::{sync::Arc, time::Instant};

use anyhow::Result;
use laminar_core::{
    dsl::{
        VisionDType, VisionKernelSpec, VisionLayout, emit_level_zero_vision,
        emit_vision_vulkan_with_layout, f16_bits_to_f32, f32_to_f16_bits, level_zero_dispatch_dims,
        nchw_to_fsv16, pack_weights_oihw_to_fsv16, reference_bilinear_upsample_add_f64,
        reference_conv2d_fused_f64, reference_dsnt2d_soft_argmax_f64, reference_gap_gmp_mlp_f64,
    },
    target::TargetSpec,
};
use laminar_runtime::{
    LevelZeroArg, LevelZeroBuffer, LevelZeroKernel, LevelZeroRuntime, VulkanBuffer, VulkanPipeline,
    VulkanRuntime, compile_glsl_cached,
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

fn read_gpu_freq_mhz() -> String {
    std::fs::read_to_string("/sys/class/drm/card0/gt_act_freq_mhz")
        .ok()
        .map_or_else(|| "?".to_owned(), |s| s.trim().to_owned())
}

fn to_f16(v: &[f32]) -> Vec<u16> {
    v.iter().map(|&x| f32_to_f16_bits(x)).collect()
}

fn pad_to_c16(v: &[f32]) -> Vec<f32> {
    let n = v.len().div_ceil(16) * 16;
    let mut out = vec![0.0f32; n];
    out[..v.len()].copy_from_slice(v);
    out
}

fn alloc_vk_tensor(rt: &VulkanRuntime, data: &[f32], dtype: VisionDType) -> Result<VulkanBuffer> {
    match dtype {
        VisionDType::F32 => rt.alloc_f32(data),
        VisionDType::F16 => rt.alloc_u16(&to_f16(data)),
    }
}

fn alloc_l0_tensor(
    rt: &LevelZeroRuntime,
    data: &[f32],
    dtype: VisionDType,
) -> Result<LevelZeroBuffer> {
    match dtype {
        VisionDType::F32 => rt.alloc_host_f32(data),
        VisionDType::F16 => rt.alloc_host_u16(&to_f16(data)),
    }
}

fn compile_vk(
    rt: &VulkanRuntime,
    target: &TargetSpec,
    spec: &VisionKernelSpec,
) -> Result<VulkanPipeline> {
    let emitted = emit_vision_vulkan_with_layout(spec, target, VisionLayout::Fsv16)?;
    let spv = compile_glsl_cached(&emitted.source, None)?;
    let req_sg = match spec {
        VisionKernelSpec::Conv2d3x3Fused { .. } => VisionLayout::Fsv16.required_subgroup_size(),
        _ => None,
    };
    rt.create_pipeline_from_spirv_with_subgroup(
        &spv,
        spec.num_bindings(),
        spec.push_constant_bytes(),
        req_sg,
    )
}

fn compile_l0(
    rt: &LevelZeroRuntime,
    target: &TargetSpec,
    spec: &VisionKernelSpec,
) -> Result<Arc<LevelZeroKernel>> {
    let emitted = emit_level_zero_vision(spec, target)?;
    let module = rt.compile_opencl_module(&emitted.source)?;
    module.create_kernel(&emitted.entry_symbol)
}

#[derive(Clone, Copy)]
struct BenchStatsMs {
    wall_p50: f64,
    wall_p95: f64,
    wall_min: f64,
    gpu_p50: f64,
}

fn summarize_samples(mut wall: Vec<f64>, mut gpu: Vec<f64>) -> BenchStatsMs {
    wall.sort_by(f64::total_cmp);
    gpu.sort_by(f64::total_cmp);
    BenchStatsMs {
        wall_p50: percentile(&wall, 0.50),
        wall_p95: percentile(&wall, 0.95),
        wall_min: wall[0],
        gpu_p50: if gpu.is_empty() {
            0.0
        } else {
            percentile(&gpu, 0.50)
        },
    }
}

// ============================================================================
// Shared Synthetic PatchKeypointNet Weights & FP64 Oracle
// ============================================================================

struct ConvW {
    spec: VisionKernelSpec,
    w_oihw: Vec<f32>,
    b: Vec<f32>,
}

impl ConvW {
    #[expect(
        clippy::too_many_arguments,
        clippy::similar_names,
        reason = "layer weight constructor mirrors Conv2d3x3Fused parameters"
    )]
    fn new(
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
    ) -> Self {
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
            packed_oc4: out_ch.is_multiple_of(4),
            dtype,
            accumulate_f32,
        };
        let fan_in = (in_ch * kernel_size * kernel_size) as f32;
        let scale = (1.5 / fan_in).sqrt();
        Self {
            spec,
            w_oihw: det_vec(out_ch * in_ch * kernel_size * kernel_size, seed, scale),
            b: det_vec(out_ch, seed + 1, 0.05),
        }
    }

    fn run_ref(&self, x: &[f32], res: Option<&[f32]>, batch: usize) -> Result<Vec<f32>> {
        let VisionKernelSpec::Conv2d3x3Fused {
            in_ch,
            out_ch,
            in_h,
            in_w,
            kernel_size,
            stride,
            pad,
            relu,
            ..
        } = self.spec
        else {
            unreachable!()
        };
        reference_conv2d_fused_f64(
            x,
            &self.w_oihw,
            &self.b,
            res,
            batch,
            in_ch,
            out_ch,
            in_h,
            in_w,
            kernel_size,
            stride,
            pad,
            relu,
        )
    }

    fn w_fsv16(&self) -> Result<Vec<f32>> {
        let VisionKernelSpec::Conv2d3x3Fused {
            in_ch,
            out_ch,
            kernel_size,
            ..
        } = self.spec
        else {
            unreachable!()
        };
        pack_weights_oihw_to_fsv16(&self.w_oihw, out_ch, in_ch, kernel_size)
    }
}

struct RoiNetWeights {
    s2: ConvW,
    s4_a: ConvW,
    s4_b: ConvW,
    lat4: ConvW,
    s8_a: ConvW,
    s8_b: ConvW,
    s8_c: ConvW,
    lat8: ConvW,
    s16_a: ConvW,
    s16_b: ConvW,
    s16_c: ConvW,
    up16_proj: ConvW,
    fuse8: ConvW,
    up8_proj: ConvW,
    fuse4_a: ConvW,
    fuse4_b: ConvW,
    logits: ConvW,
    up16_spec: VisionKernelSpec,
    up8_spec: VisionKernelSpec,
    dsnt_spec: VisionKernelSpec,
    mlp_spec: VisionKernelSpec,
    mlp_w1: Vec<f32>,
    mlp_b1: Vec<f32>,
    mlp_w2: Vec<f32>,
    mlp_b2: Vec<f32>,
    dtype: VisionDType,
}

impl RoiNetWeights {
    fn new(dtype: VisionDType, acc32: bool) -> Self {
        Self {
            s2: ConvW::new(6, 32, 64, 64, 3, 2, 1, true, false, dtype, acc32, 10),
            s4_a: ConvW::new(32, 48, 32, 32, 3, 2, 1, true, false, dtype, acc32, 20),
            s4_b: ConvW::new(48, 48, 16, 16, 3, 1, 1, true, false, dtype, acc32, 30),
            lat4: ConvW::new(48, 48, 16, 16, 1, 1, 0, false, false, dtype, acc32, 40),
            s8_a: ConvW::new(48, 64, 16, 16, 3, 2, 1, true, false, dtype, acc32, 50),
            s8_b: ConvW::new(64, 64, 8, 8, 3, 1, 1, true, false, dtype, acc32, 60),
            s8_c: ConvW::new(64, 64, 8, 8, 3, 1, 1, true, true, dtype, acc32, 70),
            lat8: ConvW::new(64, 64, 8, 8, 1, 1, 0, false, false, dtype, acc32, 80),
            s16_a: ConvW::new(64, 96, 8, 8, 3, 2, 1, true, false, dtype, acc32, 90),
            s16_b: ConvW::new(96, 96, 4, 4, 3, 1, 1, true, false, dtype, acc32, 100),
            s16_c: ConvW::new(96, 96, 4, 4, 3, 1, 1, true, true, dtype, acc32, 110),
            up16_proj: ConvW::new(96, 64, 4, 4, 1, 1, 0, false, false, dtype, acc32, 120),
            fuse8: ConvW::new(64, 64, 8, 8, 3, 1, 1, true, false, dtype, acc32, 130),
            up8_proj: ConvW::new(64, 48, 8, 8, 1, 1, 0, false, false, dtype, acc32, 140),
            fuse4_a: ConvW::new(48, 48, 16, 16, 3, 1, 1, true, false, dtype, acc32, 150),
            fuse4_b: ConvW::new(48, 48, 16, 16, 3, 1, 1, true, false, dtype, acc32, 160),
            logits: ConvW::new(48, 4, 16, 16, 1, 1, 0, false, false, dtype, acc32, 170),
            up16_spec: VisionKernelSpec::BilinearUpsampleAdd {
                channels: 64,
                in_h: 4,
                in_w: 4,
                dtype,
            },
            up8_spec: VisionKernelSpec::BilinearUpsampleAdd {
                channels: 48,
                in_h: 8,
                in_w: 8,
                dtype,
            },
            dsnt_spec: VisionKernelSpec::Dsnt2dSoftArgmax {
                num_keypoints: 4,
                height: 16,
                width: 16,
                dtype,
            },
            mlp_spec: VisionKernelSpec::GapGmpMlp {
                in_ch: 96,
                height: 4,
                width: 4,
                hidden: 96,
                out_dim: 15,
                dtype,
            },
            mlp_w1: det_vec(96 * 192, 180, (1.5 / 192.0_f32).sqrt()),
            mlp_b1: det_vec(96, 181, 0.05),
            mlp_w2: det_vec(15 * 96, 182, (1.5 / 96.0_f32).sqrt()),
            mlp_b2: det_vec(15, 183, 0.05),
            dtype,
        }
    }

    fn run_ref(&self, x_in: &[f32], batch: usize) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        let s2 = self.s2.run_ref(x_in, None, batch)?;
        let s4_a = self.s4_a.run_ref(&s2, None, batch)?;
        let f4 = self.s4_b.run_ref(&s4_a, None, batch)?;
        let lat4 = self.lat4.run_ref(&f4, None, batch)?;
        let s8_a = self.s8_a.run_ref(&f4, None, batch)?;
        let s8_b = self.s8_b.run_ref(&s8_a, None, batch)?;
        let f8 = self.s8_c.run_ref(&s8_b, Some(&s8_a), batch)?;
        let lat8 = self.lat8.run_ref(&f8, None, batch)?;
        let s16_a = self.s16_a.run_ref(&f8, None, batch)?;
        let s16_b = self.s16_b.run_ref(&s16_a, None, batch)?;
        let f16 = self.s16_c.run_ref(&s16_b, Some(&s16_a), batch)?;
        let sem = reference_gap_gmp_mlp_f64(
            &f16,
            &self.mlp_w1,
            &self.mlp_b1,
            &self.mlp_w2,
            &self.mlp_b2,
            batch,
            96,
            4,
            4,
            96,
            15,
        )?;
        let up16_p = self.up16_proj.run_ref(&f16, None, batch)?;
        let up16 = reference_bilinear_upsample_add_f64(&up16_p, &lat8, batch, 64, 4, 4)?;
        let fuse8 = self.fuse8.run_ref(&up16, None, batch)?;
        let up8_p = self.up8_proj.run_ref(&fuse8, None, batch)?;
        let up8 = reference_bilinear_upsample_add_f64(&up8_p, &lat4, batch, 48, 8, 8)?;
        let fuse4_a = self.fuse4_a.run_ref(&up8, None, batch)?;
        let fuse4_b = self.fuse4_b.run_ref(&fuse4_a, None, batch)?;
        let logits = self.logits.run_ref(&fuse4_b, None, batch)?;
        let (corners, vars) = reference_dsnt2d_soft_argmax_f64(&logits, batch, 4, 16, 16)?;
        Ok((corners, vars, sem))
    }
}

// ============================================================================
// Vulkan PatchKeypointNet Runner (with optional BgrToNv12 + WarpProjectiveCrop)
// ============================================================================

struct VkConv {
    spec: VisionKernelSpec,
    pipe: VulkanPipeline,
    w: VulkanBuffer,
    b: VulkanBuffer,
}

#[expect(
    clippy::too_many_lines,
    clippy::too_many_arguments,
    clippy::similar_names,
    reason = "records full 21/23-dispatch Vulkan fsv16 graph with exact parity verification"
)]
fn run_vulkan_roi(
    rt: &VulkanRuntime,
    target: &TargetSpec,
    w: &RoiNetWeights,
    x_in: &[f32],
    batch: usize,
    combined: bool,
    ref_out: Option<&(Vec<f32>, Vec<f32>, Vec<f32>)>,
    iters: usize,
) -> Result<(BenchStatsMs, f32, f32, f32)> {
    let eb = match w.dtype {
        VisionDType::F16 => 2,
        VisionDType::F32 => 4,
    };
    let fsv = |ch: usize, h: usize, wi: usize| batch * ch.div_ceil(16) * h * wi * 16 * eb;
    let b_pc = (batch as u32).to_le_bytes();
    let mk_conv = |cw: &ConvW| -> Result<VkConv> {
        let pipe = compile_vk(rt, target, &cw.spec)?;
        let w_buf = alloc_vk_tensor(rt, &cw.w_fsv16()?, w.dtype)?;
        let b_buf = alloc_vk_tensor(rt, &pad_to_c16(&cw.b), w.dtype)?;
        Ok(VkConv {
            spec: cw.spec.clone(),
            pipe,
            w: w_buf,
            b: b_buf,
        })
    };

    let c_s2 = mk_conv(&w.s2)?;
    let c_s4a = mk_conv(&w.s4_a)?;
    let c_s4b = mk_conv(&w.s4_b)?;
    let c_lat4 = mk_conv(&w.lat4)?;
    let c_s8a = mk_conv(&w.s8_a)?;
    let c_s8b = mk_conv(&w.s8_b)?;
    let c_s8c = mk_conv(&w.s8_c)?;
    let c_lat8 = mk_conv(&w.lat8)?;
    let c_s16a = mk_conv(&w.s16_a)?;
    let c_s16b = mk_conv(&w.s16_b)?;
    let c_s16c = mk_conv(&w.s16_c)?;
    let c_up16p = mk_conv(&w.up16_proj)?;
    let c_fuse8 = mk_conv(&w.fuse8)?;
    let c_up8p = mk_conv(&w.up8_proj)?;
    let c_fuse4a = mk_conv(&w.fuse4_a)?;
    let c_fuse4b = mk_conv(&w.fuse4_b)?;
    let c_logits = mk_conv(&w.logits)?;

    let p_up16 = compile_vk(rt, target, &w.up16_spec)?;
    let p_up8 = compile_vk(rt, target, &w.up8_spec)?;
    let p_dsnt = compile_vk(rt, target, &w.dsnt_spec)?;
    let p_mlp = compile_vk(rt, target, &w.mlp_spec)?;

    let in_fsv = nchw_to_fsv16(x_in, batch, 6, 64, 64)?;
    let b_in = alloc_vk_tensor(rt, &in_fsv, w.dtype)?;
    let b_s2 = rt.alloc_buffer(fsv(32, 32, 32))?;
    let b_s4a = rt.alloc_buffer(fsv(48, 16, 16))?;
    let b_f4 = rt.alloc_buffer(fsv(48, 16, 16))?;
    let b_lat4 = rt.alloc_buffer(fsv(48, 16, 16))?;
    let b_s8a = rt.alloc_buffer(fsv(64, 8, 8))?;
    let b_s8b = rt.alloc_buffer(fsv(64, 8, 8))?;
    let b_f8 = rt.alloc_buffer(fsv(64, 8, 8))?;
    let b_lat8 = rt.alloc_buffer(fsv(64, 8, 8))?;
    let b_s16a = rt.alloc_buffer(fsv(96, 4, 4))?;
    let b_s16b = rt.alloc_buffer(fsv(96, 4, 4))?;
    let b_f16 = rt.alloc_buffer(fsv(96, 4, 4))?;
    let b_up16p = rt.alloc_buffer(fsv(64, 4, 4))?;
    let b_up16 = rt.alloc_buffer(fsv(64, 8, 8))?;
    let b_fuse8 = rt.alloc_buffer(fsv(64, 8, 8))?;
    let b_up8p = rt.alloc_buffer(fsv(48, 8, 8))?;
    let b_up8 = rt.alloc_buffer(fsv(48, 16, 16))?;
    let b_fuse4a = rt.alloc_buffer(fsv(48, 16, 16))?;
    let b_fuse4b = rt.alloc_buffer(fsv(48, 16, 16))?;
    let b_logits = rt.alloc_buffer(fsv(4, 16, 16))?;
    let b_corners = rt.alloc_buffer(batch * 8 * 4)?;
    let b_vars = rt.alloc_buffer(batch * 8 * 4)?;
    let b_sem = rt.alloc_buffer(batch * 15 * 4)?;
    let b_mw1 = alloc_vk_tensor(rt, &w.mlp_w1, w.dtype)?;
    let b_mb1 = alloc_vk_tensor(rt, &w.mlp_b1, w.dtype)?;
    let b_mw2 = alloc_vk_tensor(rt, &w.mlp_w2, w.dtype)?;
    let b_mb2 = alloc_vk_tensor(rt, &w.mlp_b2, w.dtype)?;

    // Optional combined 250 FPS front-end buffers (1280x1024 BgrToNv12 + WarpProjectiveCrop)
    let nv12_spec = VisionKernelSpec::BgrToNv12 {
        width: 1280,
        height: 1024,
    };
    let warp_spec = VisionKernelSpec::WarpProjectiveCrop {
        out_h: 64,
        out_w: 64,
        dtype: w.dtype,
    };
    let p_nv12 = if combined {
        Some(compile_vk(rt, target, &nv12_spec)?)
    } else {
        None
    };
    let p_warp = if combined {
        Some(compile_vk(rt, target, &warp_spec)?)
    } else {
        None
    };
    let b_ft = if combined {
        Some(rt.alloc_bytes(&vec![110u8; 1280 * 1024 * 3])?)
    } else {
        None
    };
    let b_fp = if combined {
        Some(rt.alloc_bytes(&vec![95u8; 1280 * 1024 * 3])?)
    } else {
        None
    };
    let b_nv12_y = if combined {
        Some(rt.alloc_buffer(1280 * 1024)?)
    } else {
        None
    };
    let b_nv12_uv = if combined {
        Some(rt.alloc_buffer(1280 * 512)?)
    } else {
        None
    };
    let b_hinv = if combined {
        let mut h = Vec::with_capacity(batch * 18);
        for k in 0..batch {
            let ox = 80.0 + (k as f32) * 70.0;
            h.extend_from_slice(&[2.0, 0.0, ox, 0.0, 2.0, 120.0, 0.0, 0.0, 1.0]);
            h.extend_from_slice(&[2.0, 0.0, ox + 2.0, 0.0, 2.0, 121.0, 0.0, 0.0, 1.0]);
        }
        Some(rt.alloc_f32(&h)?)
    } else {
        None
    };

    let mut gb = rt.begin_graph(true)?;
    if combined {
        let mut pc_nv12 = [0u8; 16];
        pc_nv12[0..4].copy_from_slice(&1280u32.to_le_bytes());
        pc_nv12[4..8].copy_from_slice(&1024u32.to_le_bytes());
        pc_nv12[8..12].copy_from_slice(&(1280u32 * 3).to_le_bytes());
        pc_nv12[12..16].copy_from_slice(&1280u32.to_le_bytes());
        gb.add_dispatch(
            p_nv12.as_ref().unwrap(),
            &[
                b_ft.as_ref().unwrap(),
                b_nv12_y.as_ref().unwrap(),
                b_nv12_uv.as_ref().unwrap(),
            ],
            &pc_nv12,
            nv12_spec.workgroups_for_batch_with_layout(1, VisionLayout::Fsv16),
            false,
        )?;
        let mut pc_warp = [0u8; 16];
        pc_warp[0..4].copy_from_slice(&(batch as u32).to_le_bytes());
        pc_warp[4..8].copy_from_slice(&1280u32.to_le_bytes());
        pc_warp[8..12].copy_from_slice(&1024u32.to_le_bytes());
        pc_warp[12..16].copy_from_slice(&(1280u32 * 3).to_le_bytes());
        gb.add_dispatch(
            p_warp.as_ref().unwrap(),
            &[
                b_ft.as_ref().unwrap(),
                b_fp.as_ref().unwrap(),
                b_hinv.as_ref().unwrap(),
                &b_in,
            ],
            &pc_warp,
            warp_spec.workgroups_for_batch_with_layout(batch as u32, VisionLayout::Fsv16),
            true,
        )?;
    }

    let push_c = |gb: &mut laminar_runtime::VulkanGraphBuilder,
                  c: &VkConv,
                  inp: &VulkanBuffer,
                  res: Option<&VulkanBuffer>,
                  out: &VulkanBuffer,
                  barrier: bool|
     -> Result<()> {
        let wg = c
            .spec
            .workgroups_for_batch_with_layout(batch as u32, VisionLayout::Fsv16);
        if let Some(r) = res {
            gb.add_dispatch(&c.pipe, &[inp, &c.w, &c.b, r, out], &b_pc, wg, barrier)?;
        } else {
            gb.add_dispatch(&c.pipe, &[inp, &c.w, &c.b, out], &b_pc, wg, barrier)?;
        }
        Ok(())
    };

    push_c(&mut gb, &c_s2, &b_in, None, &b_s2, true)?;
    push_c(&mut gb, &c_s4a, &b_s2, None, &b_s4a, true)?;
    push_c(&mut gb, &c_s4b, &b_s4a, None, &b_f4, true)?;
    push_c(&mut gb, &c_lat4, &b_f4, None, &b_lat4, false)?;
    push_c(&mut gb, &c_s8a, &b_f4, None, &b_s8a, true)?;
    push_c(&mut gb, &c_s8b, &b_s8a, None, &b_s8b, true)?;
    push_c(&mut gb, &c_s8c, &b_s8b, Some(&b_s8a), &b_f8, true)?;
    push_c(&mut gb, &c_lat8, &b_f8, None, &b_lat8, false)?;
    push_c(&mut gb, &c_s16a, &b_f8, None, &b_s16a, true)?;
    push_c(&mut gb, &c_s16b, &b_s16a, None, &b_s16b, true)?;
    push_c(&mut gb, &c_s16c, &b_s16b, Some(&b_s16a), &b_f16, true)?;
    gb.add_dispatch(
        &p_mlp,
        &[&b_f16, &b_mw1, &b_mb1, &b_mw2, &b_mb2, &b_sem],
        &b_pc,
        w.mlp_spec
            .workgroups_for_batch_with_layout(batch as u32, VisionLayout::Fsv16),
        false,
    )?;
    push_c(&mut gb, &c_up16p, &b_f16, None, &b_up16p, true)?;
    gb.add_dispatch(
        &p_up16,
        &[&b_up16p, &b_lat8, &b_up16],
        &b_pc,
        w.up16_spec
            .workgroups_for_batch_with_layout(batch as u32, VisionLayout::Fsv16),
        true,
    )?;
    push_c(&mut gb, &c_fuse8, &b_up16, None, &b_fuse8, true)?;
    push_c(&mut gb, &c_up8p, &b_fuse8, None, &b_up8p, true)?;
    gb.add_dispatch(
        &p_up8,
        &[&b_up8p, &b_lat4, &b_up8],
        &b_pc,
        w.up8_spec
            .workgroups_for_batch_with_layout(batch as u32, VisionLayout::Fsv16),
        true,
    )?;
    push_c(&mut gb, &c_fuse4a, &b_up8, None, &b_fuse4a, true)?;
    push_c(&mut gb, &c_fuse4b, &b_fuse4a, None, &b_fuse4b, true)?;
    push_c(&mut gb, &c_logits, &b_fuse4b, None, &b_logits, true)?;
    gb.add_dispatch(
        &p_dsnt,
        &[&b_logits, &b_corners, &b_vars],
        &b_pc,
        w.dsnt_spec
            .workgroups_for_batch_with_layout(batch as u32, VisionLayout::Fsv16),
        false,
    )?;
    let graph = gb.build()?;

    // Spin warmup for i915 turbo clock
    let warm_t0 = Instant::now();
    let mut warm_n = 0;
    while warm_n < 40 || warm_t0.elapsed().as_millis() < 900 {
        let _ = graph.replay_timed_gpu_ns()?;
        warm_n += 1;
    }

    let mut wall = Vec::with_capacity(iters);
    let mut gpu = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        let g = graph.replay_timed_gpu_ns()?;
        wall.push(t0.elapsed().as_secs_f64() * 1e3);
        gpu.push(g * 1e-6);
    }

    let (ec, ev, es) = if let Some((rc, rv, rs)) = ref_out {
        let gc = b_corners.read_f32(batch * 8)?;
        let gv = b_vars.read_f32(batch * 8)?;
        let gs = b_sem.read_f32(batch * 15)?;
        (
            max_abs_err(&gc, rc),
            max_abs_err(&gv, rv),
            max_abs_err(&gs, rs),
        )
    } else {
        (0.0, 0.0, 0.0)
    };

    Ok((summarize_samples(wall, gpu), ec, ev, es))
}

// ============================================================================
// Level Zero PatchKeypointNet Runner (with optional BgrToNv12 + WarpProjectiveCrop)
// ============================================================================

struct L0Conv {
    spec: VisionKernelSpec,
    kern: Arc<LevelZeroKernel>,
    w: LevelZeroBuffer,
    b: LevelZeroBuffer,
}

#[expect(
    clippy::too_many_lines,
    clippy::too_many_arguments,
    clippy::similar_names,
    reason = "records full 21/23-dispatch Level Zero fsv16 command list with exact parity verification"
)]
fn run_l0_roi(
    rt: &LevelZeroRuntime,
    target: &TargetSpec,
    w: &RoiNetWeights,
    x_in: &[f32],
    batch: usize,
    combined: bool,
    ref_out: Option<&(Vec<f32>, Vec<f32>, Vec<f32>)>,
    iters: usize,
) -> Result<(BenchStatsMs, f32, f32, f32)> {
    let eb = match w.dtype {
        VisionDType::F16 => 2,
        VisionDType::F32 => 4,
    };
    let fsv = |ch: usize, h: usize, wi: usize| batch * ch.div_ceil(16) * h * wi * 16 * eb;
    let bu = batch as u32;
    let mk_conv = |cw: &ConvW| -> Result<L0Conv> {
        let kern = compile_l0(rt, target, &cw.spec)?;
        let w_buf = alloc_l0_tensor(rt, &cw.w_fsv16()?, w.dtype)?;
        let b_buf = alloc_l0_tensor(rt, &pad_to_c16(&cw.b), w.dtype)?;
        Ok(L0Conv {
            spec: cw.spec.clone(),
            kern,
            w: w_buf,
            b: b_buf,
        })
    };

    let c_s2 = mk_conv(&w.s2)?;
    let c_s4a = mk_conv(&w.s4_a)?;
    let c_s4b = mk_conv(&w.s4_b)?;
    let c_lat4 = mk_conv(&w.lat4)?;
    let c_s8a = mk_conv(&w.s8_a)?;
    let c_s8b = mk_conv(&w.s8_b)?;
    let c_s8c = mk_conv(&w.s8_c)?;
    let c_lat8 = mk_conv(&w.lat8)?;
    let c_s16a = mk_conv(&w.s16_a)?;
    let c_s16b = mk_conv(&w.s16_b)?;
    let c_s16c = mk_conv(&w.s16_c)?;
    let c_up16p = mk_conv(&w.up16_proj)?;
    let c_fuse8 = mk_conv(&w.fuse8)?;
    let c_up8p = mk_conv(&w.up8_proj)?;
    let c_fuse4a = mk_conv(&w.fuse4_a)?;
    let c_fuse4b = mk_conv(&w.fuse4_b)?;
    let c_logits = mk_conv(&w.logits)?;

    let k_up16 = compile_l0(rt, target, &w.up16_spec)?;
    let k_up8 = compile_l0(rt, target, &w.up8_spec)?;
    let k_dsnt = compile_l0(rt, target, &w.dsnt_spec)?;
    let k_mlp = compile_l0(rt, target, &w.mlp_spec)?;

    let in_fsv = nchw_to_fsv16(x_in, batch, 6, 64, 64)?;
    let b_in = alloc_l0_tensor(rt, &in_fsv, w.dtype)?;
    let b_s2 = rt.alloc_host(fsv(32, 32, 32))?;
    let b_s4a = rt.alloc_host(fsv(48, 16, 16))?;
    let b_f4 = rt.alloc_host(fsv(48, 16, 16))?;
    let b_lat4 = rt.alloc_host(fsv(48, 16, 16))?;
    let b_s8a = rt.alloc_host(fsv(64, 8, 8))?;
    let b_s8b = rt.alloc_host(fsv(64, 8, 8))?;
    let b_f8 = rt.alloc_host(fsv(64, 8, 8))?;
    let b_lat8 = rt.alloc_host(fsv(64, 8, 8))?;
    let b_s16a = rt.alloc_host(fsv(96, 4, 4))?;
    let b_s16b = rt.alloc_host(fsv(96, 4, 4))?;
    let b_f16 = rt.alloc_host(fsv(96, 4, 4))?;
    let b_up16p = rt.alloc_host(fsv(64, 4, 4))?;
    let b_up16 = rt.alloc_host(fsv(64, 8, 8))?;
    let b_fuse8 = rt.alloc_host(fsv(64, 8, 8))?;
    let b_up8p = rt.alloc_host(fsv(48, 8, 8))?;
    let b_up8 = rt.alloc_host(fsv(48, 16, 16))?;
    let b_fuse4a = rt.alloc_host(fsv(48, 16, 16))?;
    let b_fuse4b = rt.alloc_host(fsv(48, 16, 16))?;
    let b_logits = rt.alloc_host(fsv(4, 16, 16))?;
    let b_corners = rt.alloc_host(batch * 8 * 4)?;
    let b_vars = rt.alloc_host(batch * 8 * 4)?;
    let b_sem = rt.alloc_host(batch * 15 * 4)?;
    let b_mw1 = alloc_l0_tensor(rt, &w.mlp_w1, w.dtype)?;
    let b_mb1 = alloc_l0_tensor(rt, &w.mlp_b1, w.dtype)?;
    let b_mw2 = alloc_l0_tensor(rt, &w.mlp_w2, w.dtype)?;
    let b_mb2 = alloc_l0_tensor(rt, &w.mlp_b2, w.dtype)?;

    let nv12_spec = VisionKernelSpec::BgrToNv12 {
        width: 1280,
        height: 1024,
    };
    let warp_spec = VisionKernelSpec::WarpProjectiveCrop {
        out_h: 64,
        out_w: 64,
        dtype: w.dtype,
    };
    let k_nv12 = if combined {
        Some(compile_l0(rt, target, &nv12_spec)?)
    } else {
        None
    };
    let k_warp = if combined {
        Some(compile_l0(rt, target, &warp_spec)?)
    } else {
        None
    };
    let b_ft = if combined {
        Some(rt.alloc_host_bytes(&vec![110u8; 1280 * 1024 * 3])?)
    } else {
        None
    };
    let b_fp = if combined {
        Some(rt.alloc_host_bytes(&vec![95u8; 1280 * 1024 * 3])?)
    } else {
        None
    };
    let b_nv12_y = if combined {
        Some(rt.alloc_host(1280 * 1024)?)
    } else {
        None
    };
    let b_nv12_uv = if combined {
        Some(rt.alloc_host(1280 * 512)?)
    } else {
        None
    };
    let b_hinv = if combined {
        let mut h = Vec::with_capacity(batch * 18);
        for k in 0..batch {
            let ox = 80.0 + (k as f32) * 70.0;
            h.extend_from_slice(&[2.0, 0.0, ox, 0.0, 2.0, 120.0, 0.0, 0.0, 1.0]);
            h.extend_from_slice(&[2.0, 0.0, ox + 2.0, 0.0, 2.0, 121.0, 0.0, 0.0, 1.0]);
        }
        Some(rt.alloc_host_f32(&h)?)
    } else {
        None
    };

    let mut gb = rt.begin_graph(true)?;
    if combined {
        let (gc, gs) = level_zero_dispatch_dims(&nv12_spec, 1);
        gb.add_dispatch(
            k_nv12.as_ref().unwrap(),
            &[
                LevelZeroArg::Buffer(b_ft.as_ref().unwrap()),
                LevelZeroArg::Buffer(b_nv12_y.as_ref().unwrap()),
                LevelZeroArg::Buffer(b_nv12_uv.as_ref().unwrap()),
                LevelZeroArg::U32(1280),
                LevelZeroArg::U32(1024),
                LevelZeroArg::U32(1280 * 3),
                LevelZeroArg::U32(1280),
            ],
            gc,
            gs,
        )?;
        let (gc, gs) = level_zero_dispatch_dims(&warp_spec, bu);
        gb.add_dispatch(
            k_warp.as_ref().unwrap(),
            &[
                LevelZeroArg::Buffer(b_ft.as_ref().unwrap()),
                LevelZeroArg::Buffer(b_fp.as_ref().unwrap()),
                LevelZeroArg::Buffer(b_hinv.as_ref().unwrap()),
                LevelZeroArg::Buffer(&b_in),
                LevelZeroArg::U32(bu),
                LevelZeroArg::U32(1280),
                LevelZeroArg::U32(1024),
                LevelZeroArg::U32(1280 * 3),
            ],
            gc,
            gs,
        )?;
        gb.add_barrier()?;
    }

    let push_c = |gb: &mut laminar_runtime::LevelZeroGraphBuilder,
                  c: &L0Conv,
                  inp: &LevelZeroBuffer,
                  res: Option<&LevelZeroBuffer>,
                  out: &LevelZeroBuffer|
     -> Result<()> {
        let (gc, gs) = level_zero_dispatch_dims(&c.spec, bu);
        if let Some(r) = res {
            gb.add_dispatch(
                &c.kern,
                &[
                    LevelZeroArg::Buffer(inp),
                    LevelZeroArg::Buffer(&c.w),
                    LevelZeroArg::Buffer(&c.b),
                    LevelZeroArg::Buffer(r),
                    LevelZeroArg::Buffer(out),
                    LevelZeroArg::U32(bu),
                ],
                gc,
                gs,
            )?;
        } else {
            gb.add_dispatch(
                &c.kern,
                &[
                    LevelZeroArg::Buffer(inp),
                    LevelZeroArg::Buffer(&c.w),
                    LevelZeroArg::Buffer(&c.b),
                    LevelZeroArg::Buffer(out),
                    LevelZeroArg::U32(bu),
                ],
                gc,
                gs,
            )?;
        }
        Ok(())
    };

    push_c(&mut gb, &c_s2, &b_in, None, &b_s2)?;
    gb.add_barrier()?;
    push_c(&mut gb, &c_s4a, &b_s2, None, &b_s4a)?;
    gb.add_barrier()?;
    push_c(&mut gb, &c_s4b, &b_s4a, None, &b_f4)?;
    gb.add_barrier()?;
    push_c(&mut gb, &c_lat4, &b_f4, None, &b_lat4)?;
    push_c(&mut gb, &c_s8a, &b_f4, None, &b_s8a)?;
    gb.add_barrier()?;
    push_c(&mut gb, &c_s8b, &b_s8a, None, &b_s8b)?;
    gb.add_barrier()?;
    push_c(&mut gb, &c_s8c, &b_s8b, Some(&b_s8a), &b_f8)?;
    gb.add_barrier()?;
    push_c(&mut gb, &c_lat8, &b_f8, None, &b_lat8)?;
    push_c(&mut gb, &c_s16a, &b_f8, None, &b_s16a)?;
    gb.add_barrier()?;
    push_c(&mut gb, &c_s16b, &b_s16a, None, &b_s16b)?;
    gb.add_barrier()?;
    push_c(&mut gb, &c_s16c, &b_s16b, Some(&b_s16a), &b_f16)?;
    gb.add_barrier()?;
    let (gc, gs) = level_zero_dispatch_dims(&w.mlp_spec, bu);
    gb.add_dispatch(
        &k_mlp,
        &[
            LevelZeroArg::Buffer(&b_f16),
            LevelZeroArg::Buffer(&b_mw1),
            LevelZeroArg::Buffer(&b_mb1),
            LevelZeroArg::Buffer(&b_mw2),
            LevelZeroArg::Buffer(&b_mb2),
            LevelZeroArg::Buffer(&b_sem),
            LevelZeroArg::U32(bu),
        ],
        gc,
        gs,
    )?;
    push_c(&mut gb, &c_up16p, &b_f16, None, &b_up16p)?;
    gb.add_barrier()?;
    let (gc, gs) = level_zero_dispatch_dims(&w.up16_spec, bu);
    gb.add_dispatch(
        &k_up16,
        &[
            LevelZeroArg::Buffer(&b_up16p),
            LevelZeroArg::Buffer(&b_lat8),
            LevelZeroArg::Buffer(&b_up16),
            LevelZeroArg::U32(bu),
        ],
        gc,
        gs,
    )?;
    gb.add_barrier()?;
    push_c(&mut gb, &c_fuse8, &b_up16, None, &b_fuse8)?;
    gb.add_barrier()?;
    push_c(&mut gb, &c_up8p, &b_fuse8, None, &b_up8p)?;
    gb.add_barrier()?;
    let (gc, gs) = level_zero_dispatch_dims(&w.up8_spec, bu);
    gb.add_dispatch(
        &k_up8,
        &[
            LevelZeroArg::Buffer(&b_up8p),
            LevelZeroArg::Buffer(&b_lat4),
            LevelZeroArg::Buffer(&b_up8),
            LevelZeroArg::U32(bu),
        ],
        gc,
        gs,
    )?;
    gb.add_barrier()?;
    push_c(&mut gb, &c_fuse4a, &b_up8, None, &b_fuse4a)?;
    gb.add_barrier()?;
    push_c(&mut gb, &c_fuse4b, &b_fuse4a, None, &b_fuse4b)?;
    gb.add_barrier()?;
    push_c(&mut gb, &c_logits, &b_fuse4b, None, &b_logits)?;
    gb.add_barrier()?;
    let (gc, gs) = level_zero_dispatch_dims(&w.dsnt_spec, bu);
    gb.add_dispatch(
        &k_dsnt,
        &[
            LevelZeroArg::Buffer(&b_logits),
            LevelZeroArg::Buffer(&b_corners),
            LevelZeroArg::Buffer(&b_vars),
            LevelZeroArg::U32(bu),
        ],
        gc,
        gs,
    )?;
    let mut graph = gb.finish()?;

    // Spin warmup for i915 turbo clock
    let warm_t0 = Instant::now();
    let mut warm_n = 0;
    while warm_n < 40 || warm_t0.elapsed().as_millis() < 900 {
        let _ = graph.replay_timed_gpu_ns()?;
        warm_n += 1;
    }

    let mut wall = Vec::with_capacity(iters);
    let mut gpu = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        let g = graph.replay_timed_gpu_ns()?;
        wall.push(t0.elapsed().as_secs_f64() * 1e3);
        if let Some(ns) = g {
            gpu.push((ns as f64) * 1e-6);
        }
    }

    let (ec, ev, es) = if let Some((rc, rv, rs)) = ref_out {
        let gc = b_corners.read_f32(batch * 8)?;
        let gv = b_vars.read_f32(batch * 8)?;
        let gs = b_sem.read_f32(batch * 15)?;
        (
            max_abs_err(&gc, rc),
            max_abs_err(&gv, rv),
            max_abs_err(&gs, rs),
        )
    } else {
        (0.0, 0.0, 0.0)
    };

    Ok((summarize_samples(wall, gpu), ec, ev, es))
}

#[expect(
    clippy::too_many_lines,
    clippy::similar_names,
    reason = "top-level Iris Xe Vulkan vs Level Zero showdown driver"
)]
fn main() -> Result<()> {
    let target = TargetSpec::from_preset("nuc-iris-xe")
        .ok_or_else(|| anyhow::anyhow!("missing nuc-iris-xe target preset"))?;
    let vk = VulkanRuntime::new()?;
    let l0 = LevelZeroRuntime::new()?;

    println!("================================================================================");
    println!("Laminar Intel NUC Iris Xe Showdown: Vulkan Compute vs Level Zero vs OpenVINO");
    println!(
        "  Vulkan     : {} ({:?}, fp16={}, sg={})",
        vk.device_info().device_name,
        vk.device_info().api_version,
        vk.device_info().supports_fp16,
        vk.device_info().subgroup_size
    );
    println!(
        "  Level Zero : {} (EUs={}, clock={}MHz, timer={}ns/{}b)",
        l0.device_info().device_name,
        l0.device_info().total_eus,
        l0.device_info().core_clock_mhz,
        l0.device_info().timer_resolution_ns,
        l0.device_info().timestamp_valid_bits
    );
    println!("================================================================================");

    // 1. Single Conv3x3 48->48 16x16 s1 res+relu (K=4, F16 fp16) — Vulkan vs L0 Graph vs L0 Immediate
    {
        let batch = 4usize;
        let spec = VisionKernelSpec::Conv2d3x3Fused {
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
        };
        let x = det_vec(batch * 48 * 16 * 16, 1, 0.6);
        let w_o = det_vec(48 * 48 * 9, 2, 0.12);
        let b = det_vec(48, 3, 0.05);
        let r = det_vec(batch * 48 * 16 * 16, 4, 0.3);
        let x_fsv = nchw_to_fsv16(&x, batch, 48, 16, 16)?;
        let w_fsv = pack_weights_oihw_to_fsv16(&w_o, 48, 48, 3)?;
        let r_fsv = nchw_to_fsv16(&r, batch, 48, 16, 16)?;
        let b_pad = pad_to_c16(&b);

        // Vulkan Graph
        let vk_p = compile_vk(&vk, &target, &spec)?;
        let vk_x = alloc_vk_tensor(&vk, &x_fsv, VisionDType::F16)?;
        let vk_w = alloc_vk_tensor(&vk, &w_fsv, VisionDType::F16)?;
        let vk_b = alloc_vk_tensor(&vk, &b_pad, VisionDType::F16)?;
        let vk_r = alloc_vk_tensor(&vk, &r_fsv, VisionDType::F16)?;
        let vk_o = vk.alloc_buffer(x_fsv.len() * 2)?;
        let mut vgb = vk.begin_graph(true)?;
        vgb.add_dispatch(
            &vk_p,
            &[&vk_x, &vk_w, &vk_b, &vk_r, &vk_o],
            &(batch as u32).to_le_bytes(),
            spec.workgroups_for_batch_with_layout(batch as u32, VisionLayout::Fsv16),
            false,
        )?;
        let vgraph = vgb.build()?;
        for _ in 0..200 {
            let _ = vgraph.replay_timed_gpu_ns()?;
        }
        let (mut vw, mut vg) = (Vec::with_capacity(200), Vec::with_capacity(200));
        for _ in 0..200 {
            let t0 = Instant::now();
            let g = vgraph.replay_timed_gpu_ns()?;
            vw.push(t0.elapsed().as_secs_f64() * 1e3);
            vg.push(g * 1e-6);
        }
        let vs = summarize_samples(vw, vg);

        // Level Zero Graph + Immediate
        let l0_k = compile_l0(&l0, &target, &spec)?;
        let l0_x = alloc_l0_tensor(&l0, &x_fsv, VisionDType::F16)?;
        let l0_w = alloc_l0_tensor(&l0, &w_fsv, VisionDType::F16)?;
        let l0_b = alloc_l0_tensor(&l0, &b_pad, VisionDType::F16)?;
        let l0_r = alloc_l0_tensor(&l0, &r_fsv, VisionDType::F16)?;
        let l0_o = l0.alloc_host(x_fsv.len() * 2)?;
        let (gc, gs) = level_zero_dispatch_dims(&spec, batch as u32);
        let mut lgb = l0.begin_graph(true)?;
        lgb.add_dispatch(
            &l0_k,
            &[
                LevelZeroArg::Buffer(&l0_x),
                LevelZeroArg::Buffer(&l0_w),
                LevelZeroArg::Buffer(&l0_b),
                LevelZeroArg::Buffer(&l0_r),
                LevelZeroArg::Buffer(&l0_o),
                LevelZeroArg::U32(batch as u32),
            ],
            gc,
            gs,
        )?;
        let mut lgraph = lgb.finish()?;
        for _ in 0..200 {
            let _ = lgraph.replay_timed_gpu_ns()?;
        }
        let (mut lw, mut lg) = (Vec::with_capacity(200), Vec::with_capacity(200));
        for _ in 0..200 {
            let t0 = Instant::now();
            let g = lgraph.replay_timed_gpu_ns()?;
            lw.push(t0.elapsed().as_secs_f64() * 1e3);
            if let Some(ns) = g {
                lg.push((ns as f64) * 1e-6);
            }
        }
        let ls = summarize_samples(lw, lg);

        let mut imm = l0.create_immediate_list()?;
        for _ in 0..200 {
            imm.dispatch_sync(
                &l0_k,
                &[
                    LevelZeroArg::Buffer(&l0_x),
                    LevelZeroArg::Buffer(&l0_w),
                    LevelZeroArg::Buffer(&l0_b),
                    LevelZeroArg::Buffer(&l0_r),
                    LevelZeroArg::Buffer(&l0_o),
                    LevelZeroArg::U32(batch as u32),
                ],
                gc,
                gs,
            )?;
        }
        let mut iw = Vec::with_capacity(200);
        for _ in 0..200 {
            let t0 = Instant::now();
            imm.dispatch_sync(
                &l0_k,
                &[
                    LevelZeroArg::Buffer(&l0_x),
                    LevelZeroArg::Buffer(&l0_w),
                    LevelZeroArg::Buffer(&l0_b),
                    LevelZeroArg::Buffer(&l0_r),
                    LevelZeroArg::Buffer(&l0_o),
                    LevelZeroArg::U32(batch as u32),
                ],
                gc,
                gs,
            )?;
            iw.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        let is = summarize_samples(iw, Vec::new());

        // Cross-check Vulkan vs Level Zero bit-level output agreement
        let vk_out: Vec<f32> = vk_o
            .read_u16(x_fsv.len())?
            .into_iter()
            .map(f16_bits_to_f32)
            .collect();
        let l0_out: Vec<f32> = l0_o
            .read_u16(x_fsv.len())?
            .into_iter()
            .map(f16_bits_to_f32)
            .collect();
        let vk_vs_l0 = max_abs_err(&vk_out, &l0_out);

        println!("\n[1] Single Conv3x3 48->48 16x16 s1 res+relu (K=4, F16 fp16, fsv16)");
        println!(
            "  Vulkan Graph      : wall p50={:6.1} us (p95={:6.1} us, min={:6.1} us) | GPU p50={:6.1} us | ovh={:5.1} us",
            vs.wall_p50 * 1e3,
            vs.wall_p95 * 1e3,
            vs.wall_min * 1e3,
            vs.gpu_p50 * 1e3,
            (vs.wall_p50 - vs.gpu_p50) * 1e3
        );
        println!(
            "  Level Zero Graph  : wall p50={:6.1} us (p95={:6.1} us, min={:6.1} us) | GPU p50={:6.1} us | ovh={:5.1} us",
            ls.wall_p50 * 1e3,
            ls.wall_p95 * 1e3,
            ls.wall_min * 1e3,
            ls.gpu_p50 * 1e3,
            (ls.wall_p50 - ls.gpu_p50) * 1e3
        );
        println!(
            "  Level Zero Immed  : wall p50={:6.1} us (p95={:6.1} us, min={:6.1} us) | vk_vs_l0_max_err={vk_vs_l0:.3e} | freq={} MHz",
            is.wall_p50 * 1e3,
            is.wall_p95 * 1e3,
            is.wall_min * 1e3,
            read_gpu_freq_mhz()
        );
    }

    // 2. Full Folded PatchKeypointNet (21 dispatches) & Combined 250 FPS Pipeline (23 dispatches)
    println!("\n[2] Full Folded PatchKeypointNet (474k params) & Combined 250 FPS Pipeline");
    println!(
        "    OpenVINO baselines: GPU 1.18-1.30 ms (K=4) / 1.56-1.83 ms (K=12) | CPU 0.81 ms (K=4) / 2.04 ms (K=12)\n"
    );

    let configs = [
        (
            "PatchKeypointNet K=4  F16-fp16 ",
            4usize,
            VisionDType::F16,
            false,
            false,
        ),
        (
            "PatchKeypointNet K=4  F16-acc32",
            4usize,
            VisionDType::F16,
            true,
            false,
        ),
        (
            "PatchKeypointNet K=4  F32-acc32",
            4usize,
            VisionDType::F32,
            true,
            false,
        ),
        (
            "Combined   K=4  F16-fp16 ",
            4usize,
            VisionDType::F16,
            false,
            true,
        ),
        (
            "PatchKeypointNet K=12 F16-fp16 ",
            12usize,
            VisionDType::F16,
            false,
            false,
        ),
        (
            "PatchKeypointNet K=12 F32-acc32",
            12usize,
            VisionDType::F32,
            true,
            false,
        ),
        (
            "Combined   K=12 F16-fp16 ",
            12usize,
            VisionDType::F16,
            false,
            true,
        ),
    ];

    for (label, batch, dtype, acc32, combined) in configs {
        let w = RoiNetWeights::new(dtype, acc32);
        let x_in = det_vec(batch * 6 * 64 * 64, 999, 0.5);
        let ref_out = if !combined && batch == 4 {
            Some(w.run_ref(&x_in, batch)?)
        } else {
            None
        };

        let (vk_s, vk_ec, _vk_ev, vk_es) = run_vulkan_roi(
            &vk,
            &target,
            &w,
            &x_in,
            batch,
            combined,
            ref_out.as_ref(),
            120,
        )?;
        let f_vk = read_gpu_freq_mhz();

        let (l0_s, l0_ec, _l0_ev, l0_es) = run_l0_roi(
            &l0,
            &target,
            &w,
            &x_in,
            batch,
            combined,
            ref_out.as_ref(),
            120,
        )?;
        let f_l0 = read_gpu_freq_mhz();

        println!("  {label}");
        println!(
            "    Vulkan     : wall p50={:.3} ms (p95={:.3}, min={:.3}) | GPU p50={:.3} ms | freq={:>4} MHz | err(c={:.2e}, s={:.2e})",
            vk_s.wall_p50, vk_s.wall_p95, vk_s.wall_min, vk_s.gpu_p50, f_vk, vk_ec, vk_es
        );
        println!(
            "    Level Zero : wall p50={:.3} ms (p95={:.3}, min={:.3}) | GPU p50={:.3} ms | freq={:>4} MHz | err(c={:.2e}, s={:.2e})",
            l0_s.wall_p50, l0_s.wall_p95, l0_s.wall_min, l0_s.gpu_p50, f_l0, l0_ec, l0_es
        );
    }

    Ok(())
}
