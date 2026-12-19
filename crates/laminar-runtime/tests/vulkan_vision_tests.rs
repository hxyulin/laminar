//! Vulkan compute & vision kernel parity tests (runs live on Iris Xe / MoltenVK when
//! Vulkan + `glslc` are present, and verifies GLSL lowering + FP64 oracles everywhere).

use laminar_core::{
    dsl::{
        VisionDType, VisionKernelSpec, VisionLayout, emit_vision_vulkan,
        emit_vision_vulkan_with_layout, f16_bits_to_f32, f32_to_f16_bits, fsv16_to_nchw,
        nchw_to_fsv16, nchw_to_nhwc_pad4, nhwc_pad4_to_nchw, pack_weights_oihw_to_fsv16,
        pack_weights_oihw_to_nhwc_v4, pack_weights_oihw_to_oc4,
        pack_weights_oihw_to_winograd_fsv16, reference_bgr_to_nv12_f64,
        reference_bilinear_upsample_add_f64, reference_conv2d_fused_f64,
        reference_dsnt2d_soft_argmax_f64, reference_gap_gmp_mlp_f64,
        reference_warp_projective_crop_f64,
    },
    target::TargetSpec,
};
use laminar_runtime::{VulkanRuntime, compile_glsl_to_spirv, find_glslc, validate_spirv};

fn det_vec_f32(len: usize, seed: u64, scale: f32) -> Vec<f32> {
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
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0_f32, f32::max)
}

#[test]
#[expect(
    clippy::too_many_lines,
    clippy::similar_names,
    reason = "end-to-end live Vulkan parity suite covering all 6 vision ops"
)]
fn vision_vulkan_parity_all_ops_live_when_available() {
    let nuc = TargetSpec::from_preset("nuc-iris-xe").expect("nuc-iris-xe preset");
    assert!(!nuc.cooperative_matrix);
    assert!(nuc.unified_memory);

    let Ok(rt) = VulkanRuntime::new() else {
        eprintln!("skipping live Vulkan parity test: no Vulkan runtime on this host");
        return;
    };
    if find_glslc().is_none() {
        eprintln!("skipping live Vulkan parity test: glslc not found on PATH");
        return;
    }

    let info = rt.device_info();
    eprintln!(
        "Live Vulkan device: {} ({:?}, fp16={}, 16bit_ssbo={}, unified={}, smem={}B)",
        info.device_name,
        info.api_version,
        info.supports_fp16,
        info.supports_16bit_storage,
        info.unified_memory,
        info.max_compute_smem_bytes
    );

    // 1. Conv2d3x3Fused (F32 OIHW + residual + ReLU, and F16 OC4-packed stride 2)
    {
        let batch = 2usize;
        let (in_ch, out_ch, in_h, in_w) = (16, 16, 8, 8);
        let spec = VisionKernelSpec::Conv2d3x3Fused {
            in_ch,
            out_ch,
            in_h,
            in_w,
            kernel_size: 3,
            stride: 1,
            pad: 1,
            relu: true,
            has_residual: true,
            packed_oc4: false,
            dtype: VisionDType::F32,
            accumulate_f32: true,
        };
        let src = emit_vision_vulkan(&spec, &nuc).expect("emit conv3x3 f32");
        let spv = compile_glsl_to_spirv(&src.source).expect("compile conv3x3 f32");
        validate_spirv(&spv).expect("spirv-val conv3x3 f32");

        let input = det_vec_f32(batch * in_ch * in_h * in_w, 1, 1.0);
        let weight = det_vec_f32(out_ch * in_ch * 9, 2, 0.25);
        let bias = det_vec_f32(out_ch, 3, 0.1);
        let residual = det_vec_f32(batch * out_ch * in_h * in_w, 4, 0.5);
        let expected = reference_conv2d_fused_f64(
            &input,
            &weight,
            &bias,
            Some(&residual),
            batch,
            in_ch,
            out_ch,
            in_h,
            in_w,
            3,
            1,
            1,
            true,
        )
        .expect("conv3x3 ref");

        let b_in = rt.alloc_f32(&input).unwrap();
        let b_w = rt.alloc_f32(&weight).unwrap();
        let b_b = rt.alloc_f32(&bias).unwrap();
        let b_r = rt.alloc_f32(&residual).unwrap();
        let b_out = rt.alloc_buffer(expected.len() * 4).unwrap();
        let pipe = rt
            .create_pipeline_from_spirv(&spv, spec.num_bindings(), spec.push_constant_bytes())
            .unwrap();
        rt.dispatch_sync(
            &pipe,
            &[&b_in, &b_w, &b_b, &b_r, &b_out],
            &(batch as u32).to_le_bytes(),
            spec.workgroups_for_batch(batch as u32),
        )
        .unwrap();
        let got = b_out.read_f32(expected.len()).unwrap();
        let err = max_abs_err(&got, &expected);
        assert!(err < 1e-4, "Conv2d3x3Fused F32 max_abs_err={err}");
    }

    if info.supports_fp16 && info.supports_16bit_storage {
        let batch = 2usize;
        let (in_ch, out_ch, in_h, in_w) = (6, 32, 32, 32);
        let spec = VisionKernelSpec::Conv2d3x3Fused {
            in_ch,
            out_ch,
            in_h,
            in_w,
            kernel_size: 3,
            stride: 2,
            pad: 1,
            relu: true,
            has_residual: false,
            packed_oc4: true,
            dtype: VisionDType::F16,
            accumulate_f32: false,
        };
        let src = emit_vision_vulkan(&spec, &nuc).expect("emit conv3x3 f16");
        let spv = compile_glsl_to_spirv(&src.source).expect("compile conv3x3 f16");
        validate_spirv(&spv).expect("spirv-val conv3x3 f16");

        let input_f32 = det_vec_f32(batch * in_ch * in_h * in_w, 10, 1.0);
        let weight_f32 = det_vec_f32(out_ch * in_ch * 9, 11, 0.2);
        let bias_f32 = det_vec_f32(out_ch, 12, 0.1);
        let expected = reference_conv2d_fused_f64(
            &input_f32,
            &weight_f32,
            &bias_f32,
            None,
            batch,
            in_ch,
            out_ch,
            in_h,
            in_w,
            3,
            2,
            1,
            true,
        )
        .unwrap();

        let input_f16: Vec<u16> = input_f32.iter().map(|&v| f32_to_f16_bits(v)).collect();
        let weight_oc4 = pack_weights_oihw_to_oc4(&weight_f32, out_ch, in_ch, 3).unwrap();
        let weight_f16: Vec<u16> = weight_oc4.iter().map(|&v| f32_to_f16_bits(v)).collect();
        let bias_f16: Vec<u16> = bias_f32.iter().map(|&v| f32_to_f16_bits(v)).collect();

        let b_in = rt.alloc_u16(&input_f16).unwrap();
        let b_w = rt.alloc_u16(&weight_f16).unwrap();
        let b_b = rt.alloc_u16(&bias_f16).unwrap();
        let b_out = rt.alloc_buffer(expected.len() * 2).unwrap();
        let pipe = rt
            .create_pipeline_from_spirv(&spv, spec.num_bindings(), spec.push_constant_bytes())
            .unwrap();
        rt.dispatch_sync(
            &pipe,
            &[&b_in, &b_w, &b_b, &b_out],
            &(batch as u32).to_le_bytes(),
            spec.workgroups_for_batch(batch as u32),
        )
        .unwrap();
        let got: Vec<f32> = b_out
            .read_u16(expected.len())
            .unwrap()
            .into_iter()
            .map(f16_bits_to_f32)
            .collect();
        let err = max_abs_err(&got, &expected);
        assert!(err < 1.5e-2, "Conv2d3x3Fused F16 max_abs_err={err}");
    }

    // 2. BilinearUpsampleAdd
    {
        let (batch, ch, in_h, in_w) = (2, 16, 4, 4);
        let spec = VisionKernelSpec::BilinearUpsampleAdd {
            channels: ch,
            in_h,
            in_w,
            dtype: VisionDType::F32,
        };
        let src = emit_vision_vulkan(&spec, &nuc).unwrap();
        let spv = compile_glsl_to_spirv(&src.source).unwrap();
        validate_spirv(&spv).unwrap();

        let low = det_vec_f32(batch * ch * in_h * in_w, 20, 2.0);
        let lat = det_vec_f32(batch * ch * (in_h * 2) * (in_w * 2), 21, 1.0);
        let expected =
            reference_bilinear_upsample_add_f64(&low, &lat, batch, ch, in_h, in_w).unwrap();
        let b_low = rt.alloc_f32(&low).unwrap();
        let b_lat = rt.alloc_f32(&lat).unwrap();
        let b_out = rt.alloc_buffer(expected.len() * 4).unwrap();
        let pipe = rt
            .create_pipeline_from_spirv(&spv, spec.num_bindings(), spec.push_constant_bytes())
            .unwrap();
        rt.dispatch_sync(
            &pipe,
            &[&b_low, &b_lat, &b_out],
            &(batch as u32).to_le_bytes(),
            spec.workgroups_for_batch(batch as u32),
        )
        .unwrap();
        let got = b_out.read_f32(expected.len()).unwrap();
        let err = max_abs_err(&got, &expected);
        assert!(err < 1e-5, "BilinearUpsampleAdd max_abs_err={err}");
    }

    // 3. Dsnt2dSoftArgmax
    {
        let (batch, kp, h, w) = (4, 4, 16, 16);
        let spec = VisionKernelSpec::Dsnt2dSoftArgmax {
            num_keypoints: kp,
            height: h,
            width: w,
            dtype: VisionDType::F32,
        };
        let src = emit_vision_vulkan(&spec, &nuc).unwrap();
        let spv = compile_glsl_to_spirv(&src.source).unwrap();
        validate_spirv(&spv).unwrap();

        let logits = det_vec_f32(batch * kp * h * w, 30, 5.0);
        let (exp_c, exp_v) = reference_dsnt2d_soft_argmax_f64(&logits, batch, kp, h, w).unwrap();
        let b_in = rt.alloc_f32(&logits).unwrap();
        let b_c = rt.alloc_buffer(exp_c.len() * 4).unwrap();
        let b_v = rt.alloc_buffer(exp_v.len() * 4).unwrap();
        let pipe = rt
            .create_pipeline_from_spirv(&spv, spec.num_bindings(), spec.push_constant_bytes())
            .unwrap();
        rt.dispatch_sync(
            &pipe,
            &[&b_in, &b_c, &b_v],
            &(batch as u32).to_le_bytes(),
            spec.workgroups_for_batch(batch as u32),
        )
        .unwrap();
        let got_c = b_c.read_f32(exp_c.len()).unwrap();
        let got_v = b_v.read_f32(exp_v.len()).unwrap();
        let err_c = max_abs_err(&got_c, &exp_c);
        let err_v = max_abs_err(&got_v, &exp_v);
        assert!(err_c < 1e-5, "Dsnt2d corners max_abs_err={err_c}");
        assert!(err_v < 1e-5, "Dsnt2d var max_abs_err={err_v}");
    }

    // 4. WarpProjectiveCrop
    {
        let (batch, src_w, src_h, out_h, out_w) = (2, 160, 120, 64, 64);
        let src_stride = src_w * 3;
        let frame_t: Vec<u8> = (0..src_h * src_stride)
            .map(|i| ((i * 37 + 13) % 256) as u8)
            .collect();
        let frame_p: Vec<u8> = (0..src_h * src_stride)
            .map(|i| ((i * 53 + 71) % 256) as u8)
            .collect();
        // Slight projective tilt + translation per crop.
        let mut h_inv = Vec::with_capacity(batch * 18);
        for k in 0..batch {
            let ox = 20.0 + (k as f32) * 30.0;
            let oy = 15.0 + (k as f32) * 18.0;
            // Frame t homography
            h_inv.extend_from_slice(&[1.15, 0.06, ox, -0.04, 1.10, oy, 0.0008, -0.0005, 1.0]);
            // Frame t-1 homography
            h_inv.extend_from_slice(&[
                1.15,
                0.06,
                ox + 1.5,
                -0.04,
                1.10,
                oy - 1.0,
                0.0008,
                -0.0005,
                1.0,
            ]);
        }

        let spec = VisionKernelSpec::WarpProjectiveCrop {
            out_h,
            out_w,
            dtype: VisionDType::F32,
        };
        let src = emit_vision_vulkan(&spec, &nuc).unwrap();
        let spv = compile_glsl_to_spirv(&src.source).unwrap();
        validate_spirv(&spv).unwrap();

        let expected = reference_warp_projective_crop_f64(
            &frame_t, &frame_p, &h_inv, batch, src_w, src_h, src_stride, out_h, out_w,
        )
        .unwrap();

        let b_ft = rt.alloc_bytes(&frame_t).unwrap();
        let b_fp = rt.alloc_bytes(&frame_p).unwrap();
        let b_h = rt.alloc_f32(&h_inv).unwrap();
        let b_out = rt.alloc_buffer(expected.len() * 4).unwrap();
        let mut pc = Vec::with_capacity(16);
        for v in [batch as u32, src_w as u32, src_h as u32, src_stride as u32] {
            pc.extend_from_slice(&v.to_le_bytes());
        }
        let pipe = rt
            .create_pipeline_from_spirv(&spv, spec.num_bindings(), spec.push_constant_bytes())
            .unwrap();
        rt.dispatch_sync(
            &pipe,
            &[&b_ft, &b_fp, &b_h, &b_out],
            &pc,
            spec.workgroups_for_batch(batch as u32),
        )
        .unwrap();
        let got = b_out.read_f32(expected.len()).unwrap();
        let err = max_abs_err(&got, &expected);
        assert!(err < 1e-4, "WarpProjectiveCrop max_abs_err={err}");
    }

    // 5. GapGmpMlp
    {
        let (batch, in_ch, h, w, hidden, out_dim) = (4, 96, 4, 4, 96, 15);
        let spec = VisionKernelSpec::GapGmpMlp {
            in_ch,
            height: h,
            width: w,
            hidden,
            out_dim,
            dtype: VisionDType::F32,
        };
        let src = emit_vision_vulkan(&spec, &nuc).unwrap();
        let spv = compile_glsl_to_spirv(&src.source).unwrap();
        validate_spirv(&spv).unwrap();

        let input = det_vec_f32(batch * in_ch * h * w, 40, 1.5);
        let w1 = det_vec_f32(hidden * (in_ch * 2), 41, 0.15);
        let b1 = det_vec_f32(hidden, 42, 0.1);
        let w2 = det_vec_f32(out_dim * hidden, 43, 0.15);
        let b2 = det_vec_f32(out_dim, 44, 0.1);
        let expected = reference_gap_gmp_mlp_f64(
            &input, &w1, &b1, &w2, &b2, batch, in_ch, h, w, hidden, out_dim,
        )
        .unwrap();

        let b_in = rt.alloc_f32(&input).unwrap();
        let b_w1 = rt.alloc_f32(&w1).unwrap();
        let b_b1 = rt.alloc_f32(&b1).unwrap();
        let b_w2 = rt.alloc_f32(&w2).unwrap();
        let b_b2 = rt.alloc_f32(&b2).unwrap();
        let b_out = rt.alloc_buffer(expected.len() * 4).unwrap();
        let pipe = rt
            .create_pipeline_from_spirv(&spv, spec.num_bindings(), spec.push_constant_bytes())
            .unwrap();
        rt.dispatch_sync(
            &pipe,
            &[&b_in, &b_w1, &b_b1, &b_w2, &b_b2, &b_out],
            &(batch as u32).to_le_bytes(),
            spec.workgroups_for_batch(batch as u32),
        )
        .unwrap();
        let got = b_out.read_f32(expected.len()).unwrap();
        let err = max_abs_err(&got, &expected);
        assert!(err < 1e-4, "GapGmpMlp max_abs_err={err}");
    }

    // 6. BgrToNv12
    {
        let (w, h) = (128, 96);
        let bgr_stride = w * 3;
        let nv12_stride = w;
        let bgr: Vec<u8> = (0..h * bgr_stride)
            .map(|i| ((i * 29 + 7) % 256) as u8)
            .collect();
        let (exp_y, exp_uv) =
            reference_bgr_to_nv12_f64(&bgr, w, h, bgr_stride, nv12_stride).unwrap();

        let spec = VisionKernelSpec::BgrToNv12 {
            width: w,
            height: h,
        };
        let src = emit_vision_vulkan(&spec, &nuc).unwrap();
        let spv = compile_glsl_to_spirv(&src.source).unwrap();
        validate_spirv(&spv).unwrap();

        let b_bgr = rt.alloc_bytes(&bgr).unwrap();
        let b_y = rt.alloc_buffer(exp_y.len()).unwrap();
        let b_uv = rt.alloc_buffer(exp_uv.len()).unwrap();
        let mut pc = Vec::with_capacity(16);
        for v in [w as u32, h as u32, bgr_stride as u32, nv12_stride as u32] {
            pc.extend_from_slice(&v.to_le_bytes());
        }
        let pipe = rt
            .create_pipeline_from_spirv(&spv, spec.num_bindings(), spec.push_constant_bytes())
            .unwrap();
        rt.dispatch_sync(
            &pipe,
            &[&b_bgr, &b_y, &b_uv],
            &pc,
            spec.workgroups_for_batch(1),
        )
        .unwrap();
        let got_y = &b_y.as_slice()[..exp_y.len()];
        let got_uv = &b_uv.as_slice()[..exp_uv.len()];
        let max_dy = got_y
            .iter()
            .zip(&exp_y)
            .map(|(&a, &b)| a.abs_diff(b))
            .max()
            .unwrap_or(0);
        let max_duv = got_uv
            .iter()
            .zip(&exp_uv)
            .map(|(&a, &b)| a.abs_diff(b))
            .max()
            .unwrap_or(0);
        assert!(max_dy <= 1, "BgrToNv12 Y max_diff={max_dy}");
        assert!(max_duv <= 1, "BgrToNv12 UV max_diff={max_duv}");
    }

    // 7. Vectorized NHWC pre-recorded multi-kernel graph replay (Conv3x3 + BilinearUpsampleAdd + Dsnt2d)
    {
        let batch = 2usize;
        let conv_spec = VisionKernelSpec::Conv2d3x3Fused {
            in_ch: 16,
            out_ch: 4,
            in_h: 8,
            in_w: 8,
            kernel_size: 3,
            stride: 1,
            pad: 1,
            relu: false,
            has_residual: false,
            packed_oc4: true,
            dtype: VisionDType::F32,
            accumulate_f32: true,
        };
        let up_spec = VisionKernelSpec::BilinearUpsampleAdd {
            channels: 4,
            in_h: 8,
            in_w: 8,
            dtype: VisionDType::F32,
        };
        let dsnt_spec = VisionKernelSpec::Dsnt2dSoftArgmax {
            num_keypoints: 4,
            height: 16,
            width: 16,
            dtype: VisionDType::F32,
        };
        let p_conv = {
            let spv = compile_glsl_to_spirv(
                &emit_vision_vulkan_with_layout(&conv_spec, &nuc, VisionLayout::Nhwc)
                    .unwrap()
                    .source,
            )
            .unwrap();
            validate_spirv(&spv).unwrap();
            rt.create_pipeline_from_spirv(
                &spv,
                conv_spec.num_bindings(),
                conv_spec.push_constant_bytes(),
            )
            .unwrap()
        };
        let p_up = {
            let spv = compile_glsl_to_spirv(
                &emit_vision_vulkan_with_layout(&up_spec, &nuc, VisionLayout::Nhwc)
                    .unwrap()
                    .source,
            )
            .unwrap();
            validate_spirv(&spv).unwrap();
            rt.create_pipeline_from_spirv(
                &spv,
                up_spec.num_bindings(),
                up_spec.push_constant_bytes(),
            )
            .unwrap()
        };
        let p_dsnt = {
            let spv = compile_glsl_to_spirv(
                &emit_vision_vulkan_with_layout(&dsnt_spec, &nuc, VisionLayout::Nhwc)
                    .unwrap()
                    .source,
            )
            .unwrap();
            validate_spirv(&spv).unwrap();
            rt.create_pipeline_from_spirv(
                &spv,
                dsnt_spec.num_bindings(),
                dsnt_spec.push_constant_bytes(),
            )
            .unwrap()
        };

        let x = det_vec_f32(batch * 16 * 8 * 8, 70, 1.0);
        let w = det_vec_f32(4 * 16 * 9, 71, 0.25);
        let b = det_vec_f32(4, 72, 0.1);
        let lat = det_vec_f32(batch * 4 * 16 * 16, 73, 0.5);

        let ref_low =
            reference_conv2d_fused_f64(&x, &w, &b, None, batch, 16, 4, 8, 8, 3, 1, 1, false)
                .unwrap();
        let ref_logits =
            reference_bilinear_upsample_add_f64(&ref_low, &lat, batch, 4, 8, 8).unwrap();
        let (ref_c, ref_v) =
            reference_dsnt2d_soft_argmax_f64(&ref_logits, batch, 4, 16, 16).unwrap();

        let b_x = rt
            .alloc_f32(&nchw_to_nhwc_pad4(&x, batch, 16, 8, 8).unwrap())
            .unwrap();
        let b_w = rt
            .alloc_f32(&pack_weights_oihw_to_nhwc_v4(&w, 4, 16, 3).unwrap())
            .unwrap();
        let b_b = rt.alloc_f32(&b).unwrap();
        let b_low = rt.alloc_buffer(batch * 4 * 8 * 8 * 4).unwrap();
        let b_lat = rt
            .alloc_f32(&nchw_to_nhwc_pad4(&lat, batch, 4, 16, 16).unwrap())
            .unwrap();
        let b_logits = rt.alloc_buffer(batch * 4 * 16 * 16 * 4).unwrap();
        let b_c = rt.alloc_buffer(ref_c.len() * 4).unwrap();
        let b_v = rt.alloc_buffer(ref_v.len() * 4).unwrap();

        let pc = (batch as u32).to_le_bytes();
        let mut gb = rt.begin_graph(true).unwrap();
        gb.add_dispatch(
            &p_conv,
            &[&b_x, &b_w, &b_b, &b_low],
            &pc,
            conv_spec.workgroups_for_batch_with_layout(batch as u32, VisionLayout::Nhwc),
            true,
        )
        .unwrap();
        gb.add_dispatch(
            &p_up,
            &[&b_low, &b_lat, &b_logits],
            &pc,
            up_spec.workgroups_for_batch_with_layout(batch as u32, VisionLayout::Nhwc),
            true,
        )
        .unwrap();
        gb.add_dispatch(
            &p_dsnt,
            &[&b_logits, &b_c, &b_v],
            &pc,
            dsnt_spec.workgroups_for_batch_with_layout(batch as u32, VisionLayout::Nhwc),
            false,
        )
        .unwrap();
        let graph = gb.build().unwrap();
        let gpu_ns = graph.replay_timed_gpu_ns().unwrap();
        assert!(gpu_ns >= 0.0);

        let got_logits = nhwc_pad4_to_nchw(
            &b_logits.read_f32(ref_logits.len()).unwrap(),
            batch,
            4,
            16,
            16,
        )
        .unwrap();
        let got_c = b_c.read_f32(ref_c.len()).unwrap();
        let got_v = b_v.read_f32(ref_v.len()).unwrap();
        assert!(max_abs_err(&got_logits, &ref_logits) < 1e-4);
        assert!(max_abs_err(&got_c, &ref_c) < 1e-5);
        assert!(max_abs_err(&got_v, &ref_v) < 1e-5);
    }

    // 8. Intel Gen12 subgroup-tiled `fsv16` & fused Winograd `F(2x2, 3x3)` parity vs FP64
    for layout in [VisionLayout::Fsv16, VisionLayout::Fsv16Winograd] {
        let (batch, c, h, w) = (2usize, 32usize, 8usize, 8usize);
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
            dtype: VisionDType::F32,
            accumulate_f32: true,
        };
        let src = emit_vision_vulkan_with_layout(&spec, &nuc, layout).unwrap();
        let spv = compile_glsl_to_spirv(&src.source).unwrap();
        validate_spirv(&spv).unwrap();
        if !rt.supports_subgroup_size(16) {
            eprintln!(
                "skipping live {layout:?} dispatch on {} (subgroup_size={}; SIMD16 required)",
                info.device_name, info.subgroup_size
            );
            continue;
        }
        let pipe = rt
            .create_pipeline_from_spirv_with_subgroup(
                &spv,
                spec.num_bindings(),
                spec.push_constant_bytes(),
                layout.required_subgroup_size(),
            )
            .unwrap();
        let x = det_vec_f32(batch * c * h * w, 80, 1.0);
        let weight = det_vec_f32(c * c * 9, 81, 0.2);
        let bias = det_vec_f32(c, 82, 0.1);
        let res = det_vec_f32(batch * c * h * w, 83, 0.5);
        let expected = reference_conv2d_fused_f64(
            &x,
            &weight,
            &bias,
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
        )
        .unwrap();
        let w_packed = if layout == VisionLayout::Fsv16Winograd {
            pack_weights_oihw_to_winograd_fsv16(&weight, c, c).unwrap()
        } else {
            pack_weights_oihw_to_fsv16(&weight, c, c, 3).unwrap()
        };
        let b_x = rt
            .alloc_f32(&nchw_to_fsv16(&x, batch, c, h, w).unwrap())
            .unwrap();
        let b_w = rt.alloc_f32(&w_packed).unwrap();
        let b_b = rt.alloc_f32(&bias).unwrap();
        let b_r = rt
            .alloc_f32(&nchw_to_fsv16(&res, batch, c, h, w).unwrap())
            .unwrap();
        let b_y = rt.alloc_buffer(expected.len() * 4).unwrap();
        rt.dispatch_sync(
            &pipe,
            &[&b_x, &b_w, &b_b, &b_r, &b_y],
            &(batch as u32).to_le_bytes(),
            spec.workgroups_for_batch_with_layout(batch as u32, layout),
        )
        .unwrap();
        let got = fsv16_to_nchw(&b_y.read_f32(expected.len()).unwrap(), batch, c, h, w).unwrap();
        let err = max_abs_err(&got, &expected);
        assert!(err < 1e-4, "{layout:?} Conv3x3 F32 max_abs_err={err}");
    }
}
