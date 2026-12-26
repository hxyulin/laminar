//! Intel Level Zero compute & vision kernel parity tests (runs live on Intel Iris Xe when
//! `libze_loader.so.1` + `clang`/`llvm-spirv` are present, and verifies OpenCL-C lowering +
//! FP64 oracles everywhere).

use laminar_core::target::TargetSpec;
use laminar_vision::{
    L0Activation, L0ResidualMode, L0VisionSpec, LevelZeroArg, LevelZeroRuntime, VisionDType,
    VisionKernelSpec, compile_opencl_cached, emit_l0_warp_projective_crop_bayer_rg8,
    emit_level_zero_cnn, emit_level_zero_vision, f16_bits_to_f32, f32_to_f16_bits,
    find_opencl_spirv_compiler, fsv16_to_nchw, l0_warp_projective_crop_bayer_rg8_dispatch_dims,
    level_zero_cnn_dispatch_dims, level_zero_dispatch_dims, nchw_to_fsv16,
    pack_nchw_i8_to_dp4a_isv64, pack_weights_dw3x3_to_fsv16, pack_weights_oihw_to_dp4a_osv16_isv64,
    pack_weights_oihw_to_fsv16, pack_weights_oihw_to_osv16_isv16, reference_bayer_rg8_to_bgr,
    reference_bgr_to_nv12_f64, reference_bilinear_upsample_add_f64, reference_c2psa_attn_pe_f64,
    reference_conv2d_dp4a_i8_f64, reference_conv2d_fused_f64, reference_conv2d_l0_f64,
    reference_dsnt2d_soft_argmax_f64, reference_dwconv3x3_f64, reference_gap_gmp_mlp_f64,
    reference_sppf_maxpool5x5_f64, reference_warp_projective_crop_f64,
};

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

fn to_f16(v: &[f32]) -> Vec<u16> {
    v.iter().map(|&x| f32_to_f16_bits(x)).collect()
}

fn from_f16(v: &[u16]) -> Vec<f32> {
    v.iter().map(|&x| f16_bits_to_f32(x)).collect()
}

fn pad_to_c16(bias: &[f32]) -> Vec<f32> {
    let c16 = bias.len().div_ceil(16) * 16;
    let mut out = vec![0.0f32; c16];
    out[..bias.len()].copy_from_slice(bias);
    out
}

#[test]
fn vision_level_zero_opencl_emission_covers_all_six_ops() {
    let nuc = TargetSpec::from_preset("nuc-iris-xe").expect("nuc-iris-xe preset");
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
        VisionKernelSpec::Conv2d3x3Fused {
            in_ch: 48,
            out_ch: 4,
            in_h: 16,
            in_w: 16,
            kernel_size: 1,
            stride: 1,
            pad: 0,
            relu: false,
            has_residual: false,
            packed_oc4: true,
            dtype: VisionDType::F32,
            accumulate_f32: true,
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
        let emitted = emit_level_zero_vision(spec, &nuc).expect("emit L0 vision");
        assert!(emitted.source.contains("cl_intel_subgroups"));
        assert!(emitted.source.contains(&emitted.entry_symbol));
        let (gc, gs) = level_zero_dispatch_dims(spec, 4);
        assert!(gc.iter().all(|&d| d > 0));
        assert!(gs.iter().all(|&d| d > 0));
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    clippy::similar_names,
    reason = "end-to-end live Level Zero parity suite covering all 6 vision ops, USM host/shared, immediate lists, and pre-recorded graphs"
)]
fn vision_level_zero_parity_all_ops_live_when_available() {
    let nuc = TargetSpec::from_preset("nuc-iris-xe").expect("nuc-iris-xe preset");
    if !LevelZeroRuntime::is_available() {
        eprintln!("skipping live Level Zero parity test: libze_loader.so.1 / GPU unavailable");
        return;
    }
    if find_opencl_spirv_compiler().is_none() {
        eprintln!("skipping live Level Zero parity test: clang + llvm-spirv not found on PATH");
        return;
    }

    let rt = LevelZeroRuntime::new().expect("LevelZeroRuntime::new");
    let info = rt.device_info();
    eprintln!(
        "Live Level Zero device: {} (vendor=0x{:04x}, device=0x{:04x}, EUs={}, clock={}MHz, timer={}ns/{}b, integrated={})",
        info.device_name,
        info.vendor_id,
        info.device_id,
        info.total_eus,
        info.core_clock_mhz,
        info.timer_resolution_ns,
        info.timestamp_valid_bits,
        info.is_integrated
    );

    let mut imm = rt
        .create_immediate_list()
        .expect("create LevelZeroImmediateList");

    // 1. Conv2d3x3Fused F32 (48->48 16x16 s1 + residual + ReLU) via Immediate List + USM Shared
    {
        let batch = 2usize;
        let (in_ch, out_ch, in_h, in_w) = (48, 48, 16, 16);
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
            packed_oc4: true,
            dtype: VisionDType::F32,
            accumulate_f32: true,
        };
        let src = emit_level_zero_vision(&spec, &nuc).expect("emit conv3x3 f32");
        let spv = compile_opencl_cached(&src.source).expect("compile conv3x3 f32");
        let module = rt.create_module_from_spirv(&spv).expect("zeModuleCreate");
        let kernel = module.create_kernel(&src.entry_symbol).expect("zeKernel");

        let input = det_vec_f32(batch * in_ch * in_h * in_w, 101, 0.7);
        let weight = det_vec_f32(out_ch * in_ch * 9, 102, 0.15);
        let bias = det_vec_f32(out_ch, 103, 0.1);
        let residual = det_vec_f32(batch * out_ch * in_h * in_w, 104, 0.4);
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
        .unwrap();

        let in_fsv = nchw_to_fsv16(&input, batch, in_ch, in_h, in_w).unwrap();
        let w_fsv = pack_weights_oihw_to_fsv16(&weight, out_ch, in_ch, 3).unwrap();
        let b_pad = pad_to_c16(&bias);
        let r_fsv = nchw_to_fsv16(&residual, batch, out_ch, in_h, in_w).unwrap();

        let b_in = rt.alloc_shared_f32(&in_fsv).unwrap();
        let b_w = rt.alloc_host_f32(&w_fsv).unwrap();
        let b_b = rt.alloc_host_f32(&b_pad).unwrap();
        let b_r = rt.alloc_host_f32(&r_fsv).unwrap();
        let b_out = rt.alloc_shared(in_fsv.len() * 4).unwrap();

        let (gc, gs) = level_zero_dispatch_dims(&spec, batch as u32);
        imm.dispatch_sync(
            &kernel,
            &[
                LevelZeroArg::Buffer(&b_in),
                LevelZeroArg::Buffer(&b_w),
                LevelZeroArg::Buffer(&b_b),
                LevelZeroArg::Buffer(&b_r),
                LevelZeroArg::Buffer(&b_out),
                LevelZeroArg::U32(batch as u32),
            ],
            gc,
            gs,
        )
        .expect("imm dispatch conv3x3 f32");

        let got_fsv = b_out.read_f32(in_fsv.len()).unwrap();
        let got = fsv16_to_nchw(&got_fsv, batch, out_ch, in_h, in_w).unwrap();
        let err = max_abs_err(&got, &expected);
        eprintln!("  [L0] Conv2d3x3Fused F32 (48->48 s1 res+relu): max_abs_err={err:.3e}");
        assert!(err < 1e-4, "L0 Conv2d3x3Fused F32 max_abs_err={err}");
    }

    // 2. Conv2d3x3Fused F16 stride-2 (6->32 32x32) + 1x1 pointwise F16 (32->4 16x16)
    {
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
        let src = emit_level_zero_vision(&spec, &nuc).unwrap();
        let module = rt.compile_opencl_module(&src.source).unwrap();
        let kernel = module.create_kernel(&src.entry_symbol).unwrap();

        let input = det_vec_f32(batch * in_ch * in_h * in_w, 201, 0.8);
        let weight = det_vec_f32(out_ch * in_ch * 9, 202, 0.2);
        let bias = det_vec_f32(out_ch, 203, 0.1);
        let expected = reference_conv2d_fused_f64(
            &input, &weight, &bias, None, batch, in_ch, out_ch, in_h, in_w, 3, 2, 1, true,
        )
        .unwrap();

        let in_fsv = nchw_to_fsv16(&input, batch, in_ch, in_h, in_w).unwrap();
        let w_fsv = pack_weights_oihw_to_fsv16(&weight, out_ch, in_ch, 3).unwrap();
        let b_pad = pad_to_c16(&bias);
        let out_elems = batch * (out_ch / 16) * 16 * 16 * 16;

        let b_in = rt.alloc_host_u16(&to_f16(&in_fsv)).unwrap();
        let b_w = rt.alloc_host_u16(&to_f16(&w_fsv)).unwrap();
        let b_b = rt.alloc_host_u16(&to_f16(&b_pad)).unwrap();
        let b_out = rt.alloc_host(out_elems * 2).unwrap();

        let (gc, gs) = level_zero_dispatch_dims(&spec, batch as u32);
        imm.dispatch_sync(
            &kernel,
            &[
                LevelZeroArg::Buffer(&b_in),
                LevelZeroArg::Buffer(&b_w),
                LevelZeroArg::Buffer(&b_b),
                LevelZeroArg::Buffer(&b_out),
                LevelZeroArg::U32(batch as u32),
            ],
            gc,
            gs,
        )
        .unwrap();

        let got_fsv = from_f16(&b_out.read_u16(out_elems).unwrap());
        let got = fsv16_to_nchw(&got_fsv, batch, out_ch, 16, 16).unwrap();
        let err = max_abs_err(&got, &expected);
        eprintln!("  [L0] Conv2d3x3Fused F16 (6->32 s2): max_abs_err={err:.3e}");
        assert!(err < 3e-2, "L0 Conv2d3x3Fused F16 s2 max_abs_err={err}");
    }

    // 3. BilinearUpsampleAdd F16
    {
        let batch = 2usize;
        let (ch, in_h, in_w) = (48, 8, 8);
        let spec = VisionKernelSpec::BilinearUpsampleAdd {
            channels: ch,
            in_h,
            in_w,
            dtype: VisionDType::F16,
        };
        let src = emit_level_zero_vision(&spec, &nuc).unwrap();
        let module = rt.compile_opencl_module(&src.source).unwrap();
        let kernel = module.create_kernel(&src.entry_symbol).unwrap();

        let low = det_vec_f32(batch * ch * in_h * in_w, 301, 1.0);
        let lat = det_vec_f32(batch * ch * (in_h * 2) * (in_w * 2), 302, 1.0);
        let expected =
            reference_bilinear_upsample_add_f64(&low, &lat, batch, ch, in_h, in_w).unwrap();

        let low_fsv = nchw_to_fsv16(&low, batch, ch, in_h, in_w).unwrap();
        let lat_fsv = nchw_to_fsv16(&lat, batch, ch, in_h * 2, in_w * 2).unwrap();
        let b_low = rt.alloc_host_u16(&to_f16(&low_fsv)).unwrap();
        let b_lat = rt.alloc_host_u16(&to_f16(&lat_fsv)).unwrap();
        let b_out = rt.alloc_host(lat_fsv.len() * 2).unwrap();

        let (gc, gs) = level_zero_dispatch_dims(&spec, batch as u32);
        imm.dispatch_sync(
            &kernel,
            &[
                LevelZeroArg::Buffer(&b_low),
                LevelZeroArg::Buffer(&b_lat),
                LevelZeroArg::Buffer(&b_out),
                LevelZeroArg::U32(batch as u32),
            ],
            gc,
            gs,
        )
        .unwrap();

        let got_fsv = from_f16(&b_out.read_u16(lat_fsv.len()).unwrap());
        let got = fsv16_to_nchw(&got_fsv, batch, ch, in_h * 2, in_w * 2).unwrap();
        let err = max_abs_err(&got, &expected);
        eprintln!("  [L0] BilinearUpsampleAdd F16 (48 8->16): max_abs_err={err:.3e}");
        assert!(err < 5e-3, "L0 BilinearUpsampleAdd F16 max_abs_err={err}");
    }

    // 4. Dsnt2dSoftArgmax F16
    {
        let batch = 4usize;
        let (kp, h, w) = (4, 16, 16);
        let spec = VisionKernelSpec::Dsnt2dSoftArgmax {
            num_keypoints: kp,
            height: h,
            width: w,
            dtype: VisionDType::F16,
        };
        let src = emit_level_zero_vision(&spec, &nuc).unwrap();
        let module = rt.compile_opencl_module(&src.source).unwrap();
        let kernel = module.create_kernel(&src.entry_symbol).unwrap();

        let logits = det_vec_f32(batch * kp * h * w, 401, 2.5);
        let logits_f16_vals: Vec<f32> = logits
            .iter()
            .map(|&v| f16_bits_to_f32(f32_to_f16_bits(v)))
            .collect();
        let (exp_c, exp_v) =
            reference_dsnt2d_soft_argmax_f64(&logits_f16_vals, batch, kp, h, w).unwrap();

        let logits_fsv = nchw_to_fsv16(&logits_f16_vals, batch, kp, h, w).unwrap();
        let b_in = rt.alloc_host_u16(&to_f16(&logits_fsv)).unwrap();
        let b_c = rt.alloc_host(exp_c.len() * 4).unwrap();
        let b_v = rt.alloc_host(exp_v.len() * 4).unwrap();

        let (gc, gs) = level_zero_dispatch_dims(&spec, batch as u32);
        imm.dispatch_sync(
            &kernel,
            &[
                LevelZeroArg::Buffer(&b_in),
                LevelZeroArg::Buffer(&b_c),
                LevelZeroArg::Buffer(&b_v),
                LevelZeroArg::U32(batch as u32),
            ],
            gc,
            gs,
        )
        .unwrap();

        let got_c = b_c.read_f32(exp_c.len()).unwrap();
        let got_v = b_v.read_f32(exp_v.len()).unwrap();
        let err_c = max_abs_err(&got_c, &exp_c);
        let err_v = max_abs_err(&got_v, &exp_v);
        eprintln!(
            "  [L0] Dsnt2dSoftArgmax F16 (K=4): corners_err={err_c:.3e}, var_err={err_v:.3e}"
        );
        assert!(err_c < 1e-5, "L0 DSNT corners err={err_c}");
        assert!(err_v < 1e-5, "L0 DSNT var err={err_v}");
    }

    // 5. WarpProjectiveCrop F16
    {
        let batch = 2usize;
        let (src_w, src_h) = (160usize, 120usize);
        let src_stride = src_w * 3;
        let (out_h, out_w) = (64usize, 64usize);
        let spec = VisionKernelSpec::WarpProjectiveCrop {
            out_h,
            out_w,
            dtype: VisionDType::F16,
        };
        let src = emit_level_zero_vision(&spec, &nuc).unwrap();
        let module = rt.compile_opencl_module(&src.source).unwrap();
        let kernel = module.create_kernel(&src.entry_symbol).unwrap();

        let frame_t: Vec<u8> = (0..src_h * src_stride)
            .map(|i| ((i * 37 + 13) & 0xff) as u8)
            .collect();
        let frame_prev: Vec<u8> = (0..src_h * src_stride)
            .map(|i| ((i * 53 + 71) & 0xff) as u8)
            .collect();
        let h_inv: Vec<f32> = vec![
            1.4, 0.05, 18.0, -0.04, 1.3, 12.0, 0.0002, -0.0001, 1.0, 1.4, 0.05, 20.0, -0.04, 1.3,
            13.0, 0.0002, -0.0001, 1.0, 1.1, -0.03, 55.0, 0.02, 1.15, 25.0, -0.0001, 0.0002, 1.0,
            1.1, -0.03, 53.0, 0.02, 1.15, 24.0, -0.0001, 0.0002, 1.0,
        ];
        let expected = reference_warp_projective_crop_f64(
            &frame_t,
            &frame_prev,
            &h_inv,
            batch,
            src_w,
            src_h,
            src_stride,
            out_h,
            out_w,
        )
        .unwrap();

        let out_elems = batch * out_h * out_w * 16;
        let b_ft = rt.alloc_host_bytes(&frame_t).unwrap();
        let b_fp = rt.alloc_host_bytes(&frame_prev).unwrap();
        let b_h = rt.alloc_host_f32(&h_inv).unwrap();
        let b_out = rt.alloc_host(out_elems * 2).unwrap();

        let (gc, gs) = level_zero_dispatch_dims(&spec, batch as u32);
        imm.dispatch_sync(
            &kernel,
            &[
                LevelZeroArg::Buffer(&b_ft),
                LevelZeroArg::Buffer(&b_fp),
                LevelZeroArg::Buffer(&b_h),
                LevelZeroArg::Buffer(&b_out),
                LevelZeroArg::U32(batch as u32),
                LevelZeroArg::U32(src_w as u32),
                LevelZeroArg::U32(src_h as u32),
                LevelZeroArg::U32(src_stride as u32),
            ],
            gc,
            gs,
        )
        .unwrap();

        let got_fsv = from_f16(&b_out.read_u16(out_elems).unwrap());
        let got = fsv16_to_nchw(&got_fsv, batch, 6, out_h, out_w).unwrap();
        let err = max_abs_err(&got, &expected);
        eprintln!("  [L0] WarpProjectiveCrop F16 (64x64): max_abs_err={err:.3e}");
        assert!(err < 3e-3, "L0 WarpProjectiveCrop F16 max_abs_err={err}");
    }

    // 6. GapGmpMlp F16
    {
        let batch = 2usize;
        let (in_ch, h, w, hidden, out_dim) = (96, 4, 4, 96, 15);
        let spec = VisionKernelSpec::GapGmpMlp {
            in_ch,
            height: h,
            width: w,
            hidden,
            out_dim,
            dtype: VisionDType::F16,
        };
        let src = emit_level_zero_vision(&spec, &nuc).unwrap();
        let module = rt.compile_opencl_module(&src.source).unwrap();
        let kernel = module.create_kernel(&src.entry_symbol).unwrap();

        let input = det_vec_f32(batch * in_ch * h * w, 501, 0.8);
        let w1 = det_vec_f32(hidden * (in_ch * 2), 502, 0.12);
        let b1 = det_vec_f32(hidden, 503, 0.05);
        let w2 = det_vec_f32(out_dim * hidden, 504, 0.12);
        let b2 = det_vec_f32(out_dim, 505, 0.05);
        let expected = reference_gap_gmp_mlp_f64(
            &input, &w1, &b1, &w2, &b2, batch, in_ch, h, w, hidden, out_dim,
        )
        .unwrap();

        let in_fsv = nchw_to_fsv16(&input, batch, in_ch, h, w).unwrap();
        let b_in = rt.alloc_host_u16(&to_f16(&in_fsv)).unwrap();
        let b_w1 = rt.alloc_host_u16(&to_f16(&w1)).unwrap();
        let b_b1 = rt.alloc_host_u16(&to_f16(&b1)).unwrap();
        let b_w2 = rt.alloc_host_u16(&to_f16(&w2)).unwrap();
        let b_b2 = rt.alloc_host_u16(&to_f16(&b2)).unwrap();
        let b_out = rt.alloc_host(expected.len() * 4).unwrap();

        let (gc, gs) = level_zero_dispatch_dims(&spec, batch as u32);
        imm.dispatch_sync(
            &kernel,
            &[
                LevelZeroArg::Buffer(&b_in),
                LevelZeroArg::Buffer(&b_w1),
                LevelZeroArg::Buffer(&b_b1),
                LevelZeroArg::Buffer(&b_w2),
                LevelZeroArg::Buffer(&b_b2),
                LevelZeroArg::Buffer(&b_out),
                LevelZeroArg::U32(batch as u32),
            ],
            gc,
            gs,
        )
        .unwrap();

        let got = b_out.read_f32(expected.len()).unwrap();
        let err = max_abs_err(&got, &expected);
        eprintln!("  [L0] GapGmpMlp F16 (96->96->15): max_abs_err={err:.3e}");
        assert!(err < 1.5e-2, "L0 GapGmpMlp F16 max_abs_err={err}");
    }

    // 7. BgrToNv12 bit-exact + pre-recorded LevelZeroGraph with GPU timestamps
    {
        let (width, height) = (128usize, 64usize);
        let bgr_stride = width * 3;
        let nv12_stride = width;
        let spec = VisionKernelSpec::BgrToNv12 { width, height };
        let src = emit_level_zero_vision(&spec, &nuc).unwrap();
        let module = rt.compile_opencl_module(&src.source).unwrap();
        let kernel = module.create_kernel(&src.entry_symbol).unwrap();

        let bgr: Vec<u8> = (0..height * bgr_stride)
            .map(|i| ((i * 29 + 17) & 0xff) as u8)
            .collect();
        let (exp_y, exp_uv) =
            reference_bgr_to_nv12_f64(&bgr, width, height, bgr_stride, nv12_stride).unwrap();

        let b_bgr = rt.alloc_host_bytes(&bgr).unwrap();
        let b_y = rt.alloc_host(exp_y.len()).unwrap();
        let b_uv = rt.alloc_host(exp_uv.len()).unwrap();

        let (gc, gs) = level_zero_dispatch_dims(&spec, 1);
        let mut gb = rt.begin_graph(true).expect("begin_graph");
        gb.add_dispatch(
            &kernel,
            &[
                LevelZeroArg::Buffer(&b_bgr),
                LevelZeroArg::Buffer(&b_y),
                LevelZeroArg::Buffer(&b_uv),
                LevelZeroArg::U32(width as u32),
                LevelZeroArg::U32(height as u32),
                LevelZeroArg::U32(bgr_stride as u32),
                LevelZeroArg::U32(nv12_stride as u32),
            ],
            gc,
            gs,
        )
        .unwrap();
        gb.add_barrier().unwrap();
        let mut graph = gb.finish().expect("finish LevelZeroGraph");
        assert_eq!(graph.dispatch_count(), 1);

        let gpu_ns_1 = graph
            .replay_timed_gpu_ns()
            .expect("replay_timed_gpu_ns #1")
            .expect("timestamp enabled");
        let gpu_ns_2 = graph
            .replay_timed_gpu_ns()
            .expect("replay_timed_gpu_ns #2")
            .expect("timestamp enabled");
        assert!(
            gpu_ns_1 > 0 && gpu_ns_2 > 0,
            "expected non-zero GPU timestamps"
        );

        let got_y = b_y.read_bytes(exp_y.len()).unwrap();
        let got_uv = b_uv.read_bytes(exp_uv.len()).unwrap();
        let max_y = got_y
            .iter()
            .zip(&exp_y)
            .map(|(&a, &b)| a.abs_diff(b))
            .max()
            .unwrap_or(0);
        let max_uv = got_uv
            .iter()
            .zip(&exp_uv)
            .map(|(&a, &b)| a.abs_diff(b))
            .max()
            .unwrap_or(0);
        eprintln!(
            "  [L0] BgrToNv12 128x64 (LevelZeroGraph): max_diff=Y:{max_y},UV:{max_uv}, gpu_ns={gpu_ns_1}/{gpu_ns_2}"
        );
        assert_eq!(max_y, 0, "L0 BgrToNv12 Y mismatch");
        assert_eq!(max_uv, 0, "L0 BgrToNv12 UV mismatch");
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    clippy::similar_names,
    reason = "live Level Zero parity suite covering all new large-CNN / YOLO ops and hardware dp4a INT8"
)]
fn vision_level_zero_large_cnn_and_dp4a_parity_live_when_available() {
    let nuc = TargetSpec::from_preset("nuc-iris-xe").expect("nuc-iris-xe preset");
    if !LevelZeroRuntime::is_available() || find_opencl_spirv_compiler().is_none() {
        eprintln!("skipping live Level Zero large-CNN parity test: GPU/toolchain unavailable");
        return;
    }
    let rt = LevelZeroRuntime::new().expect("LevelZeroRuntime::new");
    let mut imm = rt.create_immediate_list().expect("immediate list");

    // 1. Direct NCHW FP32 -> fsv16 FP16 stem Conv3x3 s=2 (3->16 32x32->16x16 SiLU)
    {
        let (ic, oc, ih, iw) = (3, 16, 32, 32);
        let spec = L0VisionSpec::Conv2dFused {
            in_ch: ic,
            out_ch: oc,
            in_h: ih,
            in_w: iw,
            kernel_size: 3,
            stride: 2,
            pad: 1,
            activation: L0Activation::SiLU,
            residual: L0ResidualMode::None,
            in_nchw_f32: true,
            dtype: VisionDType::F16,
            accumulate_f32: true,
        };
        let src = emit_level_zero_cnn(&spec, &nuc).unwrap();
        let k = rt
            .compile_opencl_module(&src.source)
            .unwrap()
            .create_kernel(&src.entry_symbol)
            .unwrap();
        let input = det_vec_f32(ic * ih * iw, 1001, 0.9);
        let weight = det_vec_f32(oc * ic * 9, 1002, 0.25);
        let bias = det_vec_f32(oc, 1003, 0.1);
        let expected = reference_conv2d_l0_f64(
            &input,
            &weight,
            &bias,
            None,
            ic,
            oc,
            ih,
            iw,
            3,
            2,
            1,
            L0Activation::SiLU,
            L0ResidualMode::None,
        )
        .unwrap();
        let w_osv = pack_weights_oihw_to_osv16_isv16(&weight, oc, ic, 3).unwrap();
        let b_in = rt.alloc_host_f32(&input).unwrap();
        let b_w = rt.alloc_host_u16(&to_f16(&w_osv)).unwrap();
        let b_b = rt.alloc_host_u16(&to_f16(&pad_to_c16(&bias))).unwrap();
        let b_out = rt.alloc_host(16 * 16 * 16 * 2).unwrap();
        let (gc, gs) = level_zero_cnn_dispatch_dims(&spec);
        imm.dispatch_sync(
            &k,
            &[
                LevelZeroArg::Buffer(&b_in),
                LevelZeroArg::Buffer(&b_w),
                LevelZeroArg::Buffer(&b_b),
                LevelZeroArg::Buffer(&b_out),
            ],
            gc,
            gs,
        )
        .unwrap();
        let got_fsv = from_f16(&b_out.read_u16(16 * 16 * 16).unwrap());
        let got = fsv16_to_nchw(&got_fsv, 1, oc, 16, 16).unwrap();
        let err = max_abs_err(&got, &expected);
        eprintln!("  [L0 CNN] Stem NCHW->fsv16 (3->16 s2 SiLU): max_abs_err={err:.3e}");
        assert!(err < 1e-2, "Stem max_abs_err={err}");
    }

    // 2. Conv1x1 OC_BLK=32 OW_BLK=8 (64->64 16x16 SiLU + PostAct residual) via BufferOffset
    {
        let (ic, oc, ih, iw) = (64, 64, 16, 16);
        let spec = L0VisionSpec::Conv2dFused {
            in_ch: ic,
            out_ch: oc,
            in_h: ih,
            in_w: iw,
            kernel_size: 1,
            stride: 1,
            pad: 0,
            activation: L0Activation::SiLU,
            residual: L0ResidualMode::PostAct,
            in_nchw_f32: false,
            dtype: VisionDType::F16,
            accumulate_f32: false,
        };
        let src = emit_level_zero_cnn(&spec, &nuc).unwrap();
        let k = rt
            .compile_opencl_module(&src.source)
            .unwrap()
            .create_kernel(&src.entry_symbol)
            .unwrap();
        let input = det_vec_f32(ic * ih * iw, 1101, 0.5);
        let weight = det_vec_f32(oc * ic, 1102, 0.15);
        let bias = det_vec_f32(oc, 1103, 0.05);
        let res = det_vec_f32(oc * ih * iw, 1104, 0.4);
        let expected = reference_conv2d_l0_f64(
            &input,
            &weight,
            &bias,
            Some(&res),
            ic,
            oc,
            ih,
            iw,
            1,
            1,
            0,
            L0Activation::SiLU,
            L0ResidualMode::PostAct,
        )
        .unwrap();
        let in_fsv = nchw_to_fsv16(&input, 1, ic, ih, iw).unwrap();
        let res_fsv = nchw_to_fsv16(&res, 1, oc, ih, iw).unwrap();
        let w_osv = pack_weights_oihw_to_osv16_isv16(&weight, oc, ic, 1).unwrap();
        // Pack input, residual, and output inside one static USM arena via BufferOffset!
        let slice_bytes = in_fsv.len() * 2;
        let mut arena = rt.alloc_host(slice_bytes * 3).unwrap();
        let in_u16 = to_f16(&in_fsv);
        let res_u16 = to_f16(&res_fsv);
        for (i, &u) in in_u16.iter().enumerate() {
            arena.as_mut_slice()[i * 2..i * 2 + 2].copy_from_slice(&u.to_le_bytes());
        }
        for (i, &u) in res_u16.iter().enumerate() {
            let off = slice_bytes + i * 2;
            arena.as_mut_slice()[off..off + 2].copy_from_slice(&u.to_le_bytes());
        }
        let b_w = rt.alloc_host_u16(&to_f16(&w_osv)).unwrap();
        let b_b = rt.alloc_host_u16(&to_f16(&pad_to_c16(&bias))).unwrap();
        let (gc, gs) = level_zero_cnn_dispatch_dims(&spec);
        imm.dispatch_sync(
            &k,
            &[
                LevelZeroArg::BufferOffset(&arena, 0),
                LevelZeroArg::Buffer(&b_w),
                LevelZeroArg::Buffer(&b_b),
                LevelZeroArg::BufferOffset(&arena, slice_bytes),
                LevelZeroArg::BufferOffset(&arena, slice_bytes * 2),
            ],
            gc,
            gs,
        )
        .unwrap();
        let out_slice = &arena.as_slice()[slice_bytes * 2..slice_bytes * 3];
        let got_u16: Vec<u16> = out_slice
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| u16::from_le_bytes(c))
            .collect();
        let got = fsv16_to_nchw(&from_f16(&got_u16), 1, oc, ih, iw).unwrap();
        let err = max_abs_err(&got, &expected);
        eprintln!("  [L0 CNN] Conv1x1 OC32+PostAct+Arena (64->64 16x16): max_abs_err={err:.3e}");
        assert!(err < 2e-2, "Conv1x1 OC32 max_abs_err={err}");
    }

    // 3. DepthwiseConv3x3Fused F16 (64ch 16x16 SiLU)
    {
        let (ch, h, w) = (64, 16, 16);
        let spec = L0VisionSpec::DepthwiseConv3x3Fused {
            channels: ch,
            in_h: h,
            in_w: w,
            activation: L0Activation::SiLU,
            residual: L0ResidualMode::None,
            dtype: VisionDType::F16,
        };
        let src = emit_level_zero_cnn(&spec, &nuc).unwrap();
        let k = rt
            .compile_opencl_module(&src.source)
            .unwrap()
            .create_kernel(&src.entry_symbol)
            .unwrap();
        let input = det_vec_f32(ch * h * w, 1201, 0.7);
        let weight = det_vec_f32(ch * 9, 1202, 0.25);
        let bias = det_vec_f32(ch, 1203, 0.1);
        let expected = reference_dwconv3x3_f64(
            &input,
            &weight,
            &bias,
            None,
            ch,
            h,
            w,
            L0Activation::SiLU,
            L0ResidualMode::None,
        )
        .unwrap();
        let in_fsv = nchw_to_fsv16(&input, 1, ch, h, w).unwrap();
        let w_fsv = pack_weights_dw3x3_to_fsv16(&weight, ch).unwrap();
        let b_in = rt.alloc_host_u16(&to_f16(&in_fsv)).unwrap();
        let b_w = rt.alloc_host_u16(&to_f16(&w_fsv)).unwrap();
        let b_b = rt.alloc_host_u16(&to_f16(&pad_to_c16(&bias))).unwrap();
        let b_out = rt.alloc_host(in_fsv.len() * 2).unwrap();
        let (gc, gs) = level_zero_cnn_dispatch_dims(&spec);
        imm.dispatch_sync(
            &k,
            &[
                LevelZeroArg::Buffer(&b_in),
                LevelZeroArg::Buffer(&b_w),
                LevelZeroArg::Buffer(&b_b),
                LevelZeroArg::Buffer(&b_out),
            ],
            gc,
            gs,
        )
        .unwrap();
        let got = fsv16_to_nchw(
            &from_f16(&b_out.read_u16(in_fsv.len()).unwrap()),
            1,
            ch,
            h,
            w,
        )
        .unwrap();
        let err = max_abs_err(&got, &expected);
        eprintln!("  [L0 CNN] DWConv3x3 F16 (64 16x16 SiLU): max_abs_err={err:.3e}");
        assert!(err < 1e-2, "DWConv3x3 max_abs_err={err}");
    }

    // 4. SppfMaxPool5x5Fused F16 (128ch 20x20 -> 512ch 20x20 in-place)
    {
        let (ch, h, w) = (128, 20, 20);
        let spec = L0VisionSpec::SppfMaxPool5x5Fused {
            channels: ch,
            height: h,
            width: w,
            dtype: VisionDType::F16,
        };
        let src = emit_level_zero_cnn(&spec, &nuc).unwrap();
        let k = rt
            .compile_opencl_module(&src.source)
            .unwrap()
            .create_kernel(&src.entry_symbol)
            .unwrap();
        let input: Vec<f32> = det_vec_f32(ch * h * w, 1301, 2.0)
            .into_iter()
            .map(|v| f16_bits_to_f32(f32_to_f16_bits(v)))
            .collect();
        let expected = reference_sppf_maxpool5x5_f64(&input, ch, h, w).unwrap();
        let in_fsv = nchw_to_fsv16(&input, 1, ch, h, w).unwrap();
        let total_elems = in_fsv.len() * 4;
        let mut buf = rt.alloc_host(total_elems * 2).unwrap();
        buf.write_u16(&to_f16(&in_fsv)).unwrap();
        let (gc, gs) = level_zero_cnn_dispatch_dims(&spec);
        imm.dispatch_sync(&k, &[LevelZeroArg::Buffer(&buf)], gc, gs)
            .unwrap();
        let got_fsv = from_f16(&buf.read_u16(total_elems).unwrap());
        let got = fsv16_to_nchw(&got_fsv, 1, ch * 4, h, w).unwrap();
        let err = max_abs_err(&got, &expected);
        eprintln!("  [L0 CNN] SppfMaxPool5x5Fused F16 (128->512 20x20): max_abs_err={err:.3e}");
        assert!(err < 1e-5, "SPPF exact maxpool mismatch err={err}");
    }

    // 5. SpatialSelfAttentionPeFused F16 (C2PSA 2 heads, qk=32, v=64, 20x20)
    {
        let (heads, dqk, dv, h, w) = (2, 32, 64, 20, 20);
        let qkv_ch = heads * (dqk * 2 + dv);
        let out_ch = heads * dv;
        let spec = L0VisionSpec::SpatialSelfAttentionPeFused {
            num_heads: heads,
            dim_qk: dqk,
            dim_v: dv,
            height: h,
            width: w,
            dtype: VisionDType::F16,
        };
        let src = emit_level_zero_cnn(&spec, &nuc).unwrap();
        let k = rt
            .compile_opencl_module(&src.source)
            .unwrap()
            .create_kernel(&src.entry_symbol)
            .unwrap();
        let qkv = det_vec_f32(qkv_ch * h * w, 1401, 0.6);
        let pe_w = det_vec_f32(out_ch * 9, 1402, 0.2);
        let pe_b = det_vec_f32(out_ch, 1403, 0.05);
        let expected =
            reference_c2psa_attn_pe_f64(&qkv, &pe_w, &pe_b, heads, dqk, dv, h, w).unwrap();
        let qkv_fsv = nchw_to_fsv16(&qkv, 1, qkv_ch, h, w).unwrap();
        let pew_fsv = pack_weights_dw3x3_to_fsv16(&pe_w, out_ch).unwrap();
        let b_qkv = rt.alloc_host_u16(&to_f16(&qkv_fsv)).unwrap();
        let b_pw = rt.alloc_host_u16(&to_f16(&pew_fsv)).unwrap();
        let b_pb = rt.alloc_host_u16(&to_f16(&pad_to_c16(&pe_b))).unwrap();
        let b_out = rt.alloc_host(out_ch * h * w * 2).unwrap();
        let (gc, gs) = level_zero_cnn_dispatch_dims(&spec);
        imm.dispatch_sync(
            &k,
            &[
                LevelZeroArg::Buffer(&b_qkv),
                LevelZeroArg::Buffer(&b_pw),
                LevelZeroArg::Buffer(&b_pb),
                LevelZeroArg::Buffer(&b_out),
            ],
            gc,
            gs,
        )
        .unwrap();
        let got = fsv16_to_nchw(
            &from_f16(&b_out.read_u16(out_ch * h * w).unwrap()),
            1,
            out_ch,
            h,
            w,
        )
        .unwrap();
        let err = max_abs_err(&got, &expected);
        eprintln!("  [L0 CNN] C2PSA SpatialSelfAttention+PE F16 (20x20): max_abs_err={err:.3e}");
        assert!(err < 1e-2, "C2PSA max_abs_err={err}");
    }

    // 6. Hardware Gen12.2 dp4a INT8 Conv3x3 s=1 (64->32 16x16 SiLU)
    {
        let (ic, oc, ih, iw) = (64, 32, 16, 16);
        let spec = L0VisionSpec::Conv2dDp4aInt8 {
            in_ch: ic,
            out_ch: oc,
            in_h: ih,
            in_w: iw,
            kernel_size: 3,
            stride: 1,
            pad: 1,
            activation: L0Activation::SiLU,
        };
        let src = emit_level_zero_cnn(&spec, &nuc).unwrap();
        let k = rt
            .compile_opencl_module(&src.source)
            .unwrap()
            .create_kernel(&src.entry_symbol)
            .unwrap();
        let x_i8: Vec<i8> = (0..ic * ih * iw)
            .map(|i| ((i.wrapping_mul(29) % 15) as i8) - 7)
            .collect();
        let w_i8: Vec<i8> = (0..oc * ic * 9)
            .map(|i| ((i.wrapping_mul(13) % 11) as i8) - 5)
            .collect();
        let sc: Vec<f32> = (0..oc).map(|c| 0.0004 + (c as f32) * 0.00002).collect();
        let bias = det_vec_f32(oc, 1503, 0.1);
        let expected = reference_conv2d_dp4a_i8_f64(
            &x_i8,
            &w_i8,
            &sc,
            &bias,
            ic,
            oc,
            ih,
            iw,
            3,
            1,
            1,
            L0Activation::SiLU,
        )
        .unwrap();
        let x_p = pack_nchw_i8_to_dp4a_isv64(&x_i8, ic, ih, iw).unwrap();
        let w_p = pack_weights_oihw_to_dp4a_osv16_isv64(&w_i8, oc, ic, 3).unwrap();
        let b_in = rt.alloc_host_u32(&x_p).unwrap();
        let b_w = rt.alloc_host_u32(&w_p).unwrap();
        let b_sc = rt.alloc_host_f32(&sc).unwrap();
        let b_b = rt.alloc_host_f32(&bias).unwrap();
        let b_out = rt.alloc_host(oc * ih * iw * 2).unwrap();
        let (gc, gs) = level_zero_cnn_dispatch_dims(&spec);
        imm.dispatch_sync(
            &k,
            &[
                LevelZeroArg::Buffer(&b_in),
                LevelZeroArg::Buffer(&b_w),
                LevelZeroArg::Buffer(&b_sc),
                LevelZeroArg::Buffer(&b_b),
                LevelZeroArg::Buffer(&b_out),
            ],
            gc,
            gs,
        )
        .unwrap();
        let got = fsv16_to_nchw(
            &from_f16(&b_out.read_u16(oc * ih * iw).unwrap()),
            1,
            oc,
            ih,
            iw,
        )
        .unwrap();
        let err = max_abs_err(&got, &expected);
        eprintln!(
            "  [L0 CNN] Hardware dp4a INT8 Conv3x3 (64->32 16x16 SiLU): max_abs_err={err:.3e}"
        );
        assert!(err < 1e-2, "dp4a INT8 Conv3x3 max_abs_err={err}");
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end live verification of BgrToNv12L0Session and KeypointRefinerL0Session on real ONNX models"
)]
fn vision_level_zero_sessions_real_onnx_live_when_available() {
    use std::path::PathBuf;

    use laminar_vision::{BgrToNv12L0Session, KeypointRefinerL0Config, KeypointRefinerL0Session};

    if !LevelZeroRuntime::is_available() || find_opencl_spirv_compiler().is_none() {
        eprintln!("skipping live Level Zero session test: Level Zero or compiler unavailable");
        return;
    }

    // 1. BgrToNv12L0Session at production 1440x1080 resolution (bit-exact Y:0, UV:0).
    {
        let (w, h) = (1440usize, 1080usize);
        let mut sess = BgrToNv12L0Session::new(w, h).expect("BgrToNv12L0Session 1440x1080");
        let bgr: Vec<u8> = (0..w * h * 3)
            .map(|i| ((i.wrapping_mul(53) ^ (i >> 5)) & 0xff) as u8)
            .collect();
        let (y, uv) = sess.convert(&bgr).expect("BgrToNv12 convert 1440x1080");
        let (ref_y, ref_uv) =
            reference_bgr_to_nv12_f64(&bgr, w, h, w * 3, w).expect("ref nv12 1440x1080");
        let max_y = y
            .iter()
            .zip(&ref_y)
            .map(|(&a, &b)| a.abs_diff(b))
            .max()
            .unwrap_or(0);
        let max_uv = uv
            .iter()
            .zip(&ref_uv)
            .map(|(&a, &b)| a.abs_diff(b))
            .max()
            .unwrap_or(0);
        let diff_y_cnt = y.iter().zip(&ref_y).filter(|(a, b)| a != b).count();
        eprintln!(
            "  [L0 Session] BgrToNv12 1440x1080: max_y={max_y} ({diff_y_cnt}/{} px @ +/-1 LSB), max_uv={max_uv}",
            y.len()
        );
        assert!(max_y <= 1, "Y plane max diff {max_y}");
        assert!(max_uv <= 1, "UV plane max diff {max_uv}");
    }

    // 2. Real trained PatchKeypointNet ONNX models (standard and/or MaskedPool when provided).
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(paths) = std::env::var("LAMINAR_KEYPOINT_ONNX") {
        for p in paths.split(':').filter(|s| !s.is_empty()) {
            candidates.push(PathBuf::from(p));
        }
    }

    let rt = LevelZeroRuntime::new().expect("LevelZeroRuntime::new");
    let (fw, fh) = (1440usize, 1080usize);
    let frame_t: Vec<u8> = (0..fw * fh * 3)
        .map(|i| ((i.wrapping_mul(19) ^ (i >> 4)) & 0xff) as u8)
        .collect();
    let frame_p: Vec<u8> = (0..fw * fh * 3)
        .map(|i| ((i.wrapping_mul(23) ^ (i >> 3)) & 0xff) as u8)
        .collect();
    let hs: [[f32; 9]; 4] = [
        [2.0, 0.0, 400.0, 0.0, 2.0, 300.0, 0.0, 0.0, 1.0],
        [1.5, 0.0, 620.0, 0.0, 1.5, 420.0, 0.0, 0.0, 1.0],
        [1.0, 0.0, 200.0, 0.0, 1.0, 180.0, 0.0, 0.0, 1.0],
        [2.5, 0.0, 800.0, 0.0, 2.5, 500.0, 0.0, 0.0, 1.0],
    ];

    for path in candidates {
        if !path.is_file() {
            continue;
        }
        let cfg_f32 = KeypointRefinerL0Config {
            frame_width: fw,
            frame_height: fh,
            max_batch: Some(4),
            dtype: VisionDType::F32,
            accumulate_f32: true,
            enable_nv12: true,
            enable_timestamps: true,
        };
        let cfg_f16 = KeypointRefinerL0Config {
            dtype: VisionDType::F16,
            accumulate_f32: false,
            ..cfg_f32
        };

        let mut sess_f32 =
            KeypointRefinerL0Session::from_onnx_file_with_runtime(rt.clone(), &path, cfg_f32)
                .expect("KeypointRefinerL0Session F32");
        let mut sess_f16 =
            KeypointRefinerL0Session::from_onnx_file_with_runtime(rt.clone(), &path, cfg_f16)
                .expect("KeypointRefinerL0Session F16");

        let out32 = sess_f32
            .infer_frame(&frame_t, &frame_p, &hs, true)
            .expect("infer_frame F32");
        let out16 = sess_f16
            .infer_frame(&frame_t, &frame_p, &hs, true)
            .expect("infer_frame F16");

        let mut max_c = 0.0_f32;
        let mut max_v = 0.0_f32;
        let mut max_s = 0.0_f32;
        for k in 0..4 {
            for j in 0..4 {
                for d in 0..2 {
                    max_c = max_c.max((out32.corners[k][j][d] - out16.corners[k][j][d]).abs());
                    max_v = max_v.max((out32.var[k][j][d] - out16.var[k][j][d]).abs());
                }
            }
            for (a, b) in out32.sem[k].iter().zip(&out16.sem[k]) {
                max_s = max_s.max((a - b).abs());
            }
        }
        let (y16, uv16) = out16.nv12.expect("fused nv12 present");
        let (y32, uv32) = out32.nv12.expect("fused nv12 present");
        assert_eq!(y16, y32, "fused NV12 Y plane differs");
        assert_eq!(uv16, uv32, "fused NV12 UV plane differs");
        let gpu_ms = out16.gpu_ns.unwrap_or(0) as f64 * 1e-6;

        eprintln!(
            "  [L0 Session] {} ({:?}, {} convs, {}+nv12 dispatches, arena={}B): F16 vs F32 max_err(corners={:.4e} [{:.3}px], var={:.4e}, sem={:.4e}) gpu_f16={:.3}ms",
            path.display(),
            sess_f16.stats().sem_head,
            sess_f16.stats().conv_layers,
            sess_f16.stats().total_dispatches_with_nv12,
            sess_f16.stats().arena_bytes,
            max_c,
            max_c * 64.0,
            max_v,
            max_s,
            gpu_ms,
        );
        assert!(max_c < 2e-2, "F16 vs F32 corner error too large: {max_c}");
        assert!(max_s < 0.25, "F16 vs F32 sem error too large: {max_s}");
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    clippy::similar_names,
    reason = "end-to-end live Level Zero parity test for Bayer warp, Bayer stem, FpnPeakExtract, and DMA-BUF"
)]
fn vision_level_zero_bayer_peak_extract_and_dmabuf_live_when_available() {
    if !LevelZeroRuntime::is_available() || find_opencl_spirv_compiler().is_none() {
        return;
    }
    let rt = LevelZeroRuntime::new().expect("LevelZeroRuntime::new");
    let mut imm = rt.create_immediate_list().expect("immediate list");
    let nuc = TargetSpec::from_preset("nuc-iris-xe").expect("nuc-iris-xe");

    // 1. WarpProjectiveCropBayerRg8 vs WarpProjectiveCrop(reference_bayer_rg8_to_bgr)
    {
        let (src_w, src_h, out_p, batch) = (160usize, 120usize, 64usize, 4usize);
        let bayer_t: Vec<u8> = (0..src_w * src_h)
            .map(|i| ((i.wrapping_mul(37) ^ (i >> 3)) & 0xff) as u8)
            .collect();
        let bayer_p: Vec<u8> = (0..src_w * src_h)
            .map(|i| ((i.wrapping_mul(53) ^ (i >> 2)) & 0xff) as u8)
            .collect();
        let bgr_t = reference_bayer_rg8_to_bgr(&bayer_t, src_w, src_h);
        let bgr_p = reference_bayer_rg8_to_bgr(&bayer_p, src_w, src_h);
        let h_invs: Vec<f32> = (0..batch)
            .flat_map(|k| {
                let ox = 20.0 + (k as f32) * 12.0;
                let oy = 15.0 + (k as f32) * 8.0;
                let s = 1.25_f32;
                [
                    s, 0.0, ox, 0.0, s, oy, 0.0, 0.0, 1.0, s, 0.0, ox, 0.0, s, oy, 0.0, 0.0, 1.0,
                ]
            })
            .collect();

        let bayer_em =
            emit_l0_warp_projective_crop_bayer_rg8(out_p, out_p, VisionDType::F32, &nuc).unwrap();
        let bgr_spec = VisionKernelSpec::WarpProjectiveCrop {
            out_h: out_p,
            out_w: out_p,
            dtype: VisionDType::F32,
        };
        let bgr_em = emit_level_zero_vision(&bgr_spec, &nuc).unwrap();
        let k_bayer = rt
            .compile_opencl_module(&bayer_em.source)
            .unwrap()
            .create_kernel(&bayer_em.entry_symbol)
            .unwrap();
        let k_bgr = rt
            .compile_opencl_module(&bgr_em.source)
            .unwrap()
            .create_kernel(&bgr_em.entry_symbol)
            .unwrap();

        let b_bt = rt.alloc_host_bytes(&bayer_t).unwrap();
        let b_bp = rt.alloc_host_bytes(&bayer_p).unwrap();
        let b_gt = rt.alloc_host_bytes(&bgr_t).unwrap();
        let b_gp = rt.alloc_host_bytes(&bgr_p).unwrap();
        let b_h = rt.alloc_host_f32(&h_invs).unwrap();
        let out_elems = batch * out_p * out_p * 16;
        let out_bayer = rt.alloc_host(out_elems * 4).unwrap();
        let out_bgr = rt.alloc_host(out_elems * 4).unwrap();

        let (gc, gs) = l0_warp_projective_crop_bayer_rg8_dispatch_dims(out_p, out_p, batch as u32);
        imm.dispatch_sync(
            &k_bayer,
            &[
                LevelZeroArg::Buffer(&b_bt),
                LevelZeroArg::Buffer(&b_bp),
                LevelZeroArg::Buffer(&b_h),
                LevelZeroArg::Buffer(&out_bayer),
                LevelZeroArg::U32(batch as u32),
                LevelZeroArg::U32(src_w as u32),
                LevelZeroArg::U32(src_h as u32),
                LevelZeroArg::U32(src_w as u32),
            ],
            gc,
            gs,
        )
        .unwrap();
        imm.dispatch_sync(
            &k_bgr,
            &[
                LevelZeroArg::Buffer(&b_gt),
                LevelZeroArg::Buffer(&b_gp),
                LevelZeroArg::Buffer(&b_h),
                LevelZeroArg::Buffer(&out_bgr),
                LevelZeroArg::U32(batch as u32),
                LevelZeroArg::U32(src_w as u32),
                LevelZeroArg::U32(src_h as u32),
                LevelZeroArg::U32((src_w * 3) as u32),
            ],
            gc,
            gs,
        )
        .unwrap();

        let got_bayer = out_bayer.read_f32(out_elems).unwrap();
        let got_bgr = out_bgr.read_f32(out_elems).unwrap();
        let err = max_abs_err(&got_bayer, &got_bgr);
        eprintln!("  [L0] WarpProjectiveCropBayerRg8 vs BGR: max_abs_err={err:.3e}");
        assert!(err < 1e-6, "Bayer warp vs BGR warp err={err}");
    }

    // 2. BayerRg8LetterboxStem vs BgrLetterboxStem(reference_bayer_rg8_to_bgr)
    for (ksize, stride, out_ch, dst_h, dst_w) in [(3, 2, 16, 64, 96), (6, 4, 32, 96, 128)] {
        let (src_h, src_w) = (120usize, 160usize);
        let bayer: Vec<u8> = (0..src_w * src_h)
            .map(|i| ((i.wrapping_mul(41) ^ (i >> 3)) & 0xff) as u8)
            .collect();
        let bgr = reference_bayer_rg8_to_bgr(&bayer, src_w, src_h);
        let weight = det_vec_f32(out_ch * 3 * ksize * ksize, 701, 0.2);
        let bias = det_vec_f32(out_ch, 702, 0.1);
        let w_pack = pack_weights_oihw_to_osv16_isv16(&weight, out_ch, 3, ksize).unwrap();
        let b_pad = pad_to_c16(&bias);

        let bayer_spec = L0VisionSpec::BayerRg8LetterboxStem {
            src_h,
            src_w,
            dst_h,
            dst_w,
            out_ch,
            kernel_size: ksize,
            stride,
            pad: 1,
            pad_value: 114,
            activation: L0Activation::ReLU,
            dtype: VisionDType::F32,
            out_dp4a_u8: false,
        };
        let bgr_spec = L0VisionSpec::BgrLetterboxStem {
            src_h,
            src_w,
            dst_h,
            dst_w,
            out_ch,
            kernel_size: ksize,
            stride,
            pad: 1,
            pad_value: 114,
            activation: L0Activation::ReLU,
            dtype: VisionDType::F32,
            out_dp4a_u8: false,
        };
        let (oh, ow) = bayer_spec.output_hw();
        let out_elems = out_ch.div_ceil(16) * oh * ow * 16;

        let em_bayer = emit_level_zero_cnn(&bayer_spec, &nuc).unwrap();
        let em_bgr = emit_level_zero_cnn(&bgr_spec, &nuc).unwrap();
        let k_bayer = rt
            .compile_opencl_module(&em_bayer.source)
            .unwrap()
            .create_kernel(&em_bayer.entry_symbol)
            .unwrap();
        let k_bgr = rt
            .compile_opencl_module(&em_bgr.source)
            .unwrap()
            .create_kernel(&em_bgr.entry_symbol)
            .unwrap();

        let b_in_bayer = rt.alloc_host_bytes(&bayer).unwrap();
        let b_in_bgr = rt.alloc_host_bytes(&bgr).unwrap();
        let b_w = rt.alloc_host_f32(&w_pack).unwrap();
        let b_b = rt.alloc_host_f32(&b_pad).unwrap();
        let b_out_bayer = rt.alloc_host(out_elems * 4).unwrap();
        let b_out_bgr = rt.alloc_host(out_elems * 4).unwrap();

        let (gc, gs) = level_zero_cnn_dispatch_dims(&bayer_spec);
        imm.dispatch_sync(
            &k_bayer,
            &[
                LevelZeroArg::Buffer(&b_in_bayer),
                LevelZeroArg::Buffer(&b_w),
                LevelZeroArg::Buffer(&b_b),
                LevelZeroArg::Buffer(&b_out_bayer),
            ],
            gc,
            gs,
        )
        .unwrap();
        imm.dispatch_sync(
            &k_bgr,
            &[
                LevelZeroArg::Buffer(&b_in_bgr),
                LevelZeroArg::Buffer(&b_w),
                LevelZeroArg::Buffer(&b_b),
                LevelZeroArg::Buffer(&b_out_bgr),
            ],
            gc,
            gs,
        )
        .unwrap();

        let got_bayer = b_out_bayer.read_f32(out_elems).unwrap();
        let got_bgr = b_out_bgr.read_f32(out_elems).unwrap();
        let err = max_abs_err(&got_bayer, &got_bgr);
        eprintln!(
            "  [L0] BayerRg8LetterboxStem {ksize}x{ksize} s={stride} vs BGR: max_abs_err={err:.3e}"
        );
        assert!(err < 1e-5, "Bayer stem vs BGR stem err={err}");
    }

    // 3. FpnPeakExtract synthetic P3/P4 peaks + prior merge + NMS + H_inv verification
    {
        let (p3_h, p3_w, p4_h, p4_w, max_k, patch) =
            (24usize, 32usize, 12usize, 16usize, 4usize, 64usize);
        let p3_plane = p3_h * p3_w;
        let p4_plane = p4_h * p4_w;
        let mut p3 = vec![-10.0_f32; 5 * p3_plane];
        let mut p4 = vec![-10.0_f32; 5 * p4_plane];
        // Peak 1 on P3 at (gx=10, gy=8): logit=3.0, l=2, t=2, r=2, b=2
        let idx1 = 8 * p3_w + 10;
        p3[idx1] = 3.0;
        p3[idx1 + 1] = 2.5; // neighbor suppressed by 3x3 local max
        p3[p3_plane + idx1] = 2.0;
        p3[2 * p3_plane + idx1] = 2.0;
        p3[3 * p3_plane + idx1] = 2.0;
        p3[4 * p3_plane + idx1] = 2.0;
        // Peak 2 on P4 at (gx=12, gy=6): logit=2.0, l=1.5, t=1.5, r=1.5, b=1.5
        let idx2 = 6 * p4_w + 12;
        p4[idx2] = 2.0;
        p4[p4_plane + idx2] = 1.5;
        p4[2 * p4_plane + idx2] = 1.5;
        p4[3 * p4_plane + idx2] = 1.5;
        p4[4 * p4_plane + idx2] = 1.5;

        let spec = L0VisionSpec::FpnPeakExtract {
            p3_h,
            p3_w,
            p4_h,
            p4_w,
            max_k,
            patch_size: patch,
            local_max_3x3: true,
            use_softplus: false,
        };
        let em = emit_level_zero_cnn(&spec, &nuc).unwrap();
        let kern = rt
            .compile_opencl_module(&em.source)
            .unwrap()
            .create_kernel(&em.entry_symbol)
            .unwrap();
        let b_p3 = rt.alloc_host_f32(&p3).unwrap();
        let b_p4 = rt.alloc_host_f32(&p4).unwrap();
        let priors = [40.0_f32, 30.0, 90.0, 80.0];
        let b_priors = rt.alloc_host_f32(&priors).unwrap();
        let params = [
            1.0_f32, -1.7346, 0.55, 1.05, 1.0, 512.0, 384.0, 2.05, 20.0, 640.0,
        ];
        let b_params = rt.alloc_host_f32(&params).unwrap();
        let b_props = rt.alloc_host(max_k * 5 * 4).unwrap();
        let b_hinv = rt.alloc_host(max_k * 18 * 4).unwrap();
        let b_cnt = rt.alloc_host_u32(&[0]).unwrap();

        let (gc, gs) = level_zero_cnn_dispatch_dims(&spec);
        imm.dispatch_sync(
            &kern,
            &[
                LevelZeroArg::Buffer(&b_p3),
                LevelZeroArg::Buffer(&b_p4),
                LevelZeroArg::Buffer(&b_priors),
                LevelZeroArg::Buffer(&b_params),
                LevelZeroArg::Buffer(&b_props),
                LevelZeroArg::Buffer(&b_hinv),
                LevelZeroArg::Buffer(&b_cnt),
            ],
            gc,
            gs,
        )
        .unwrap();

        let kept = b_cnt.as_u32_slice()[0];
        let props = b_props.read_f32(max_k * 5).unwrap();
        let hinvs = b_hinv.read_f32(max_k * 18).unwrap();
        eprintln!(
            "  [L0] FpnPeakExtract: kept={kept} scores=[{:.3}, {:.3}, {:.3}]",
            props[4], props[9], props[14]
        );
        assert_eq!(kept, 3, "expected 1 prior + 2 distinct peaks");
        assert!((props[4] - 1.05).abs() < 1e-5, "prior should rank first");
        assert!(props[9] > props[14], "P3 peak should outrank P4 peak");
        assert!(hinvs[0] > 0.0 && (hinvs[8] - 1.0).abs() < 1e-6);
    }

    // 4. DMA-BUF external memory properties + export/import RAII check
    {
        let props = rt
            .external_memory_properties()
            .expect("external_memory_properties");
        eprintln!("  [L0] ExternalMemoryProperties: {props:?}");
        if props.mem_export_dmabuf && props.mem_import_dmabuf {
            let exported = rt.export_dmabuf(65536).expect("export_dmabuf");
            assert!(exported.dmabuf_fd() >= 0);
            let imported = rt
                .import_dmabuf(exported.dmabuf_fd(), exported.byte_len())
                .expect("import_dmabuf");
            assert!(!imported.buffer().device_ptr().is_null());
            drop(imported);
            drop(exported);
        }
    }
}

#[test]
#[ignore = "Requires live Intel Level Zero GPU (Iris Xe / Arc) + clang-18 + llvm-spirv-18"]
#[expect(
    clippy::too_many_lines,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::similar_names,
    reason = "Live Iris Xe parity and throughput test for declarative stdlib/vision.lam kernels via emit_level_zero"
)]
fn level_zero_declarative_vision_lam_parity_and_bench() {
    use std::time::Instant;

    use laminar_core::dsl::{emit_level_zero, level_zero_contract_conv2d_dispatch};
    use laminar_vision::pack_weights_oihw_to_cpu_vnni_oc16_ic4;

    if !LevelZeroRuntime::is_available() {
        eprintln!("Level Zero runtime unavailable on this host; skipping.");
        return;
    }
    let rt = LevelZeroRuntime::new().expect("LevelZeroRuntime::new");
    let mut imm = rt.create_immediate_list().expect("create_immediate_list");
    let nuc = TargetSpec::from_preset("nuc-iris-xe").expect("nuc-iris-xe");

    let src = include_str!("../../../stdlib/vision.lam");
    let kernels = laminar_core::lang::parse_lam(src).expect("parse stdlib/vision.lam");
    let find = |name: &str| kernels.iter().find(|k| k.name == name).unwrap().clone();

    // 1. vision_conv2d_f32_k3s1_res_relu parity (FP32 3x3 + bias + residual + ReLU)
    {
        let (h, w_dim, in_ch, out_ch) = (16usize, 20usize, 16usize, 24usize);
        let prog = find("vision_conv2d_f32_k3s1_res_relu");
        let em = emit_level_zero(&prog, &nuc).expect("emit_level_zero f32");
        let kern = rt
            .compile_opencl_module(&em.source)
            .expect("compile L0 f32 conv2d")
            .create_kernel(&em.entry_symbol)
            .unwrap();
        let x: Vec<f32> = (0..h * w_dim * in_ch)
            .map(|i| ((i as i32 * 13 + 7) % 23 - 11) as f32 * 0.05)
            .collect();
        let wt: Vec<f32> = (0..out_ch * 9 * in_ch)
            .map(|i| ((i as i32 * 17 + 3) % 19 - 9) as f32 * 0.04)
            .collect();
        let bias: Vec<f32> = (0..out_ch).map(|i| (i as f32 - 12.0) * 0.05).collect();
        let res: Vec<f32> = (0..h * w_dim * out_ch)
            .map(|i| ((i as i32 * 7) % 11 - 5) as f32 * 0.03)
            .collect();
        let bx = rt.alloc_host_f32(&x).unwrap();
        let bw = rt.alloc_host_f32(&wt).unwrap();
        let bout = rt.alloc_host(h * w_dim * out_ch * 4).unwrap();
        let bb = rt.alloc_host_f32(&bias).unwrap();
        let bres = rt.alloc_host_f32(&res).unwrap();
        let (gc, gs) = level_zero_contract_conv2d_dispatch(h, w_dim, out_ch);
        imm.dispatch_sync(
            &kern,
            &[
                LevelZeroArg::Buffer(&bx),
                LevelZeroArg::Buffer(&bw),
                LevelZeroArg::Buffer(&bout),
                LevelZeroArg::Buffer(&bb),
                LevelZeroArg::Buffer(&bres),
                LevelZeroArg::I32(h as i32),
                LevelZeroArg::I32(w_dim as i32),
                LevelZeroArg::I32(in_ch as i32),
                LevelZeroArg::I32(out_ch as i32),
                LevelZeroArg::I32(h as i32),
                LevelZeroArg::I32(w_dim as i32),
            ],
            gc,
            gs,
        )
        .unwrap();
        let out = bout.read_f32(h * w_dim * out_ch).unwrap();
        let mut max_err = 0.0_f64;
        for oh in 0..h {
            for ow in 0..w_dim {
                for (oc, &b_oc) in bias.iter().enumerate() {
                    let mut acc = 0.0_f64;
                    for ky in 0..3isize {
                        let iy = oh as isize + ky - 1;
                        if iy < 0 || iy >= h as isize {
                            continue;
                        }
                        for kx in 0..3isize {
                            let ix = ow as isize + kx - 1;
                            if ix < 0 || ix >= w_dim as isize {
                                continue;
                            }
                            let xb = ((iy as usize) * w_dim + (ix as usize)) * in_ch;
                            let wb = (oc * 9 + (ky as usize) * 3 + (kx as usize)) * in_ch;
                            for ic in 0..in_ch {
                                acc += f64::from(x[xb + ic]) * f64::from(wt[wb + ic]);
                            }
                        }
                    }
                    let idx = (oh * w_dim + ow) * out_ch + oc;
                    let exp = (acc + f64::from(b_oc) + f64::from(res[idx])).max(0.0);
                    max_err = max_err.max((f64::from(out[idx]) - exp).abs());
                }
            }
        }
        eprintln!("  [L0 .lam] vision_conv2d_f32_k3s1_res_relu max_err={max_err:.3e}");
        assert!(max_err < 1e-4, "L0 .lam f32 conv2d max_err={max_err}");
    }

    // 2. vision_conv2d_u8_i8_k1s1_tail_packed (shared CPU-VNNI / L0-dp4a oc16_ic4 weight layout!)
    {
        let (h, w_dim, in_ch, out_ch) = (60usize, 80usize, 48usize, 24usize);
        let prog = find("vision_conv2d_u8_i8_k1s1_tail_packed");
        let em = emit_level_zero(&prog, &nuc).expect("emit_level_zero k1 packed");
        let kern = rt
            .compile_opencl_module(&em.source)
            .expect("compile L0 dp4a packed")
            .create_kernel(&em.entry_symbol)
            .unwrap();
        let x: Vec<u8> = (0..h * w_dim * in_ch)
            .map(|i| ((i * 19 + 3) % 180) as u8)
            .collect();
        let wt: Vec<i8> = (0..out_ch * in_ch)
            .map(|i| (((i * 23 + 7) % 61) as i32 - 30) as i8)
            .collect();
        let packed_w = pack_weights_oihw_to_cpu_vnni_oc16_ic4(&wt, out_ch, in_ch, 1).unwrap();
        let packed_w_u8: Vec<u8> = packed_w.iter().map(|&v| v as u8).collect();
        let scale = vec![0.001_f32; out_ch];
        let bias = vec![2.0_f32; out_ch];

        let bx = rt.alloc_host_bytes(&x).unwrap();
        let bw = rt.alloc_host_bytes(&packed_w_u8).unwrap();
        let bout = rt.alloc_host(h * w_dim * out_ch).unwrap();
        let bsc = rt.alloc_host_f32(&scale).unwrap();
        let bbi = rt.alloc_host_f32(&bias).unwrap();
        let (gc, gs) = level_zero_contract_conv2d_dispatch(h, w_dim, out_ch);
        let args = [
            LevelZeroArg::Buffer(&bx),
            LevelZeroArg::Buffer(&bw),
            LevelZeroArg::Buffer(&bout),
            LevelZeroArg::Buffer(&bsc),
            LevelZeroArg::Buffer(&bbi),
            LevelZeroArg::F32(4.0),
            LevelZeroArg::I32(h as i32),
            LevelZeroArg::I32(w_dim as i32),
            LevelZeroArg::I32(in_ch as i32),
            LevelZeroArg::I32(out_ch as i32),
            LevelZeroArg::I32(h as i32),
            LevelZeroArg::I32(w_dim as i32),
        ];
        imm.dispatch_sync(&kern, &args, gc, gs).unwrap();
        let out = bout.read_bytes(h * w_dim * out_ch).unwrap();
        let mut max_diff = 0i32;
        for pix in 0..h * w_dim {
            for oc in 0..out_ch {
                let mut acc = 0_i32;
                for ic in 0..in_ch {
                    acc += i32::from(x[pix * in_ch + ic]) * i32::from(wt[oc * in_ch + ic]);
                }
                let y = ((acc as f32) * scale[oc] + bias[oc]).max(0.0);
                let q = (y * 4.0).clamp(0.0, 255.0).round_ties_even() as u8;
                max_diff = max_diff.max((i32::from(out[pix * out_ch + oc]) - i32::from(q)).abs());
            }
        }
        assert!(max_diff <= 1, "L0 .lam dp4a packed max_diff={max_diff}");

        for _ in 0..10 {
            imm.dispatch_sync(&kern, &args, gc, gs).unwrap();
        }
        let mut times = Vec::with_capacity(60);
        for _ in 0..60 {
            let t0 = Instant::now();
            imm.dispatch_sync(&kern, &args, gc, gs).unwrap();
            times.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        times.sort_by(f64::total_cmp);
        let p50 = times[times.len() / 2];
        let ops = 2.0 * (h * w_dim * out_ch * in_ch) as f64;
        eprintln!(
            "  [L0 .lam] vision_conv2d_u8_i8_k1s1_tail_packed (60x80x48->24): max_diff={max_diff} | wall p50={p50:.3} ms (min={:.3} ms) | {:.1} GOPS",
            times[0],
            ops / (p50 * 1e6),
        );
    }

    // 3. vision_conv2d_u8_i8_k3s2_requant (hardware dp4a 3x3 s=2, 240x320x32->48)
    {
        let (in_h, in_w, in_ch, out_ch, out_h, out_w) =
            (240usize, 320usize, 32usize, 48usize, 120usize, 160usize);
        let prog = find("vision_conv2d_u8_i8_k3s2_requant");
        let em = emit_level_zero(&prog, &nuc).expect("emit_level_zero k3s2");
        let kern = rt
            .compile_opencl_module(&em.source)
            .expect("compile L0 dp4a 3x3")
            .create_kernel(&em.entry_symbol)
            .unwrap();
        let x: Vec<u8> = (0..in_h * in_w * in_ch)
            .map(|i| ((i * 7) % 160) as u8)
            .collect();
        let wt: Vec<u8> = (0..out_ch * 9 * in_ch)
            .map(|i| (((i * 11) % 31) as i8) as u8)
            .collect();
        let scale = vec![0.0005_f32; out_ch];
        let bias = vec![0.5_f32; out_ch];
        let bx = rt.alloc_host_bytes(&x).unwrap();
        let bw = rt.alloc_host_bytes(&wt).unwrap();
        let bout = rt.alloc_host(out_h * out_w * out_ch).unwrap();
        let bsc = rt.alloc_host_f32(&scale).unwrap();
        let bbi = rt.alloc_host_f32(&bias).unwrap();
        let (gc, gs) = level_zero_contract_conv2d_dispatch(out_h, out_w, out_ch);
        let args = [
            LevelZeroArg::Buffer(&bx),
            LevelZeroArg::Buffer(&bw),
            LevelZeroArg::Buffer(&bout),
            LevelZeroArg::Buffer(&bsc),
            LevelZeroArg::Buffer(&bbi),
            LevelZeroArg::F32(8.0),
            LevelZeroArg::I32(in_h as i32),
            LevelZeroArg::I32(in_w as i32),
            LevelZeroArg::I32(in_ch as i32),
            LevelZeroArg::I32(out_ch as i32),
            LevelZeroArg::I32(out_h as i32),
            LevelZeroArg::I32(out_w as i32),
        ];
        for _ in 0..10 {
            imm.dispatch_sync(&kern, &args, gc, gs).unwrap();
        }
        let mut times = Vec::with_capacity(60);
        for _ in 0..60 {
            let t0 = Instant::now();
            imm.dispatch_sync(&kern, &args, gc, gs).unwrap();
            times.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        times.sort_by(f64::total_cmp);
        let p50 = times[times.len() / 2];
        let ops = 2.0 * (out_h * out_w * out_ch * 9 * in_ch) as f64;
        let out_raw = bout.as_slice().to_vec();
        eprintln!(
            "  [L0 .lam] vision_conv2d_u8_i8_k3s2_requant RAW (240x320x32->48): wall p50={p50:.3} ms (min={:.3} ms) | {:.1} GOPS (peak {:.1})",
            times[0],
            ops / (p50 * 1e6),
            ops / (times[0] * 1e6),
        );

        // Also measure the exact same 3x3 s=2 kernel with `packed_weights = true` (shared CPU-VNNI / L0-dp4a oc16_ic4 layout)!
        let mut prog_pk = prog.clone();
        if let laminar_core::dsl::KernelBody::Contract(ref mut c) = prog_pk.body
            && let laminar_core::dsl::ContractGeometry::Conv2d {
                ref mut packed_weights,
                ..
            } = c.geometry
        {
            *packed_weights = true;
        }
        let wt_i8: Vec<i8> = wt.iter().map(|&b| b as i8).collect();
        let wt_pk = pack_weights_oihw_to_cpu_vnni_oc16_ic4(&wt_i8, out_ch, in_ch, 3).unwrap();
        let wt_pk_u8: Vec<u8> = wt_pk.iter().map(|&v| v as u8).collect();
        let bw_pk = rt.alloc_host_bytes(&wt_pk_u8).unwrap();
        let mut bout_pk = rt.alloc_host(out_h * out_w * out_ch).unwrap();
        bout_pk.as_mut_slice().fill(0);
        let em_pk = emit_level_zero(&prog_pk, &nuc).expect("emit_level_zero k3s2 packed");
        let kern_pk = rt
            .compile_opencl_module(&em_pk.source)
            .expect("compile L0 dp4a 3x3 packed")
            .create_kernel(&em_pk.entry_symbol)
            .unwrap();
        let args_pk = [
            LevelZeroArg::Buffer(&bx),
            LevelZeroArg::Buffer(&bw_pk),
            LevelZeroArg::Buffer(&bout_pk),
            LevelZeroArg::Buffer(&bsc),
            LevelZeroArg::Buffer(&bbi),
            LevelZeroArg::F32(8.0),
            LevelZeroArg::I32(in_h as i32),
            LevelZeroArg::I32(in_w as i32),
            LevelZeroArg::I32(in_ch as i32),
            LevelZeroArg::I32(out_ch as i32),
            LevelZeroArg::I32(out_h as i32),
            LevelZeroArg::I32(out_w as i32),
        ];
        imm.dispatch_sync(&kern_pk, &args_pk, gc, gs).unwrap();
        let max_pk_diff = out_raw
            .iter()
            .zip(bout_pk.as_slice().iter())
            .map(|(&a, &b)| a.abs_diff(b))
            .max()
            .unwrap_or(0);
        assert_eq!(
            max_pk_diff, 0,
            "L0 .lam packed block_read8 dp4a must match RAW dp4a bit-for-bit!"
        );
        for _ in 0..10 {
            imm.dispatch_sync(&kern_pk, &args_pk, gc, gs).unwrap();
        }
        let mut times_pk = Vec::with_capacity(60);
        for _ in 0..60 {
            let t0 = Instant::now();
            imm.dispatch_sync(&kern_pk, &args_pk, gc, gs).unwrap();
            times_pk.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        times_pk.sort_by(f64::total_cmp);
        let p50_pk = times_pk[times_pk.len() / 2];
        eprintln!(
            "  [L0 .lam] vision_conv2d_u8_i8_k3s2_requant PACKED (240x320x32->48): max_diff={max_pk_diff} | wall p50={p50_pk:.3} ms (min={:.3} ms) | {:.1} GOPS (peak {:.1})",
            times_pk[0],
            ops / (p50_pk * 1e6),
            ops / (times_pk[0] * 1e6),
        );
    }

    // 4. vision_fpn_fuse_add_f32 + vision_dsnt_soft_argmax TileProgram parity on Iris Xe
    {
        let (pixels, ch) = (512usize, 64usize);
        let prog = find("vision_fpn_fuse_add_f32");
        let em = emit_level_zero(&prog, &nuc).unwrap();
        let kern = rt
            .compile_opencl_module(&em.source)
            .unwrap()
            .create_kernel(&em.entry_symbol)
            .unwrap();
        let lo: Vec<f32> = (0..pixels * ch)
            .map(|i| ((i as i32 * 7) % 19 - 9) as f32 * 0.1)
            .collect();
        let lat: Vec<f32> = (0..pixels * ch)
            .map(|i| ((i as i32 * 11) % 17 - 8) as f32 * 0.1)
            .collect();
        let blo = rt.alloc_host_f32(&lo).unwrap();
        let blat = rt.alloc_host_f32(&lat).unwrap();
        let bout = rt.alloc_host(pixels * ch * 4).unwrap();
        let (gc, gs) = ([pixels as u32, 1, 1], em.launch_block);
        imm.dispatch_sync(
            &kern,
            &[
                LevelZeroArg::Buffer(&blo),
                LevelZeroArg::Buffer(&blat),
                LevelZeroArg::Buffer(&bout),
                LevelZeroArg::I32(pixels as i32),
                LevelZeroArg::I32(ch as i32),
                LevelZeroArg::F32(0.7),
                LevelZeroArg::F32(0.3),
            ],
            gc,
            gs,
        )
        .unwrap();
        let out = bout.read_f32(pixels * ch).unwrap();
        for i in 0..pixels * ch {
            let exp = (lo[i] * 0.7 + lat[i] * 0.3).max(0.0);
            assert!((out[i] - exp).abs() < 1e-5);
        }

        let (num_maps, side) = (16usize, 16usize);
        let hw = side * side;
        let prog_d = find("vision_dsnt_soft_argmax");
        let em_d = emit_level_zero(&prog_d, &nuc).unwrap();
        let kern_d = rt
            .compile_opencl_module(&em_d.source)
            .unwrap()
            .create_kernel(&em_d.entry_symbol)
            .unwrap();
        let mut gx = vec![0.0_f32; hw];
        let mut gy = vec![0.0_f32; hw];
        for y in 0..side {
            for x in 0..side {
                gx[y * side + x] = (x as f32 + 0.5) / side as f32;
                gy[y * side + x] = (y as f32 + 0.5) / side as f32;
            }
        }
        let logits: Vec<f32> = (0..num_maps * hw)
            .map(|i| ((i as i32 * 17 + 5) % 41 - 20) as f32 * 0.25)
            .collect();
        let bl = rt.alloc_host_f32(&logits).unwrap();
        let bgx = rt.alloc_host_f32(&gx).unwrap();
        let bgy = rt.alloc_host_f32(&gy).unwrap();
        let bc = rt.alloc_host(num_maps * 2 * 4).unwrap();
        let (gc_d, gs_d) = ([num_maps as u32, 1, 1], em_d.launch_block);
        imm.dispatch_sync(
            &kern_d,
            &[
                LevelZeroArg::Buffer(&bl),
                LevelZeroArg::Buffer(&bgx),
                LevelZeroArg::Buffer(&bgy),
                LevelZeroArg::Buffer(&bc),
                LevelZeroArg::I32(num_maps as i32),
                LevelZeroArg::I32(hw as i32),
            ],
            gc_d,
            gs_d,
        )
        .unwrap();
        let coords = bc.read_f32(num_maps * 2).unwrap();
        let mut max_dsnt_err = 0.0_f64;
        for m in 0..num_maps {
            let slice = &logits[m * hw..(m + 1) * hw];
            let max_v = slice.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f64> = slice.iter().map(|&v| f64::from(v - max_v).exp()).collect();
            let sum_e: f64 = exps.iter().sum();
            let (mut ex, mut ey) = (0.0_f64, 0.0_f64);
            for i in 0..hw {
                let p = exps[i] / sum_e;
                ex += p * f64::from(gx[i]);
                ey += p * f64::from(gy[i]);
            }
            max_dsnt_err = max_dsnt_err.max((f64::from(coords[m * 2]) - ex).abs());
            max_dsnt_err = max_dsnt_err.max((f64::from(coords[m * 2 + 1]) - ey).abs());
        }
        eprintln!(
            "  [L0 .lam] vision_fpn_fuse_add_f32 + vision_dsnt_soft_argmax OK (max_dsnt_err={max_dsnt_err:.3e})"
        );
        assert!(max_dsnt_err < 1e-5, "L0 .lam dsnt max_err={max_dsnt_err}");
    }
}

#[test]
fn vision_level_zero_dsnt_6kp_parity_live_when_available() {
    let target = TargetSpec::from_preset("nuc-iris-xe").expect("nuc-iris-xe");
    let (batch, num_kp, h, w) = (6usize, 6usize, 16usize, 16usize);
    let logits_nchw = det_vec_f32(batch * num_kp * h * w, 0x600d_6460, 2.0);
    let (ref_c, ref_v) =
        reference_dsnt2d_soft_argmax_f64(&logits_nchw, batch, num_kp, h, w).expect("ref dsnt 6kp");

    let spec_f32 = VisionKernelSpec::Dsnt2dSoftArgmax {
        num_keypoints: num_kp,
        height: h,
        width: w,
        dtype: VisionDType::F32,
    };
    let spec_f16 = VisionKernelSpec::Dsnt2dSoftArgmax {
        num_keypoints: num_kp,
        height: h,
        width: w,
        dtype: VisionDType::F16,
    };
    let em32 = emit_level_zero_vision(&spec_f32, &target).expect("emit dsnt 6kp f32");
    let em16 = emit_level_zero_vision(&spec_f16, &target).expect("emit dsnt 6kp f16");
    assert!(em32.source.contains(&em32.entry_symbol));
    assert!(em16.source.contains(&em16.entry_symbol));

    if !LevelZeroRuntime::is_available() || find_opencl_spirv_compiler().is_none() {
        eprintln!("Skipping live 6-kp DSNT Level Zero test (runtime/compiler unavailable).");
        return;
    }

    let rt = LevelZeroRuntime::new().expect("LevelZeroRuntime::new");
    let mut imm = rt.create_immediate_list().expect("create_immediate_list");
    let logits_fsv = nchw_to_fsv16(&logits_nchw, batch, num_kp, h, w).expect("fsv16");

    for (spec, em, is_f16, tol) in [
        (&spec_f32, &em32, false, 1e-5_f32),
        (&spec_f16, &em16, true, 3e-3_f32),
    ] {
        let kern = rt
            .compile_opencl_module(&em.source)
            .expect("compile 6-kp DSNT")
            .create_kernel(&em.entry_symbol)
            .expect("create_kernel");
        let b_in = if is_f16 {
            rt.alloc_host_u16(&to_f16(&logits_fsv)).unwrap()
        } else {
            rt.alloc_host_f32(&logits_fsv).unwrap()
        };
        let b_c = rt.alloc_host(batch * num_kp * 2 * 4).unwrap();
        let b_v = rt.alloc_host(batch * num_kp * 2 * 4).unwrap();
        let (gc, gs) = level_zero_dispatch_dims(spec, batch as u32);
        imm.dispatch_sync(
            &kern,
            &[
                LevelZeroArg::Buffer(&b_in),
                LevelZeroArg::Buffer(&b_c),
                LevelZeroArg::Buffer(&b_v),
                LevelZeroArg::U32(batch as u32),
            ],
            gc,
            gs,
        )
        .expect("dispatch 6-kp DSNT");
        let got_c = b_c.read_f32(batch * num_kp * 2).unwrap();
        let got_v = b_v.read_f32(batch * num_kp * 2).unwrap();
        let err_c = max_abs_err(&got_c, &ref_c);
        let err_v = max_abs_err(&got_v, &ref_v);
        eprintln!(
            "  [L0] Dsnt2dSoftArgmax(B={batch}, K={num_kp}, f16={is_f16}) err_c={err_c:.3e} err_v={err_v:.3e}"
        );
        assert!(err_c < tol, "6-kp DSNT coords err {err_c} >= {tol}");
        assert!(err_v < tol, "6-kp DSNT var err {err_v} >= {tol}");
    }
}
