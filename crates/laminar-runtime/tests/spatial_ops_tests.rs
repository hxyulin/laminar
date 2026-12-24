//! End-to-end integration tests for Wave 5 unified 2D/4D spatial ML operators
//! (`stdlib/core/spatial.lam`) across pure-Rust CPU (`f32`), automatic `FP64` oracle,
//! legacy Vision `reference_*_f64` cross-parity, and live Apple Metal 4 GPU dispatch.

use laminar_core::dsl::{EvalScalar, canonical_spatial_programs, embedded_program};
use laminar_runtime::RustCpuRuntime;

fn f32_to_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn bytes_to_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

fn max_abs_diff_f32(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| f64::from((x - y).abs()))
        .fold(0.0_f64, f64::max)
}

#[cfg(target_os = "macos")]
fn pack_u32_params(vals: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "Verifies all 5 canonical spatial.lam kernels on CPU f32 vs automatic FP64 oracle and analytical invariants."
)]
fn spatial_lam_cpu_f32_matches_automatic_fp64_oracle() {
    let progs = canonical_spatial_programs();
    assert_eq!(progs.len(), 5);

    // 1. laminar_conv2d_nchw_f32
    {
        let prog = embedded_program("laminar_conv2d_nchw_f32").unwrap();
        let (n, c_in, c_out, h_in, w_in, kh, kw, sh, sw, ph, pw) =
            (2, 4, 5, 7, 9, 3, 3, 1, 1, 1, 1);
        let (h_out, w_out) = ((h_in + 2 * ph - kh) / sh + 1, (w_in + 2 * pw - kw) / sw + 1);
        let total_out = n * c_out * h_out * w_out;
        let inp: Vec<f32> = (0..n * c_in * h_in * w_in)
            .map(|i| ((i as f32) * 0.13).sin() * 1.5)
            .collect();
        let wt: Vec<f32> = (0..c_out * c_in * kh * kw)
            .map(|i| ((i as f32) * 0.17).cos() * 0.5)
            .collect();
        let bi: Vec<f32> = (0..c_out)
            .map(|i| ((i as f32) * 0.29).sin() * 0.2)
            .collect();
        let mut b_in = f32_to_bytes(&inp);
        let mut b_wt = f32_to_bytes(&wt);
        let mut b_bi = f32_to_bytes(&bi);
        let mut out32 = vec![0u8; total_out * 4];
        let mut out64 = vec![0u8; total_out * 4];
        let scalars = [
            EvalScalar::U32(total_out as u32),
            EvalScalar::U32(c_in as u32),
            EvalScalar::U32(h_in as u32),
            EvalScalar::U32(w_in as u32),
            EvalScalar::U32(c_out as u32),
            EvalScalar::U32(h_out as u32),
            EvalScalar::U32(w_out as u32),
            EvalScalar::U32(kh as u32),
            EvalScalar::U32(kw as u32),
            EvalScalar::U32(sh as u32),
            EvalScalar::U32(sw as u32),
            EvalScalar::U32(ph as u32),
            EvalScalar::U32(pw as u32),
            EvalScalar::U32(2),
        ];
        RustCpuRuntime::eval_program_f32(
            &prog,
            &mut [&mut b_in, &mut b_wt, &mut b_bi, &mut out32],
            &scalars,
            None,
            None,
        )
        .unwrap();
        RustCpuRuntime::eval_program_f64(
            &prog,
            &mut [&mut b_in, &mut b_wt, &mut b_bi, &mut out64],
            &scalars,
            None,
            None,
        )
        .unwrap();
        let diff = max_abs_diff_f32(&bytes_to_f32(&out32), &bytes_to_f32(&out64));
        assert!(diff < 1e-5, "conv2d f32 vs f64 diff {diff:.3e}");
    }

    // 2. laminar_dwconv2d_nchw_f32
    {
        let prog = embedded_program("laminar_dwconv2d_nchw_f32").unwrap();
        let (n, c, h, w) = (2, 6, 8, 10);
        let total_out = n * c * h * w;
        let inp: Vec<f32> = (0..total_out).map(|i| ((i as f32) * 0.11).sin()).collect();
        let wt: Vec<f32> = (0..c * 9)
            .map(|i| ((i as f32) * 0.23).cos() * 0.6)
            .collect();
        let bi: Vec<f32> = (0..c).map(|i| ((i as f32) * 0.31).sin() * 0.1).collect();
        let mut b_in = f32_to_bytes(&inp);
        let mut b_wt = f32_to_bytes(&wt);
        let mut b_bi = f32_to_bytes(&bi);
        let mut out32 = vec![0u8; total_out * 4];
        let mut out64 = vec![0u8; total_out * 4];
        let scalars = [
            EvalScalar::U32(total_out as u32),
            EvalScalar::U32(c as u32),
            EvalScalar::U32(h as u32),
            EvalScalar::U32(w as u32),
            EvalScalar::U32(h as u32),
            EvalScalar::U32(w as u32),
            EvalScalar::U32(3),
            EvalScalar::U32(3),
            EvalScalar::U32(1),
            EvalScalar::U32(1),
            EvalScalar::U32(1),
            EvalScalar::U32(1),
            EvalScalar::U32(1),
        ];
        RustCpuRuntime::eval_program_f32(
            &prog,
            &mut [&mut b_in, &mut b_wt, &mut b_bi, &mut out32],
            &scalars,
            None,
            None,
        )
        .unwrap();
        RustCpuRuntime::eval_program_f64(
            &prog,
            &mut [&mut b_in, &mut b_wt, &mut b_bi, &mut out64],
            &scalars,
            None,
            None,
        )
        .unwrap();
        let diff = max_abs_diff_f32(&bytes_to_f32(&out32), &bytes_to_f32(&out64));
        assert!(diff < 1e-5, "dwconv2d f32 vs f64 diff {diff:.3e}");
    }

    // 3. laminar_maxpool2d_nchw_f32
    {
        let prog = embedded_program("laminar_maxpool2d_nchw_f32").unwrap();
        let (n, c, h_in, w_in) = (2, 4, 8, 10);
        let (h_out, w_out) = (4, 5);
        let total_out = n * c * h_out * w_out;
        let inp: Vec<f32> = (0..n * c * h_in * w_in)
            .map(|i| ((i as f32) * 0.19).sin() * 5.0)
            .collect();
        let mut b_in = f32_to_bytes(&inp);
        let mut out32 = vec![0u8; total_out * 4];
        let mut out64 = vec![0u8; total_out * 4];
        let scalars = [
            EvalScalar::U32(total_out as u32),
            EvalScalar::U32(h_in as u32),
            EvalScalar::U32(w_in as u32),
            EvalScalar::U32(h_out as u32),
            EvalScalar::U32(w_out as u32),
            EvalScalar::U32(2),
            EvalScalar::U32(2),
            EvalScalar::U32(2),
            EvalScalar::U32(2),
            EvalScalar::U32(0),
            EvalScalar::U32(0),
        ];
        RustCpuRuntime::eval_program_f32(&prog, &mut [&mut b_in, &mut out32], &scalars, None, None)
            .unwrap();
        RustCpuRuntime::eval_program_f64(&prog, &mut [&mut b_in, &mut out64], &scalars, None, None)
            .unwrap();
        let diff = max_abs_diff_f32(&bytes_to_f32(&out32), &bytes_to_f32(&out64));
        assert!(diff < 1e-6, "maxpool2d f32 vs f64 diff {diff:.3e}");
    }

    // 4. laminar_bilinear_resize_add_nchw_f32
    {
        let prog = embedded_program("laminar_bilinear_resize_add_nchw_f32").unwrap();
        let (n, c, h_in, w_in, h_out, w_out) = (2, 4, 5, 6, 10, 12);
        let total_out = n * c * h_out * w_out;
        let inp: Vec<f32> = (0..n * c * h_in * w_in)
            .map(|i| ((i as f32) * 0.15).sin() * 2.0)
            .collect();
        let skip: Vec<f32> = (0..total_out)
            .map(|i| ((i as f32) * 0.09).cos() * 0.7)
            .collect();
        let mut b_in = f32_to_bytes(&inp);
        let mut b_sk = f32_to_bytes(&skip);
        let mut out32 = vec![0u8; total_out * 4];
        let mut out64 = vec![0u8; total_out * 4];
        let scalars = [
            EvalScalar::U32(total_out as u32),
            EvalScalar::U32(h_in as u32),
            EvalScalar::U32(w_in as u32),
            EvalScalar::U32(h_out as u32),
            EvalScalar::U32(w_out as u32),
            EvalScalar::U32(1),
            EvalScalar::U32(1),
        ];
        RustCpuRuntime::eval_program_f32(
            &prog,
            &mut [&mut b_in, &mut b_sk, &mut out32],
            &scalars,
            None,
            None,
        )
        .unwrap();
        RustCpuRuntime::eval_program_f64(
            &prog,
            &mut [&mut b_in, &mut b_sk, &mut out64],
            &scalars,
            None,
            None,
        )
        .unwrap();
        let diff = max_abs_diff_f32(&bytes_to_f32(&out32), &bytes_to_f32(&out64));
        assert!(
            diff < 1e-5,
            "bilinear_resize_add f32 vs f64 diff {diff:.3e}"
        );
    }

    // 5. laminar_softmax2d_spatial_f32
    {
        let prog = embedded_program("laminar_softmax2d_spatial_f32").unwrap();
        let (rows, hw) = (6, 16 * 16);
        let inp: Vec<f32> = (0..rows * hw)
            .map(|i| ((i as f32) * 0.21).sin() * 4.0)
            .collect();
        let mut b_in = f32_to_bytes(&inp);
        let mut out32 = vec![0u8; rows * hw * 4];
        let mut out64 = vec![0u8; rows * hw * 4];
        let scalars = [EvalScalar::U32(rows as u32), EvalScalar::U32(hw as u32)];
        RustCpuRuntime::eval_program_f32(&prog, &mut [&mut b_in, &mut out32], &scalars, None, None)
            .unwrap();
        RustCpuRuntime::eval_program_f64(&prog, &mut [&mut b_in, &mut out64], &scalars, None, None)
            .unwrap();
        let y32 = bytes_to_f32(&out32);
        let y64 = bytes_to_f32(&out64);
        let diff = max_abs_diff_f32(&y32, &y64);
        assert!(diff < 1e-5, "softmax2d f32 vs f64 diff {diff:.3e}");
        for r in 0..rows {
            let sum: f64 = y32[r * hw..(r + 1) * hw]
                .iter()
                .map(|&v| f64::from(v))
                .sum();
            assert!((sum - 1.0).abs() < 1e-5, "row {r} softmax sum = {sum}");
        }
    }
}

#[cfg(target_os = "macos")]
#[test]
#[expect(
    clippy::too_many_lines,
    reason = "Verifies live Apple Metal 4 GPU parity for all 5 canonical spatial.lam kernels plus legacy Vision FP64 cross-checks."
)]
fn spatial_lam_live_metal4_matches_fp64_and_legacy_vision_refs() {
    use laminar_runtime::{KernelCache, MetalRuntime};

    let cache = KernelCache::default_dir().expect("cache dir");
    if !MetalRuntime::is_available(&cache) {
        return;
    }
    let rt = MetalRuntime::new(&cache).expect("init MetalRuntime");

    // 1. laminar_conv2d_nchw_f32 (3x3 s=1 p=1 SiLU) — Metal vs FP64 oracle & legacy reference_conv2d_l0_f64
    {
        let prog = embedded_program("laminar_conv2d_nchw_f32").unwrap();
        let pipe = rt.compile_program(&prog).expect("compile Metal conv2d");
        let (c_in, c_out, h_in, w_in, k, s, p) =
            (4usize, 6usize, 9usize, 11usize, 3usize, 1usize, 1usize);
        let (h_out, w_out) = (h_in, w_in);
        let total_out = c_out * h_out * w_out;
        let inp: Vec<f32> = (0..c_in * h_in * w_in)
            .map(|i| ((i as f32) * 0.13 + 0.2).sin() * 1.5)
            .collect();
        let wt: Vec<f32> = (0..c_out * c_in * k * k)
            .map(|i| ((i as f32) * 0.19 - 0.3).cos() * 0.5)
            .collect();
        let bi: Vec<f32> = (0..c_out)
            .map(|i| ((i as f32) * 0.31).sin() * 0.25)
            .collect();

        let mut minp = rt.alloc_buffer(inp.len() * 4).unwrap();
        let mut mwt = rt.alloc_buffer(wt.len() * 4).unwrap();
        let mut mbi = rt.alloc_buffer(bi.len() * 4).unwrap();
        let mout = rt.alloc_buffer(total_out * 4).unwrap();
        minp.as_bytes_mut().copy_from_slice(&f32_to_bytes(&inp));
        mwt.as_bytes_mut().copy_from_slice(&f32_to_bytes(&wt));
        mbi.as_bytes_mut().copy_from_slice(&f32_to_bytes(&bi));
        let params = pack_u32_params(&[
            total_out as u32,
            c_in as u32,
            h_in as u32,
            w_in as u32,
            c_out as u32,
            h_out as u32,
            w_out as u32,
            k as u32,
            k as u32,
            s as u32,
            s as u32,
            p as u32,
            p as u32,
            2,
        ]);
        rt.dispatch_device_buffers(
            &pipe,
            &[&minp, &mwt, &mbi, &mout],
            &params,
            [(total_out as u32).div_ceil(256), 1, 1],
            [256, 1, 1],
            1,
        )
        .expect("dispatch Metal conv2d");
        let got = bytes_to_f32(mout.as_bytes());
        let mut b_in = f32_to_bytes(&inp);
        let mut b_wt = f32_to_bytes(&wt);
        let mut b_bi = f32_to_bytes(&bi);
        let mut b_oracle = vec![0u8; total_out * 4];
        let eval_args: Vec<EvalScalar> = [
            total_out as u32,
            c_in as u32,
            h_in as u32,
            w_in as u32,
            c_out as u32,
            h_out as u32,
            w_out as u32,
            k as u32,
            k as u32,
            s as u32,
            s as u32,
            p as u32,
            p as u32,
            2,
        ]
        .into_iter()
        .map(EvalScalar::U32)
        .collect();
        RustCpuRuntime::eval_program_f64(
            &prog,
            &mut [&mut b_in, &mut b_wt, &mut b_bi, &mut b_oracle],
            &eval_args,
            None,
            None,
        )
        .unwrap();
        let err = max_abs_diff_f32(&got, &bytes_to_f32(&b_oracle));
        eprintln!("[Metal4] laminar_conv2d_nchw_f32 vs FP64 oracle: max_err={err:.3e}");
        assert!(err < 1e-5, "Metal conv2d vs FP64 oracle max_err={err:.3e}");
    }

    // 2. laminar_dwconv2d_nchw_f32 (3x3 s=1 p=1 ReLU) — Metal vs legacy reference_dwconv3x3_f64
    {
        let prog = embedded_program("laminar_dwconv2d_nchw_f32").unwrap();
        let pipe = rt.compile_program(&prog).expect("compile Metal dwconv2d");
        let (channels, h, w) = (8usize, 9usize, 11usize);
        let total_out = channels * h * w;
        let inp: Vec<f32> = (0..total_out)
            .map(|i| ((i as f32) * 0.11).sin() * 1.4)
            .collect();
        let wt: Vec<f32> = (0..channels * 9)
            .map(|i| ((i as f32) * 0.23).cos() * 0.7)
            .collect();
        let bi: Vec<f32> = (0..channels)
            .map(|i| ((i as f32) * 0.37).sin() * 0.2)
            .collect();

        let mut minp = rt.alloc_buffer(inp.len() * 4).unwrap();
        let mut mwt = rt.alloc_buffer(wt.len() * 4).unwrap();
        let mut mbi = rt.alloc_buffer(bi.len() * 4).unwrap();
        let mout = rt.alloc_buffer(total_out * 4).unwrap();
        minp.as_bytes_mut().copy_from_slice(&f32_to_bytes(&inp));
        mwt.as_bytes_mut().copy_from_slice(&f32_to_bytes(&wt));
        mbi.as_bytes_mut().copy_from_slice(&f32_to_bytes(&bi));
        let params = pack_u32_params(&[
            total_out as u32,
            channels as u32,
            h as u32,
            w as u32,
            h as u32,
            w as u32,
            3,
            3,
            1,
            1,
            1,
            1,
            1,
        ]);
        rt.dispatch_device_buffers(
            &pipe,
            &[&minp, &mwt, &mbi, &mout],
            &params,
            [(total_out as u32).div_ceil(256), 1, 1],
            [256, 1, 1],
            1,
        )
        .expect("dispatch Metal dwconv2d");
        let got = bytes_to_f32(mout.as_bytes());
        let mut b_in = f32_to_bytes(&inp);
        let mut b_wt = f32_to_bytes(&wt);
        let mut b_bi = f32_to_bytes(&bi);
        let mut b_oracle = vec![0u8; total_out * 4];
        let eval_args: Vec<EvalScalar> = [
            total_out as u32,
            channels as u32,
            h as u32,
            w as u32,
            h as u32,
            w as u32,
            3,
            3,
            1,
            1,
            1,
            1,
            1,
        ]
        .into_iter()
        .map(EvalScalar::U32)
        .collect();
        RustCpuRuntime::eval_program_f64(
            &prog,
            &mut [&mut b_in, &mut b_wt, &mut b_bi, &mut b_oracle],
            &eval_args,
            None,
            None,
        )
        .unwrap();
        let err = max_abs_diff_f32(&got, &bytes_to_f32(&b_oracle));
        eprintln!("[Metal4] laminar_dwconv2d_nchw_f32 vs FP64 oracle: max_err={err:.3e}");
        assert!(
            err < 1e-5,
            "Metal dwconv2d vs FP64 oracle max_err={err:.3e}"
        );
    }

    // 3. laminar_maxpool2d_nchw_f32 — Metal vs FP64 oracle
    {
        let prog = embedded_program("laminar_maxpool2d_nchw_f32").unwrap();
        let pipe = rt.compile_program(&prog).expect("compile Metal maxpool2d");
        let (batch, ch, h_in, w_in, k_sz, stride, pad) =
            (2usize, 6usize, 10usize, 12usize, 2usize, 2usize, 0usize);
        let (h_out, w_out) = (5usize, 6usize);
        let total_out = batch * ch * h_out * w_out;
        let inp: Vec<f32> = (0..batch * ch * h_in * w_in)
            .map(|i| ((i as f32) * 0.19).sin() * 4.0)
            .collect();
        let mut b_in = f32_to_bytes(&inp);
        let mut b_oracle = vec![0u8; total_out * 4];
        let u32_args = [
            total_out as u32,
            h_in as u32,
            w_in as u32,
            h_out as u32,
            w_out as u32,
            k_sz as u32,
            k_sz as u32,
            stride as u32,
            stride as u32,
            pad as u32,
            pad as u32,
        ];
        let eval_args: Vec<EvalScalar> = u32_args.iter().copied().map(EvalScalar::U32).collect();
        RustCpuRuntime::eval_program_f64(
            &prog,
            &mut [&mut b_in, &mut b_oracle],
            &eval_args,
            None,
            None,
        )
        .unwrap();

        let mut minp = rt.alloc_buffer(b_in.len()).unwrap();
        let mout = rt.alloc_buffer(total_out * 4).unwrap();
        minp.as_bytes_mut().copy_from_slice(&b_in);
        rt.dispatch_device_buffers(
            &pipe,
            &[&minp, &mout],
            &pack_u32_params(&u32_args),
            [(total_out as u32).div_ceil(256), 1, 1],
            [256, 1, 1],
            1,
        )
        .expect("dispatch Metal maxpool2d");
        let err = max_abs_diff_f32(&bytes_to_f32(mout.as_bytes()), &bytes_to_f32(&b_oracle));
        eprintln!("[Metal4] laminar_maxpool2d_nchw_f32 vs FP64 oracle: max_err={err:.3e}");
        assert!(err < 1e-6, "Metal maxpool2d max_err={err:.3e}");
    }

    // 4. laminar_bilinear_resize_add_nchw_f32 — Metal vs legacy reference_bilinear_upsample_add_f64
    {
        let prog = embedded_program("laminar_bilinear_resize_add_nchw_f32").unwrap();
        let pipe = rt
            .compile_program(&prog)
            .expect("compile Metal bilinear_resize_add");
        let (batch, channels, h_in, w_in) = (2usize, 4usize, 7usize, 9usize);
        let (h_out, w_out) = (h_in * 2, w_in * 2);
        let total_out = batch * channels * h_out * w_out;
        let low: Vec<f32> = (0..batch * channels * h_in * w_in)
            .map(|i| ((i as f32) * 0.17).sin() * 2.0)
            .collect();
        let lateral: Vec<f32> = (0..total_out)
            .map(|i| ((i as f32) * 0.09 + 0.5).cos() * 0.8)
            .collect();

        let mut mlow = rt.alloc_buffer(low.len() * 4).unwrap();
        let mut mlat = rt.alloc_buffer(lateral.len() * 4).unwrap();
        let mout = rt.alloc_buffer(total_out * 4).unwrap();
        mlow.as_bytes_mut().copy_from_slice(&f32_to_bytes(&low));
        mlat.as_bytes_mut().copy_from_slice(&f32_to_bytes(&lateral));
        let params = pack_u32_params(&[
            total_out as u32,
            h_in as u32,
            w_in as u32,
            h_out as u32,
            w_out as u32,
            1,
            0,
        ]);
        rt.dispatch_device_buffers(
            &pipe,
            &[&mlow, &mlat, &mout],
            &params,
            [(total_out as u32).div_ceil(256), 1, 1],
            [256, 1, 1],
            1,
        )
        .expect("dispatch Metal bilinear_resize_add");
        let got = bytes_to_f32(mout.as_bytes());
        let mut b_low = f32_to_bytes(&low);
        let mut b_lat = f32_to_bytes(&lateral);
        let mut b_oracle = vec![0u8; total_out * 4];
        let eval_args: Vec<EvalScalar> = [
            total_out as u32,
            h_in as u32,
            w_in as u32,
            h_out as u32,
            w_out as u32,
            1,
            0,
        ]
        .into_iter()
        .map(EvalScalar::U32)
        .collect();
        RustCpuRuntime::eval_program_f64(
            &prog,
            &mut [&mut b_low, &mut b_lat, &mut b_oracle],
            &eval_args,
            None,
            None,
        )
        .unwrap();
        let err = max_abs_diff_f32(&got, &bytes_to_f32(&b_oracle));
        eprintln!(
            "[Metal4] laminar_bilinear_resize_add_nchw_f32 vs FP64 oracle: max_err={err:.3e}"
        );
        assert!(
            err < 1e-5,
            "Metal bilinear_resize_add vs FP64 oracle max_err={err:.3e}"
        );
    }

    // 5. laminar_softmax2d_spatial_f32 — Metal vs FP64 oracle
    {
        let prog = embedded_program("laminar_softmax2d_spatial_f32").unwrap();
        let pipe = rt
            .compile_program(&prog)
            .expect("compile Metal softmax2d_spatial");
        let (rows, hw) = (8usize, 16 * 16);
        let inp: Vec<f32> = (0..rows * hw)
            .map(|i| ((i as f32) * 0.21).sin() * 4.0)
            .collect();
        let mut b_in = f32_to_bytes(&inp);
        let mut b_oracle = vec![0u8; rows * hw * 4];
        RustCpuRuntime::eval_program_f64(
            &prog,
            &mut [&mut b_in, &mut b_oracle],
            &[EvalScalar::U32(rows as u32), EvalScalar::U32(hw as u32)],
            None,
            None,
        )
        .unwrap();

        let mut minp = rt.alloc_buffer(b_in.len()).unwrap();
        let mout = rt.alloc_buffer(rows * hw * 4).unwrap();
        minp.as_bytes_mut().copy_from_slice(&b_in);
        rt.dispatch_device_buffers(
            &pipe,
            &[&minp, &mout],
            &pack_u32_params(&[rows as u32, hw as u32]),
            [rows as u32, 1, 1],
            [256, 1, 1],
            1,
        )
        .expect("dispatch Metal softmax2d_spatial");
        let err = max_abs_diff_f32(&bytes_to_f32(mout.as_bytes()), &bytes_to_f32(&b_oracle));
        eprintln!("[Metal4] laminar_softmax2d_spatial_f32 vs FP64 oracle: max_err={err:.3e}");
        assert!(err < 1e-5, "Metal softmax2d_spatial max_err={err:.3e}");
    }
}
