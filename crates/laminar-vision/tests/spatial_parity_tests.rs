//! Cross-check tests verifying canonical `stdlib/core/spatial.lam` `BlockIr` kernels
//! against `laminar-vision`'s legacy FP64 reference implementations.

use laminar_core::dsl::{EvalPrecision, EvalScalar, eval_canonical_block_ir};
use laminar_vision::{
    L0Activation, L0ResidualMode, reference_bilinear_upsample_add_f64, reference_conv2d_l0_f64,
    reference_dwconv3x3_f64,
};

fn f32_bytes(xs: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(xs.len() * 4);
    for &x in xs {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn bytes_to_f32(bs: &[u8]) -> Vec<f32> {
    bs.as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect()
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "Cross-checks conv2d, dwconv2d, and bilinear_resize_add against legacy Vision FP64 references."
)]
fn spatial_lam_kernels_match_legacy_vision_fp64_references() {
    // 1. laminar_conv2d_nchw_f32 vs reference_conv2d_l0_f64 (Identity, ReLU, SiLU; stride 1 & 2)
    for (k, s, p, act_mode, l0_act) in [
        (3usize, 1usize, 1usize, 0u32, L0Activation::Identity),
        (3, 1, 1, 1, L0Activation::ReLU),
        (3, 2, 1, 2, L0Activation::SiLU),
        (1, 1, 0, 1, L0Activation::ReLU),
    ] {
        let (c_in, c_out, h_in, w_in) = (4usize, 6usize, 7usize, 9usize);
        let h_out = (h_in + 2 * p - k) / s + 1;
        let w_out = (w_in + 2 * p - k) / s + 1;
        let total_out = c_out * h_out * w_out;
        let input: Vec<f32> = (0..c_in * h_in * w_in)
            .map(|i| ((i as f32) * 0.13 + 0.2).sin() * 1.5)
            .collect();
        let weight: Vec<f32> = (0..c_out * c_in * k * k)
            .map(|i| ((i as f32) * 0.19 - 0.3).cos() * 0.6)
            .collect();
        let bias: Vec<f32> = (0..c_out)
            .map(|i| ((i as f32) * 0.31).sin() * 0.25)
            .collect();

        let expected = reference_conv2d_l0_f64(
            &input,
            &weight,
            &bias,
            None,
            c_in,
            c_out,
            h_in,
            w_in,
            k,
            s,
            p,
            l0_act,
            L0ResidualMode::None,
        )
        .unwrap();

        let mut in_b = f32_bytes(&input);
        let mut w_b = f32_bytes(&weight);
        let mut b_b = f32_bytes(&bias);
        let mut out_b = vec![0u8; total_out * 4];
        let scalars = [
            EvalScalar::U32(total_out as u32),
            EvalScalar::U32(c_in as u32),
            EvalScalar::U32(h_in as u32),
            EvalScalar::U32(w_in as u32),
            EvalScalar::U32(c_out as u32),
            EvalScalar::U32(h_out as u32),
            EvalScalar::U32(w_out as u32),
            EvalScalar::U32(k as u32),
            EvalScalar::U32(k as u32),
            EvalScalar::U32(s as u32),
            EvalScalar::U32(s as u32),
            EvalScalar::U32(p as u32),
            EvalScalar::U32(p as u32),
            EvalScalar::U32(act_mode),
        ];
        eval_canonical_block_ir(
            "laminar_conv2d_nchw_f32",
            &mut [&mut in_b, &mut w_b, &mut b_b, &mut out_b],
            &scalars,
            EvalPrecision::F32,
        )
        .unwrap();
        let got = bytes_to_f32(&out_b);
        let max_err = got
            .iter()
            .zip(expected.iter())
            .map(|(&a, &b)| f64::from((a - b).abs()))
            .fold(0.0_f64, f64::max);
        assert!(
            max_err < 1e-5,
            "conv2d (k={k}, s={s}, p={p}, act={act_mode}) max_err={max_err:.3e} >= 1e-5"
        );
    }

    // 2. laminar_dwconv2d_nchw_f32 vs reference_dwconv3x3_f64 (Identity, ReLU, SiLU)
    for (act_mode, l0_act) in [
        (0u32, L0Activation::Identity),
        (1, L0Activation::ReLU),
        (2, L0Activation::SiLU),
    ] {
        let (channels, h, w) = (8usize, 7usize, 9usize);
        let total_out = channels * h * w;
        let input: Vec<f32> = (0..total_out)
            .map(|i| ((i as f32) * 0.11).sin() * 1.4)
            .collect();
        let weight: Vec<f32> = (0..channels * 9)
            .map(|i| ((i as f32) * 0.23).cos() * 0.7)
            .collect();
        let bias: Vec<f32> = (0..channels)
            .map(|i| ((i as f32) * 0.37).sin() * 0.2)
            .collect();

        let expected = reference_dwconv3x3_f64(
            &input,
            &weight,
            &bias,
            None,
            channels,
            h,
            w,
            l0_act,
            L0ResidualMode::None,
        )
        .unwrap();

        let mut in_b = f32_bytes(&input);
        let mut w_b = f32_bytes(&weight);
        let mut b_b = f32_bytes(&bias);
        let mut out_b = vec![0u8; total_out * 4];
        let scalars = [
            EvalScalar::U32(total_out as u32),
            EvalScalar::U32(channels as u32),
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
            EvalScalar::U32(act_mode),
        ];
        eval_canonical_block_ir(
            "laminar_dwconv2d_nchw_f32",
            &mut [&mut in_b, &mut w_b, &mut b_b, &mut out_b],
            &scalars,
            EvalPrecision::F32,
        )
        .unwrap();
        let got = bytes_to_f32(&out_b);
        let max_err = got
            .iter()
            .zip(expected.iter())
            .map(|(&a, &b)| f64::from((a - b).abs()))
            .fold(0.0_f64, f64::max);
        assert!(
            max_err < 1e-5,
            "dwconv2d (act={act_mode}) max_err={max_err:.3e} >= 1e-5"
        );
    }

    // 3. laminar_bilinear_resize_add_nchw_f32 vs reference_bilinear_upsample_add_f64
    {
        let (batch, channels, h_in, w_in) = (2usize, 4usize, 5usize, 7usize);
        let (h_out, w_out) = (h_in * 2, w_in * 2);
        let total_out = batch * channels * h_out * w_out;
        let low: Vec<f32> = (0..batch * channels * h_in * w_in)
            .map(|i| ((i as f32) * 0.17).sin() * 2.0)
            .collect();
        let lateral: Vec<f32> = (0..total_out)
            .map(|i| ((i as f32) * 0.09 + 0.5).cos() * 0.8)
            .collect();
        let expected =
            reference_bilinear_upsample_add_f64(&low, &lateral, batch, channels, h_in, w_in)
                .unwrap();

        let mut low_b = f32_bytes(&low);
        let mut lat_b = f32_bytes(&lateral);
        let mut out_b = vec![0u8; total_out * 4];
        let scalars = [
            EvalScalar::U32(total_out as u32),
            EvalScalar::U32(h_in as u32),
            EvalScalar::U32(w_in as u32),
            EvalScalar::U32(h_out as u32),
            EvalScalar::U32(w_out as u32),
            EvalScalar::U32(1),
            EvalScalar::U32(0),
        ];
        eval_canonical_block_ir(
            "laminar_bilinear_resize_add_nchw_f32",
            &mut [&mut low_b, &mut lat_b, &mut out_b],
            &scalars,
            EvalPrecision::F32,
        )
        .unwrap();
        let got = bytes_to_f32(&out_b);
        let max_err = got
            .iter()
            .zip(expected.iter())
            .map(|(&a, &b)| f64::from((a - b).abs()))
            .fold(0.0_f64, f64::max);
        assert!(
            max_err < 1e-5,
            "bilinear_resize_add max_err={max_err:.3e} >= 1e-5"
        );
    }
}
