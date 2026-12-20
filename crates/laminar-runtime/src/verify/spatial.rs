//! Generic 2D/4D spatial ML operator verification suite (`stdlib/core/spatial.lam`).
//!
//! Verifies all 5 canonical BlockIr spatial kernels (`laminar_conv2d_nchw_f32`,
//! `laminar_dwconv2d_nchw_f32`, `laminar_maxpool2d_nchw_f32`,
//! `laminar_bilinear_resize_add_nchw_f32`, `laminar_softmax2d_spatial_f32`) on Metal, CUDA,
//! Vulkan, and pure-Rust CPU with `0x7FC00000` F32 qNaN guard canaries, back-to-back bit-exact
//! determinism checks, and automatic `FP64` `eval_canonical_block_ir` oracles.

use laminar_core::dsl::{EvalPrecision, EvalScalar, eval_canonical_block_ir};

use super::{
    DispatchStep, GpuExecutor, GuardedBufArg, OutputElemFormat, ScalarArg, VerifyCaseResult,
    VerifyConfig, VerifyContract, VerifyInputSuite, bytes_to_f32_vec, evaluate_output_contract,
    f32_slice_to_bytes,
};

fn synth_f32_spatial(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        let u = ((x >> 40) as f32) / ((1u32 << 24) as f32);
        out.push((u * 2.0 - 1.0) * scale);
    }
    out
}

fn eval_f64_oracle(
    symbol: &str,
    inputs: &[&[f32]],
    out_len: usize,
    scalars: &[ScalarArg],
) -> anyhow::Result<Vec<f64>> {
    let mut bufs: Vec<Vec<u8>> = inputs.iter().map(|s| f32_slice_to_bytes(s)).collect();
    bufs.push(vec![0u8; out_len * 4]);
    let mut slices: Vec<&mut [u8]> = bufs.iter_mut().map(Vec::as_mut_slice).collect();
    let eval_scalars: Vec<EvalScalar> = scalars
        .iter()
        .map(|&s| match s {
            ScalarArg::U32(v) => EvalScalar::U32(v),
            ScalarArg::F32(v) => EvalScalar::F32(v),
        })
        .collect();
    eval_canonical_block_ir(symbol, &mut slices, &eval_scalars, EvalPrecision::F64)?;
    let out_bytes = bufs.last().map_or(&[][..], Vec::as_slice);
    Ok(bytes_to_f32_vec(out_bytes)
        .into_iter()
        .map(f64::from)
        .collect())
}

#[expect(
    clippy::too_many_lines,
    reason = "Verifies all 5 canonical spatial kernels across standard and stress shapes."
)]
pub(super) fn verify_spatial_suite(
    exec: &mut GpuExecutor,
    cfg: &VerifyConfig,
    results: &mut Vec<VerifyCaseResult>,
) -> anyhow::Result<()> {
    let guard = cfg.guard_canary_bytes;
    let backend = exec.label().to_owned();
    let f32_contract = VerifyContract {
        max_abs_err: 1e-4,
        max_rel_l2_err: 1e-4,
        guard_canary_bytes: guard,
        ..VerifyContract::default()
    };

    // 1. laminar_conv2d_nchw_f32 (3x3 s=1 p=1 SiLU + stress 3x3 s=2 p=1 ReLU multi-batch)
    if cfg.matches_kernel("laminar_conv2d_nchw_f32") {
        for (case_name, n, c_in, c_out, h_in, w_in, k, s, p, act_mode, suite_tag) in [
            (
                "conv3x3_s1_p1_silu",
                2usize,
                4usize,
                6usize,
                9usize,
                11usize,
                3usize,
                1usize,
                1usize,
                2u32,
                VerifyInputSuite::NormalRandom,
            ),
            (
                "conv3x3_s2_p1_relu_partial",
                2,
                5,
                7,
                13,
                15,
                3,
                2,
                1,
                1,
                VerifyInputSuite::PartialTileAndRingWrap,
            ),
        ] {
            if !cfg.stress && suite_tag != VerifyInputSuite::NormalRandom {
                continue;
            }
            let h_out = (h_in + 2 * p - k) / s + 1;
            let w_out = (w_in + 2 * p - k) / s + 1;
            let total_out = n * c_out * h_out * w_out;
            let input = synth_f32_spatial(n * c_in * h_in * w_in, 5101 + u64::from(act_mode), 1.5);
            let weight = synth_f32_spatial(c_out * c_in * k * k, 5102 + u64::from(act_mode), 0.5);
            let bias = synth_f32_spatial(c_out, 5103 + u64::from(act_mode), 0.25);
            let scalars = vec![
                ScalarArg::U32(total_out as u32),
                ScalarArg::U32(c_in as u32),
                ScalarArg::U32(h_in as u32),
                ScalarArg::U32(w_in as u32),
                ScalarArg::U32(c_out as u32),
                ScalarArg::U32(h_out as u32),
                ScalarArg::U32(w_out as u32),
                ScalarArg::U32(k as u32),
                ScalarArg::U32(k as u32),
                ScalarArg::U32(s as u32),
                ScalarArg::U32(s as u32),
                ScalarArg::U32(p as u32),
                ScalarArg::U32(p as u32),
                ScalarArg::U32(act_mode),
            ];
            let expected = eval_f64_oracle(
                "laminar_conv2d_nchw_f32",
                &[&input, &weight, &bias],
                total_out,
                &scalars,
            )?;
            let bufs = vec![
                GuardedBufArg::input_f32(&input),
                GuardedBufArg::input_f32(&weight),
                GuardedBufArg::input_f32(&bias),
                GuardedBufArg::output_f32(total_out),
            ];
            let steps = vec![DispatchStep {
                symbol: "laminar_conv2d_nchw_f32",
                buf_indices: vec![0, 1, 2, 3],
                scalars,
                grid: [(total_out as u32).div_ceil(256), 1, 1],
                block: [256, 1, 1],
            }];
            let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
            results.push(evaluate_output_contract(
                "laminar_conv2d_nchw_f32",
                case_name,
                suite_tag,
                &backend,
                OutputElemFormat::F32,
                &expected,
                &out.run1[3],
                &out.run2[3],
                out.guard_corrupted,
                &f32_contract,
            ));
        }
    }

    // 2. laminar_dwconv2d_nchw_f32 (3x3 s=1 p=1 SiLU + stress 5x5 s=2 p=2 Identity)
    if cfg.matches_kernel("laminar_dwconv2d_nchw_f32") {
        for (case_name, n, channels, h_in, w_in, k, s, p, act_mode, suite_tag) in [
            (
                "dwconv3x3_s1_p1_silu",
                2usize,
                8usize,
                11usize,
                13usize,
                3usize,
                1usize,
                1usize,
                2u32,
                VerifyInputSuite::NormalRandom,
            ),
            (
                "dwconv5x5_s2_p2_id",
                2,
                7,
                14,
                17,
                5,
                2,
                2,
                0,
                VerifyInputSuite::PartialTileAndRingWrap,
            ),
        ] {
            if !cfg.stress && suite_tag != VerifyInputSuite::NormalRandom {
                continue;
            }
            let h_out = (h_in + 2 * p - k) / s + 1;
            let w_out = (w_in + 2 * p - k) / s + 1;
            let total_out = n * channels * h_out * w_out;
            let input = synth_f32_spatial(n * channels * h_in * w_in, 5201 + k as u64, 1.5);
            let weight = synth_f32_spatial(channels * k * k, 5202 + k as u64, 0.5);
            let bias = synth_f32_spatial(channels, 5203 + k as u64, 0.25);
            let scalars = vec![
                ScalarArg::U32(total_out as u32),
                ScalarArg::U32(channels as u32),
                ScalarArg::U32(h_in as u32),
                ScalarArg::U32(w_in as u32),
                ScalarArg::U32(h_out as u32),
                ScalarArg::U32(w_out as u32),
                ScalarArg::U32(k as u32),
                ScalarArg::U32(k as u32),
                ScalarArg::U32(s as u32),
                ScalarArg::U32(s as u32),
                ScalarArg::U32(p as u32),
                ScalarArg::U32(p as u32),
                ScalarArg::U32(act_mode),
            ];
            let expected = eval_f64_oracle(
                "laminar_dwconv2d_nchw_f32",
                &[&input, &weight, &bias],
                total_out,
                &scalars,
            )?;
            let bufs = vec![
                GuardedBufArg::input_f32(&input),
                GuardedBufArg::input_f32(&weight),
                GuardedBufArg::input_f32(&bias),
                GuardedBufArg::output_f32(total_out),
            ];
            let steps = vec![DispatchStep {
                symbol: "laminar_dwconv2d_nchw_f32",
                buf_indices: vec![0, 1, 2, 3],
                scalars,
                grid: [(total_out as u32).div_ceil(256), 1, 1],
                block: [256, 1, 1],
            }];
            let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
            results.push(evaluate_output_contract(
                "laminar_dwconv2d_nchw_f32",
                case_name,
                suite_tag,
                &backend,
                OutputElemFormat::F32,
                &expected,
                &out.run1[3],
                &out.run2[3],
                out.guard_corrupted,
                &f32_contract,
            ));
        }
    }

    // 3. laminar_maxpool2d_nchw_f32 (2x2 s=2 p=0 + stress 5x5 s=1 p=2 SPPF-style)
    if cfg.matches_kernel("laminar_maxpool2d_nchw_f32") {
        for (case_name, n, channels, h_in, w_in, k, s, p, suite_tag) in [
            (
                "maxpool2x2_s2_p0",
                2usize,
                6usize,
                12usize,
                14usize,
                2usize,
                2usize,
                0usize,
                VerifyInputSuite::NormalRandom,
            ),
            (
                "maxpool5x5_s1_p2_sppf",
                2,
                5,
                11,
                13,
                5,
                1,
                2,
                VerifyInputSuite::PartialTileAndRingWrap,
            ),
        ] {
            if !cfg.stress && suite_tag != VerifyInputSuite::NormalRandom {
                continue;
            }
            let h_out = (h_in + 2 * p - k) / s + 1;
            let w_out = (w_in + 2 * p - k) / s + 1;
            let total_out = n * channels * h_out * w_out;
            let input = synth_f32_spatial(n * channels * h_in * w_in, 5301 + k as u64, 3.0);
            let scalars = vec![
                ScalarArg::U32(total_out as u32),
                ScalarArg::U32(h_in as u32),
                ScalarArg::U32(w_in as u32),
                ScalarArg::U32(h_out as u32),
                ScalarArg::U32(w_out as u32),
                ScalarArg::U32(k as u32),
                ScalarArg::U32(k as u32),
                ScalarArg::U32(s as u32),
                ScalarArg::U32(s as u32),
                ScalarArg::U32(p as u32),
                ScalarArg::U32(p as u32),
            ];
            let expected =
                eval_f64_oracle("laminar_maxpool2d_nchw_f32", &[&input], total_out, &scalars)?;
            let bufs = vec![
                GuardedBufArg::input_f32(&input),
                GuardedBufArg::output_f32(total_out),
            ];
            let steps = vec![DispatchStep {
                symbol: "laminar_maxpool2d_nchw_f32",
                buf_indices: vec![0, 1],
                scalars,
                grid: [(total_out as u32).div_ceil(256), 1, 1],
                block: [256, 1, 1],
            }];
            let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
            results.push(evaluate_output_contract(
                "laminar_maxpool2d_nchw_f32",
                case_name,
                suite_tag,
                &backend,
                OutputElemFormat::F32,
                &expected,
                &out.run1[1],
                &out.run2[1],
                out.guard_corrupted,
                &f32_contract,
            ));
        }
    }

    // 4. laminar_bilinear_resize_add_nchw_f32 (2x upsample + skip + non-integer resize + ReLU)
    if cfg.matches_kernel("laminar_bilinear_resize_add_nchw_f32") {
        for (case_name, n, c, h_in, w_in, h_out, w_out, has_skip, apply_relu, suite_tag) in [
            (
                "upsample2x_skip",
                2usize,
                4usize,
                7usize,
                9usize,
                14usize,
                18usize,
                1u32,
                0u32,
                VerifyInputSuite::NormalRandom,
            ),
            (
                "non_int_resize_relu_noskip",
                2,
                5,
                6,
                8,
                11,
                15,
                0,
                1,
                VerifyInputSuite::PartialTileAndRingWrap,
            ),
        ] {
            if !cfg.stress && suite_tag != VerifyInputSuite::NormalRandom {
                continue;
            }
            let total_out = n * c * h_out * w_out;
            let input = synth_f32_spatial(n * c * h_in * w_in, 5401 + u64::from(has_skip), 2.0);
            let skip = if has_skip != 0 {
                synth_f32_spatial(total_out, 5402 + u64::from(has_skip), 1.0)
            } else {
                vec![0.0_f32; 1]
            };
            let scalars = vec![
                ScalarArg::U32(total_out as u32),
                ScalarArg::U32(h_in as u32),
                ScalarArg::U32(w_in as u32),
                ScalarArg::U32(h_out as u32),
                ScalarArg::U32(w_out as u32),
                ScalarArg::U32(has_skip),
                ScalarArg::U32(apply_relu),
            ];
            let expected = eval_f64_oracle(
                "laminar_bilinear_resize_add_nchw_f32",
                &[&input, &skip],
                total_out,
                &scalars,
            )?;
            let bufs = vec![
                GuardedBufArg::input_f32(&input),
                GuardedBufArg::input_f32(&skip),
                GuardedBufArg::output_f32(total_out),
            ];
            let steps = vec![DispatchStep {
                symbol: "laminar_bilinear_resize_add_nchw_f32",
                buf_indices: vec![0, 1, 2],
                scalars,
                grid: [(total_out as u32).div_ceil(256), 1, 1],
                block: [256, 1, 1],
            }];
            let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
            results.push(evaluate_output_contract(
                "laminar_bilinear_resize_add_nchw_f32",
                case_name,
                suite_tag,
                &backend,
                OutputElemFormat::F32,
                &expected,
                &out.run1[2],
                &out.run2[2],
                out.guard_corrupted,
                &f32_contract,
            ));
        }
    }

    // 5. laminar_softmax2d_spatial_f32 (16x16 + stress 19x23 large-logit shift)
    if cfg.matches_kernel("laminar_softmax2d_spatial_f32") {
        for (case_name, rows, hw, scale, suite_tag) in [
            (
                "spatial_16x16",
                8usize,
                256usize,
                3.0_f32,
                VerifyInputSuite::NormalRandom,
            ),
            (
                "spatial_19x23_high_range",
                6,
                19 * 23,
                25.0,
                VerifyInputSuite::ScaleRescaleStress,
            ),
        ] {
            if !cfg.stress && suite_tag != VerifyInputSuite::NormalRandom {
                continue;
            }
            let total = rows * hw;
            let input = synth_f32_spatial(total, 5501 + hw as u64, scale);
            let scalars = vec![ScalarArg::U32(rows as u32), ScalarArg::U32(hw as u32)];
            let expected =
                eval_f64_oracle("laminar_softmax2d_spatial_f32", &[&input], total, &scalars)?;
            let bufs = vec![
                GuardedBufArg::input_f32(&input),
                GuardedBufArg::output_f32(total),
            ];
            let steps = vec![DispatchStep {
                symbol: "laminar_softmax2d_spatial_f32",
                buf_indices: vec![0, 1],
                scalars,
                grid: [rows as u32, 1, 1],
                block: [256, 1, 1],
            }];
            let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
            results.push(evaluate_output_contract(
                "laminar_softmax2d_spatial_f32",
                case_name,
                suite_tag,
                &backend,
                OutputElemFormat::F32,
                &expected,
                &out.run1[1],
                &out.run2[1],
                out.guard_corrupted,
                &f32_contract,
            ));
        }
    }

    Ok(())
}
