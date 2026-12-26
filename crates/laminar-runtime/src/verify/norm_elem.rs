//! Norm, elementwise, embedding, argmax, and activation-quantization verification suite.

use laminar_core::dsl::{
    NormWeightMode,
    reference_eval::{
        bf16_to_f64, dequant_nvfp4_block16, f64_to_bf16, fp8_e4m3_to_f64, ref_add_inplace_bf16,
        ref_argmax_f32, ref_embed_nvfp4_bf16, ref_post_norm_add_rmsnorm_bf16,
        ref_quant_act_fp8_e4m3, ref_quant_act_nvfp4, ref_relu2_bf16, ref_rmsnorm_bf16,
        ref_swiglu_bf16,
    },
};

use crate::parity::TestInputSuite;

use super::{
    DispatchStep, GpuExecutor, GuardedBufArg, OutputElemFormat, ScalarArg, VerifyCaseResult,
    VerifyConfig, VerifyContract, VerifyInputSuite, bf16_vec_to_f64, bytes_to_f32_vec,
    evaluate_output_contract, f32_slice_to_bytes, synth_bf16, synth_nvfp4_weights,
};

#[expect(
    clippy::too_many_lines,
    reason = "Verifies all 6 canonical norm/elementwise/utility kernels against pure-Rust f64 oracles."
)]
pub(super) fn verify_norm_suite(
    exec: &mut GpuExecutor,
    cfg: &VerifyConfig,
    results: &mut Vec<VerifyCaseResult>,
) -> anyhow::Result<()> {
    let guard = cfg.guard_canary_bytes;
    let backend = exec.label().to_owned();

    // 1. laminar_rmsnorm_bf16 (Standard + OnePlusW + non-power-of-two dim)
    if cfg.matches_kernel("laminar_rmsnorm_bf16") {
        for (case_name, dim, plus_one, suite_tag) in [
            (
                "standard_d256",
                256usize,
                0u32,
                VerifyInputSuite::NormalRandom,
            ),
            (
                "one_plus_w_d512",
                512usize,
                1u32,
                VerifyInputSuite::NormalRandom,
            ),
            (
                "partial_d192_1p",
                192usize,
                1u32,
                VerifyInputSuite::PartialTileAndRingWrap,
            ),
        ] {
            if !cfg.stress && suite_tag != VerifyInputSuite::NormalRandom {
                continue;
            }
            let rows = 5usize;
            let eps = 1e-6_f32;
            let x = synth_bf16(rows * dim, TestInputSuite::NormalRandom, 101 + dim as u64);
            let w = synth_bf16(dim, TestInputSuite::NormalRandom, 202 + dim as u64);
            let mode = if plus_one != 0 {
                NormWeightMode::OnePlusW
            } else {
                NormWeightMode::Standard
            };
            let expected = bf16_vec_to_f64(&ref_rmsnorm_bf16(
                &x,
                Some(&w),
                rows,
                dim,
                f64::from(eps),
                mode,
            ));
            let bufs = vec![
                GuardedBufArg::input_bf16(&x),
                GuardedBufArg::input_bf16(&w),
                GuardedBufArg::output_bf16(rows * dim),
            ];
            let steps = vec![DispatchStep {
                symbol: "laminar_rmsnorm_bf16",
                buf_indices: vec![0, 1, 2],
                scalars: vec![
                    ScalarArg::F32(eps),
                    ScalarArg::U32(dim as u32),
                    ScalarArg::U32(rows as u32),
                    ScalarArg::U32(plus_one),
                ],
                grid: [rows as u32, 1, 1],
                block: [256, 1, 1],
            }];
            let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
            let contract = VerifyContract {
                max_abs_err: 0.04,
                max_rel_l2_err: 1.5e-2,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            };
            results.push(evaluate_output_contract(
                "laminar_rmsnorm_bf16",
                case_name,
                suite_tag,
                &backend,
                OutputElemFormat::Bf16,
                &expected,
                &out.run1[2],
                &out.run2[2],
                out.guard_corrupted,
                &contract,
            ));
        }
    }

    // 2. laminar_post_norm_add_rmsnorm_bf16 (verifies both mutated residual & out_normed)
    if cfg.matches_kernel("laminar_post_norm_add_rmsnorm_bf16") {
        let rows = 4usize;
        let dim = 256usize;
        let post_eps = 1e-6_f32;
        let next_eps = 1e-5_f32;
        let residual = synth_bf16(rows * dim, TestInputSuite::NormalRandom, 301);
        let sub_out = synth_bf16(rows * dim, TestInputSuite::NormalRandom, 302);
        let w_post = synth_bf16(dim, TestInputSuite::NormalRandom, 303);
        let w_next = synth_bf16(dim, TestInputSuite::NormalRandom, 304);
        let mut ref_res = residual.clone();
        let ref_norm = ref_post_norm_add_rmsnorm_bf16(
            &mut ref_res,
            &sub_out,
            &w_post,
            &w_next,
            rows,
            dim,
            f64::from(post_eps),
            f64::from(next_eps),
            true,
        );
        let bufs = vec![
            GuardedBufArg::inout_bf16(&residual),
            GuardedBufArg::input_bf16(&sub_out),
            GuardedBufArg::input_bf16(&w_post),
            GuardedBufArg::input_bf16(&w_next),
            GuardedBufArg::output_bf16(rows * dim),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_post_norm_add_rmsnorm_bf16",
            buf_indices: vec![0, 1, 2, 3, 4],
            scalars: vec![
                ScalarArg::F32(post_eps),
                ScalarArg::F32(next_eps),
                ScalarArg::U32(dim as u32),
                ScalarArg::U32(rows as u32),
                ScalarArg::U32(1),
            ],
            grid: [rows as u32, 1, 1],
            block: [256, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        let contract = VerifyContract {
            max_abs_err: 0.05,
            max_rel_l2_err: 1.5e-2,
            guard_canary_bytes: guard,
            ..VerifyContract::default()
        };
        results.push(evaluate_output_contract(
            "laminar_post_norm_add_rmsnorm_bf16",
            "fused_residual_and_next",
            VerifyInputSuite::NormalRandom,
            &backend,
            OutputElemFormat::Bf16,
            &bf16_vec_to_f64(&ref_norm),
            &out.run1[4],
            &out.run2[4],
            out.guard_corrupted,
            &contract,
        ));
    }

    // 2b. laminar_add_rmsnorm_bf16 (fused residual += sub_out + RMSNorm, standard & 1+w)
    if cfg.matches_kernel("laminar_add_rmsnorm_bf16") {
        let rows = 3usize;
        let dim = 256usize;
        let eps = 1e-5_f32;
        let sub_out = synth_bf16(rows * dim, TestInputSuite::NormalRandom, 351);
        let residual = synth_bf16(rows * dim, TestInputSuite::NormalRandom, 352);
        let w_next = synth_bf16(dim, TestInputSuite::NormalRandom, 353);
        let mut ref_res = residual.clone();
        ref_add_inplace_bf16(&mut ref_res, &sub_out);
        let ref_norm = ref_rmsnorm_bf16(
            &ref_res,
            Some(&w_next),
            rows,
            dim,
            f64::from(eps),
            laminar_core::dsl::NormWeightMode::Standard,
        );
        let bufs = vec![
            GuardedBufArg::inout_bf16(&residual),
            GuardedBufArg::input_bf16(&sub_out),
            GuardedBufArg::input_bf16(&w_next),
            GuardedBufArg::output_bf16(rows * dim),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_add_rmsnorm_bf16",
            buf_indices: vec![0, 1, 2, 3],
            scalars: vec![
                ScalarArg::F32(eps),
                ScalarArg::U32(dim as u32),
                ScalarArg::U32(rows as u32),
                ScalarArg::U32(0),
            ],
            grid: [rows as u32, 1, 1],
            block: [256, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        let contract = VerifyContract {
            max_abs_err: 0.05,
            max_rel_l2_err: 1.5e-2,
            guard_canary_bytes: guard,
            ..VerifyContract::default()
        };
        results.push(evaluate_output_contract(
            "laminar_add_rmsnorm_bf16",
            "fused_res_and_norm_d256",
            VerifyInputSuite::NormalRandom,
            &backend,
            OutputElemFormat::Bf16,
            &bf16_vec_to_f64(&ref_norm),
            &out.run1[3],
            &out.run2[3],
            out.guard_corrupted,
            &contract,
        ));
    }

    // 3. laminar_swiglu_bf16 (partial non-aligned element count = 1031)
    if cfg.matches_kernel("laminar_swiglu_bf16") {
        let n_elems = 1031usize;
        let gate = synth_bf16(n_elems, TestInputSuite::NormalRandom, 401);
        let up = synth_bf16(n_elems, TestInputSuite::NormalRandom, 402);
        let expected = bf16_vec_to_f64(&ref_swiglu_bf16(&gate, &up));
        let bufs = vec![
            GuardedBufArg::input_bf16(&gate),
            GuardedBufArg::input_bf16(&up),
            GuardedBufArg::output_bf16(n_elems),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_swiglu_bf16",
            buf_indices: vec![0, 1, 2],
            scalars: vec![ScalarArg::U32(n_elems as u32)],
            grid: [(n_elems as u32).div_ceil(256), 1, 1],
            block: [256, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        let contract = VerifyContract {
            max_abs_err: 0.02,
            max_rel_l2_err: 1.5e-2,
            guard_canary_bytes: guard,
            ..VerifyContract::default()
        };
        results.push(evaluate_output_contract(
            "laminar_swiglu_bf16",
            "partial_n1031",
            VerifyInputSuite::PartialTileAndRingWrap,
            &backend,
            OutputElemFormat::Bf16,
            &expected,
            &out.run1[2],
            &out.run2[2],
            out.guard_corrupted,
            &contract,
        ));
    }

    // 3b. laminar_relu2_bf16 (partial non-aligned element count = 1031, signed inputs)
    if cfg.matches_kernel("laminar_relu2_bf16") {
        let n_elems = 1031usize;
        let x = synth_bf16(n_elems, TestInputSuite::NormalRandom, 451);
        let expected = bf16_vec_to_f64(&ref_relu2_bf16(&x));
        let bufs = vec![
            GuardedBufArg::input_bf16(&x),
            GuardedBufArg::output_bf16(n_elems),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_relu2_bf16",
            buf_indices: vec![0, 1],
            scalars: vec![ScalarArg::U32(n_elems as u32)],
            grid: [(n_elems as u32).div_ceil(256), 1, 1],
            block: [256, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        let contract = VerifyContract {
            max_abs_err: 0.02,
            max_rel_l2_err: 1.5e-2,
            guard_canary_bytes: guard,
            ..VerifyContract::default()
        };
        results.push(evaluate_output_contract(
            "laminar_relu2_bf16",
            "partial_n1031",
            VerifyInputSuite::PartialTileAndRingWrap,
            &backend,
            OutputElemFormat::Bf16,
            &expected,
            &out.run1[1],
            &out.run2[1],
            out.guard_corrupted,
            &contract,
        ));
    }

    // 3c. laminar_gelu_bf16 (partial non-aligned element count = 1031)
    if cfg.matches_kernel("laminar_gelu_bf16") {
        let n_elems = 1031usize;
        let x = synth_bf16(n_elems, TestInputSuite::NormalRandom, 461);
        let expected: Vec<f64> = bf16_vec_to_f64(&x)
            .into_iter()
            .map(|v| {
                let inner = 0.797_884_560_8 * (v + 0.044_715 * v * v * v);
                0.5 * v * (1.0 + inner.tanh())
            })
            .collect();
        let bufs = vec![
            GuardedBufArg::input_bf16(&x),
            GuardedBufArg::output_bf16(n_elems),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_gelu_bf16",
            buf_indices: vec![0, 1],
            scalars: vec![ScalarArg::U32(n_elems as u32)],
            grid: [(n_elems as u32).div_ceil(256), 1, 1],
            block: [256, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        let contract = VerifyContract {
            max_abs_err: 0.05,
            max_rel_l2_err: 1.5e-2,
            guard_canary_bytes: guard,
            ..VerifyContract::default()
        };
        results.push(evaluate_output_contract(
            "laminar_gelu_bf16",
            "partial_n1031",
            VerifyInputSuite::PartialTileAndRingWrap,
            &backend,
            OutputElemFormat::Bf16,
            &expected,
            &out.run1[1],
            &out.run2[1],
            out.guard_corrupted,
            &contract,
        ));
    }

    // 3d. laminar_geglu_bf16 (partial non-aligned element count = 1031)
    if cfg.matches_kernel("laminar_geglu_bf16") {
        let n_elems = 1031usize;
        let gate = synth_bf16(n_elems, TestInputSuite::NormalRandom, 471);
        let up = synth_bf16(n_elems, TestInputSuite::NormalRandom, 472);
        let expected: Vec<f64> = bf16_vec_to_f64(&gate)
            .into_iter()
            .zip(bf16_vec_to_f64(&up))
            .map(|(g, u)| {
                let inner = 0.797_884_560_8 * (g + 0.044_715 * g * g * g);
                0.5 * g * (1.0 + inner.tanh()) * u
            })
            .collect();
        let bufs = vec![
            GuardedBufArg::input_bf16(&gate),
            GuardedBufArg::input_bf16(&up),
            GuardedBufArg::output_bf16(n_elems),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_geglu_bf16",
            buf_indices: vec![0, 1, 2],
            scalars: vec![ScalarArg::U32(n_elems as u32)],
            grid: [(n_elems as u32).div_ceil(256), 1, 1],
            block: [256, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        let contract = VerifyContract {
            max_abs_err: 0.05,
            max_rel_l2_err: 1.5e-2,
            guard_canary_bytes: guard,
            ..VerifyContract::default()
        };
        results.push(evaluate_output_contract(
            "laminar_geglu_bf16",
            "partial_n1031",
            VerifyInputSuite::PartialTileAndRingWrap,
            &backend,
            OutputElemFormat::Bf16,
            &expected,
            &out.run1[2],
            &out.run2[2],
            out.guard_corrupted,
            &contract,
        ));
    }

    // 4. laminar_add_inplace_bf16 (partial non-aligned element count = 1029)
    if cfg.matches_kernel("laminar_add_inplace_bf16") {
        let n_elems = 1029usize;
        let a = synth_bf16(n_elems, TestInputSuite::NormalRandom, 501);
        let b = synth_bf16(n_elems, TestInputSuite::NormalRandom, 502);
        let mut expected_bf16 = a.clone();
        ref_add_inplace_bf16(&mut expected_bf16, &b);
        let bufs = vec![GuardedBufArg::inout_bf16(&a), GuardedBufArg::input_bf16(&b)];
        let steps = vec![DispatchStep {
            symbol: "laminar_add_inplace_bf16",
            buf_indices: vec![0, 1],
            scalars: vec![ScalarArg::U32(n_elems as u32)],
            grid: [(n_elems as u32).div_ceil(256), 1, 1],
            block: [256, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        let contract = VerifyContract {
            max_abs_err: 0.02,
            max_rel_l2_err: 1.5e-2,
            guard_canary_bytes: guard,
            ..VerifyContract::default()
        };
        results.push(evaluate_output_contract(
            "laminar_add_inplace_bf16",
            "partial_n1029",
            VerifyInputSuite::PartialTileAndRingWrap,
            &backend,
            OutputElemFormat::Bf16,
            &bf16_vec_to_f64(&expected_bf16),
            &out.run1[0],
            &out.run2[0],
            out.guard_corrupted,
            &contract,
        ));
    }

    // 5. laminar_embed_nvfp4_bf16 (NormalRandom + ScaleRescaleStress with apply_norm)
    if cfg.matches_kernel("laminar_embed_nvfp4_bf16") {
        for (case_name, stress, apply_norm) in [
            ("normal_norm1", false, 1u32),
            ("scale_rescale_stress_norm0", true, 0u32),
        ] {
            if stress && !cfg.stress {
                continue;
            }
            let vocab = 16usize;
            let hidden = 256usize;
            let token_ids = vec![3u32, 0, 15, 7];
            let (w_u8, sc_u8, gs2) = synth_nvfp4_weights(vocab, hidden, stress, 601);
            let eps = 1e-6_f32;
            let expected = bf16_vec_to_f64(&ref_embed_nvfp4_bf16(
                &token_ids,
                &w_u8,
                &sc_u8,
                hidden,
                f64::from(gs2),
                f64::from(eps),
                apply_norm != 0,
            ));
            let bufs = vec![
                GuardedBufArg::input_u32(&token_ids),
                GuardedBufArg::input_u8(w_u8),
                GuardedBufArg::input_u8(sc_u8),
                GuardedBufArg::output_bf16(token_ids.len() * hidden),
            ];
            let steps = vec![DispatchStep {
                symbol: "laminar_embed_nvfp4_bf16",
                buf_indices: vec![0, 1, 2, 3],
                scalars: vec![
                    ScalarArg::F32(gs2),
                    ScalarArg::F32(eps),
                    ScalarArg::U32(hidden as u32),
                    ScalarArg::U32(token_ids.len() as u32),
                    ScalarArg::U32(apply_norm),
                ],
                grid: [token_ids.len() as u32, 1, 1],
                block: [256, 1, 1],
            }];
            let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
            let contract = VerifyContract {
                max_abs_err: if stress { 0.08 } else { 0.04 },
                max_rel_l2_err: 1.5e-2,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            };
            results.push(evaluate_output_contract(
                "laminar_embed_nvfp4_bf16",
                case_name,
                if stress {
                    VerifyInputSuite::ScaleRescaleStress
                } else {
                    VerifyInputSuite::NormalRandom
                },
                &backend,
                OutputElemFormat::Bf16,
                &expected,
                &out.run1[3],
                &out.run2[3],
                out.guard_corrupted,
                &contract,
            ));
        }
    }

    // 6. laminar_argmax_f32 (vectorized vocab=2048 + non-mult-of-4 vocab=1027 + tie breaking + all-negative row)
    if cfg.matches_kernel("laminar_argmax_f32") {
        for (case_name, vocab, suite_tag) in [
            (
                "vec_vocab2048_tiebreak",
                2048usize,
                VerifyInputSuite::NormalRandom,
            ),
            (
                "tail_vocab1027_tiebreak",
                1027usize,
                VerifyInputSuite::PartialTileAndRingWrap,
            ),
        ] {
            let n_rows = 4usize;
            let mut logits = vec![0.0_f32; n_rows * vocab];
            for r in 0..n_rows {
                for v in 0..vocab {
                    let x = ((r * 31 + v) as f32 * 0.13).sin() * 5.0;
                    logits[r * vocab + v] = if r == 2 { -10.0 - x.abs() } else { x };
                }
            }
            // Plant exact tie in row 1 at indices 42 and 900 -> lowest index 42 must win!
            logits[vocab + 42] = 99.5;
            logits[vocab + 900] = 99.5;
            // Plant max in the last element of row 3.
            logits[3 * vocab + (vocab - 1)] = 123.25;

            let expected: Vec<f64> = ref_argmax_f32(&logits, n_rows, vocab)
                .into_iter()
                .map(f64::from)
                .collect();
            let bufs = vec![
                GuardedBufArg::input_f32(&logits),
                GuardedBufArg::output_u32(n_rows),
            ];
            let steps = vec![DispatchStep {
                symbol: "laminar_argmax_f32",
                buf_indices: vec![0, 1],
                scalars: vec![ScalarArg::U32(n_rows as u32), ScalarArg::U32(vocab as u32)],
                grid: [n_rows as u32, 1, 1],
                block: [256, 1, 1],
            }];
            let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
            let contract = VerifyContract {
                max_abs_err: 0.0,
                max_rel_l2_err: 0.0,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            };
            results.push(evaluate_output_contract(
                "laminar_argmax_f32",
                case_name,
                suite_tag,
                &backend,
                OutputElemFormat::U32,
                &expected,
                &out.run1[1],
                &out.run2[1],
                out.guard_corrupted,
                &contract,
            ));
        }
    }

    // 7. laminar_quant_act_nvfp4 (Four-Over-Six NVFP4 activation quantizer: Normal + wide-range odd n_blk)
    if cfg.matches_kernel("laminar_quant_act_nvfp4") {
        for (case_name, m, k, stress, suite_tag) in [
            (
                "normal_m4_k256",
                4usize,
                256usize,
                false,
                VerifyInputSuite::NormalRandom,
            ),
            (
                "stress_m3_k144_wide_range",
                3usize,
                144usize,
                true,
                VerifyInputSuite::ScaleRescaleStress,
            ),
        ] {
            if !cfg.stress && stress {
                continue;
            }
            let mut x = synth_bf16(m * k, TestInputSuite::NormalRandom, 651 + k as u64);
            if stress {
                for r in 0..m {
                    let mult = match r {
                        0 => 48.0,
                        1 => 0.015,
                        _ => 180.0,
                    };
                    for c in 0..k {
                        x[r * k + c] = f64_to_bf16(bf16_to_f64(x[r * k + c]) * mult);
                    }
                }
            }
            let ref_q = ref_quant_act_nvfp4(&x, m, k);
            let bufs = vec![
                GuardedBufArg::input_bf16(&x),
                GuardedBufArg::output_u8(m * (k / 2)),
                GuardedBufArg::output_u8(m * (k / 16)),
                GuardedBufArg::output_f32(m),
            ];
            let steps = vec![DispatchStep {
                symbol: "laminar_quant_act_nvfp4",
                buf_indices: vec![0, 1, 2, 3],
                scalars: vec![ScalarArg::U32(m as u32), ScalarArg::U32(k as u32)],
                grid: [m as u32, 1, 1],
                block: [256, 1, 1],
            }];
            let out = exec.run_guarded_twice(&bufs, &steps, guard)?;

            let decode_mat = |u8_b: &[u8], sc_b: &[u8], outer_b: &[f32]| -> Vec<f64> {
                let n_blk = k / 16;
                let half_k = k / 2;
                let mut vals = Vec::with_capacity(m * k);
                for (r, &outer_r) in outer_b.iter().enumerate().take(m) {
                    for b in 0..n_blk {
                        vals.extend_from_slice(&dequant_nvfp4_block16(
                            &u8_b[r * half_k + b * 8..r * half_k + (b + 1) * 8],
                            sc_b[r * n_blk + b],
                            f64::from(outer_r),
                        ));
                    }
                }
                vals
            };
            let ref_deq = decode_mat(&ref_q.x_u8, &ref_q.x_sc, &ref_q.x_outer);
            let g1_outer = bytes_to_f32_vec(&out.run1[3]);
            let g2_outer = bytes_to_f32_vec(&out.run2[3]);
            let g1_deq: Vec<f32> = decode_mat(&out.run1[1], &out.run1[2], &g1_outer)
                .into_iter()
                .map(|v| v as f32)
                .collect();
            let g2_deq: Vec<f32> = decode_mat(&out.run2[1], &out.run2[2], &g2_outer)
                .into_iter()
                .map(|v| v as f32)
                .collect();
            let det_all = out.run1[1] == out.run2[1]
                && out.run1[2] == out.run2[2]
                && out.run1[3] == out.run2[3];
            let contract = VerifyContract {
                max_abs_err: if stress { 12.0 } else { 0.15 },
                max_rel_l2_err: 3.0e-2,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            };
            let mut res = evaluate_output_contract(
                "laminar_quant_act_nvfp4",
                case_name,
                suite_tag,
                &backend,
                OutputElemFormat::F32,
                &ref_deq,
                &f32_slice_to_bytes(&g1_deq),
                &f32_slice_to_bytes(&g2_deq),
                out.guard_corrupted,
                &contract,
            );
            if !det_all {
                res.deterministic = false;
                res.passed = false;
                res.failure_reason =
                    Some("non-deterministic NVFP4 quantizer output bytes".to_owned());
            }
            results.push(res);
        }
    }

    // 8. laminar_quant_act_fp8_e4m3 (Per-row dynamic FP8 E4M3 activation quantizer: Normal + odd k=263)
    if cfg.matches_kernel("laminar_quant_act_fp8_e4m3") {
        for (case_name, m, k, stress, suite_tag) in [
            (
                "normal_m4_k256",
                4usize,
                256usize,
                false,
                VerifyInputSuite::NormalRandom,
            ),
            (
                "partial_m3_k263_wide_range",
                3usize,
                263usize,
                true,
                VerifyInputSuite::PartialTileAndRingWrap,
            ),
        ] {
            if !cfg.stress && stress {
                continue;
            }
            let mut x = synth_bf16(m * k, TestInputSuite::NormalRandom, 671 + k as u64);
            if stress {
                for r in 0..m {
                    let mult = match r {
                        0 => 90.0,
                        1 => 0.005,
                        _ => 320.0,
                    };
                    for c in 0..k {
                        x[r * k + c] = f64_to_bf16(bf16_to_f64(x[r * k + c]) * mult);
                    }
                }
            }
            let ref_q = ref_quant_act_fp8_e4m3(&x, m, k);
            let bufs = vec![
                GuardedBufArg::input_bf16(&x),
                GuardedBufArg::output_u8(m * k),
                GuardedBufArg::output_f32(m),
            ];
            let steps = vec![DispatchStep {
                symbol: "laminar_quant_act_fp8_e4m3",
                buf_indices: vec![0, 1, 2],
                scalars: vec![ScalarArg::U32(m as u32), ScalarArg::U32(k as u32)],
                grid: [m as u32, 1, 1],
                block: [256, 1, 1],
            }];
            let out = exec.run_guarded_twice(&bufs, &steps, guard)?;

            let decode_fp8 = |fp8_b: &[u8], sc_b: &[f32]| -> Vec<f64> {
                let mut vals = Vec::with_capacity(m * k);
                for (r, &sc_r) in sc_b.iter().enumerate().take(m) {
                    for c in 0..k {
                        vals.push(fp8_e4m3_to_f64(fp8_b[r * k + c]) * f64::from(sc_r));
                    }
                }
                vals
            };
            let ref_deq = decode_fp8(&ref_q.x_fp8, &ref_q.x_scale);
            let g1_sc = bytes_to_f32_vec(&out.run1[2]);
            let g2_sc = bytes_to_f32_vec(&out.run2[2]);
            let g1_deq: Vec<f32> = decode_fp8(&out.run1[1], &g1_sc)
                .into_iter()
                .map(|v| v as f32)
                .collect();
            let g2_deq: Vec<f32> = decode_fp8(&out.run2[1], &g2_sc)
                .into_iter()
                .map(|v| v as f32)
                .collect();
            let det_all = out.run1[1] == out.run2[1] && out.run1[2] == out.run2[2];
            let contract = VerifyContract {
                max_abs_err: if stress { 4.0 } else { 0.05 },
                max_rel_l2_err: 1.5e-2,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            };
            let mut res = evaluate_output_contract(
                "laminar_quant_act_fp8_e4m3",
                case_name,
                suite_tag,
                &backend,
                OutputElemFormat::F32,
                &ref_deq,
                &f32_slice_to_bytes(&g1_deq),
                &f32_slice_to_bytes(&g2_deq),
                out.guard_corrupted,
                &contract,
            );
            if !det_all {
                res.deterministic = false;
                res.passed = false;
                res.failure_reason =
                    Some("non-deterministic FP8 quantizer output bytes".to_owned());
            }
            results.push(res);
        }
    }

    Ok(())
}
