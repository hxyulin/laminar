//! Frontier core canonical operator verification suite (cases 1..18).

use laminar_core::dsl::reference_eval::{
    bf16_to_f64, f64_to_bf16, f64_to_fp8_e4m3, ref_add_bias_bf16, ref_attn_res_mix_bf16,
    ref_clipped_swiglu_bf16, ref_conv1d_short_bf16, ref_delta_rule_step_bf16,
    ref_gated_stream_inject_bf16, ref_gemm_fp8_b32_ue8m0_bf16, ref_gqa_attn_sink_bf16,
    ref_indexer_score_bf16, ref_layernorm_bf16, ref_mhc_mix_bf16, ref_mhc_post_bf16,
    ref_mhc_pre_bf16, ref_mhc_sinkhorn_f32, ref_moe_router_group_topk,
    ref_rope_interleaved_partial_bf16, ref_situ_bf16, ref_sparse_kv_attn_sink_bf16,
};

use crate::parity::TestInputSuite;

use super::{
    DispatchStep, GpuExecutor, GuardedBufArg, OutputElemFormat, ScalarArg, VerifyCaseResult,
    VerifyConfig, VerifyContract, VerifyInputSuite, evaluate_output_contract, synth_bf16,
};

/// Verifies frontier core operators (cases 1..18: norms, mHC, Conv1D, delta-rule, sink/sparse attention, FP8 GEMM).
#[expect(
    clippy::too_many_lines,
    reason = "Verifies frontier core canonical operators (cases 1..18) across normal and edge cases."
)]
pub(super) fn verify_frontier_core_suite(
    exec: &mut GpuExecutor,
    cfg: &VerifyConfig,
    results: &mut Vec<VerifyCaseResult>,
) -> anyhow::Result<()> {
    let guard = cfg.guard_canary_bytes;
    let backend = exec.label().to_owned();

    // 1. laminar_layernorm_bf16 (with bias + without bias, non-multiple dim)
    if cfg.matches_kernel("laminar_layernorm_bf16") {
        for (case_name, rows, dim, has_bias, suite_tag) in [
            (
                "r4_d130_bias",
                4usize,
                130usize,
                true,
                VerifyInputSuite::NormalRandom,
            ),
            (
                "r3_d257_nobias",
                3usize,
                257usize,
                false,
                VerifyInputSuite::PartialTileAndRingWrap,
            ),
        ] {
            if !cfg.stress && suite_tag != VerifyInputSuite::NormalRandom {
                continue;
            }
            let eps = 1e-5_f32;
            let x = synth_bf16(rows * dim, TestInputSuite::NormalRandom, 5101 + dim as u64);
            let gamma = synth_bf16(dim, TestInputSuite::NormalRandom, 5102 + dim as u64);
            let beta = if has_bias {
                synth_bf16(dim, TestInputSuite::NormalRandom, 5103 + dim as u64)
            } else {
                vec![0u16; 1]
            };
            let expected_u16 = ref_layernorm_bf16(
                &x,
                &gamma,
                if has_bias { Some(&beta) } else { None },
                rows,
                dim,
                f64::from(eps),
            );
            let expected: Vec<f64> = expected_u16.iter().copied().map(bf16_to_f64).collect();
            let bufs = vec![
                GuardedBufArg::input_bf16(&x),
                GuardedBufArg::input_bf16(&gamma),
                GuardedBufArg::input_bf16(&beta),
                GuardedBufArg::output_bf16(rows * dim),
            ];
            let steps = vec![DispatchStep {
                symbol: "laminar_layernorm_bf16",
                buf_indices: vec![0, 1, 2, 3],
                scalars: vec![
                    ScalarArg::F32(eps),
                    ScalarArg::U32(dim as u32),
                    ScalarArg::U32(rows as u32),
                    ScalarArg::U32(u32::from(has_bias)),
                ],
                grid: [rows as u32, 1, 1],
                block: [256, 1, 1],
            }];
            let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
            results.push(evaluate_output_contract(
                "laminar_layernorm_bf16",
                case_name,
                suite_tag,
                &backend,
                OutputElemFormat::Bf16,
                &expected,
                &out.run1[3],
                &out.run2[3],
                out.guard_corrupted,
                &VerifyContract {
                    max_abs_err: 0.04,
                    max_rel_l2_err: 1.5e-2,
                    guard_canary_bytes: guard,
                    ..VerifyContract::default()
                },
            ));
        }
    }

    // 2. laminar_add_bias_bf16
    if cfg.matches_kernel("laminar_add_bias_bf16") {
        let (rows, dim) = (5usize, 131usize);
        let x = synth_bf16(rows * dim, TestInputSuite::NormalRandom, 5201);
        let bias = synth_bf16(dim, TestInputSuite::NormalRandom, 5202);
        let expected_u16 = ref_add_bias_bf16(&x, &bias, rows, dim);
        let expected: Vec<f64> = expected_u16.iter().copied().map(bf16_to_f64).collect();
        let bufs = vec![
            GuardedBufArg::input_bf16(&x),
            GuardedBufArg::input_bf16(&bias),
            GuardedBufArg::output_bf16(rows * dim),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_add_bias_bf16",
            buf_indices: vec![0, 1, 2],
            scalars: vec![ScalarArg::U32(dim as u32), ScalarArg::U32(rows as u32)],
            grid: [rows as u32, 1, 1],
            block: [256, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        results.push(evaluate_output_contract(
            "laminar_add_bias_bf16",
            "r5_d131",
            VerifyInputSuite::NormalRandom,
            &backend,
            OutputElemFormat::Bf16,
            &expected,
            &out.run1[2],
            &out.run2[2],
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: 0.02,
                max_rel_l2_err: 1e-2,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        ));
    }

    // 3. laminar_clipped_swiglu_bf16 (GPT-OSS alpha=1.702, limit=7.0, up_offset=1.0 + unclamped)
    if cfg.matches_kernel("laminar_clipped_swiglu_bf16") {
        for (case_name, n_elems, alpha, limit, up_offset, suite_tag) in [
            (
                "gpt_oss_clamp7_alpha1702_off1",
                517usize,
                1.702_f32,
                7.0_f32,
                1.0_f32,
                VerifyInputSuite::NormalRandom,
            ),
            (
                "standard_unclamped_n259",
                259usize,
                1.0_f32,
                1e6_f32,
                0.0_f32,
                VerifyInputSuite::PartialTileAndRingWrap,
            ),
        ] {
            if !cfg.stress && suite_tag != VerifyInputSuite::NormalRandom {
                continue;
            }
            // Span [-12, +12] to thoroughly exercise both clamp saturation and interior values.
            let gate: Vec<u16> = (0..n_elems)
                .map(|i| f64_to_bf16(((i as f64) * 0.37).sin() * 12.0))
                .collect();
            let up: Vec<u16> = (0..n_elems)
                .map(|i| f64_to_bf16(((i as f64) * 0.29 + 0.5).cos() * 11.0))
                .collect();
            let expected_u16 = ref_clipped_swiglu_bf16(
                &gate,
                &up,
                f64::from(alpha),
                f64::from(limit),
                f64::from(up_offset),
            );
            let expected: Vec<f64> = expected_u16.iter().copied().map(bf16_to_f64).collect();
            let bufs = vec![
                GuardedBufArg::input_bf16(&gate),
                GuardedBufArg::input_bf16(&up),
                GuardedBufArg::output_bf16(n_elems),
            ];
            let steps = vec![DispatchStep {
                symbol: "laminar_clipped_swiglu_bf16",
                buf_indices: vec![0, 1, 2],
                scalars: vec![
                    ScalarArg::U32(n_elems as u32),
                    ScalarArg::F32(alpha),
                    ScalarArg::F32(limit),
                    ScalarArg::F32(up_offset),
                ],
                grid: [(n_elems as u32).div_ceil(256), 1, 1],
                block: [256, 1, 1],
            }];
            let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
            results.push(evaluate_output_contract(
                "laminar_clipped_swiglu_bf16",
                case_name,
                suite_tag,
                &backend,
                OutputElemFormat::Bf16,
                &expected,
                &out.run1[2],
                &out.run2[2],
                out.guard_corrupted,
                &VerifyContract {
                    max_abs_err: 0.25,
                    max_rel_l2_err: 1.5e-2,
                    guard_canary_bytes: guard,
                    ..VerifyContract::default()
                },
            ));
        }
    }

    // 4. laminar_situ_bf16
    if cfg.matches_kernel("laminar_situ_bf16") {
        for (case_name, n_elems, beta, linear_beta, suite_tag) in [
            (
                "beta15_lin025_n515",
                515usize,
                1.5_f32,
                0.25_f32,
                VerifyInputSuite::NormalRandom,
            ),
            (
                "silu_equiv_n257",
                257usize,
                1.0_f32,
                0.0_f32,
                VerifyInputSuite::PartialTileAndRingWrap,
            ),
        ] {
            if !cfg.stress && suite_tag != VerifyInputSuite::NormalRandom {
                continue;
            }
            let x: Vec<u16> = (0..n_elems)
                .map(|i| f64_to_bf16(((i as f64) * 0.23 - 0.4).sin() * 4.0))
                .collect();
            let expected_u16 = ref_situ_bf16(&x, f64::from(beta), f64::from(linear_beta));
            let expected: Vec<f64> = expected_u16.iter().copied().map(bf16_to_f64).collect();
            let bufs = vec![
                GuardedBufArg::input_bf16(&x),
                GuardedBufArg::output_bf16(n_elems),
            ];
            let steps = vec![DispatchStep {
                symbol: "laminar_situ_bf16",
                buf_indices: vec![0, 1],
                scalars: vec![
                    ScalarArg::U32(n_elems as u32),
                    ScalarArg::F32(beta),
                    ScalarArg::F32(linear_beta),
                ],
                grid: [(n_elems as u32).div_ceil(256), 1, 1],
                block: [256, 1, 1],
            }];
            let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
            results.push(evaluate_output_contract(
                "laminar_situ_bf16",
                case_name,
                suite_tag,
                &backend,
                OutputElemFormat::Bf16,
                &expected,
                &out.run1[1],
                &out.run2[1],
                out.guard_corrupted,
                &VerifyContract {
                    max_abs_err: 0.05,
                    max_rel_l2_err: 1.5e-2,
                    guard_canary_bytes: guard,
                    ..VerifyContract::default()
                },
            ));
        }
    }

    // 5. laminar_moe_router_group_topk (softmax flat, sigmoid+bias grouped, sqrtsoftplus+bias grouped)
    if cfg.matches_kernel("laminar_moe_router_group_topk") {
        for (
            case_name,
            n_tokens,
            num_experts,
            top_k,
            n_group,
            topk_group,
            scoring_mode,
            has_bias,
            renorm,
            scale,
            suite_tag,
        ) in [
            (
                "sigmoid_bias_g8_tkg4_e64_k8",
                3usize,
                64usize,
                8usize,
                8usize,
                4usize,
                1u32,
                true,
                true,
                2.5_f32,
                VerifyInputSuite::NormalRandom,
            ),
            (
                "softmax_flat_g1_e32_k4",
                2usize,
                32usize,
                4usize,
                1usize,
                1usize,
                0u32,
                false,
                true,
                1.0_f32,
                VerifyInputSuite::PartialTileAndRingWrap,
            ),
            (
                "sqrtsoftplus_bias_g4_tkg2_e32_k4",
                2usize,
                32usize,
                4usize,
                4usize,
                2usize,
                2u32,
                true,
                true,
                1.5_f32,
                VerifyInputSuite::ScaleRescaleStress,
            ),
        ] {
            if !cfg.stress && suite_tag != VerifyInputSuite::NormalRandom {
                continue;
            }
            // Choose distinct deterministic logits (avoid exact ties across FP32/FP64) including
            // >20.0 values for sqrtsoftplus overflow-stability stress.
            let logits: Vec<f32> = (0..n_tokens * num_experts)
                .map(|i| {
                    let base =
                        ((i as f32) * 1.17 + 0.31).sin() * 4.5 + ((i % num_experts) as f32) * 0.031;
                    if scoring_mode == 2 && i % 11 == 0 {
                        24.0 + (i as f32) * 0.07
                    } else {
                        base
                    }
                })
                .collect();
            let bias: Vec<f32> = if has_bias {
                (0..num_experts)
                    .map(|e| ((e as f32) * 0.43 + 0.1).cos() * 0.15)
                    .collect()
            } else {
                vec![0.0_f32; 1]
            };
            let (ref_ids, ref_w) = ref_moe_router_group_topk(
                &logits,
                if has_bias { Some(&bias) } else { None },
                n_tokens,
                num_experts,
                top_k,
                n_group,
                topk_group,
                scoring_mode,
                renorm,
                f64::from(scale),
            );
            let bufs = vec![
                GuardedBufArg::input_f32(&logits),
                GuardedBufArg::input_f32(&bias),
                GuardedBufArg::output_u32(n_tokens * top_k),
                GuardedBufArg::output_f32(n_tokens * top_k),
            ];
            let steps = vec![DispatchStep {
                symbol: "laminar_moe_router_group_topk",
                buf_indices: vec![0, 1, 2, 3],
                scalars: vec![
                    ScalarArg::U32(n_tokens as u32),
                    ScalarArg::U32(num_experts as u32),
                    ScalarArg::U32(top_k as u32),
                    ScalarArg::U32(n_group as u32),
                    ScalarArg::U32(topk_group as u32),
                    ScalarArg::U32(scoring_mode),
                    ScalarArg::U32(u32::from(has_bias)),
                    ScalarArg::U32(u32::from(renorm)),
                    ScalarArg::F32(scale),
                ],
                grid: [n_tokens as u32, 1, 1],
                block: [256, 1, 1],
            }];
            let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
            let expected_ids: Vec<f64> = ref_ids.iter().copied().map(f64::from).collect();
            let expected_w: Vec<f64> = ref_w.iter().copied().map(f64::from).collect();
            results.push(evaluate_output_contract(
                "laminar_moe_router_group_topk",
                &format!("{case_name}_ids"),
                suite_tag,
                &backend,
                OutputElemFormat::U32,
                &expected_ids,
                &out.run1[2],
                &out.run2[2],
                out.guard_corrupted,
                &VerifyContract {
                    max_abs_err: 0.0,
                    max_rel_l2_err: 0.0,
                    guard_canary_bytes: guard,
                    ..VerifyContract::default()
                },
            ));
            results.push(evaluate_output_contract(
                "laminar_moe_router_group_topk",
                &format!("{case_name}_weights"),
                suite_tag,
                &backend,
                OutputElemFormat::F32,
                &expected_w,
                &out.run1[3],
                &out.run2[3],
                out.guard_corrupted,
                &VerifyContract {
                    max_abs_err: 1e-4,
                    max_rel_l2_err: 1e-4,
                    guard_canary_bytes: guard,
                    ..VerifyContract::default()
                },
            ));
        }
    }

    // 6. laminar_attn_res_mix_bf16 (with norm_w + weightless)
    if cfg.matches_kernel("laminar_attn_res_mix_bf16") {
        for (case_name, n_tokens, num_states, dim, has_norm_w, suite_tag) in [
            (
                "t3_k6_d130_weighted",
                3usize,
                6usize,
                130usize,
                true,
                VerifyInputSuite::NormalRandom,
            ),
            (
                "t2_k4_d257_weightless",
                2usize,
                4usize,
                257usize,
                false,
                VerifyInputSuite::PartialTileAndRingWrap,
            ),
        ] {
            if !cfg.stress && suite_tag != VerifyInputSuite::NormalRandom {
                continue;
            }
            let eps = 1e-6_f32;
            let states = synth_bf16(
                n_tokens * num_states * dim,
                TestInputSuite::NormalRandom,
                5601 + dim as u64,
            );
            let q = synth_bf16(dim, TestInputSuite::NormalRandom, 5602 + dim as u64);
            let norm_w = if has_norm_w {
                synth_bf16(dim, TestInputSuite::NormalRandom, 5603 + dim as u64)
            } else {
                vec![0u16; 1]
            };
            let expected_u16 = ref_attn_res_mix_bf16(
                &states,
                &q,
                if has_norm_w { Some(&norm_w) } else { None },
                n_tokens,
                num_states,
                dim,
                f64::from(eps),
            );
            let expected: Vec<f64> = expected_u16.iter().copied().map(bf16_to_f64).collect();
            let bufs = vec![
                GuardedBufArg::input_bf16(&states),
                GuardedBufArg::input_bf16(&q),
                GuardedBufArg::input_bf16(&norm_w),
                GuardedBufArg::output_bf16(n_tokens * dim),
            ];
            let steps = vec![DispatchStep {
                symbol: "laminar_attn_res_mix_bf16",
                buf_indices: vec![0, 1, 2, 3],
                scalars: vec![
                    ScalarArg::U32(n_tokens as u32),
                    ScalarArg::U32(num_states as u32),
                    ScalarArg::U32(dim as u32),
                    ScalarArg::F32(eps),
                    ScalarArg::U32(u32::from(has_norm_w)),
                ],
                grid: [n_tokens as u32, 1, 1],
                block: [256, 1, 1],
            }];
            let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
            results.push(evaluate_output_contract(
                "laminar_attn_res_mix_bf16",
                case_name,
                suite_tag,
                &backend,
                OutputElemFormat::Bf16,
                &expected,
                &out.run1[3],
                &out.run2[3],
                out.guard_corrupted,
                &VerifyContract {
                    max_abs_err: 0.04,
                    max_rel_l2_err: 1.5e-2,
                    guard_canary_bytes: guard,
                    ..VerifyContract::default()
                },
            ));
        }
    }

    // 7. laminar_mhc_mix_bf16 (S=4 doubly-stochastic mixing + branch injection)
    if cfg.matches_kernel("laminar_mhc_mix_bf16") {
        let (n_tokens, num_streams, dim) = (3usize, 4usize, 130usize);
        let streams_in = synth_bf16(
            n_tokens * num_streams * dim,
            TestInputSuite::NormalRandom,
            5701,
        );
        let branch = synth_bf16(n_tokens * dim, TestInputSuite::NormalRandom, 5702);
        // Doubly-stochastic 4x4 mixing matrix (rows and columns each sum to 1.0).
        let h_res: Vec<f32> = vec![
            0.55, 0.20, 0.15, 0.10, 0.15, 0.55, 0.10, 0.20, 0.20, 0.10, 0.55, 0.15, 0.10, 0.15,
            0.20, 0.55,
        ];
        let h_post: Vec<f32> = vec![0.40, 0.25, 0.20, 0.15];
        let expected_u16 = ref_mhc_mix_bf16(
            &streams_in,
            &branch,
            &h_res,
            &h_post,
            n_tokens,
            num_streams,
            dim,
        );
        let expected: Vec<f64> = expected_u16.iter().copied().map(bf16_to_f64).collect();
        let bufs = vec![
            GuardedBufArg::input_bf16(&streams_in),
            GuardedBufArg::input_bf16(&branch),
            GuardedBufArg::input_f32(&h_res),
            GuardedBufArg::input_f32(&h_post),
            GuardedBufArg::output_bf16(n_tokens * num_streams * dim),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_mhc_mix_bf16",
            buf_indices: vec![0, 1, 2, 3, 4],
            scalars: vec![
                ScalarArg::U32(n_tokens as u32),
                ScalarArg::U32(num_streams as u32),
                ScalarArg::U32(dim as u32),
            ],
            grid: [n_tokens as u32, num_streams as u32, 1],
            block: [256, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        results.push(evaluate_output_contract(
            "laminar_mhc_mix_bf16",
            "t3_s4_d130",
            VerifyInputSuite::NormalRandom,
            &backend,
            OutputElemFormat::Bf16,
            &expected,
            &out.run1[4],
            &out.run2[4],
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: 0.03,
                max_rel_l2_err: 1.5e-2,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        ));
    }

    // 8. laminar_conv1d_short_bf16 (k=4 with bias+silu, and k=3 without bias/silu)
    if cfg.matches_kernel("laminar_conv1d_short_bf16") {
        for (case_name, n_tokens, channels, k_size, has_bias, apply_silu, suite_tag) in [
            (
                "k4_bias_silu_t4_c260",
                4usize,
                260usize,
                4usize,
                true,
                true,
                VerifyInputSuite::NormalRandom,
            ),
            (
                "k3_nobias_linear_t3_c131",
                3usize,
                131usize,
                3usize,
                false,
                false,
                VerifyInputSuite::PartialTileAndRingWrap,
            ),
        ] {
            if !cfg.stress && suite_tag != VerifyInputSuite::NormalRandom {
                continue;
            }
            let state_len = k_size - 1;
            let x = synth_bf16(
                n_tokens * channels,
                TestInputSuite::NormalRandom,
                5801 + channels as u64,
            );
            let conv_w: Vec<f32> = (0..channels * k_size)
                .map(|i| ((i as f32) * 0.17 + 0.1).sin() * 0.45)
                .collect();
            let conv_b: Vec<f32> = if has_bias {
                (0..channels)
                    .map(|i| ((i as f32) * 0.09).cos() * 0.2)
                    .collect()
            } else {
                vec![0.0_f32; 1]
            };
            let conv_state_init: Vec<f32> = (0..channels * state_len)
                .map(|i| ((i as f32) * 0.21).sin() * 0.35)
                .collect();
            let mut ref_state = conv_state_init.clone();
            let expected_y_u16 = ref_conv1d_short_bf16(
                &x,
                &conv_w,
                if has_bias { Some(&conv_b) } else { None },
                &mut ref_state,
                n_tokens,
                channels,
                k_size,
                apply_silu,
            );
            let expected_y: Vec<f64> = expected_y_u16.iter().copied().map(bf16_to_f64).collect();
            let expected_st: Vec<f64> = ref_state.iter().copied().map(f64::from).collect();

            let bufs = vec![
                GuardedBufArg::input_bf16(&x),
                GuardedBufArg::input_f32(&conv_w),
                GuardedBufArg::input_f32(&conv_b),
                GuardedBufArg::inout_f32(&conv_state_init),
                GuardedBufArg::output_bf16(n_tokens * channels),
            ];
            let steps = vec![DispatchStep {
                symbol: "laminar_conv1d_short_bf16",
                buf_indices: vec![0, 1, 2, 3, 4],
                scalars: vec![
                    ScalarArg::U32(n_tokens as u32),
                    ScalarArg::U32(channels as u32),
                    ScalarArg::U32(k_size as u32),
                    ScalarArg::U32(u32::from(has_bias)),
                    ScalarArg::U32(u32::from(apply_silu)),
                ],
                grid: [(channels as u32).div_ceil(256), 1, 1],
                block: [256, 1, 1],
            }];
            let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
            results.push(evaluate_output_contract(
                "laminar_conv1d_short_bf16",
                &format!("{case_name}_y"),
                suite_tag,
                &backend,
                OutputElemFormat::Bf16,
                &expected_y,
                &out.run1[4],
                &out.run2[4],
                out.guard_corrupted,
                &VerifyContract {
                    max_abs_err: 0.03,
                    max_rel_l2_err: 1.5e-2,
                    guard_canary_bytes: guard,
                    ..VerifyContract::default()
                },
            ));
            results.push(evaluate_output_contract(
                "laminar_conv1d_short_bf16",
                &format!("{case_name}_state"),
                suite_tag,
                &backend,
                OutputElemFormat::F32,
                &expected_st,
                &out.run1[3],
                &out.run2[3],
                out.guard_corrupted,
                &VerifyContract {
                    max_abs_err: 1e-5,
                    max_rel_l2_err: 1e-5,
                    guard_canary_bytes: guard,
                    ..VerifyContract::default()
                },
            ));
        }
    }

    // 9. laminar_delta_rule_step_bf16 (scalar per-head decay GDN + per-key vector decay KDA)
    if cfg.matches_kernel("laminar_delta_rule_step_bf16") {
        for (case_name, n_tokens, n_heads, k_dim, v_dim, vector_decay, suite_tag) in [
            (
                "gdn_scalar_decay_t3_h4_k32_v64",
                3usize,
                4usize,
                32usize,
                64usize,
                false,
                VerifyInputSuite::NormalRandom,
            ),
            (
                "kda_vector_decay_t2_h3_k48_v65",
                2usize,
                3usize,
                48usize,
                65usize,
                true,
                VerifyInputSuite::PartialTileAndRingWrap,
            ),
        ] {
            if !cfg.stress && suite_tag != VerifyInputSuite::NormalRandom {
                continue;
            }
            let q: Vec<u16> = (0..n_tokens * n_heads * k_dim)
                .map(|i| f64_to_bf16(((i as f64) * 0.13).sin() * 0.25))
                .collect();
            let k: Vec<u16> = (0..n_tokens * n_heads * k_dim)
                .map(|i| f64_to_bf16(((i as f64) * 0.19 + 0.3).cos() * 0.2))
                .collect();
            let v: Vec<u16> = (0..n_tokens * n_heads * v_dim)
                .map(|i| f64_to_bf16(((i as f64) * 0.11 - 0.2).sin() * 0.5))
                .collect();
            let decay_len = if vector_decay {
                n_tokens * n_heads * k_dim
            } else {
                n_tokens * n_heads
            };
            let decay: Vec<f32> = (0..decay_len)
                .map(|i| 0.75 + 0.20 * ((i as f32) * 0.27).sin().abs())
                .collect();
            let beta: Vec<f32> = (0..n_tokens * n_heads)
                .map(|i| 0.25 + 0.5 * ((i as f32) * 0.31).cos().abs())
                .collect();
            let state_init: Vec<f32> = (0..n_heads * k_dim * v_dim)
                .map(|i| ((i as f32) * 0.07).sin() * 0.15)
                .collect();
            let mut ref_state = state_init.clone();
            let expected_y_u16 = ref_delta_rule_step_bf16(
                &q,
                &k,
                &v,
                &decay,
                &beta,
                &mut ref_state,
                n_tokens,
                n_heads,
                k_dim,
                v_dim,
                vector_decay,
            );
            let expected_y: Vec<f64> = expected_y_u16.iter().copied().map(bf16_to_f64).collect();
            let expected_st: Vec<f64> = ref_state.iter().copied().map(f64::from).collect();

            let bufs = vec![
                GuardedBufArg::input_bf16(&q),
                GuardedBufArg::input_bf16(&k),
                GuardedBufArg::input_bf16(&v),
                GuardedBufArg::input_f32(&decay),
                GuardedBufArg::input_f32(&beta),
                GuardedBufArg::inout_f32(&state_init),
                GuardedBufArg::output_bf16(n_tokens * n_heads * v_dim),
            ];
            let steps = vec![DispatchStep {
                symbol: "laminar_delta_rule_step_bf16",
                buf_indices: vec![0, 1, 2, 3, 4, 5, 6],
                scalars: vec![
                    ScalarArg::U32(n_tokens as u32),
                    ScalarArg::U32(n_heads as u32),
                    ScalarArg::U32(k_dim as u32),
                    ScalarArg::U32(v_dim as u32),
                    ScalarArg::U32(u32::from(vector_decay)),
                ],
                grid: [n_heads as u32, 1, 1],
                block: [256, 1, 1],
            }];
            let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
            results.push(evaluate_output_contract(
                "laminar_delta_rule_step_bf16",
                &format!("{case_name}_y"),
                suite_tag,
                &backend,
                OutputElemFormat::Bf16,
                &expected_y,
                &out.run1[6],
                &out.run2[6],
                out.guard_corrupted,
                &VerifyContract {
                    max_abs_err: 0.03,
                    max_rel_l2_err: 1.5e-2,
                    guard_canary_bytes: guard,
                    ..VerifyContract::default()
                },
            ));
            results.push(evaluate_output_contract(
                "laminar_delta_rule_step_bf16",
                &format!("{case_name}_state"),
                suite_tag,
                &backend,
                OutputElemFormat::F32,
                &expected_st,
                &out.run1[5],
                &out.run2[5],
                out.guard_corrupted,
                &VerifyContract {
                    max_abs_err: 1e-4,
                    max_rel_l2_err: 1e-4,
                    guard_canary_bytes: guard,
                    ..VerifyContract::default()
                },
            ));
        }
    }

    // 10. laminar_gqa_attn_sink_bf16 (full causal + sink, and SWA ring-wrap + softcap + sink)
    if cfg.matches_kernel("laminar_gqa_attn_sink_bf16") {
        for (
            case_name,
            pos0,
            n_toks,
            n_q_heads,
            n_kv_heads,
            head_dim,
            kv_cap,
            window,
            is_ring,
            softcap,
            suite_tag,
        ) in [
            (
                "causal_sink_q8_kv2_d64_p15",
                15usize,
                2usize,
                8usize,
                2usize,
                64usize,
                32usize,
                0usize,
                false,
                0.0_f32,
                VerifyInputSuite::NormalRandom,
            ),
            (
                "swa_ring_softcap_sink_q8_kv2_d128_p40",
                40usize,
                3usize,
                8usize,
                2usize,
                128usize,
                32usize,
                16usize,
                true,
                30.0_f32,
                VerifyInputSuite::PartialTileAndRingWrap,
            ),
        ] {
            if !cfg.stress && suite_tag != VerifyInputSuite::NormalRandom {
                continue;
            }
            let scale = 1.0_f32 / (head_dim as f32).sqrt();
            let q = synth_bf16(
                n_toks * n_q_heads * head_dim,
                TestInputSuite::NormalRandom,
                6001 + head_dim as u64,
            );
            let k_cache = synth_bf16(
                kv_cap * n_kv_heads * head_dim,
                TestInputSuite::NormalRandom,
                6002 + head_dim as u64,
            );
            let v_cache = synth_bf16(
                kv_cap * n_kv_heads * head_dim,
                TestInputSuite::NormalRandom,
                6003 + head_dim as u64,
            );
            let sinks: Vec<f32> = (0..n_q_heads).map(|h| -1.5 + (h as f32) * 0.75).collect();
            let expected_u16 = ref_gqa_attn_sink_bf16(
                &q,
                &k_cache,
                &v_cache,
                &sinks,
                pos0,
                n_toks,
                n_q_heads,
                n_kv_heads,
                head_dim,
                kv_cap,
                window,
                is_ring,
                f64::from(scale),
                f64::from(softcap),
            );
            let expected: Vec<f64> = expected_u16.iter().copied().map(bf16_to_f64).collect();
            let bufs = vec![
                GuardedBufArg::input_bf16(&q),
                GuardedBufArg::input_bf16(&k_cache),
                GuardedBufArg::input_bf16(&v_cache),
                GuardedBufArg::input_f32(&sinks),
                GuardedBufArg::output_bf16(n_toks * n_q_heads * head_dim),
            ];
            let steps = vec![DispatchStep {
                symbol: "laminar_gqa_attn_sink_bf16",
                buf_indices: vec![0, 1, 2, 3, 4],
                scalars: vec![
                    ScalarArg::U32(pos0 as u32),
                    ScalarArg::U32(n_toks as u32),
                    ScalarArg::U32(n_q_heads as u32),
                    ScalarArg::U32(n_kv_heads as u32),
                    ScalarArg::U32(head_dim as u32),
                    ScalarArg::U32(kv_cap as u32),
                    ScalarArg::U32(window as u32),
                    ScalarArg::U32(u32::from(is_ring)),
                    ScalarArg::F32(scale),
                    ScalarArg::F32(softcap),
                ],
                grid: [n_q_heads as u32, n_toks as u32, 1],
                block: [128, 1, 1],
            }];
            let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
            results.push(evaluate_output_contract(
                "laminar_gqa_attn_sink_bf16",
                case_name,
                suite_tag,
                &backend,
                OutputElemFormat::Bf16,
                &expected,
                &out.run1[4],
                &out.run2[4],
                out.guard_corrupted,
                &VerifyContract {
                    max_abs_err: 0.04,
                    max_rel_l2_err: 1.5e-2,
                    guard_canary_bytes: guard,
                    ..VerifyContract::default()
                },
            ));
        }
    }

    // 11. laminar_mhc_sinkhorn_f32 (S=4, 20 iters, verify pre / post / doubly-stochastic comb)
    if cfg.matches_kernel("laminar_mhc_sinkhorn_f32") {
        let (n_tokens, s, iters, eps) = (3usize, 4usize, 20usize, 1e-6_f32);
        let stride = (2 + s) * s;
        let mixes: Vec<f32> = (0..n_tokens * stride)
            .map(|i| (((i as f32) * 0.37).sin()) * 1.4)
            .collect();
        let scale = vec![0.6_f32, 0.8, 0.5];
        let base: Vec<f32> = (0..stride)
            .map(|i| (((i as f32) * 0.23).cos()) * 0.4)
            .collect();
        let (exp_pre, exp_post, exp_comb) =
            ref_mhc_sinkhorn_f32(&mixes, &scale, &base, n_tokens, s, iters, f64::from(eps));
        let bufs = vec![
            GuardedBufArg::input_f32(&mixes),
            GuardedBufArg::input_f32(&scale),
            GuardedBufArg::input_f32(&base),
            GuardedBufArg::output_f32(n_tokens * s),
            GuardedBufArg::output_f32(n_tokens * s),
            GuardedBufArg::output_f32(n_tokens * s * s),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_mhc_sinkhorn_f32",
            buf_indices: vec![0, 1, 2, 3, 4, 5],
            scalars: vec![
                ScalarArg::U32(n_tokens as u32),
                ScalarArg::U32(s as u32),
                ScalarArg::U32(iters as u32),
                ScalarArg::F32(eps),
            ],
            grid: [n_tokens as u32, 1, 1],
            block: [64, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        for (tag, buf_idx, exp_slice) in [
            ("sinkhorn_s4_pre", 3usize, &exp_pre),
            ("sinkhorn_s4_post", 4usize, &exp_post),
            ("sinkhorn_s4_comb", 5usize, &exp_comb),
        ] {
            let expected: Vec<f64> = exp_slice.iter().map(|&v| f64::from(v)).collect();
            results.push(evaluate_output_contract(
                "laminar_mhc_sinkhorn_f32",
                tag,
                VerifyInputSuite::NormalRandom,
                &backend,
                OutputElemFormat::F32,
                &expected,
                &out.run1[buf_idx],
                &out.run2[buf_idx],
                out.guard_corrupted,
                &VerifyContract {
                    max_abs_err: 2e-5,
                    max_rel_l2_err: 2e-5,
                    guard_canary_bytes: guard,
                    ..VerifyContract::default()
                },
            ));
        }
    }

    // 12. laminar_mhc_pre_bf16 (non-multiple-of-256 dim=270, S=4)
    if cfg.matches_kernel("laminar_mhc_pre_bf16") {
        let (n_tokens, s, dim) = (3usize, 4usize, 270usize);
        let x = synth_bf16(n_tokens * s * dim, TestInputSuite::NormalRandom, 6101);
        let pre: Vec<f32> = (0..n_tokens * s)
            .map(|i| 0.1 + 0.2 * (((i as f32) * 0.41).sin() + 1.0))
            .collect();
        let expected: Vec<f64> = ref_mhc_pre_bf16(&x, &pre, n_tokens, s, dim)
            .into_iter()
            .map(bf16_to_f64)
            .collect();
        let bufs = vec![
            GuardedBufArg::input_bf16(&x),
            GuardedBufArg::input_f32(&pre),
            GuardedBufArg::output_bf16(n_tokens * dim),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_mhc_pre_bf16",
            buf_indices: vec![0, 1, 2],
            scalars: vec![
                ScalarArg::U32(n_tokens as u32),
                ScalarArg::U32(s as u32),
                ScalarArg::U32(dim as u32),
            ],
            grid: [(dim as u32).div_ceil(256), n_tokens as u32, 1],
            block: [256, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        results.push(evaluate_output_contract(
            "laminar_mhc_pre_bf16",
            "s4_dim270",
            VerifyInputSuite::PartialTileAndRingWrap,
            &backend,
            OutputElemFormat::Bf16,
            &expected,
            &out.run1[2],
            &out.run2[2],
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: 0.03,
                max_rel_l2_err: 1e-2,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        ));
    }

    // 12b. laminar_mhc_pre_rmsnorm_bf16 (fused mHC pre-contraction + RMSNorm, dim=270, S=4)
    if cfg.matches_kernel("laminar_mhc_pre_rmsnorm_bf16") {
        let (n_tokens, s, dim, eps) = (3usize, 4usize, 270usize, 1e-6_f32);
        let x = synth_bf16(n_tokens * s * dim, TestInputSuite::NormalRandom, 6103);
        let pre: Vec<f32> = (0..n_tokens * s)
            .map(|i| 0.1 + 0.2 * (((i as f32) * 0.41).sin() + 1.0))
            .collect();
        let w = synth_bf16(dim, TestInputSuite::NormalRandom, 6104);
        let collapsed = ref_mhc_pre_bf16(&x, &pre, n_tokens, s, dim);
        let expected: Vec<f64> = laminar_core::dsl::reference_eval::ref_rmsnorm_bf16(
            &collapsed,
            Some(&w),
            n_tokens,
            dim,
            f64::from(eps),
            laminar_core::dsl::NormWeightMode::Standard,
        )
        .into_iter()
        .map(bf16_to_f64)
        .collect();
        let bufs = vec![
            GuardedBufArg::input_bf16(&x),
            GuardedBufArg::input_f32(&pre),
            GuardedBufArg::input_bf16(&w),
            GuardedBufArg::output_bf16(n_tokens * dim),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_mhc_pre_rmsnorm_bf16",
            buf_indices: vec![0, 1, 2, 3],
            scalars: vec![
                ScalarArg::U32(n_tokens as u32),
                ScalarArg::U32(s as u32),
                ScalarArg::U32(dim as u32),
                ScalarArg::F32(eps),
            ],
            grid: [n_tokens as u32, 1, 1],
            block: [256, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        results.push(evaluate_output_contract(
            "laminar_mhc_pre_rmsnorm_bf16",
            "s4_dim270",
            VerifyInputSuite::PartialTileAndRingWrap,
            &backend,
            OutputElemFormat::Bf16,
            &expected,
            &out.run1[3],
            &out.run2[3],
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: 0.03,
                max_rel_l2_err: 1e-2,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        ));
    }

    // 13. laminar_mhc_post_bf16 (asymmetric comb to verify exact column contraction comb[t, j, k])
    if cfg.matches_kernel("laminar_mhc_post_bf16") {
        let (n_tokens, s, dim) = (3usize, 4usize, 270usize);
        let residual = synth_bf16(n_tokens * s * dim, TestInputSuite::NormalRandom, 6102);
        let branch = synth_bf16(n_tokens * dim, TestInputSuite::NormalRandom, 6103);
        let post: Vec<f32> = (0..n_tokens * s)
            .map(|i| 0.3 + 0.5 * ((i as f32) * 0.29).cos().abs())
            .collect();
        let comb: Vec<f32> = (0..n_tokens * s * s)
            .map(|i| 0.05 + 0.35 * (((i as f32) * 0.73).sin() + 1.0))
            .collect();
        let expected: Vec<f64> =
            ref_mhc_post_bf16(&residual, &branch, &post, &comb, n_tokens, s, dim)
                .into_iter()
                .map(bf16_to_f64)
                .collect();
        let bufs = vec![
            GuardedBufArg::input_bf16(&residual),
            GuardedBufArg::input_bf16(&branch),
            GuardedBufArg::input_f32(&post),
            GuardedBufArg::input_f32(&comb),
            GuardedBufArg::output_bf16(n_tokens * s * dim),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_mhc_post_bf16",
            buf_indices: vec![0, 1, 2, 3, 4],
            scalars: vec![
                ScalarArg::U32(n_tokens as u32),
                ScalarArg::U32(s as u32),
                ScalarArg::U32(dim as u32),
            ],
            grid: [(dim as u32).div_ceil(256), s as u32, n_tokens as u32],
            block: [256, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        results.push(evaluate_output_contract(
            "laminar_mhc_post_bf16",
            "s4_dim270_col_contract",
            VerifyInputSuite::PartialTileAndRingWrap,
            &backend,
            OutputElemFormat::Bf16,
            &expected,
            &out.run1[4],
            &out.run2[4],
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: 0.03,
                max_rel_l2_err: 1e-2,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        ));
    }

    // 14. laminar_gated_stream_inject_bf16 (Engram / multi-stream gated residual injection)
    if cfg.matches_kernel("laminar_gated_stream_inject_bf16") {
        let (n_tokens, s, dim, eps, clamp_min) = (2usize, 4usize, 270usize, 1e-6_f32, 1e-6_f32);
        let h = synth_bf16(n_tokens * s * dim, TestInputSuite::NormalRandom, 6104);
        let key = synth_bf16(n_tokens * s * dim, TestInputSuite::NormalRandom, 6105);
        let value = synth_bf16(n_tokens * dim, TestInputSuite::NormalRandom, 6106);
        let qk_weight = synth_bf16(s * dim, TestInputSuite::NormalRandom, 6107);
        let expected: Vec<f64> = ref_gated_stream_inject_bf16(
            &h,
            &key,
            &value,
            &qk_weight,
            n_tokens,
            s,
            dim,
            f64::from(eps),
            f64::from(clamp_min),
        )
        .into_iter()
        .map(bf16_to_f64)
        .collect();
        let bufs = vec![
            GuardedBufArg::input_bf16(&h),
            GuardedBufArg::input_bf16(&key),
            GuardedBufArg::input_bf16(&value),
            GuardedBufArg::input_bf16(&qk_weight),
            GuardedBufArg::output_bf16(n_tokens * s * dim),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_gated_stream_inject_bf16",
            buf_indices: vec![0, 1, 2, 3, 4],
            scalars: vec![
                ScalarArg::U32(n_tokens as u32),
                ScalarArg::U32(s as u32),
                ScalarArg::U32(dim as u32),
                ScalarArg::F32(eps),
                ScalarArg::F32(clamp_min),
            ],
            grid: [n_tokens as u32, s as u32, 1],
            block: [256, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        results.push(evaluate_output_contract(
            "laminar_gated_stream_inject_bf16",
            "s4_dim270",
            VerifyInputSuite::NormalRandom,
            &backend,
            OutputElemFormat::Bf16,
            &expected,
            &out.run1[4],
            &out.run2[4],
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: 0.03,
                max_rel_l2_err: 1e-2,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        ));
    }

    // 15. laminar_rope_interleaved_partial_bf16 (forward + conjugate inverse on head_dim=512 tail 64)
    if cfg.matches_kernel("laminar_rope_interleaved_partial_bf16") {
        for &(case_name, inverse) in &[
            ("fwd_d512_off448_r64", false),
            ("inv_d512_off448_r64", true),
        ] {
            let (n_tokens, n_heads, head_dim, rope_offset, rope_dim) =
                (2usize, 4usize, 512usize, 448usize, 64usize);
            let max_pos = 16usize;
            let half_rope = rope_dim / 2;
            let x = synth_bf16(
                n_tokens * n_heads * head_dim,
                TestInputSuite::NormalRandom,
                6108 + u64::from(inverse),
            );
            let mut cos_table = vec![0.0_f32; max_pos * half_rope];
            let mut sin_table = vec![0.0_f32; max_pos * half_rope];
            for p in 0..max_pos {
                for i in 0..half_rope {
                    let theta =
                        (p as f32) * 10000.0_f32.powf(-(2.0 * (i as f32)) / (rope_dim as f32));
                    cos_table[p * half_rope + i] = theta.cos();
                    sin_table[p * half_rope + i] = theta.sin();
                }
            }
            let pos_ids = vec![3u32, 11u32];
            let expected: Vec<f64> = ref_rope_interleaved_partial_bf16(
                &x,
                &cos_table,
                &sin_table,
                &pos_ids,
                n_tokens,
                n_heads,
                head_dim,
                rope_offset,
                rope_dim,
                inverse,
            )
            .into_iter()
            .map(bf16_to_f64)
            .collect();
            let bufs = vec![
                GuardedBufArg::inout_bf16(&x),
                GuardedBufArg::input_f32(&cos_table),
                GuardedBufArg::input_f32(&sin_table),
                GuardedBufArg::input_u32(&pos_ids),
            ];
            let steps = vec![DispatchStep {
                symbol: "laminar_rope_interleaved_partial_bf16",
                buf_indices: vec![0, 1, 2, 3],
                scalars: vec![
                    ScalarArg::U32(n_tokens as u32),
                    ScalarArg::U32(n_heads as u32),
                    ScalarArg::U32(head_dim as u32),
                    ScalarArg::U32(rope_offset as u32),
                    ScalarArg::U32(rope_dim as u32),
                    ScalarArg::U32(u32::from(inverse)),
                ],
                grid: [n_heads as u32, n_tokens as u32, 1],
                block: [64, 1, 1],
            }];
            let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
            results.push(evaluate_output_contract(
                "laminar_rope_interleaved_partial_bf16",
                case_name,
                VerifyInputSuite::NormalRandom,
                &backend,
                OutputElemFormat::Bf16,
                &expected,
                &out.run1[0],
                &out.run2[0],
                out.guard_corrupted,
                &VerifyContract {
                    max_abs_err: 0.02,
                    max_rel_l2_err: 1e-2,
                    guard_canary_bytes: guard,
                    ..VerifyContract::default()
                },
            ));
        }
    }

    // 16. laminar_sparse_kv_attn_sink_bf16 (head_dim=512/576/128 sparse + sink + zero-valid-index case)
    if cfg.matches_kernel("laminar_sparse_kv_attn_sink_bf16") {
        for &(case_name, head_dim, max_k, all_invalid) in &[
            ("d512_sparse_sink", 512usize, 8usize, false),
            ("d512_zero_valid_out0", 512usize, 8usize, true),
            ("d576_k20_sparse_sink", 576usize, 20usize, false),
            ("d128_generic_sparse_sink", 128usize, 8usize, false),
        ] {
            let (n_tokens, n_heads, kv_len) = (2usize, 4usize, 24usize);
            let softmax_scale = 1.0_f32 / (head_dim as f32).sqrt();
            let seed_off = (head_dim as u64) + u64::from(all_invalid);
            let q = synth_bf16(
                n_tokens * n_heads * head_dim,
                TestInputSuite::NormalRandom,
                6110 + seed_off,
            );
            let kv = synth_bf16(
                kv_len * head_dim,
                TestInputSuite::NormalRandom,
                6112 + seed_off,
            );
            let topk_idxs: Vec<i32> = if all_invalid {
                vec![-1i32; n_tokens * max_k]
            } else {
                (0..n_tokens * max_k)
                    .map(|i| {
                        if i % 7 == 2 {
                            -1
                        } else if i % 19 == 18 {
                            i32::try_from(kv_len).unwrap_or(0)
                        } else {
                            i32::try_from((i * 5 + 3) % kv_len).unwrap_or(0)
                        }
                    })
                    .collect()
            };
            let topk_idxs_u32: Vec<u32> = topk_idxs.iter().map(|&v| v.cast_unsigned()).collect();
            let attn_sink: Vec<f32> = (0..n_heads).map(|h| -1.0 + (h as f32) * 0.8).collect();
            let expected: Vec<f64> = ref_sparse_kv_attn_sink_bf16(
                &q,
                &kv,
                &topk_idxs,
                &attn_sink,
                n_tokens,
                n_heads,
                head_dim,
                kv_len,
                max_k,
                f64::from(softmax_scale),
            )
            .into_iter()
            .map(bf16_to_f64)
            .collect();
            let bufs = vec![
                GuardedBufArg::input_bf16(&q),
                GuardedBufArg::input_bf16(&kv),
                GuardedBufArg::input_u32(&topk_idxs_u32),
                GuardedBufArg::input_f32(&attn_sink),
                GuardedBufArg::output_bf16(n_tokens * n_heads * head_dim),
            ];
            let steps = vec![DispatchStep {
                symbol: "laminar_sparse_kv_attn_sink_bf16",
                buf_indices: vec![0, 1, 2, 3, 4],
                scalars: vec![
                    ScalarArg::U32(n_tokens as u32),
                    ScalarArg::U32(n_heads as u32),
                    ScalarArg::U32(head_dim as u32),
                    ScalarArg::U32(kv_len as u32),
                    ScalarArg::U32(max_k as u32),
                    ScalarArg::F32(softmax_scale),
                ],
                grid: [n_heads as u32, n_tokens as u32, 1],
                block: [128, 1, 1],
            }];
            let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
            results.push(evaluate_output_contract(
                "laminar_sparse_kv_attn_sink_bf16",
                case_name,
                VerifyInputSuite::NormalRandom,
                &backend,
                OutputElemFormat::Bf16,
                &expected,
                &out.run1[4],
                &out.run2[4],
                out.guard_corrupted,
                &VerifyContract {
                    max_abs_err: 0.04,
                    max_rel_l2_err: 1.5e-2,
                    guard_canary_bytes: guard,
                    ..VerifyContract::default()
                },
            ));
        }
    }

    // 17. laminar_indexer_score_bf16
    if cfg.matches_kernel("laminar_indexer_score_bf16") {
        let (n_tokens, n_heads, head_dim, kv_len) = (2usize, 8usize, 128usize, 12usize);
        let q = synth_bf16(
            n_tokens * n_heads * head_dim,
            TestInputSuite::NormalRandom,
            6120,
        );
        let k = synth_bf16(kv_len * head_dim, TestInputSuite::NormalRandom, 6121);
        let weights: Vec<f32> = (0..n_tokens * n_heads)
            .map(|i| 0.25 + 0.5 * ((i as f32) * 0.33).sin().abs())
            .collect();
        let expected: Vec<f64> =
            ref_indexer_score_bf16(&q, &k, &weights, n_tokens, n_heads, head_dim, kv_len)
                .into_iter()
                .map(f64::from)
                .collect();
        let bufs = vec![
            GuardedBufArg::input_bf16(&q),
            GuardedBufArg::input_bf16(&k),
            GuardedBufArg::input_f32(&weights),
            GuardedBufArg::output_f32(n_tokens * kv_len),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_indexer_score_bf16",
            buf_indices: vec![0, 1, 2, 3],
            scalars: vec![
                ScalarArg::U32(n_tokens as u32),
                ScalarArg::U32(n_heads as u32),
                ScalarArg::U32(head_dim as u32),
                ScalarArg::U32(kv_len as u32),
            ],
            grid: [kv_len as u32, n_tokens as u32, 1],
            block: [128, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        results.push(evaluate_output_contract(
            "laminar_indexer_score_bf16",
            "h8_d128_kv12",
            VerifyInputSuite::NormalRandom,
            &backend,
            OutputElemFormat::F32,
            &expected,
            &out.run1[3],
            &out.run2[3],
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: 2e-3,
                max_rel_l2_err: 1e-4,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        ));
    }

    // 18. laminar_gemm_fp8_b32_ue8m0_bf16 (decode M=1, verify M=2..8, prefill M=16 & M=17, aligned & unaligned K)
    if cfg.matches_kernel("laminar_gemm_fp8_b32_ue8m0_bf16") {
        for &(case_name, m, n, k, s_stride) in &[
            ("decode_m1_n37_k96", 1usize, 37usize, 96usize, 3usize),
            ("decode_m1_n37_k256", 1usize, 37usize, 256usize, 8usize),
            ("decode_m1_n37_k1056", 1usize, 37usize, 1056usize, 33usize),
            ("verify_m2_n65_k256_pad8", 2usize, 65usize, 256usize, 8usize),
            ("prefill_m3_n65_k70_pad4", 3usize, 65usize, 70usize, 4usize),
            (
                "verify_m4_n65_k288_pad10",
                4usize,
                65usize,
                288usize,
                10usize,
            ),
            ("verify_m5_n65_k256_pad8", 5usize, 65usize, 256usize, 8usize),
            (
                "verify_m5_n65_k1056_pad34",
                5usize,
                65usize,
                1056usize,
                34usize,
            ),
            ("verify_m6_n65_k256_pad8", 6usize, 65usize, 256usize, 8usize),
            (
                "verify_m6_n65_k1056_pad34",
                6usize,
                65usize,
                1056usize,
                34usize,
            ),
            ("verify_m7_n65_k256_pad8", 7usize, 65usize, 256usize, 8usize),
            ("verify_m8_n65_k256_pad8", 8usize, 65usize, 256usize, 8usize),
            (
                "prefill_m16_n65_k256_pad8",
                16usize,
                65usize,
                256usize,
                8usize,
            ),
            (
                "prefill_m17_n65_k160_pad6",
                17usize,
                65usize,
                160usize,
                6usize,
            ),
        ] {
            let x = synth_bf16(m * k, TestInputSuite::NormalRandom, 6130 + m as u64);
            let w: Vec<u8> = (0..n * k)
                .map(|i| {
                    let v = (((i as f64) * 0.27).sin()) * 3.0;
                    f64_to_fp8_e4m3(v)
                })
                .collect();
            let n_blk_n = n.div_ceil(32);
            let scale: Vec<u8> = (0..n_blk_n * s_stride)
                .map(|i| 124u8 + ((i % 6) as u8)) // 2^-3 .. 2^+2
                .collect();
            let expected: Vec<f64> = ref_gemm_fp8_b32_ue8m0_bf16(&x, &w, &scale, m, n, k, s_stride)
                .into_iter()
                .map(bf16_to_f64)
                .collect();
            let bufs = vec![
                GuardedBufArg::input_bf16(&x),
                GuardedBufArg::input_u8(w),
                GuardedBufArg::input_u8(scale),
                GuardedBufArg::output_bf16(m * n),
            ];
            let steps = vec![DispatchStep {
                symbol: "laminar_gemm_fp8_b32_ue8m0_bf16",
                buf_indices: vec![0, 1, 2, 3],
                scalars: vec![
                    ScalarArg::U32(m as u32),
                    ScalarArg::U32(n as u32),
                    ScalarArg::U32(k as u32),
                    ScalarArg::U32(s_stride as u32),
                ],
                grid: [(n as u32).div_ceil(4), (m as u32).div_ceil(8), 1],
                block: [128, 1, 1],
            }];
            let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
            results.push(evaluate_output_contract(
                "laminar_gemm_fp8_b32_ue8m0_bf16",
                case_name,
                VerifyInputSuite::PartialTileAndRingWrap,
                &backend,
                OutputElemFormat::Bf16,
                &expected,
                &out.run1[3],
                &out.run2[3],
                out.guard_corrupted,
                &VerifyContract {
                    max_abs_err: 0.08,
                    max_rel_l2_err: 1.5e-2,
                    guard_canary_bytes: guard,
                    ..VerifyContract::default()
                },
            ));
        }
    }

    // 18. laminar_v_residual_lerp_bf16 (per-KV-head Value-Residual v = (1 - lam[h]) * v + lam[h] * v0)
    if cfg.matches_kernel("laminar_v_residual_lerp_bf16") {
        let (rows, n_kv, head_dim) = (4usize, 4usize, 64usize);
        let kv_width = n_kv * head_dim;
        let v = synth_bf16(rows * kv_width, TestInputSuite::NormalRandom, 5901);
        let v0 = synth_bf16(rows * kv_width, TestInputSuite::NormalRandom, 5902);
        let lam: Vec<f32> = vec![0.15, 0.35, 0.60, 0.85];
        let mut expected = vec![0.0_f64; rows * kv_width];
        for r in 0..rows {
            for (h, &lam_h) in lam.iter().enumerate() {
                let l = f64::from(lam_h);
                for d in 0..head_dim {
                    let idx = r * kv_width + h * head_dim + d;
                    expected[idx] = (1.0 - l) * bf16_to_f64(v[idx]) + l * bf16_to_f64(v0[idx]);
                }
            }
        }
        let lam_bytes: Vec<u8> = lam.iter().flat_map(|x| x.to_le_bytes()).collect();
        let bufs = vec![
            GuardedBufArg::input_bf16(&v),
            GuardedBufArg::input_bf16(&v0),
            GuardedBufArg::input_u8(lam_bytes),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_v_residual_lerp_bf16",
            buf_indices: vec![0, 1, 2],
            scalars: vec![
                ScalarArg::U32(rows as u32),
                ScalarArg::U32(n_kv as u32),
                ScalarArg::U32(head_dim as u32),
            ],
            grid: [rows as u32, 1, 1],
            block: [256, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        results.push(evaluate_output_contract(
            "laminar_v_residual_lerp_bf16",
            "r4_kv4_hd64",
            VerifyInputSuite::NormalRandom,
            &backend,
            OutputElemFormat::Bf16,
            &expected,
            &out.run1[0],
            &out.run2[0],
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: 0.02,
                max_rel_l2_err: 1e-2,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        ));
    }

    // 19. laminar_scale_add_bf16 (dst += scale * src)
    if cfg.matches_kernel("laminar_scale_add_bf16") {
        let n = 517usize;
        let scale = 0.25_f32;
        let dst = synth_bf16(n, TestInputSuite::NormalRandom, 5911);
        let src = synth_bf16(n, TestInputSuite::NormalRandom, 5912);
        let expected: Vec<f64> = dst
            .iter()
            .zip(&src)
            .map(|(&d, &s)| bf16_to_f64(d) + f64::from(scale) * bf16_to_f64(s))
            .collect();
        let bufs = vec![
            GuardedBufArg::input_bf16(&dst),
            GuardedBufArg::input_bf16(&src),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_scale_add_bf16",
            buf_indices: vec![0, 1],
            scalars: vec![ScalarArg::U32(n as u32), ScalarArg::F32(scale)],
            grid: [(n as u32).div_ceil(256), 1, 1],
            block: [256, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        results.push(evaluate_output_contract(
            "laminar_scale_add_bf16",
            "n517_scale025",
            VerifyInputSuite::NormalRandom,
            &backend,
            OutputElemFormat::Bf16,
            &expected,
            &out.run1[0],
            &out.run2[0],
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: 0.02,
                max_rel_l2_err: 1e-2,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        ));
    }

    // 20. laminar_row_mean_center_bf16 (moe_center_first_router)
    if cfg.matches_kernel("laminar_row_mean_center_bf16") {
        let (rows, dim) = (5usize, 131usize);
        let x = synth_bf16(rows * dim, TestInputSuite::NormalRandom, 5921);
        let mut expected = vec![0.0_f64; rows * dim];
        for r in 0..rows {
            let mu: f64 = (0..dim).map(|c| bf16_to_f64(x[r * dim + c])).sum::<f64>() / (dim as f64);
            for c in 0..dim {
                expected[r * dim + c] = bf16_to_f64(x[r * dim + c]) - mu;
            }
        }
        let bufs = vec![
            GuardedBufArg::input_bf16(&x),
            GuardedBufArg::output_bf16(rows * dim),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_row_mean_center_bf16",
            buf_indices: vec![0, 1],
            scalars: vec![ScalarArg::U32(dim as u32), ScalarArg::U32(rows as u32)],
            grid: [rows as u32, 1, 1],
            block: [256, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        results.push(evaluate_output_contract(
            "laminar_row_mean_center_bf16",
            "r5_d131",
            VerifyInputSuite::NormalRandom,
            &backend,
            OutputElemFormat::Bf16,
            &expected,
            &out.run1[1],
            &out.run2[1],
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: 0.02,
                max_rel_l2_err: 1e-2,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        ));
    }

    // 21. laminar_gated_ple_mix_bf16 (Mini-Engram GatedPLELayer)
    if cfg.matches_kernel("laminar_gated_ple_mix_bf16") {
        let (rows, dim, eps) = (4usize, 128usize, 1e-6_f32);
        let x = synth_bf16(rows * dim, TestInputSuite::NormalRandom, 5931);
        let wk = synth_bf16(rows * dim, TestInputSuite::NormalRandom, 5932);
        let wv = synth_bf16(rows * dim, TestInputSuite::NormalRandom, 5933);
        let mut expected = vec![0.0_f64; rows * dim];
        for r in 0..rows {
            let sx: f64 = (0..dim)
                .map(|c| {
                    let v = bf16_to_f64(x[r * dim + c]);
                    v * v
                })
                .sum();
            let sk: f64 = (0..dim)
                .map(|c| {
                    let v = bf16_to_f64(wk[r * dim + c]);
                    v * v
                })
                .sum();
            let inv_x = 1.0 / (sx / (dim as f64) + f64::from(eps)).sqrt();
            let inv_k = 1.0 / (sk / (dim as f64) + f64::from(eps)).sqrt();
            let dot: f64 = (0..dim)
                .map(|c| bf16_to_f64(x[r * dim + c]) * inv_x * bf16_to_f64(wk[r * dim + c]) * inv_k)
                .sum();
            let gate = 1.0 / (1.0 + (-(dot / (dim as f64).sqrt())).exp());
            for c in 0..dim {
                expected[r * dim + c] = gate * bf16_to_f64(wv[r * dim + c]);
            }
        }
        let bufs = vec![
            GuardedBufArg::input_bf16(&x),
            GuardedBufArg::input_bf16(&wk),
            GuardedBufArg::input_bf16(&wv),
            GuardedBufArg::output_bf16(rows * dim),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_gated_ple_mix_bf16",
            buf_indices: vec![0, 1, 2, 3],
            scalars: vec![
                ScalarArg::U32(rows as u32),
                ScalarArg::U32(dim as u32),
                ScalarArg::F32(eps),
            ],
            grid: [rows as u32, 1, 1],
            block: [256, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        results.push(evaluate_output_contract(
            "laminar_gated_ple_mix_bf16",
            "r4_d128",
            VerifyInputSuite::NormalRandom,
            &backend,
            OutputElemFormat::Bf16,
            &expected,
            &out.run1[3],
            &out.run2[3],
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: 0.03,
                max_rel_l2_err: 1.5e-2,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        ));
    }

    // 22. laminar_ssmax_q_scale_bf16 (SSMax per-head query position log-scaling)
    if cfg.matches_kernel("laminar_ssmax_q_scale_bf16") {
        let (rows, n_q, head_dim) = (4usize, 4usize, 64usize);
        let q_width = n_q * head_dim;
        let (floor, swa_cap) = (16.0_f32, 512.0_f32);
        let q = synth_bf16(rows * q_width, TestInputSuite::NormalRandom, 5941);
        let pos_ids: Vec<u32> = vec![0, 15, 255, 1024];
        let alpha: Vec<f32> = vec![-0.1, 0.0, 0.25, 0.45];
        let mut expected = vec![0.0_f64; rows * q_width];
        for (r, &pos) in pos_ids.iter().enumerate() {
            let p = f64::from(pos + 1).min(f64::from(swa_cap));
            let lr = (p.max(f64::from(floor)) / f64::from(floor)).ln();
            for (h, &alpha_h) in alpha.iter().enumerate() {
                let a = f64::from(alpha_h.max(0.0));
                let scale = 1.0 + a * lr;
                for d in 0..head_dim {
                    let idx = r * q_width + h * head_dim + d;
                    expected[idx] = bf16_to_f64(q[idx]) * scale;
                }
            }
        }
        let pos_bytes: Vec<u8> = pos_ids.iter().flat_map(|v| v.to_le_bytes()).collect();
        let alpha_bytes: Vec<u8> = alpha.iter().flat_map(|v| v.to_le_bytes()).collect();
        let bufs = vec![
            GuardedBufArg::input_bf16(&q),
            GuardedBufArg::input_u8(pos_bytes),
            GuardedBufArg::input_u8(alpha_bytes),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_ssmax_q_scale_bf16",
            buf_indices: vec![0, 1, 2],
            scalars: vec![
                ScalarArg::U32(rows as u32),
                ScalarArg::U32(n_q as u32),
                ScalarArg::U32(head_dim as u32),
                ScalarArg::F32(floor),
                ScalarArg::F32(swa_cap),
            ],
            grid: [rows as u32, 1, 1],
            block: [256, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        results.push(evaluate_output_contract(
            "laminar_ssmax_q_scale_bf16",
            "r4_nq4_hd64_swa512",
            VerifyInputSuite::NormalRandom,
            &backend,
            OutputElemFormat::Bf16,
            &expected,
            &out.run1[0],
            &out.run2[0],
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: 0.03,
                max_rel_l2_err: 1.5e-2,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        ));
    }

    Ok(())
}
