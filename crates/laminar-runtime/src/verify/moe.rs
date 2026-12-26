//! MoE routers and MXFP4/NVFP4/BF16 routed expert verification suite.

use laminar_core::dsl::reference_eval::{
    MoeExpertNvfp4Input, MoeRouterInput, f64_to_bf16, ref_moe_bf16_down_combine,
    ref_moe_bf16_gate_up_swiglu, ref_moe_bf16_w1_relu2, ref_moe_expert_nvfp4, ref_moe_mxfp4_w1_act,
    ref_moe_mxfp4_w2_combine, ref_moe_nvfp4_w2_combine, ref_moe_router_topk,
};

use crate::parity::TestInputSuite;

use super::{
    DispatchStep, GpuExecutor, GuardedBufArg, OutputElemFormat, ScalarArg, VerifyCaseResult,
    VerifyConfig, VerifyContract, VerifyInputSuite, bf16_vec_to_f64, evaluate_output_contract,
    synth_bf16, synth_mxfp4_weights, synth_nvfp4_weights,
};

#[expect(
    clippy::similar_names,
    clippy::too_many_lines,
    reason = "Verifies all 9 canonical MoE routers and routed expert kernels (MXFP4/NVFP4/BF16)."
)]
pub(super) fn verify_moe_suite(
    exec: &mut GpuExecutor,
    cfg: &VerifyConfig,
    results: &mut Vec<VerifyCaseResult>,
) -> anyhow::Result<()> {
    let guard = cfg.guard_canary_bytes;
    let backend = exec.label().to_owned();

    // 14b. laminar_moe_router_gemm_bf16_f32 (BF16 act x BF16 router weight -> FP32 logits)
    if cfg.matches_kernel("laminar_moe_router_gemm_bf16_f32") {
        let (m, n, k) = (4usize, 64usize, 256usize);
        let x_bf16 = synth_bf16(m * k, TestInputSuite::NormalRandom, 141);
        let w_bf16 = synth_bf16(n * k, TestInputSuite::NormalRandom, 142);
        let x_f64 = bf16_vec_to_f64(&x_bf16);
        let w_f64 = bf16_vec_to_f64(&w_bf16);
        let mut expected = vec![0.0_f64; m * n];
        for r in 0..m {
            for e in 0..n {
                let mut acc = 0.0_f64;
                for c in 0..k {
                    acc += x_f64[r * k + c] * w_f64[e * k + c];
                }
                expected[r * n + e] = acc;
            }
        }
        let bufs = vec![
            GuardedBufArg::input_bf16(&x_bf16),
            GuardedBufArg::input_bf16(&w_bf16),
            GuardedBufArg::output_f32(m * n),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_moe_router_gemm_bf16_f32",
            buf_indices: vec![0, 1, 2],
            scalars: vec![
                ScalarArg::U32(m as u32),
                ScalarArg::U32(n as u32),
                ScalarArg::U32(k as u32),
            ],
            grid: [n as u32, m as u32, 1],
            block: [32, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        let contract = VerifyContract {
            max_abs_err: 2e-2,
            max_rel_l2_err: 2e-3,
            guard_canary_bytes: guard,
            ..VerifyContract::default()
        };
        results.push(evaluate_output_contract(
            "laminar_moe_router_gemm_bf16_f32",
            "m4_e64_k256",
            VerifyInputSuite::NormalRandom,
            &backend,
            OutputElemFormat::F32,
            &expected,
            &out.run1[2],
            &out.run2[2],
            out.guard_corrupted,
            &contract,
        ));
    }

    // 15. laminar_moe_router_sigmoid_bias_topk (both bias_on_logits=0 and bias_on_logits=1)
    if cfg.matches_kernel("laminar_moe_router_sigmoid_bias_topk") {
        for (case_name, bias_on_logits) in [
            ("bias_on_scores_e128_k8", 0u32),
            ("bias_on_logits_e128_k8", 1u32),
        ] {
            if !cfg.stress && bias_on_logits == 1 {
                continue;
            }
            let num_tokens = 4usize;
            let num_experts = 128usize;
            let topk = 8usize;
            let routed_scale = 2.5_f32;

            let mut logits = vec![0.0_f32; num_tokens * num_experts];
            for t in 0..num_tokens {
                for e in 0..num_experts {
                    // Distinct well-separated values so top-K IDs are unique and unambiguous.
                    logits[t * num_experts + e] =
                        (((t * 131 + e * 17) % 128) as f32 - 64.0) * 0.07 + (e as f32) * 0.001;
                }
            }
            let biases: Vec<f32> = (0..num_experts)
                .map(|e| ((e as f32) * 0.29).sin() * 0.15)
                .collect();

            let ref_out = ref_moe_router_topk(&MoeRouterInput::SigmoidBias {
                logits: &logits,
                biases: &biases,
                num_tokens,
                num_experts,
                topk,
                bias_on_logits: bias_on_logits != 0,
                routed_scale: f64::from(routed_scale),
            });

            let bufs = vec![
                GuardedBufArg::input_f32(&logits),
                GuardedBufArg::input_f32(&biases),
                GuardedBufArg::output_u32(num_tokens * topk),
                GuardedBufArg::output_f32(num_tokens * topk),
            ];
            let steps = vec![DispatchStep {
                symbol: "laminar_moe_router_sigmoid_bias_topk",
                buf_indices: vec![0, 1, 2, 3],
                scalars: vec![
                    ScalarArg::U32(num_tokens as u32),
                    ScalarArg::U32(num_experts as u32),
                    ScalarArg::U32(topk as u32),
                    ScalarArg::U32(bias_on_logits),
                    ScalarArg::F32(routed_scale),
                ],
                grid: [num_tokens as u32, 1, 1],
                block: [128, 1, 1],
            }];
            let out = exec.run_guarded_twice(&bufs, &steps, guard)?;

            let id_ref: Vec<f64> = ref_out.topk_ids.iter().copied().map(f64::from).collect();
            let w_ref: Vec<f64> = ref_out
                .topk_weights
                .iter()
                .copied()
                .map(f64::from)
                .collect();
            let id_contract = VerifyContract {
                max_abs_err: 0.0,
                max_rel_l2_err: 0.0,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            };
            let w_contract = VerifyContract {
                max_abs_err: 1e-4,
                max_rel_l2_err: 1e-4,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            };
            let id_res = evaluate_output_contract(
                "laminar_moe_router_sigmoid_bias_topk",
                case_name,
                VerifyInputSuite::NormalRandom,
                &backend,
                OutputElemFormat::U32,
                &id_ref,
                &out.run1[2],
                &out.run2[2],
                out.guard_corrupted,
                &id_contract,
            );
            let w_res = evaluate_output_contract(
                "laminar_moe_router_sigmoid_bias_topk",
                case_name,
                VerifyInputSuite::NormalRandom,
                &backend,
                OutputElemFormat::F32,
                &w_ref,
                &out.run1[3],
                &out.run2[3],
                out.guard_corrupted,
                &w_contract,
            );
            results.push(if id_res.passed { w_res } else { id_res });
        }
    }

    // 22. laminar_moe_router_softmax_topk (norm_topk=1 and norm_topk=0)
    if cfg.matches_kernel("laminar_moe_router_softmax_topk") {
        for (case_name, num_experts, top_k, norm_topk) in [
            ("norm1_e64_k4", 64usize, 4usize, 1u32),
            ("norm0_e128_k8", 128usize, 8usize, 0u32),
        ] {
            if !cfg.stress && norm_topk == 0 {
                continue;
            }
            let rows = 4usize;
            let mut logits = vec![0u16; rows * num_experts];
            for r in 0..rows {
                for e in 0..num_experts {
                    let v = (((r * 97 + e * 23) % num_experts) as f64 - (num_experts as f64) * 0.5)
                        * 0.09
                        + (e as f64) * 0.002;
                    logits[r * num_experts + e] = f64_to_bf16(v);
                }
            }
            let ref_out = ref_moe_router_topk(&MoeRouterInput::Softmax {
                logits_bf16: &logits,
                rows,
                num_experts,
                top_k,
                norm_topk: norm_topk != 0,
            });
            let bufs = vec![
                GuardedBufArg::input_bf16(&logits),
                GuardedBufArg::output_u32(rows * top_k),
                GuardedBufArg::output_f32(rows * top_k),
            ];
            let steps = vec![DispatchStep {
                symbol: "laminar_moe_router_softmax_topk",
                buf_indices: vec![0, 1, 2],
                scalars: vec![
                    ScalarArg::U32(rows as u32),
                    ScalarArg::U32(num_experts as u32),
                    ScalarArg::U32(top_k as u32),
                    ScalarArg::U32(norm_topk),
                ],
                grid: [rows as u32, 1, 1],
                block: [256, 1, 1],
            }];
            let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
            let id_ref: Vec<f64> = ref_out.topk_ids.iter().copied().map(f64::from).collect();
            let w_ref: Vec<f64> = ref_out
                .topk_weights
                .iter()
                .copied()
                .map(f64::from)
                .collect();
            let id_res = evaluate_output_contract(
                "laminar_moe_router_softmax_topk",
                case_name,
                VerifyInputSuite::NormalRandom,
                &backend,
                OutputElemFormat::U32,
                &id_ref,
                &out.run1[1],
                &out.run2[1],
                out.guard_corrupted,
                &VerifyContract {
                    max_abs_err: 0.0,
                    max_rel_l2_err: 0.0,
                    guard_canary_bytes: guard,
                    ..VerifyContract::default()
                },
            );
            let w_res = evaluate_output_contract(
                "laminar_moe_router_softmax_topk",
                case_name,
                VerifyInputSuite::NormalRandom,
                &backend,
                OutputElemFormat::F32,
                &w_ref,
                &out.run1[2],
                &out.run2[2],
                out.guard_corrupted,
                &VerifyContract {
                    max_abs_err: 2e-2,
                    max_rel_l2_err: 2e-2,
                    guard_canary_bytes: guard,
                    ..VerifyContract::default()
                },
            );
            results.push(if id_res.passed { w_res } else { id_res });
        }
    }

    // 23. laminar_moe_mxfp4_w1_act (including non-multiple-of-128 latent_dim=96 / odd hidden=29!)
    if cfg.matches_kernel("laminar_moe_mxfp4_w1_act") {
        for (case_name, latent_dim, hidden_dim, suite_tag) in [
            (
                "normal_t2_k2_d128_h32",
                128usize,
                32usize,
                VerifyInputSuite::NormalRandom,
            ),
            (
                "partial_nblk3_d96_h29",
                96usize,
                29usize,
                VerifyInputSuite::PartialTileAndRingWrap,
            ),
        ] {
            if !cfg.stress && suite_tag != VerifyInputSuite::NormalRandom {
                continue;
            }
            let num_tokens = 2usize;
            let topk = 2usize;
            let num_experts = 4usize;
            let clamp_scale = 7.0_f32;
            let inv_clamp_scale = 1.0_f32 / clamp_scale;
            let topk_ids = vec![0u32, 2, 3, 1];
            let latent_in = synth_bf16(
                num_tokens * latent_dim,
                TestInputSuite::NormalRandom,
                2301 + latent_dim as u64,
            );
            let (w1_q, w1_s) = synth_mxfp4_weights(num_experts * hidden_dim, latent_dim, 2302);
            let ref_y = ref_moe_mxfp4_w1_act(
                &latent_in,
                &topk_ids,
                &w1_q,
                &w1_s,
                num_tokens,
                topk,
                latent_dim,
                hidden_dim,
                f64::from(clamp_scale),
                f64::from(inv_clamp_scale),
            );
            let bufs = vec![
                GuardedBufArg::input_bf16(&latent_in),
                GuardedBufArg::input_u32(&topk_ids),
                GuardedBufArg::input_u8(w1_q),
                GuardedBufArg::input_u8(w1_s),
                GuardedBufArg::output_bf16(num_tokens * topk * hidden_dim),
            ];
            let steps = vec![DispatchStep {
                symbol: "laminar_moe_mxfp4_w1_act",
                buf_indices: vec![0, 1, 2, 3, 4],
                scalars: vec![
                    ScalarArg::U32(num_tokens as u32),
                    ScalarArg::U32(topk as u32),
                    ScalarArg::U32(latent_dim as u32),
                    ScalarArg::U32(hidden_dim as u32),
                    ScalarArg::F32(clamp_scale),
                    ScalarArg::F32(inv_clamp_scale),
                ],
                grid: [
                    (hidden_dim as u32).div_ceil(4),
                    topk as u32,
                    num_tokens as u32,
                ],
                block: [128, 1, 1],
            }];
            let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
            results.push(evaluate_output_contract(
                "laminar_moe_mxfp4_w1_act",
                case_name,
                suite_tag,
                &backend,
                OutputElemFormat::Bf16,
                &bf16_vec_to_f64(&ref_y),
                &out.run1[4],
                &out.run2[4],
                out.guard_corrupted,
                &VerifyContract {
                    max_abs_err: 0.6,
                    max_rel_l2_err: 2.5e-2,
                    guard_canary_bytes: guard,
                    ..VerifyContract::default()
                },
            ));
        }
    }

    // 24. laminar_moe_mxfp4_w2_combine (including non-multiple-of-128 hidden_dim=96 / odd latent=29!)
    if cfg.matches_kernel("laminar_moe_mxfp4_w2_combine") {
        for (case_name, latent_dim, hidden_dim, suite_tag) in [
            (
                "normal_t2_k2_d32_h128",
                32usize,
                128usize,
                VerifyInputSuite::NormalRandom,
            ),
            (
                "partial_nblk3_d29_h96",
                29usize,
                96usize,
                VerifyInputSuite::PartialTileAndRingWrap,
            ),
        ] {
            if !cfg.stress && suite_tag != VerifyInputSuite::NormalRandom {
                continue;
            }
            let num_tokens = 2usize;
            let topk = 2usize;
            let num_experts = 4usize;
            let topk_ids = vec![1u32, 3, 2, 0];
            let topk_weights = vec![0.65_f32, 0.35, 0.4, 0.6];
            let expert_hidden = synth_bf16(
                num_tokens * topk * hidden_dim,
                TestInputSuite::NormalRandom,
                2401 + hidden_dim as u64,
            );
            let (w2_q, w2_s) = synth_mxfp4_weights(num_experts * latent_dim, hidden_dim, 2402);
            let ref_y = ref_moe_mxfp4_w2_combine(
                &expert_hidden,
                &topk_ids,
                &topk_weights,
                &w2_q,
                &w2_s,
                num_tokens,
                topk,
                latent_dim,
                hidden_dim,
            );
            let bufs = vec![
                GuardedBufArg::input_bf16(&expert_hidden),
                GuardedBufArg::input_u32(&topk_ids),
                GuardedBufArg::input_f32(&topk_weights),
                GuardedBufArg::input_u8(w2_q),
                GuardedBufArg::input_u8(w2_s),
                GuardedBufArg::output_bf16(num_tokens * latent_dim),
            ];
            let steps = vec![DispatchStep {
                symbol: "laminar_moe_mxfp4_w2_combine",
                buf_indices: vec![0, 1, 2, 3, 4, 5],
                scalars: vec![
                    ScalarArg::U32(num_tokens as u32),
                    ScalarArg::U32(topk as u32),
                    ScalarArg::U32(latent_dim as u32),
                    ScalarArg::U32(hidden_dim as u32),
                ],
                grid: [(latent_dim as u32).div_ceil(4), num_tokens as u32, 1],
                block: [128, 1, 1],
            }];
            let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
            results.push(evaluate_output_contract(
                "laminar_moe_mxfp4_w2_combine",
                case_name,
                suite_tag,
                &backend,
                OutputElemFormat::Bf16,
                &bf16_vec_to_f64(&ref_y),
                &out.run1[5],
                &out.run2[5],
                out.guard_corrupted,
                &VerifyContract {
                    max_abs_err: 0.4,
                    max_rel_l2_err: 2.0e-2,
                    guard_canary_bytes: guard,
                    ..VerifyContract::default()
                },
            ));
        }
    }

    // 25. laminar_moe_nvfp4_w1_act (Normal + ScaleRescaleStress with odd n_blk=9)
    if cfg.matches_kernel("laminar_moe_nvfp4_w1_act") {
        for (case_name, latent_dim, hidden_dim, stress, suite_tag) in [
            (
                "normal_t2_k2_d128_h32",
                128usize,
                32usize,
                false,
                VerifyInputSuite::NormalRandom,
            ),
            (
                "scale_stress_d144_h29",
                144usize,
                29usize,
                true,
                VerifyInputSuite::ScaleRescaleStress,
            ),
        ] {
            if !cfg.stress && stress {
                continue;
            }
            let num_tokens = 2usize;
            let topk = 2usize;
            let num_experts = 4usize;
            let clamp_scale = 7.0_f32;
            let inv_clamp_scale = 1.0_f32 / clamp_scale;
            let topk_ids = vec![0u32, 2, 3, 1];
            let latent_in = synth_bf16(
                num_tokens * latent_dim,
                TestInputSuite::NormalRandom,
                2501 + latent_dim as u64,
            );
            let (w1_q, w1_s, gs) =
                synth_nvfp4_weights(num_experts * hidden_dim, latent_dim, stress, 2502);
            let ref_y = ref_moe_expert_nvfp4(&MoeExpertNvfp4Input::ClampedRelu2 {
                latent_in: &latent_in,
                topk_ids: &topk_ids,
                w1_q: &w1_q,
                w1_s: &w1_s,
                num_tokens,
                topk,
                latent_dim,
                hidden_dim,
                global_scale: f64::from(gs),
                clamp_scale: f64::from(clamp_scale),
                inv_clamp_scale: f64::from(inv_clamp_scale),
            });
            let bufs = vec![
                GuardedBufArg::input_bf16(&latent_in),
                GuardedBufArg::input_u32(&topk_ids),
                GuardedBufArg::input_u8(w1_q),
                GuardedBufArg::input_u8(w1_s),
                GuardedBufArg::output_bf16(num_tokens * topk * hidden_dim),
            ];
            let steps = vec![DispatchStep {
                symbol: "laminar_moe_nvfp4_w1_act",
                buf_indices: vec![0, 1, 2, 3, 4],
                scalars: vec![
                    ScalarArg::U32(num_tokens as u32),
                    ScalarArg::U32(topk as u32),
                    ScalarArg::U32(latent_dim as u32),
                    ScalarArg::U32(hidden_dim as u32),
                    ScalarArg::F32(gs),
                    ScalarArg::F32(clamp_scale),
                    ScalarArg::F32(inv_clamp_scale),
                ],
                grid: [
                    (hidden_dim as u32).div_ceil(4),
                    topk as u32,
                    num_tokens as u32,
                ],
                block: [128, 1, 1],
            }];
            let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
            results.push(evaluate_output_contract(
                "laminar_moe_nvfp4_w1_act",
                case_name,
                suite_tag,
                &backend,
                OutputElemFormat::Bf16,
                &bf16_vec_to_f64(&ref_y),
                &out.run1[4],
                &out.run2[4],
                out.guard_corrupted,
                &VerifyContract {
                    max_abs_err: if stress { 0.8 } else { 0.5 },
                    max_rel_l2_err: 2.5e-2,
                    guard_canary_bytes: guard,
                    ..VerifyContract::default()
                },
            ));
        }
    }

    // 26. laminar_moe_nvfp4_w2_combine (Normal + ScaleRescaleStress with odd n_blk=9)
    if cfg.matches_kernel("laminar_moe_nvfp4_w2_combine") {
        for (case_name, latent_dim, hidden_dim, stress, suite_tag) in [
            (
                "normal_t2_k2_d32_h128",
                32usize,
                128usize,
                false,
                VerifyInputSuite::NormalRandom,
            ),
            (
                "scale_stress_d29_h144",
                29usize,
                144usize,
                true,
                VerifyInputSuite::ScaleRescaleStress,
            ),
        ] {
            if !cfg.stress && stress {
                continue;
            }
            let num_tokens = 2usize;
            let topk = 2usize;
            let num_experts = 4usize;
            let topk_ids = vec![2u32, 0, 1, 3];
            let topk_weights = vec![0.7_f32, 0.3, 0.45, 0.55];
            let expert_hidden = synth_bf16(
                num_tokens * topk * hidden_dim,
                TestInputSuite::NormalRandom,
                2601 + hidden_dim as u64,
            );
            let (w2_q, w2_s, gs) =
                synth_nvfp4_weights(num_experts * latent_dim, hidden_dim, stress, 2602);
            let ref_y = ref_moe_nvfp4_w2_combine(
                &expert_hidden,
                &topk_ids,
                &topk_weights,
                &w2_q,
                &w2_s,
                num_tokens,
                topk,
                latent_dim,
                hidden_dim,
                f64::from(gs),
            );
            let bufs = vec![
                GuardedBufArg::input_bf16(&expert_hidden),
                GuardedBufArg::input_u32(&topk_ids),
                GuardedBufArg::input_f32(&topk_weights),
                GuardedBufArg::input_u8(w2_q),
                GuardedBufArg::input_u8(w2_s),
                GuardedBufArg::output_bf16(num_tokens * latent_dim),
            ];
            let steps = vec![DispatchStep {
                symbol: "laminar_moe_nvfp4_w2_combine",
                buf_indices: vec![0, 1, 2, 3, 4, 5],
                scalars: vec![
                    ScalarArg::U32(num_tokens as u32),
                    ScalarArg::U32(topk as u32),
                    ScalarArg::U32(latent_dim as u32),
                    ScalarArg::U32(hidden_dim as u32),
                    ScalarArg::F32(gs),
                ],
                grid: [(latent_dim as u32).div_ceil(4), num_tokens as u32, 1],
                block: [128, 1, 1],
            }];
            let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
            results.push(evaluate_output_contract(
                "laminar_moe_nvfp4_w2_combine",
                case_name,
                suite_tag,
                &backend,
                OutputElemFormat::Bf16,
                &bf16_vec_to_f64(&ref_y),
                &out.run1[5],
                &out.run2[5],
                out.guard_corrupted,
                &VerifyContract {
                    max_abs_err: if stress { 0.4 } else { 0.2 },
                    max_rel_l2_err: 2.0e-2,
                    guard_canary_bytes: guard,
                    ..VerifyContract::default()
                },
            ));
        }
    }

    // 27. laminar_moe_nvfp4_gate_up_swiglu (Normal + ScaleRescaleStress with odd n_blk=9)
    if cfg.matches_kernel("laminar_moe_nvfp4_gate_up_swiglu") {
        for (case_name, hidden_dim, inter_dim, stress, suite_tag) in [
            (
                "normal_t2_k2_d128_i32",
                128usize,
                32usize,
                false,
                VerifyInputSuite::NormalRandom,
            ),
            (
                "scale_stress_d144_i29",
                144usize,
                29usize,
                true,
                VerifyInputSuite::ScaleRescaleStress,
            ),
        ] {
            if !cfg.stress && stress {
                continue;
            }
            let num_tokens = 2usize;
            let topk = 2usize;
            let num_experts = 4usize;
            let topk_ids = vec![3u32, 1, 0, 2];
            let x = synth_bf16(
                num_tokens * hidden_dim,
                TestInputSuite::NormalRandom,
                2701 + hidden_dim as u64,
            );
            let (w_gate_q, w_gate_s, gs2_gate) =
                synth_nvfp4_weights(num_experts * inter_dim, hidden_dim, stress, 2702);
            let (w_up_q, w_up_s, gs2_up) =
                synth_nvfp4_weights(num_experts * inter_dim, hidden_dim, stress, 2703);
            let ref_y = ref_moe_expert_nvfp4(&MoeExpertNvfp4Input::SwiGlu {
                x: &x,
                topk_ids: &topk_ids,
                w_gate_q: &w_gate_q,
                w_gate_s: &w_gate_s,
                w_up_q: &w_up_q,
                w_up_s: &w_up_s,
                num_tokens,
                topk,
                hidden_dim,
                inter_dim,
                gs2_gate: f64::from(gs2_gate),
                gs2_up: f64::from(gs2_up),
            });
            let bufs = vec![
                GuardedBufArg::input_bf16(&x),
                GuardedBufArg::input_u32(&topk_ids),
                GuardedBufArg::input_u8(w_gate_q),
                GuardedBufArg::input_u8(w_gate_s),
                GuardedBufArg::input_u8(w_up_q),
                GuardedBufArg::input_u8(w_up_s),
                GuardedBufArg::output_bf16(num_tokens * topk * inter_dim),
            ];
            let steps = vec![DispatchStep {
                symbol: "laminar_moe_nvfp4_gate_up_swiglu",
                buf_indices: vec![0, 1, 2, 3, 4, 5, 6],
                scalars: vec![
                    ScalarArg::U32(num_tokens as u32),
                    ScalarArg::U32(topk as u32),
                    ScalarArg::U32(hidden_dim as u32),
                    ScalarArg::U32(inter_dim as u32),
                    ScalarArg::F32(gs2_gate),
                    ScalarArg::F32(gs2_up),
                ],
                grid: [
                    (inter_dim as u32).div_ceil(4),
                    topk as u32,
                    num_tokens as u32,
                ],
                block: [128, 1, 1],
            }];
            let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
            results.push(evaluate_output_contract(
                "laminar_moe_nvfp4_gate_up_swiglu",
                case_name,
                suite_tag,
                &backend,
                OutputElemFormat::Bf16,
                &bf16_vec_to_f64(&ref_y),
                &out.run1[6],
                &out.run2[6],
                out.guard_corrupted,
                &VerifyContract {
                    max_abs_err: if stress { 2.0 } else { 0.4 },
                    max_rel_l2_err: 2.5e-2,
                    guard_canary_bytes: guard,
                    ..VerifyContract::default()
                },
            ));
        }
    }

    // 28. laminar_moe_bf16_gate_up_swiglu (vectorized d=256 + odd d=130)
    if cfg.matches_kernel("laminar_moe_bf16_gate_up_swiglu") {
        for (case_name, hidden_dim, inter_dim, suite_tag) in [
            (
                "vec_t2_k3_d256_i32",
                256usize,
                32usize,
                VerifyInputSuite::NormalRandom,
            ),
            (
                "partial_t2_k3_d130_i29",
                130usize,
                29usize,
                VerifyInputSuite::PartialTileAndRingWrap,
            ),
        ] {
            let num_tokens = 2usize;
            let topk = 3usize;
            let num_experts = 4usize;
            let topk_ids = vec![0u32, 2, 3, 1, 3, 0];
            let x = synth_bf16(num_tokens * hidden_dim, TestInputSuite::NormalRandom, 2801);
            let w_gate = synth_bf16(
                num_experts * inter_dim * hidden_dim,
                TestInputSuite::NormalRandom,
                2802,
            );
            let w_up = synth_bf16(
                num_experts * inter_dim * hidden_dim,
                TestInputSuite::NormalRandom,
                2803,
            );
            let ref_y = ref_moe_bf16_gate_up_swiglu(
                &x, &topk_ids, &w_gate, &w_up, num_tokens, topk, hidden_dim, inter_dim,
            );
            let bufs = vec![
                GuardedBufArg::input_bf16(&x),
                GuardedBufArg::input_u32(&topk_ids),
                GuardedBufArg::input_bf16(&w_gate),
                GuardedBufArg::input_bf16(&w_up),
                GuardedBufArg::output_bf16(num_tokens * topk * inter_dim),
            ];
            let steps = vec![DispatchStep {
                symbol: "laminar_moe_bf16_gate_up_swiglu",
                buf_indices: vec![0, 1, 2, 3, 4],
                scalars: vec![
                    ScalarArg::U32(num_tokens as u32),
                    ScalarArg::U32(topk as u32),
                    ScalarArg::U32(hidden_dim as u32),
                    ScalarArg::U32(inter_dim as u32),
                ],
                grid: [
                    (inter_dim as u32).div_ceil(4),
                    topk as u32,
                    num_tokens as u32,
                ],
                block: [128, 1, 1],
            }];
            let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
            results.push(evaluate_output_contract(
                "laminar_moe_bf16_gate_up_swiglu",
                case_name,
                suite_tag,
                &backend,
                OutputElemFormat::Bf16,
                &bf16_vec_to_f64(&ref_y),
                &out.run1[4],
                &out.run2[4],
                out.guard_corrupted,
                &VerifyContract {
                    max_abs_err: 0.4,
                    max_rel_l2_err: 2.0e-2,
                    guard_canary_bytes: guard,
                    ..VerifyContract::default()
                },
            ));
        }
    }

    // 29. laminar_moe_bf16_down_combine (vectorized h=256 + odd h=130)
    if cfg.matches_kernel("laminar_moe_bf16_down_combine") {
        for (case_name, latent_dim, hidden_dim, suite_tag) in [
            (
                "vec_t2_k3_d32_h256",
                32usize,
                256usize,
                VerifyInputSuite::NormalRandom,
            ),
            (
                "partial_t2_k3_d29_h130",
                29usize,
                130usize,
                VerifyInputSuite::PartialTileAndRingWrap,
            ),
        ] {
            let num_tokens = 2usize;
            let topk = 3usize;
            let num_experts = 4usize;
            let topk_ids = vec![1u32, 3, 0, 2, 0, 1];
            let topk_weights = vec![0.5_f32, 0.3, 0.2, 0.4, 0.35, 0.25];
            let expert_hidden = synth_bf16(
                num_tokens * topk * hidden_dim,
                TestInputSuite::NormalRandom,
                2901,
            );
            let w2 = synth_bf16(
                num_experts * latent_dim * hidden_dim,
                TestInputSuite::NormalRandom,
                2902,
            );
            let ref_y = ref_moe_bf16_down_combine(
                &expert_hidden,
                &topk_ids,
                &topk_weights,
                &w2,
                num_tokens,
                topk,
                latent_dim,
                hidden_dim,
            );
            let bufs = vec![
                GuardedBufArg::input_bf16(&expert_hidden),
                GuardedBufArg::input_u32(&topk_ids),
                GuardedBufArg::input_f32(&topk_weights),
                GuardedBufArg::input_bf16(&w2),
                GuardedBufArg::output_bf16(num_tokens * latent_dim),
            ];
            let steps = vec![DispatchStep {
                symbol: "laminar_moe_bf16_down_combine",
                buf_indices: vec![0, 1, 2, 3, 4],
                scalars: vec![
                    ScalarArg::U32(num_tokens as u32),
                    ScalarArg::U32(topk as u32),
                    ScalarArg::U32(latent_dim as u32),
                    ScalarArg::U32(hidden_dim as u32),
                ],
                grid: [(latent_dim as u32).div_ceil(4), num_tokens as u32, 1],
                block: [128, 1, 1],
            }];
            let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
            results.push(evaluate_output_contract(
                "laminar_moe_bf16_down_combine",
                case_name,
                suite_tag,
                &backend,
                OutputElemFormat::Bf16,
                &bf16_vec_to_f64(&ref_y),
                &out.run1[4],
                &out.run2[4],
                out.guard_corrupted,
                &VerifyContract {
                    max_abs_err: 0.25,
                    max_rel_l2_err: 2.0e-2,
                    guard_canary_bytes: guard,
                    ..VerifyContract::default()
                },
            ));
        }
    }

    // 30. laminar_moe_bf16_w1_relu2 (unclamped ReLU^2, vectorized d=256 + partial d=130)
    if cfg.matches_kernel("laminar_moe_bf16_w1_relu2") {
        for (case_name, latent_dim, hidden_dim, suite_tag) in [
            (
                "vec_t2_k3_d256_h32",
                256usize,
                32usize,
                VerifyInputSuite::NormalRandom,
            ),
            (
                "partial_t2_k3_d130_h37",
                130usize,
                37usize,
                VerifyInputSuite::PartialTileAndRingWrap,
            ),
        ] {
            let num_tokens = 2usize;
            let topk = 3usize;
            let num_experts = 4usize;
            let topk_ids = vec![2u32, 0, 3, 1, 3, 0];
            let latent_in = synth_bf16(num_tokens * latent_dim, TestInputSuite::NormalRandom, 3001);
            let w1 = synth_bf16(
                num_experts * hidden_dim * latent_dim,
                TestInputSuite::NormalRandom,
                3002,
            );
            let ref_y = ref_moe_bf16_w1_relu2(
                &latent_in, &topk_ids, &w1, num_tokens, topk, latent_dim, hidden_dim,
            );
            let bufs = vec![
                GuardedBufArg::input_bf16(&latent_in),
                GuardedBufArg::input_u32(&topk_ids),
                GuardedBufArg::input_bf16(&w1),
                GuardedBufArg::output_bf16(num_tokens * topk * hidden_dim),
            ];
            let steps = vec![DispatchStep {
                symbol: "laminar_moe_bf16_w1_relu2",
                buf_indices: vec![0, 1, 2, 3],
                scalars: vec![
                    ScalarArg::U32(num_tokens as u32),
                    ScalarArg::U32(topk as u32),
                    ScalarArg::U32(latent_dim as u32),
                    ScalarArg::U32(hidden_dim as u32),
                ],
                grid: [
                    (hidden_dim as u32).div_ceil(4),
                    topk as u32,
                    num_tokens as u32,
                ],
                block: [128, 1, 1],
            }];
            let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
            results.push(evaluate_output_contract(
                "laminar_moe_bf16_w1_relu2",
                case_name,
                suite_tag,
                &backend,
                OutputElemFormat::Bf16,
                &bf16_vec_to_f64(&ref_y),
                &out.run1[3],
                &out.run2[3],
                out.guard_corrupted,
                &VerifyContract {
                    max_abs_err: 0.5,
                    max_rel_l2_err: 2.0e-2,
                    guard_canary_bytes: guard,
                    ..VerifyContract::default()
                },
            ));
        }
    }

    // 31. laminar_moe_nvfp4_w1_relu2 (Normal + ScaleRescaleStress with odd n_blk=9)
    if cfg.matches_kernel("laminar_moe_nvfp4_w1_relu2") {
        for (case_name, latent_dim, hidden_dim, stress, suite_tag) in [
            (
                "normal_t2_k2_d128_h32",
                128usize,
                32usize,
                false,
                VerifyInputSuite::NormalRandom,
            ),
            (
                "scale_stress_d144_h29",
                144usize,
                29usize,
                true,
                VerifyInputSuite::ScaleRescaleStress,
            ),
        ] {
            if !cfg.stress && stress {
                continue;
            }
            let num_tokens = 2usize;
            let topk = 2usize;
            let num_experts = 4usize;
            let topk_ids = vec![0u32, 3, 2, 1];
            let latent_in = synth_bf16(
                num_tokens * latent_dim,
                TestInputSuite::NormalRandom,
                3101 + latent_dim as u64,
            );
            let (w1_q, w1_s, gs) =
                synth_nvfp4_weights(num_experts * hidden_dim, latent_dim, stress, 3102);
            let ref_y = ref_moe_expert_nvfp4(&MoeExpertNvfp4Input::Relu2 {
                latent_in: &latent_in,
                topk_ids: &topk_ids,
                w1_q: &w1_q,
                w1_s: &w1_s,
                num_tokens,
                topk,
                latent_dim,
                hidden_dim,
                global_scale: f64::from(gs),
            });
            let bufs = vec![
                GuardedBufArg::input_bf16(&latent_in),
                GuardedBufArg::input_u32(&topk_ids),
                GuardedBufArg::input_u8(w1_q),
                GuardedBufArg::input_u8(w1_s),
                GuardedBufArg::output_bf16(num_tokens * topk * hidden_dim),
            ];
            let steps = vec![DispatchStep {
                symbol: "laminar_moe_nvfp4_w1_relu2",
                buf_indices: vec![0, 1, 2, 3, 4],
                scalars: vec![
                    ScalarArg::U32(num_tokens as u32),
                    ScalarArg::U32(topk as u32),
                    ScalarArg::U32(latent_dim as u32),
                    ScalarArg::U32(hidden_dim as u32),
                    ScalarArg::F32(gs),
                ],
                grid: [
                    (hidden_dim as u32).div_ceil(4),
                    topk as u32,
                    num_tokens as u32,
                ],
                block: [128, 1, 1],
            }];
            let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
            results.push(evaluate_output_contract(
                "laminar_moe_nvfp4_w1_relu2",
                case_name,
                suite_tag,
                &backend,
                OutputElemFormat::Bf16,
                &bf16_vec_to_f64(&ref_y),
                &out.run1[4],
                &out.run2[4],
                out.guard_corrupted,
                &VerifyContract {
                    max_abs_err: if stress { 2.0 } else { 0.8 },
                    max_rel_l2_err: 2.0e-2,
                    guard_canary_bytes: guard,
                    ..VerifyContract::default()
                },
            ));
        }
    }

    Ok(())
}
