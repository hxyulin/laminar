//! Frontier MoE, FWHT-256, AbsVQ-4D/4096, and CSR verification suite (cases 19..36).

use laminar_core::dsl::reference_eval::{
    bf16_to_f64, f64_to_f16, f64_to_fp8_e4m3, ref_fwht256_bf16, ref_fwht256_bf16_to_f32,
    ref_moe_absvq4d256_gate_up_swiglu, ref_moe_absvq4d256_gate_up_swiglu_csr,
    ref_moe_absvq4d256_w2_combine, ref_moe_absvq4d256_w2_combine_csr,
    ref_moe_absvq4096_gate_up_swiglu, ref_moe_absvq4096_gate_up_swiglu_csr,
    ref_moe_absvq4096_w2_combine, ref_moe_absvq4096_w2_combine_csr, ref_moe_csr_group_u32,
    ref_moe_mxfp4_gate_up_swiglu, ref_moe_mxfp4_gate_up_swiglu_csr, ref_moe_mxfp4_w2_combine_csr,
    ref_moe_nvfp4_pe_gate_up_swiglu, ref_moe_nvfp4_pe_gate_up_swiglu_csr,
    ref_moe_nvfp4_pe_w2_combine, ref_moe_nvfp4_pe_w2_combine_csr,
};

use crate::parity::TestInputSuite;

use super::{
    DispatchStep, GpuExecutor, GuardedBufArg, OutputElemFormat, ScalarArg, VerifyCaseResult,
    VerifyConfig, VerifyContract, VerifyInputSuite, evaluate_output_contract, synth_bf16,
};

/// Verifies frontier MoE & AbsVQ-4D/4096/CSR operators (cases 19..36).
#[expect(
    clippy::too_many_lines,
    reason = "Verifies frontier MoE, FWHT-256, AbsVQ-4D/4096, and CSR canonical operators (cases 19..36)."
)]
pub(super) fn verify_frontier_moe_suite(
    exec: &mut GpuExecutor,
    cfg: &VerifyConfig,
    results: &mut Vec<VerifyCaseResult>,
) -> anyhow::Result<()> {
    let guard = cfg.guard_canary_bytes;
    let backend = exec.label().to_owned();

    // 19. laminar_fwht256_bf16_to_f32
    if cfg.matches_kernel("laminar_fwht256_bf16_to_f32") {
        let (rows, k) = (3usize, 512usize);
        let src = synth_bf16(rows * k, TestInputSuite::NormalRandom, 6140);
        let expected: Vec<f64> = ref_fwht256_bf16_to_f32(&src, rows, k)
            .into_iter()
            .map(f64::from)
            .collect();
        let bufs = vec![
            GuardedBufArg::input_bf16(&src),
            GuardedBufArg::output_f32(rows * k),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_fwht256_bf16_to_f32",
            buf_indices: vec![0, 1],
            scalars: vec![ScalarArg::U32(rows as u32), ScalarArg::U32(k as u32)],
            grid: [(k / 256) as u32, rows as u32, 1],
            block: [32, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        results.push(evaluate_output_contract(
            "laminar_fwht256_bf16_to_f32",
            "rows3_k512",
            VerifyInputSuite::NormalRandom,
            &backend,
            OutputElemFormat::F32,
            &expected,
            &out.run1[1],
            &out.run2[1],
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: 5e-4,
                max_rel_l2_err: 5e-4,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        ));
    }

    // 20. laminar_moe_absvq4d256_gate_up_swiglu (1-chunk + 5-chunk partial-CTA unclamped & clamped SwiGLU)
    if cfg.matches_kernel("laminar_moe_absvq4d256_gate_up_swiglu") {
        for &(case_name, hidden_dim, inter_dim, swiglu_limit) in &[
            ("unclamped", 256usize, 12usize, 0.0_f32),
            ("clamped_7", 256usize, 12usize, 7.0_f32),
            ("h1280_n13_clamped", 1280usize, 13usize, 7.0_f32),
        ] {
            let (num_tokens, num_experts, topk, group_shift) = (2usize, 4usize, 2usize, 7usize);
            let row_bytes = (hidden_dim / 256) * 96;
            let row_scales = hidden_dim >> group_shift;
            let x = synth_bf16(num_tokens * hidden_dim, TestInputSuite::NormalRandom, 6150);
            let topk_ids = vec![1u32, 3, 2, 0];
            let cb_u8: Vec<u8> = (0usize..256 * 4)
                .map(|i| ((i.wrapping_mul(37).wrapping_add(13)) % 120) as u8)
                .collect();
            let w_gate_q: Vec<u8> = (0..num_experts * inter_dim * row_bytes)
                .map(|i| (i.wrapping_mul(73).wrapping_add(19) & 0xFF) as u8)
                .collect();
            let w_up_q: Vec<u8> = (0..num_experts * inter_dim * row_bytes)
                .map(|i| (i.wrapping_mul(59).wrapping_add(31) & 0xFF) as u8)
                .collect();
            let w_gate_s_u16: Vec<u16> = (0..num_experts * inter_dim * row_scales)
                .map(|i| f64_to_f16(0.05 + 0.03 * ((i % 7) as f64)))
                .collect();
            let w_up_s_u16: Vec<u16> = (0..num_experts * inter_dim * row_scales)
                .map(|i| f64_to_f16(0.04 + 0.025 * ((i % 9) as f64)))
                .collect();
            let u16_to_bytes =
                |s: &[u16]| -> Vec<u8> { s.iter().flat_map(|v| v.to_le_bytes()).collect() };
            let expected: Vec<f64> = ref_moe_absvq4d256_gate_up_swiglu(
                &x,
                &topk_ids,
                &w_gate_q,
                &w_gate_s_u16,
                &w_up_q,
                &w_up_s_u16,
                &cb_u8,
                num_tokens,
                topk,
                hidden_dim,
                inter_dim,
                group_shift,
                f64::from(swiglu_limit),
            )
            .into_iter()
            .map(bf16_to_f64)
            .collect();
            let bufs = vec![
                GuardedBufArg::input_bf16(&x),
                GuardedBufArg::input_u32(&topk_ids),
                GuardedBufArg::input_u8(w_gate_q),
                GuardedBufArg::input_u8(u16_to_bytes(&w_gate_s_u16)),
                GuardedBufArg::input_u8(w_up_q),
                GuardedBufArg::input_u8(u16_to_bytes(&w_up_s_u16)),
                GuardedBufArg::input_u8(cb_u8),
                GuardedBufArg::output_bf16(num_tokens * topk * inter_dim),
            ];
            let steps = vec![DispatchStep {
                symbol: "laminar_moe_absvq4d256_gate_up_swiglu",
                buf_indices: vec![0, 1, 2, 3, 4, 5, 6, 7],
                scalars: vec![
                    ScalarArg::U32(num_tokens as u32),
                    ScalarArg::U32(topk as u32),
                    ScalarArg::U32(hidden_dim as u32),
                    ScalarArg::U32(inter_dim as u32),
                    ScalarArg::U32(group_shift as u32),
                    ScalarArg::F32(swiglu_limit),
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
                "laminar_moe_absvq4d256_gate_up_swiglu",
                case_name,
                VerifyInputSuite::NormalRandom,
                &backend,
                OutputElemFormat::Bf16,
                &expected,
                &out.run1[7],
                &out.run2[7],
                out.guard_corrupted,
                &VerifyContract {
                    max_abs_err: 0.12,
                    max_rel_l2_err: 1.5e-2,
                    guard_canary_bytes: guard,
                    ..VerifyContract::default()
                },
            ));
        }
    }

    // 21. laminar_moe_absvq4d256_w2_combine (1-chunk + 5-chunk partial-CTA)
    if cfg.matches_kernel("laminar_moe_absvq4d256_w2_combine") {
        for &(case_name, latent_dim, hidden_dim) in &[
            ("h256_g128", 12usize, 256usize),
            ("h1280_d13", 13usize, 1280usize),
        ] {
            let (num_tokens, num_experts, topk, group_shift) = (2usize, 4usize, 2usize, 7usize);
            let row_bytes = (hidden_dim / 256) * 96;
            let row_scales = hidden_dim >> group_shift;
            let eh = synth_bf16(
                num_tokens * topk * hidden_dim,
                TestInputSuite::NormalRandom,
                6155,
            );
            let topk_ids = vec![2u32, 0, 3, 1];
            let topk_weights = vec![0.6_f32, 0.4, 0.35, 0.65];
            let cb_u8: Vec<u8> = (0usize..256 * 4)
                .map(|i| ((i.wrapping_mul(41).wrapping_add(7)) % 120) as u8)
                .collect();
            let w2_q: Vec<u8> = (0..num_experts * latent_dim * row_bytes)
                .map(|i| (i.wrapping_mul(83).wrapping_add(11) & 0xFF) as u8)
                .collect();
            let w2_s_u16: Vec<u16> = (0..num_experts * latent_dim * row_scales)
                .map(|i| f64_to_f16(0.05 + 0.02 * ((i % 7) as f64)))
                .collect();
            let expected: Vec<f64> = ref_moe_absvq4d256_w2_combine(
                &eh,
                &topk_ids,
                &topk_weights,
                &w2_q,
                &w2_s_u16,
                &cb_u8,
                num_tokens,
                topk,
                latent_dim,
                hidden_dim,
                group_shift,
            )
            .into_iter()
            .map(bf16_to_f64)
            .collect();
            let w2_s_bytes: Vec<u8> = w2_s_u16.iter().flat_map(|v| v.to_le_bytes()).collect();
            let bufs = vec![
                GuardedBufArg::input_bf16(&eh),
                GuardedBufArg::input_u32(&topk_ids),
                GuardedBufArg::input_f32(&topk_weights),
                GuardedBufArg::input_u8(w2_q),
                GuardedBufArg::input_u8(w2_s_bytes),
                GuardedBufArg::input_u8(cb_u8),
                GuardedBufArg::output_bf16(num_tokens * latent_dim),
            ];
            let steps = vec![DispatchStep {
                symbol: "laminar_moe_absvq4d256_w2_combine",
                buf_indices: vec![0, 1, 2, 3, 4, 5, 6],
                scalars: vec![
                    ScalarArg::U32(num_tokens as u32),
                    ScalarArg::U32(topk as u32),
                    ScalarArg::U32(latent_dim as u32),
                    ScalarArg::U32(hidden_dim as u32),
                    ScalarArg::U32(group_shift as u32),
                ],
                grid: [(latent_dim as u32).div_ceil(4), num_tokens as u32, 1],
                block: [128, 1, 1],
            }];
            let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
            results.push(evaluate_output_contract(
                "laminar_moe_absvq4d256_w2_combine",
                case_name,
                VerifyInputSuite::NormalRandom,
                &backend,
                OutputElemFormat::Bf16,
                &expected,
                &out.run1[6],
                &out.run2[6],
                out.guard_corrupted,
                &VerifyContract {
                    max_abs_err: 0.12,
                    max_rel_l2_err: 1.5e-2,
                    guard_canary_bytes: guard,
                    ..VerifyContract::default()
                },
            ));
        }
    }

    // 22. laminar_moe_absvq4096_w2_combine
    if cfg.matches_kernel("laminar_moe_absvq4096_w2_combine") {
        let (num_tokens, num_experts, topk, latent_dim, hidden_dim, group_shift) =
            (2usize, 4usize, 2usize, 12usize, 256usize, 7usize);
        let row_bytes = (hidden_dim / 256) * 80;
        let row_scales = hidden_dim >> group_shift;
        let eh = synth_bf16(
            num_tokens * topk * hidden_dim,
            TestInputSuite::NormalRandom,
            6158,
        );
        let topk_ids = vec![3u32, 1, 0, 2];
        let topk_weights = vec![0.55_f32, 0.45, 0.7, 0.3];
        let cb_u8: Vec<u8> = (0usize..4096 * 8)
            .map(|i| ((i.wrapping_mul(29).wrapping_add(17)) % 120) as u8)
            .collect();
        let w2_q: Vec<u8> = (0..num_experts * latent_dim * row_bytes)
            .map(|i| (i.wrapping_mul(97).wrapping_add(23) & 0xFF) as u8)
            .collect();
        let w2_s_u16: Vec<u16> = (0..num_experts * latent_dim * row_scales)
            .map(|i| f64_to_f16(0.05 + 0.02 * ((i % 7) as f64)))
            .collect();
        let expected: Vec<f64> = ref_moe_absvq4096_w2_combine(
            &eh,
            &topk_ids,
            &topk_weights,
            &w2_q,
            &w2_s_u16,
            &cb_u8,
            num_tokens,
            topk,
            latent_dim,
            hidden_dim,
            group_shift,
        )
        .into_iter()
        .map(bf16_to_f64)
        .collect();
        let w2_s_bytes: Vec<u8> = w2_s_u16.iter().flat_map(|v| v.to_le_bytes()).collect();
        let bufs = vec![
            GuardedBufArg::input_bf16(&eh),
            GuardedBufArg::input_u32(&topk_ids),
            GuardedBufArg::input_f32(&topk_weights),
            GuardedBufArg::input_u8(w2_q),
            GuardedBufArg::input_u8(w2_s_bytes),
            GuardedBufArg::input_u8(cb_u8),
            GuardedBufArg::output_bf16(num_tokens * latent_dim),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_moe_absvq4096_w2_combine",
            buf_indices: vec![0, 1, 2, 3, 4, 5, 6],
            scalars: vec![
                ScalarArg::U32(num_tokens as u32),
                ScalarArg::U32(topk as u32),
                ScalarArg::U32(latent_dim as u32),
                ScalarArg::U32(hidden_dim as u32),
                ScalarArg::U32(group_shift as u32),
            ],
            grid: [(latent_dim as u32).div_ceil(4), num_tokens as u32, 1],
            block: [128, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        results.push(evaluate_output_contract(
            "laminar_moe_absvq4096_w2_combine",
            "h256_g128",
            VerifyInputSuite::NormalRandom,
            &backend,
            OutputElemFormat::Bf16,
            &expected,
            &out.run1[6],
            &out.run2[6],
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: 0.06,
                max_rel_l2_err: 1.5e-2,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        ));
    }

    // 23. laminar_moe_mxfp4_gate_up_swiglu (unclamped + clamped SwiGLU)
    if cfg.matches_kernel("laminar_moe_mxfp4_gate_up_swiglu") {
        let (num_tokens, num_experts, topk, hidden_dim, inter_dim) =
            (2usize, 4usize, 2usize, 96usize, 12usize);
        let n_blk = hidden_dim / 32;
        let row_q = hidden_dim / 2;
        let x = synth_bf16(num_tokens * hidden_dim, TestInputSuite::NormalRandom, 6160);
        let topk_ids = vec![0u32, 2, 1, 3];
        let w_gate_q: Vec<u8> = (0..num_experts * inter_dim * row_q)
            .map(|i| (i.wrapping_mul(43).wrapping_add(5) & 0xFF) as u8)
            .collect();
        let w_gate_s: Vec<u8> = (0..num_experts * inter_dim * n_blk)
            .map(|i| 124u8 + ((i % 4) as u8))
            .collect();
        let w_up_q: Vec<u8> = (0..num_experts * inter_dim * row_q)
            .map(|i| (i.wrapping_mul(67).wrapping_add(11) & 0xFF) as u8)
            .collect();
        let w_up_s: Vec<u8> = (0..num_experts * inter_dim * n_blk)
            .map(|i| 124u8 + (((i + 1) % 4) as u8))
            .collect();
        for &(case_name, swiglu_limit) in &[("unclamped", 0.0_f32), ("clamped_7", 7.0_f32)] {
            let expected: Vec<f64> = ref_moe_mxfp4_gate_up_swiglu(
                &x,
                &topk_ids,
                &w_gate_q,
                &w_gate_s,
                &w_up_q,
                &w_up_s,
                num_tokens,
                topk,
                hidden_dim,
                inter_dim,
                f64::from(swiglu_limit),
            )
            .into_iter()
            .map(bf16_to_f64)
            .collect();
            let bufs = vec![
                GuardedBufArg::input_bf16(&x),
                GuardedBufArg::input_u32(&topk_ids),
                GuardedBufArg::input_u8(w_gate_q.clone()),
                GuardedBufArg::input_u8(w_gate_s.clone()),
                GuardedBufArg::input_u8(w_up_q.clone()),
                GuardedBufArg::input_u8(w_up_s.clone()),
                GuardedBufArg::output_bf16(num_tokens * topk * inter_dim),
            ];
            let steps = vec![DispatchStep {
                symbol: "laminar_moe_mxfp4_gate_up_swiglu",
                buf_indices: vec![0, 1, 2, 3, 4, 5, 6],
                scalars: vec![
                    ScalarArg::U32(num_tokens as u32),
                    ScalarArg::U32(topk as u32),
                    ScalarArg::U32(hidden_dim as u32),
                    ScalarArg::U32(inter_dim as u32),
                    ScalarArg::F32(swiglu_limit),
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
                "laminar_moe_mxfp4_gate_up_swiglu",
                case_name,
                VerifyInputSuite::NormalRandom,
                &backend,
                OutputElemFormat::Bf16,
                &expected,
                &out.run1[6],
                &out.run2[6],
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

    // 24. laminar_moe_nvfp4_pe_gate_up_swiglu (per-expert w_gs2 + unclamped & clamped SwiGLU)
    if cfg.matches_kernel("laminar_moe_nvfp4_pe_gate_up_swiglu") {
        let (num_tokens, num_experts, topk, hidden_dim, inter_dim) =
            (2usize, 4usize, 2usize, 144usize, 12usize);
        let n_blk = hidden_dim / 16;
        let row_q = hidden_dim / 2;
        let x = synth_bf16(num_tokens * hidden_dim, TestInputSuite::NormalRandom, 6170);
        let topk_ids = vec![3u32, 1, 0, 2];
        let w_gate_q: Vec<u8> = (0..num_experts * inter_dim * row_q)
            .map(|i| (i.wrapping_mul(31).wrapping_add(9) & 0xFF) as u8)
            .collect();
        let w_gate_s: Vec<u8> = (0..num_experts * inter_dim * n_blk)
            .map(|i| f64_to_fp8_e4m3(0.25 + 0.15 * ((i % 5) as f64)))
            .collect();
        let w_gate_gs2 = vec![0.15_f32, 0.35, 0.22, 0.48];
        let w_up_q: Vec<u8> = (0..num_experts * inter_dim * row_q)
            .map(|i| (i.wrapping_mul(53).wrapping_add(17) & 0xFF) as u8)
            .collect();
        let w_up_s: Vec<u8> = (0..num_experts * inter_dim * n_blk)
            .map(|i| f64_to_fp8_e4m3(0.2 + 0.12 * ((i % 6) as f64)))
            .collect();
        let w_up_gs2 = vec![0.25_f32, 0.18, 0.42, 0.30];
        for &(case_name, swiglu_limit) in &[("pe_unclamped", 0.0_f32), ("pe_clamped_7", 7.0_f32)] {
            let expected: Vec<f64> = ref_moe_nvfp4_pe_gate_up_swiglu(
                &x,
                &topk_ids,
                &w_gate_q,
                &w_gate_s,
                &w_gate_gs2,
                &w_up_q,
                &w_up_s,
                &w_up_gs2,
                num_tokens,
                topk,
                hidden_dim,
                inter_dim,
                f64::from(swiglu_limit),
            )
            .into_iter()
            .map(bf16_to_f64)
            .collect();
            let bufs = vec![
                GuardedBufArg::input_bf16(&x),
                GuardedBufArg::input_u32(&topk_ids),
                GuardedBufArg::input_u8(w_gate_q.clone()),
                GuardedBufArg::input_u8(w_gate_s.clone()),
                GuardedBufArg::input_f32(&w_gate_gs2),
                GuardedBufArg::input_u8(w_up_q.clone()),
                GuardedBufArg::input_u8(w_up_s.clone()),
                GuardedBufArg::input_f32(&w_up_gs2),
                GuardedBufArg::output_bf16(num_tokens * topk * inter_dim),
            ];
            let steps = vec![DispatchStep {
                symbol: "laminar_moe_nvfp4_pe_gate_up_swiglu",
                buf_indices: vec![0, 1, 2, 3, 4, 5, 6, 7, 8],
                scalars: vec![
                    ScalarArg::U32(num_tokens as u32),
                    ScalarArg::U32(topk as u32),
                    ScalarArg::U32(hidden_dim as u32),
                    ScalarArg::U32(inter_dim as u32),
                    ScalarArg::F32(swiglu_limit),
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
                "laminar_moe_nvfp4_pe_gate_up_swiglu",
                case_name,
                VerifyInputSuite::NormalRandom,
                &backend,
                OutputElemFormat::Bf16,
                &expected,
                &out.run1[8],
                &out.run2[8],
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

    // 25. laminar_moe_nvfp4_pe_w2_combine (per-expert w_gs2)
    if cfg.matches_kernel("laminar_moe_nvfp4_pe_w2_combine") {
        let (num_tokens, num_experts, topk, latent_dim, hidden_dim) =
            (2usize, 4usize, 2usize, 12usize, 144usize);
        let n_blk = hidden_dim / 16;
        let row_q = hidden_dim / 2;
        let eh = synth_bf16(
            num_tokens * topk * hidden_dim,
            TestInputSuite::NormalRandom,
            6175,
        );
        let topk_ids = vec![1u32, 3, 2, 0];
        let topk_weights = vec![0.6_f32, 0.4, 0.3, 0.7];
        let w2_q: Vec<u8> = (0..num_experts * latent_dim * row_q)
            .map(|i| (i.wrapping_mul(47).wrapping_add(13) & 0xFF) as u8)
            .collect();
        let w2_s: Vec<u8> = (0..num_experts * latent_dim * n_blk)
            .map(|i| f64_to_fp8_e4m3(0.2 + 0.15 * ((i % 5) as f64)))
            .collect();
        let w_gs2 = vec![0.12_f32, 0.28, 0.36, 0.20];
        let expected: Vec<f64> = ref_moe_nvfp4_pe_w2_combine(
            &eh,
            &topk_ids,
            &topk_weights,
            &w2_q,
            &w2_s,
            &w_gs2,
            num_tokens,
            topk,
            latent_dim,
            hidden_dim,
        )
        .into_iter()
        .map(bf16_to_f64)
        .collect();
        let bufs = vec![
            GuardedBufArg::input_bf16(&eh),
            GuardedBufArg::input_u32(&topk_ids),
            GuardedBufArg::input_f32(&topk_weights),
            GuardedBufArg::input_u8(w2_q),
            GuardedBufArg::input_u8(w2_s),
            GuardedBufArg::input_f32(&w_gs2),
            GuardedBufArg::output_bf16(num_tokens * latent_dim),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_moe_nvfp4_pe_w2_combine",
            buf_indices: vec![0, 1, 2, 3, 4, 5, 6],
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
            "laminar_moe_nvfp4_pe_w2_combine",
            "pe_gs2_nblk9",
            VerifyInputSuite::NormalRandom,
            &backend,
            OutputElemFormat::Bf16,
            &expected,
            &out.run1[6],
            &out.run2[6],
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: 0.08,
                max_rel_l2_err: 1.5e-2,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        ));
    }

    // 26. laminar_fwht256_bf16
    if cfg.matches_kernel("laminar_fwht256_bf16") {
        let (rows, k) = (3usize, 512usize);
        let src = synth_bf16(rows * k, TestInputSuite::NormalRandom, 6180);
        let expected: Vec<f64> = ref_fwht256_bf16(&src, rows, k)
            .into_iter()
            .map(bf16_to_f64)
            .collect();
        let bufs = vec![
            GuardedBufArg::input_bf16(&src),
            GuardedBufArg::output_bf16(rows * k),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_fwht256_bf16",
            buf_indices: vec![0, 1],
            scalars: vec![ScalarArg::U32(rows as u32), ScalarArg::U32(k as u32)],
            grid: [(k / 256) as u32, rows as u32, 1],
            block: [32, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        results.push(evaluate_output_contract(
            "laminar_fwht256_bf16",
            "rows3_k512",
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

    // 27. laminar_moe_absvq4096_gate_up_swiglu (unclamped + clamped SwiGLU)
    if cfg.matches_kernel("laminar_moe_absvq4096_gate_up_swiglu") {
        let (num_tokens, num_experts, topk, hidden_dim, inter_dim, group_shift) =
            (2usize, 4usize, 2usize, 256usize, 12usize, 7usize);
        let row_bytes = (hidden_dim / 256) * 80;
        let row_scales = hidden_dim >> group_shift;
        let x = synth_bf16(num_tokens * hidden_dim, TestInputSuite::NormalRandom, 6185);
        let topk_ids = vec![1u32, 3, 2, 0];
        let cb_u8: Vec<u8> = (0usize..4096 * 8)
            .map(|i| ((i.wrapping_mul(31).wrapping_add(17)) % 120) as u8)
            .collect();
        let w_gate_q: Vec<u8> = (0..num_experts * inter_dim * row_bytes)
            .map(|i| (i.wrapping_mul(73).wrapping_add(19) & 0xFF) as u8)
            .collect();
        let w_up_q: Vec<u8> = (0..num_experts * inter_dim * row_bytes)
            .map(|i| (i.wrapping_mul(59).wrapping_add(31) & 0xFF) as u8)
            .collect();
        let w_gate_s_u16: Vec<u16> = (0..num_experts * inter_dim * row_scales)
            .map(|i| f64_to_f16(0.05 + 0.03 * ((i % 7) as f64)))
            .collect();
        let w_up_s_u16: Vec<u16> = (0..num_experts * inter_dim * row_scales)
            .map(|i| f64_to_f16(0.04 + 0.025 * ((i % 9) as f64)))
            .collect();
        let u16_to_bytes =
            |s: &[u16]| -> Vec<u8> { s.iter().flat_map(|v| v.to_le_bytes()).collect() };
        for &(case_name, swiglu_limit) in &[("unclamped", 0.0_f32), ("clamped_7", 7.0_f32)] {
            let expected: Vec<f64> = ref_moe_absvq4096_gate_up_swiglu(
                &x,
                &topk_ids,
                &w_gate_q,
                &w_gate_s_u16,
                &w_up_q,
                &w_up_s_u16,
                &cb_u8,
                num_tokens,
                topk,
                hidden_dim,
                inter_dim,
                group_shift as u32,
                swiglu_limit,
            )
            .into_iter()
            .map(bf16_to_f64)
            .collect();
            let bufs = vec![
                GuardedBufArg::input_bf16(&x),
                GuardedBufArg::input_u32(&topk_ids),
                GuardedBufArg::input_u8(w_gate_q.clone()),
                GuardedBufArg::input_u8(u16_to_bytes(&w_gate_s_u16)),
                GuardedBufArg::input_u8(w_up_q.clone()),
                GuardedBufArg::input_u8(u16_to_bytes(&w_up_s_u16)),
                GuardedBufArg::input_u8(cb_u8.clone()),
                GuardedBufArg::output_bf16(num_tokens * topk * inter_dim),
            ];
            let steps = vec![DispatchStep {
                symbol: "laminar_moe_absvq4096_gate_up_swiglu",
                buf_indices: vec![0, 1, 2, 3, 4, 5, 6, 7],
                scalars: vec![
                    ScalarArg::U32(num_tokens as u32),
                    ScalarArg::U32(topk as u32),
                    ScalarArg::U32(hidden_dim as u32),
                    ScalarArg::U32(inter_dim as u32),
                    ScalarArg::U32(group_shift as u32),
                    ScalarArg::F32(swiglu_limit),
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
                "laminar_moe_absvq4096_gate_up_swiglu",
                case_name,
                VerifyInputSuite::NormalRandom,
                &backend,
                OutputElemFormat::Bf16,
                &expected,
                &out.run1[7],
                &out.run2[7],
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

    // 28. laminar_moe_csr_group_u32 (repeated experts + u32::MAX masked verify slots)
    if cfg.matches_kernel("laminar_moe_csr_group_u32") {
        let num_experts = 8usize;
        let topk_ids = vec![
            3u32,
            1,
            u32::MAX,
            5,
            1,
            3,
            7,
            u32::MAX,
            3,
            0,
            5,
            3,
            1,
            7,
            u32::MAX,
            3,
        ];
        let total_slots = topk_ids.len();
        let (ref_ue, ref_off, ref_sts, ref_nu) = ref_moe_csr_group_u32(&topk_ids, num_experts);
        let nu = ref_nu as usize;
        let valid_total = ref_sts.len();
        let bufs = vec![
            GuardedBufArg::input_u32(&topk_ids),
            GuardedBufArg::output_u32(total_slots),
            GuardedBufArg::output_u32(total_slots + 1),
            GuardedBufArg::output_u32(total_slots),
            GuardedBufArg::output_u32(1),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_moe_csr_group_u32",
            buf_indices: vec![0, 1, 2, 3, 4],
            scalars: vec![
                ScalarArg::U32(total_slots as u32),
                ScalarArg::U32(num_experts as u32),
            ],
            grid: [1, 1, 1],
            block: [256, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        let mut expected_all: Vec<f64> = Vec::new();
        expected_all.push(f64::from(ref_nu));
        expected_all.extend(ref_ue.iter().map(|&v| f64::from(v)));
        expected_all.extend(ref_off.iter().map(|&v| f64::from(v)));
        expected_all.extend(ref_sts.iter().map(|&v| f64::from(v)));
        let pack_csr = |run: &[Vec<u8>]| -> Vec<u8> {
            let mut v = Vec::new();
            v.extend_from_slice(&run[4][..4]);
            v.extend_from_slice(&run[1][..nu * 4]);
            v.extend_from_slice(&run[2][..(nu + 1) * 4]);
            v.extend_from_slice(&run[3][..valid_total * 4]);
            v
        };
        let r1 = pack_csr(&out.run1);
        let r2 = pack_csr(&out.run2);
        results.push(evaluate_output_contract(
            "laminar_moe_csr_group_u32",
            "dup_and_masked_slots",
            VerifyInputSuite::PartialTileAndRingWrap,
            &backend,
            OutputElemFormat::U32,
            &expected_all,
            &r1,
            &r2,
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: 0.0,
                max_rel_l2_err: 0.0,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        ));
    }

    // Shared multi-token CSR routing setup (M=6 verify tokens, topk=2, expert 1 reused 5x, slot masked)
    let csr_num_tokens = 6usize;
    let csr_topk = 2usize;
    let csr_num_experts = 4usize;
    let csr_topk_ids = vec![1u32, 2, 1, 0, 1, 3, 1, u32::MAX, 2, 1, u32::MAX, u32::MAX];
    let csr_weights = vec![
        0.6_f32, 0.4, 0.7, 0.3, 0.55, 0.45, 0.8, 0.0, 0.35, 0.65, 0.0, 0.0,
    ];
    let (csr_ue, csr_off, csr_sts, csr_nu) = ref_moe_csr_group_u32(&csr_topk_ids, csr_num_experts);
    let csr_max_unique = (csr_num_tokens * csr_topk) as u32;
    let csr_nu_vec = vec![csr_nu];

    // 29. laminar_moe_nvfp4_pe_gate_up_swiglu_csr
    if cfg.matches_kernel("laminar_moe_nvfp4_pe_gate_up_swiglu_csr") {
        let (hidden_dim, inter_dim) = (144usize, 12usize);
        let n_blk = hidden_dim / 16;
        let row_q = hidden_dim / 2;
        let x = synth_bf16(
            csr_num_tokens * hidden_dim,
            TestInputSuite::NormalRandom,
            6190,
        );
        let w_gate_q: Vec<u8> = (0..csr_num_experts * inter_dim * row_q)
            .map(|i| (i.wrapping_mul(37).wrapping_add(9) & 0xFF) as u8)
            .collect();
        let w_gate_s: Vec<u8> = (0..csr_num_experts * inter_dim * n_blk)
            .map(|i| f64_to_fp8_e4m3(0.25 + 0.125 * ((i % 6) as f64)))
            .collect();
        let w_gate_gs2 = vec![0.15_f32, 0.25, 0.35, 0.18];
        let w_up_q: Vec<u8> = (0..csr_num_experts * inter_dim * row_q)
            .map(|i| (i.wrapping_mul(61).wrapping_add(17) & 0xFF) as u8)
            .collect();
        let w_up_s: Vec<u8> = (0..csr_num_experts * inter_dim * n_blk)
            .map(|i| f64_to_fp8_e4m3(0.2 + 0.15 * ((i % 5) as f64)))
            .collect();
        let w_up_gs2 = vec![0.22_f32, 0.19, 0.31, 0.27];
        let swiglu_limit = 7.0_f32;
        let expected: Vec<f64> = ref_moe_nvfp4_pe_gate_up_swiglu_csr(
            &x,
            &csr_ue,
            &csr_off,
            &csr_sts,
            csr_nu as usize,
            &w_gate_q,
            &w_gate_s,
            &w_gate_gs2,
            &w_up_q,
            &w_up_s,
            &w_up_gs2,
            csr_num_tokens,
            csr_topk,
            hidden_dim,
            inter_dim,
            swiglu_limit,
        )
        .into_iter()
        .map(bf16_to_f64)
        .collect();
        let bufs = vec![
            GuardedBufArg::input_bf16(&x),
            GuardedBufArg::input_u32(&csr_ue),
            GuardedBufArg::input_u32(&csr_off),
            GuardedBufArg::input_u32(&csr_sts),
            GuardedBufArg::input_u32(&csr_nu_vec),
            GuardedBufArg::input_u8(w_gate_q),
            GuardedBufArg::input_u8(w_gate_s),
            GuardedBufArg::input_f32(&w_gate_gs2),
            GuardedBufArg::input_u8(w_up_q),
            GuardedBufArg::input_u8(w_up_s),
            GuardedBufArg::input_f32(&w_up_gs2),
            GuardedBufArg::output_bf16(csr_num_tokens * csr_topk * inter_dim),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_moe_nvfp4_pe_gate_up_swiglu_csr",
            buf_indices: vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
            scalars: vec![
                ScalarArg::U32(csr_num_tokens as u32),
                ScalarArg::U32(csr_topk as u32),
                ScalarArg::U32(hidden_dim as u32),
                ScalarArg::U32(inter_dim as u32),
                ScalarArg::F32(swiglu_limit),
            ],
            grid: [(inter_dim as u32).div_ceil(4), csr_max_unique, 1],
            block: [128, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        results.push(evaluate_output_contract(
            "laminar_moe_nvfp4_pe_gate_up_swiglu_csr",
            "csr_reuse_m6_clamped7",
            VerifyInputSuite::PartialTileAndRingWrap,
            &backend,
            OutputElemFormat::Bf16,
            &expected,
            &out.run1[11],
            &out.run2[11],
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: 0.08,
                max_rel_l2_err: 1.5e-2,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        ));
    }

    // 30. laminar_moe_nvfp4_pe_w2_combine_csr
    if cfg.matches_kernel("laminar_moe_nvfp4_pe_w2_combine_csr") {
        let (latent_dim, hidden_dim) = (12usize, 144usize);
        let n_blk = hidden_dim / 16;
        let row_q = hidden_dim / 2;
        let eh = synth_bf16(
            csr_num_tokens * csr_topk * hidden_dim,
            TestInputSuite::NormalRandom,
            6192,
        );
        let w2_q: Vec<u8> = (0..csr_num_experts * latent_dim * row_q)
            .map(|i| (i.wrapping_mul(47).wrapping_add(13) & 0xFF) as u8)
            .collect();
        let w2_s: Vec<u8> = (0..csr_num_experts * latent_dim * n_blk)
            .map(|i| f64_to_fp8_e4m3(0.2 + 0.15 * ((i % 5) as f64)))
            .collect();
        let w_gs2 = vec![0.12_f32, 0.28, 0.36, 0.20];
        let expected: Vec<f64> = ref_moe_nvfp4_pe_w2_combine_csr(
            &eh,
            &csr_weights,
            &csr_ue,
            &csr_off,
            &csr_sts,
            csr_nu as usize,
            &w2_q,
            &w2_s,
            &w_gs2,
            csr_num_tokens,
            csr_topk,
            latent_dim,
            hidden_dim,
        )
        .into_iter()
        .map(bf16_to_f64)
        .collect();
        let bufs = vec![
            GuardedBufArg::input_bf16(&eh),
            GuardedBufArg::input_f32(&csr_weights),
            GuardedBufArg::input_u32(&csr_ue),
            GuardedBufArg::input_u32(&csr_off),
            GuardedBufArg::input_u32(&csr_sts),
            GuardedBufArg::input_u32(&csr_nu_vec),
            GuardedBufArg::input_u8(w2_q),
            GuardedBufArg::input_u8(w2_s),
            GuardedBufArg::input_f32(&w_gs2),
            GuardedBufArg::output_bf16(csr_num_tokens * latent_dim),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_moe_nvfp4_pe_w2_combine_csr",
            buf_indices: vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
            scalars: vec![
                ScalarArg::U32(csr_num_tokens as u32),
                ScalarArg::U32(csr_topk as u32),
                ScalarArg::U32(latent_dim as u32),
                ScalarArg::U32(hidden_dim as u32),
            ],
            grid: [
                (latent_dim as u32).div_ceil(4),
                (csr_num_tokens as u32).div_ceil(8),
                1,
            ],
            block: [128, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        results.push(evaluate_output_contract(
            "laminar_moe_nvfp4_pe_w2_combine_csr",
            "csr_reuse_m6_masked",
            VerifyInputSuite::PartialTileAndRingWrap,
            &backend,
            OutputElemFormat::Bf16,
            &expected,
            &out.run1[9],
            &out.run2[9],
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: 0.08,
                max_rel_l2_err: 1.5e-2,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        ));
    }

    // 31. laminar_moe_mxfp4_gate_up_swiglu_csr
    if cfg.matches_kernel("laminar_moe_mxfp4_gate_up_swiglu_csr") {
        let (hidden_dim, inter_dim) = (96usize, 12usize);
        let n_blk = hidden_dim / 32;
        let row_q = hidden_dim / 2;
        let x = synth_bf16(
            csr_num_tokens * hidden_dim,
            TestInputSuite::NormalRandom,
            6194,
        );
        let w_gate_q: Vec<u8> = (0..csr_num_experts * inter_dim * row_q)
            .map(|i| (i.wrapping_mul(43).wrapping_add(5) & 0xFF) as u8)
            .collect();
        let w_gate_s: Vec<u8> = (0..csr_num_experts * inter_dim * n_blk)
            .map(|i| 124u8 + ((i % 4) as u8))
            .collect();
        let w_up_q: Vec<u8> = (0..csr_num_experts * inter_dim * row_q)
            .map(|i| (i.wrapping_mul(67).wrapping_add(11) & 0xFF) as u8)
            .collect();
        let w_up_s: Vec<u8> = (0..csr_num_experts * inter_dim * n_blk)
            .map(|i| 124u8 + (((i + 1) % 4) as u8))
            .collect();
        let swiglu_limit = 7.0_f32;
        let expected: Vec<f64> = ref_moe_mxfp4_gate_up_swiglu_csr(
            &x,
            &csr_ue,
            &csr_off,
            &csr_sts,
            csr_nu as usize,
            &w_gate_q,
            &w_gate_s,
            &w_up_q,
            &w_up_s,
            csr_num_tokens,
            csr_topk,
            hidden_dim,
            inter_dim,
            swiglu_limit,
        )
        .into_iter()
        .map(bf16_to_f64)
        .collect();
        let bufs = vec![
            GuardedBufArg::input_bf16(&x),
            GuardedBufArg::input_u32(&csr_ue),
            GuardedBufArg::input_u32(&csr_off),
            GuardedBufArg::input_u32(&csr_sts),
            GuardedBufArg::input_u32(&csr_nu_vec),
            GuardedBufArg::input_u8(w_gate_q),
            GuardedBufArg::input_u8(w_gate_s),
            GuardedBufArg::input_u8(w_up_q),
            GuardedBufArg::input_u8(w_up_s),
            GuardedBufArg::output_bf16(csr_num_tokens * csr_topk * inter_dim),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_moe_mxfp4_gate_up_swiglu_csr",
            buf_indices: vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
            scalars: vec![
                ScalarArg::U32(csr_num_tokens as u32),
                ScalarArg::U32(csr_topk as u32),
                ScalarArg::U32(hidden_dim as u32),
                ScalarArg::U32(inter_dim as u32),
                ScalarArg::F32(swiglu_limit),
            ],
            grid: [(inter_dim as u32).div_ceil(4), csr_max_unique, 1],
            block: [128, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        results.push(evaluate_output_contract(
            "laminar_moe_mxfp4_gate_up_swiglu_csr",
            "csr_reuse_m6_clamped7",
            VerifyInputSuite::PartialTileAndRingWrap,
            &backend,
            OutputElemFormat::Bf16,
            &expected,
            &out.run1[9],
            &out.run2[9],
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: 0.08,
                max_rel_l2_err: 1.5e-2,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        ));
    }

    // 32. laminar_moe_mxfp4_w2_combine_csr
    if cfg.matches_kernel("laminar_moe_mxfp4_w2_combine_csr") {
        let (latent_dim, hidden_dim) = (12usize, 96usize);
        let n_blk = hidden_dim / 32;
        let row_q = hidden_dim / 2;
        let eh = synth_bf16(
            csr_num_tokens * csr_topk * hidden_dim,
            TestInputSuite::NormalRandom,
            6196,
        );
        let w2_q: Vec<u8> = (0..csr_num_experts * latent_dim * row_q)
            .map(|i| (i.wrapping_mul(53).wrapping_add(7) & 0xFF) as u8)
            .collect();
        let w2_s: Vec<u8> = (0..csr_num_experts * latent_dim * n_blk)
            .map(|i| 124u8 + ((i % 4) as u8))
            .collect();
        let expected: Vec<f64> = ref_moe_mxfp4_w2_combine_csr(
            &eh,
            &csr_weights,
            &csr_ue,
            &csr_off,
            &csr_sts,
            csr_nu as usize,
            &w2_q,
            &w2_s,
            csr_num_tokens,
            csr_topk,
            latent_dim,
            hidden_dim,
        )
        .into_iter()
        .map(bf16_to_f64)
        .collect();
        let bufs = vec![
            GuardedBufArg::input_bf16(&eh),
            GuardedBufArg::input_f32(&csr_weights),
            GuardedBufArg::input_u32(&csr_ue),
            GuardedBufArg::input_u32(&csr_off),
            GuardedBufArg::input_u32(&csr_sts),
            GuardedBufArg::input_u32(&csr_nu_vec),
            GuardedBufArg::input_u8(w2_q),
            GuardedBufArg::input_u8(w2_s),
            GuardedBufArg::output_bf16(csr_num_tokens * latent_dim),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_moe_mxfp4_w2_combine_csr",
            buf_indices: vec![0, 1, 2, 3, 4, 5, 6, 7, 8],
            scalars: vec![
                ScalarArg::U32(csr_num_tokens as u32),
                ScalarArg::U32(csr_topk as u32),
                ScalarArg::U32(latent_dim as u32),
                ScalarArg::U32(hidden_dim as u32),
            ],
            grid: [
                (latent_dim as u32).div_ceil(4),
                (csr_num_tokens as u32).div_ceil(8),
                1,
            ],
            block: [128, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        results.push(evaluate_output_contract(
            "laminar_moe_mxfp4_w2_combine_csr",
            "csr_reuse_m6_masked",
            VerifyInputSuite::PartialTileAndRingWrap,
            &backend,
            OutputElemFormat::Bf16,
            &expected,
            &out.run1[8],
            &out.run2[8],
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: 0.08,
                max_rel_l2_err: 1.5e-2,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        ));
    }

    // 33-34. laminar_moe_absvq4d256_{gate_up_swiglu,w2_combine}_csr (pre_rotated = 0 & 1, 1-chunk & 5-chunk)
    if cfg.matches_kernel("laminar_moe_absvq4d256_gate_up_swiglu_csr")
        || cfg.matches_kernel("laminar_moe_absvq4d256_w2_combine_csr")
    {
        for &(dim_tag, hidden_dim, inter_dim, latent_dim) in &[
            ("h256", 256usize, 12usize, 12usize),
            ("h1280_n13", 1280usize, 13usize, 13usize),
        ] {
            let group_shift = 7usize;
            let row_bytes = (hidden_dim / 256) * 96;
            let row_scales = hidden_dim >> group_shift;
            let x = synth_bf16(
                csr_num_tokens * hidden_dim,
                TestInputSuite::NormalRandom,
                6200,
            );
            let eh = synth_bf16(
                csr_num_tokens * csr_topk * hidden_dim,
                TestInputSuite::NormalRandom,
                6201,
            );
            let cb_u8: Vec<u8> = (0usize..256 * 4)
                .map(|i| ((i.wrapping_mul(37).wrapping_add(13)) % 120) as u8)
                .collect();
            let w_gate_q: Vec<u8> = (0..csr_num_experts * inter_dim * row_bytes)
                .map(|i| (i.wrapping_mul(73).wrapping_add(19) & 0xFF) as u8)
                .collect();
            let w_up_q: Vec<u8> = (0..csr_num_experts * inter_dim * row_bytes)
                .map(|i| (i.wrapping_mul(59).wrapping_add(31) & 0xFF) as u8)
                .collect();
            let w2_q: Vec<u8> = (0..csr_num_experts * latent_dim * row_bytes)
                .map(|i| (i.wrapping_mul(83).wrapping_add(11) & 0xFF) as u8)
                .collect();
            let w_gate_s: Vec<u16> = (0..csr_num_experts * inter_dim * row_scales)
                .map(|i| f64_to_f16(0.05 + 0.03 * ((i % 7) as f64)))
                .collect();
            let w_up_s: Vec<u16> = (0..csr_num_experts * inter_dim * row_scales)
                .map(|i| f64_to_f16(0.04 + 0.025 * ((i % 9) as f64)))
                .collect();
            let w2_s: Vec<u16> = (0..csr_num_experts * latent_dim * row_scales)
                .map(|i| f64_to_f16(0.05 + 0.02 * ((i % 7) as f64)))
                .collect();
            let u16_bytes =
                |s: &[u16]| -> Vec<u8> { s.iter().flat_map(|v| v.to_le_bytes()).collect() };
            for &(rot_tag, pre_rot) in &[("csr_rot0", 0u32), ("csr_prerot1", 1u32)] {
                let case_name = format!("{dim_tag}_{rot_tag}");
                if cfg.matches_kernel("laminar_moe_absvq4d256_gate_up_swiglu_csr") {
                    let expected_gu: Vec<f64> = ref_moe_absvq4d256_gate_up_swiglu_csr(
                        &x,
                        &csr_ue,
                        &csr_off,
                        &csr_sts,
                        csr_nu as usize,
                        &w_gate_q,
                        &w_gate_s,
                        &w_up_q,
                        &w_up_s,
                        &cb_u8,
                        csr_num_tokens,
                        csr_topk,
                        hidden_dim,
                        inter_dim,
                        group_shift as u32,
                        7.0_f32,
                        pre_rot != 0,
                    )
                    .into_iter()
                    .map(bf16_to_f64)
                    .collect();
                    let bufs_gu = vec![
                        GuardedBufArg::input_bf16(&x),
                        GuardedBufArg::input_u32(&csr_ue),
                        GuardedBufArg::input_u32(&csr_off),
                        GuardedBufArg::input_u32(&csr_sts),
                        GuardedBufArg::input_u32(&csr_nu_vec),
                        GuardedBufArg::input_u8(w_gate_q.clone()),
                        GuardedBufArg::input_u8(u16_bytes(&w_gate_s)),
                        GuardedBufArg::input_u8(w_up_q.clone()),
                        GuardedBufArg::input_u8(u16_bytes(&w_up_s)),
                        GuardedBufArg::input_u8(cb_u8.clone()),
                        GuardedBufArg::output_bf16(csr_num_tokens * csr_topk * inter_dim),
                    ];
                    let steps_gu = vec![DispatchStep {
                        symbol: "laminar_moe_absvq4d256_gate_up_swiglu_csr",
                        buf_indices: vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
                        scalars: vec![
                            ScalarArg::U32(csr_num_tokens as u32),
                            ScalarArg::U32(csr_topk as u32),
                            ScalarArg::U32(hidden_dim as u32),
                            ScalarArg::U32(inter_dim as u32),
                            ScalarArg::U32(group_shift as u32),
                            ScalarArg::F32(7.0),
                            ScalarArg::U32(pre_rot),
                        ],
                        grid: [(inter_dim as u32).div_ceil(4), csr_max_unique, 1],
                        block: [128, 1, 1],
                    }];
                    let out_gu = exec.run_guarded_twice(&bufs_gu, &steps_gu, guard)?;
                    results.push(evaluate_output_contract(
                        "laminar_moe_absvq4d256_gate_up_swiglu_csr",
                        &case_name,
                        VerifyInputSuite::PartialTileAndRingWrap,
                        &backend,
                        OutputElemFormat::Bf16,
                        &expected_gu,
                        &out_gu.run1[10],
                        &out_gu.run2[10],
                        out_gu.guard_corrupted,
                        &VerifyContract {
                            max_abs_err: 0.12,
                            max_rel_l2_err: 1.5e-2,
                            guard_canary_bytes: guard,
                            ..VerifyContract::default()
                        },
                    ));
                }

                if cfg.matches_kernel("laminar_moe_absvq4d256_w2_combine_csr") {
                    let expected_w2: Vec<f64> = ref_moe_absvq4d256_w2_combine_csr(
                        &eh,
                        &csr_weights,
                        &csr_ue,
                        &csr_off,
                        &csr_sts,
                        csr_nu as usize,
                        &w2_q,
                        &w2_s,
                        &cb_u8,
                        csr_num_tokens,
                        csr_topk,
                        latent_dim,
                        hidden_dim,
                        group_shift as u32,
                        pre_rot != 0,
                    )
                    .into_iter()
                    .map(bf16_to_f64)
                    .collect();
                    let bufs_w2 = vec![
                        GuardedBufArg::input_bf16(&eh),
                        GuardedBufArg::input_f32(&csr_weights),
                        GuardedBufArg::input_u32(&csr_ue),
                        GuardedBufArg::input_u32(&csr_off),
                        GuardedBufArg::input_u32(&csr_sts),
                        GuardedBufArg::input_u32(&csr_nu_vec),
                        GuardedBufArg::input_u8(w2_q.clone()),
                        GuardedBufArg::input_u8(u16_bytes(&w2_s)),
                        GuardedBufArg::input_u8(cb_u8.clone()),
                        GuardedBufArg::output_bf16(csr_num_tokens * latent_dim),
                    ];
                    let steps_w2 = vec![DispatchStep {
                        symbol: "laminar_moe_absvq4d256_w2_combine_csr",
                        buf_indices: vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
                        scalars: vec![
                            ScalarArg::U32(csr_num_tokens as u32),
                            ScalarArg::U32(csr_topk as u32),
                            ScalarArg::U32(latent_dim as u32),
                            ScalarArg::U32(hidden_dim as u32),
                            ScalarArg::U32(group_shift as u32),
                            ScalarArg::U32(pre_rot),
                        ],
                        grid: [
                            (latent_dim as u32).div_ceil(4),
                            (csr_num_tokens as u32).div_ceil(8),
                            1,
                        ],
                        block: [128, 1, 1],
                    }];
                    let out_w2 = exec.run_guarded_twice(&bufs_w2, &steps_w2, guard)?;
                    results.push(evaluate_output_contract(
                        "laminar_moe_absvq4d256_w2_combine_csr",
                        &case_name,
                        VerifyInputSuite::PartialTileAndRingWrap,
                        &backend,
                        OutputElemFormat::Bf16,
                        &expected_w2,
                        &out_w2.run1[9],
                        &out_w2.run2[9],
                        out_w2.guard_corrupted,
                        &VerifyContract {
                            max_abs_err: 0.12,
                            max_rel_l2_err: 1.5e-2,
                            guard_canary_bytes: guard,
                            ..VerifyContract::default()
                        },
                    ));
                }
            }
        }
    }

    // 35-36. laminar_moe_absvq4096_{gate_up_swiglu,w2_combine}_csr (pre_rotated = 0 & 1)
    if cfg.matches_kernel("laminar_moe_absvq4096_gate_up_swiglu_csr")
        || cfg.matches_kernel("laminar_moe_absvq4096_w2_combine_csr")
    {
        let (hidden_dim, inter_dim, latent_dim, group_shift) = (256usize, 12usize, 12usize, 7usize);
        let row_bytes = (hidden_dim / 256) * 80;
        let row_scales = hidden_dim >> group_shift;
        let x = synth_bf16(
            csr_num_tokens * hidden_dim,
            TestInputSuite::NormalRandom,
            6204,
        );
        let eh = synth_bf16(
            csr_num_tokens * csr_topk * hidden_dim,
            TestInputSuite::NormalRandom,
            6205,
        );
        let cb_u8: Vec<u8> = (0usize..4096 * 8)
            .map(|i| ((i.wrapping_mul(29).wrapping_add(17)) % 120) as u8)
            .collect();
        let w_gate_q: Vec<u8> = (0..csr_num_experts * inter_dim * row_bytes)
            .map(|i| (i.wrapping_mul(71).wrapping_add(13) & 0xFF) as u8)
            .collect();
        let w_up_q: Vec<u8> = (0..csr_num_experts * inter_dim * row_bytes)
            .map(|i| (i.wrapping_mul(67).wrapping_add(29) & 0xFF) as u8)
            .collect();
        let w2_q: Vec<u8> = (0..csr_num_experts * latent_dim * row_bytes)
            .map(|i| (i.wrapping_mul(97).wrapping_add(23) & 0xFF) as u8)
            .collect();
        let w_gate_s: Vec<u16> = (0..csr_num_experts * inter_dim * row_scales)
            .map(|i| f64_to_f16(0.05 + 0.03 * ((i % 7) as f64)))
            .collect();
        let w_up_s: Vec<u16> = (0..csr_num_experts * inter_dim * row_scales)
            .map(|i| f64_to_f16(0.04 + 0.025 * ((i % 9) as f64)))
            .collect();
        let w2_s: Vec<u16> = (0..csr_num_experts * latent_dim * row_scales)
            .map(|i| f64_to_f16(0.05 + 0.02 * ((i % 7) as f64)))
            .collect();
        let u16_bytes = |s: &[u16]| -> Vec<u8> { s.iter().flat_map(|v| v.to_le_bytes()).collect() };
        for &(case_name, pre_rot) in &[("csr_rot0", 0u32), ("csr_prerot1", 1u32)] {
            if cfg.matches_kernel("laminar_moe_absvq4096_gate_up_swiglu_csr") {
                let expected_gu: Vec<f64> = ref_moe_absvq4096_gate_up_swiglu_csr(
                    &x,
                    &csr_ue,
                    &csr_off,
                    &csr_sts,
                    csr_nu as usize,
                    &w_gate_q,
                    &w_gate_s,
                    &w_up_q,
                    &w_up_s,
                    &cb_u8,
                    csr_num_tokens,
                    csr_topk,
                    hidden_dim,
                    inter_dim,
                    group_shift as u32,
                    7.0_f32,
                    pre_rot != 0,
                )
                .into_iter()
                .map(bf16_to_f64)
                .collect();
                let bufs_gu = vec![
                    GuardedBufArg::input_bf16(&x),
                    GuardedBufArg::input_u32(&csr_ue),
                    GuardedBufArg::input_u32(&csr_off),
                    GuardedBufArg::input_u32(&csr_sts),
                    GuardedBufArg::input_u32(&csr_nu_vec),
                    GuardedBufArg::input_u8(w_gate_q.clone()),
                    GuardedBufArg::input_u8(u16_bytes(&w_gate_s)),
                    GuardedBufArg::input_u8(w_up_q.clone()),
                    GuardedBufArg::input_u8(u16_bytes(&w_up_s)),
                    GuardedBufArg::input_u8(cb_u8.clone()),
                    GuardedBufArg::output_bf16(csr_num_tokens * csr_topk * inter_dim),
                ];
                let steps_gu = vec![DispatchStep {
                    symbol: "laminar_moe_absvq4096_gate_up_swiglu_csr",
                    buf_indices: vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
                    scalars: vec![
                        ScalarArg::U32(csr_num_tokens as u32),
                        ScalarArg::U32(csr_topk as u32),
                        ScalarArg::U32(hidden_dim as u32),
                        ScalarArg::U32(inter_dim as u32),
                        ScalarArg::U32(group_shift as u32),
                        ScalarArg::F32(7.0),
                        ScalarArg::U32(pre_rot),
                    ],
                    grid: [(inter_dim as u32).div_ceil(4), csr_max_unique, 1],
                    block: [128, 1, 1],
                }];
                let out_gu = exec.run_guarded_twice(&bufs_gu, &steps_gu, guard)?;
                results.push(evaluate_output_contract(
                    "laminar_moe_absvq4096_gate_up_swiglu_csr",
                    case_name,
                    VerifyInputSuite::PartialTileAndRingWrap,
                    &backend,
                    OutputElemFormat::Bf16,
                    &expected_gu,
                    &out_gu.run1[10],
                    &out_gu.run2[10],
                    out_gu.guard_corrupted,
                    &VerifyContract {
                        max_abs_err: 0.08,
                        max_rel_l2_err: 1.5e-2,
                        guard_canary_bytes: guard,
                        ..VerifyContract::default()
                    },
                ));
            }

            if cfg.matches_kernel("laminar_moe_absvq4096_w2_combine_csr") {
                let expected_w2: Vec<f64> = ref_moe_absvq4096_w2_combine_csr(
                    &eh,
                    &csr_weights,
                    &csr_ue,
                    &csr_off,
                    &csr_sts,
                    csr_nu as usize,
                    &w2_q,
                    &w2_s,
                    &cb_u8,
                    csr_num_tokens,
                    csr_topk,
                    latent_dim,
                    hidden_dim,
                    group_shift as u32,
                    pre_rot != 0,
                )
                .into_iter()
                .map(bf16_to_f64)
                .collect();
                let bufs_w2 = vec![
                    GuardedBufArg::input_bf16(&eh),
                    GuardedBufArg::input_f32(&csr_weights),
                    GuardedBufArg::input_u32(&csr_ue),
                    GuardedBufArg::input_u32(&csr_off),
                    GuardedBufArg::input_u32(&csr_sts),
                    GuardedBufArg::input_u32(&csr_nu_vec),
                    GuardedBufArg::input_u8(w2_q.clone()),
                    GuardedBufArg::input_u8(u16_bytes(&w2_s)),
                    GuardedBufArg::input_u8(cb_u8.clone()),
                    GuardedBufArg::output_bf16(csr_num_tokens * latent_dim),
                ];
                let steps_w2 = vec![DispatchStep {
                    symbol: "laminar_moe_absvq4096_w2_combine_csr",
                    buf_indices: vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
                    scalars: vec![
                        ScalarArg::U32(csr_num_tokens as u32),
                        ScalarArg::U32(csr_topk as u32),
                        ScalarArg::U32(latent_dim as u32),
                        ScalarArg::U32(hidden_dim as u32),
                        ScalarArg::U32(group_shift as u32),
                        ScalarArg::U32(pre_rot),
                    ],
                    grid: [
                        (latent_dim as u32).div_ceil(4),
                        (csr_num_tokens as u32).div_ceil(8),
                        1,
                    ],
                    block: [128, 1, 1],
                }];
                let out_w2 = exec.run_guarded_twice(&bufs_w2, &steps_w2, guard)?;
                results.push(evaluate_output_contract(
                    "laminar_moe_absvq4096_w2_combine_csr",
                    case_name,
                    VerifyInputSuite::PartialTileAndRingWrap,
                    &backend,
                    OutputElemFormat::Bf16,
                    &expected_w2,
                    &out_w2.run1[9],
                    &out_w2.run2[9],
                    out_w2.guard_corrupted,
                    &VerifyContract {
                        max_abs_err: 0.08,
                        max_rel_l2_err: 1.5e-2,
                        guard_canary_bytes: guard,
                        ..VerifyContract::default()
                    },
                ));
            }
        }
    }

    Ok(())
}
