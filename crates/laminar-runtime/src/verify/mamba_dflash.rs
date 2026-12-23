//! Mamba-2 SSM and DFlash-2 draft/verification suite.

use laminar_core::dsl::reference_eval::{
    ref_dflash_attn_bf16, ref_dflash_conv_apply, ref_dflash_pack_taps,
    ref_dflash_qk_norm_rope_kv_append, ref_dflash_selector_score, ref_dflash_topk_vocab,
    ref_mamba_rmsnorm_gated_bf16, ref_mamba2_conv1d_silu, ref_mamba2_ssd_scan,
    ref_sample_topkp_dflash_f32,
};

use crate::parity::TestInputSuite;

use super::{
    ActiveBackendKind, DispatchStep, GpuExecutor, GuardedBufArg, OutputElemFormat, ScalarArg,
    VerifyCaseResult, VerifyConfig, VerifyContract, VerifyInputSuite, bf16_vec_to_f64,
    concat_slices, evaluate_output_contract, synth_bf16,
};

#[expect(
    clippy::too_many_lines,
    reason = "Verifies all 3 generic Mamba-2 SSM canonical kernels against pure-Rust f64 oracles."
)]
pub(super) fn verify_mamba_suite(
    exec: &mut GpuExecutor,
    cfg: &VerifyConfig,
    results: &mut Vec<VerifyCaseResult>,
) -> anyhow::Result<()> {
    let guard = cfg.guard_canary_bytes;
    let backend = exec.label().to_owned();

    // 1. laminar_mamba2_conv1d_silu (k=4 fast path with strided offset + bias, and generic k=3 no-bias)
    if cfg.matches_kernel("laminar_mamba2_conv1d_silu") {
        for (case_name, n_toks, channels, kernel_size, in_stride, in_offset, has_bias, suite_tag) in [
            (
                "k4_strided_bias_t5_c320",
                5usize,
                320usize,
                4usize,
                448usize,
                64usize,
                true,
                VerifyInputSuite::NormalRandom,
            ),
            (
                "k3_nobias_partial_t3_c273",
                3usize,
                273usize,
                3usize,
                300usize,
                17usize,
                false,
                VerifyInputSuite::PartialTileAndRingWrap,
            ),
        ] {
            if !cfg.stress && suite_tag != VerifyInputSuite::NormalRandom {
                continue;
            }
            let state_len = kernel_size - 1;
            let x_in = synth_bf16(
                n_toks * in_stride,
                TestInputSuite::NormalRandom,
                4101 + channels as u64,
            );
            let conv_w: Vec<f32> = (0..channels * kernel_size)
                .map(|i| ((i as f32) * 0.13 + 0.2).sin() * 0.5)
                .collect();
            let conv_b: Vec<f32> = (0..channels)
                .map(|i| ((i as f32) * 0.07 - 0.1).cos() * 0.25)
                .collect();
            let conv_state_init: Vec<f32> = (0..channels * state_len)
                .map(|i| ((i as f32) * 0.19).sin() * 0.4)
                .collect();
            let expected = ref_mamba2_conv1d_silu(
                &x_in,
                &conv_w,
                &conv_b,
                &conv_state_init,
                n_toks,
                channels,
                kernel_size,
                in_stride,
                in_offset,
                has_bias,
            );
            let bufs = vec![
                GuardedBufArg::input_bf16(&x_in),
                GuardedBufArg::input_f32(&conv_w),
                GuardedBufArg::input_f32(&conv_b),
                GuardedBufArg::inout_f32(&conv_state_init),
                GuardedBufArg::output_bf16(n_toks * channels),
            ];
            let steps = vec![DispatchStep {
                symbol: "laminar_mamba2_conv1d_silu",
                buf_indices: vec![0, 1, 2, 3, 4],
                scalars: vec![
                    ScalarArg::U32(n_toks as u32),
                    ScalarArg::U32(channels as u32),
                    ScalarArg::U32(kernel_size as u32),
                    ScalarArg::U32(in_stride as u32),
                    ScalarArg::U32(in_offset as u32),
                    ScalarArg::U32(u32::from(has_bias)),
                ],
                grid: [(channels as u32).div_ceil(256), 1, 1],
                block: [256, 1, 1],
            }];
            let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
            let out_contract = VerifyContract {
                max_abs_err: 0.04,
                max_rel_l2_err: 1.5e-2,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            };
            results.push(evaluate_output_contract(
                "laminar_mamba2_conv1d_silu",
                &format!("{case_name}_out"),
                suite_tag,
                &backend,
                OutputElemFormat::Bf16,
                &bf16_vec_to_f64(&expected.out_y),
                &out.run1[4],
                &out.run2[4],
                out.guard_corrupted,
                &out_contract,
            ));
            let st_expected: Vec<f64> = expected.conv_state.iter().map(|&v| f64::from(v)).collect();
            results.push(evaluate_output_contract(
                "laminar_mamba2_conv1d_silu",
                &format!("{case_name}_state"),
                suite_tag,
                &backend,
                OutputElemFormat::F32,
                &st_expected,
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

    // 2. laminar_mamba2_ssd_scan (exact Nemotron-H n_groups=8, n_heads=64, head_dim=64, d_state=128 + generic partial shape)
    if cfg.matches_kernel("laminar_mamba2_ssd_scan") {
        for (
            case_name,
            n_toks,
            n_heads,
            head_dim,
            d_state,
            n_groups,
            dt_stride,
            dt_offset,
            suite_tag,
        ) in [
            (
                "g8_h64_d64_s128_t4",
                4usize,
                64usize,
                64usize,
                128usize,
                8usize,
                1024usize,
                960usize,
                VerifyInputSuite::NormalRandom,
            ),
            (
                "generic_g4_h12_d17_s48_t3",
                3usize,
                12usize,
                17usize,
                48usize,
                4usize,
                64usize,
                20usize,
                VerifyInputSuite::PartialTileAndRingWrap,
            ),
        ] {
            if !cfg.stress && suite_tag != VerifyInputSuite::NormalRandom {
                continue;
            }
            let d_inner = n_heads * head_dim;
            let x_bc_stride = d_inner + 2 * n_groups * d_state;
            let x_bc = synth_bf16(
                n_toks * x_bc_stride,
                TestInputSuite::NormalRandom,
                4201 + n_heads as u64,
            );
            let dt_in = synth_bf16(
                n_toks * dt_stride,
                TestInputSuite::NormalRandom,
                4202 + n_heads as u64,
            );
            let dt_bias: Vec<f32> = (0..n_heads).map(|h| -1.5 + (h as f32) * 0.03).collect();
            let a_neg: Vec<f32> = (0..n_heads)
                .map(|h| -0.5 - ((h % 7) as f32) * 0.2)
                .collect();
            let d_skip: Vec<f32> = (0..n_heads)
                .map(|h| 0.5 + ((h % 5) as f32) * 0.15)
                .collect();
            let ssm_state_init: Vec<f32> = (0..n_heads * head_dim * d_state)
                .map(|i| ((i as f32) * 0.071).sin() * 0.1)
                .collect();
            let dt_lo = 0.001_f32;
            let dt_hi = 0.1_f32;

            let expected = ref_mamba2_ssd_scan(
                &x_bc,
                &dt_in,
                &dt_bias,
                &a_neg,
                &d_skip,
                &ssm_state_init,
                n_toks,
                n_heads,
                head_dim,
                d_state,
                n_groups,
                dt_stride,
                dt_offset,
                f64::from(dt_lo),
                f64::from(dt_hi),
            );
            let bufs = vec![
                GuardedBufArg::input_bf16(&x_bc),
                GuardedBufArg::input_bf16(&dt_in),
                GuardedBufArg::input_f32(&dt_bias),
                GuardedBufArg::input_f32(&a_neg),
                GuardedBufArg::input_f32(&d_skip),
                GuardedBufArg::inout_f32(&ssm_state_init),
                GuardedBufArg::output_bf16(n_toks * d_inner),
            ];
            let steps = vec![DispatchStep {
                symbol: "laminar_mamba2_ssd_scan",
                buf_indices: vec![0, 1, 2, 3, 4, 5, 6],
                scalars: vec![
                    ScalarArg::U32(n_toks as u32),
                    ScalarArg::U32(n_heads as u32),
                    ScalarArg::U32(head_dim as u32),
                    ScalarArg::U32(d_state as u32),
                    ScalarArg::U32(n_groups as u32),
                    ScalarArg::U32(dt_stride as u32),
                    ScalarArg::U32(dt_offset as u32),
                    ScalarArg::F32(dt_lo),
                    ScalarArg::F32(dt_hi),
                ],
                grid: [(head_dim as u32).div_ceil(4), n_heads as u32, 1],
                block: [128, 1, 1],
            }];
            let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
            results.push(evaluate_output_contract(
                "laminar_mamba2_ssd_scan",
                &format!("{case_name}_out"),
                suite_tag,
                &backend,
                OutputElemFormat::Bf16,
                &bf16_vec_to_f64(&expected.y_out),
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
            let st_expected: Vec<f64> = expected.ssm_state.iter().map(|&v| f64::from(v)).collect();
            results.push(evaluate_output_contract(
                "laminar_mamba2_ssd_scan",
                &format!("{case_name}_state"),
                suite_tag,
                &backend,
                OutputElemFormat::F32,
                &st_expected,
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

    // 3. laminar_mamba_rmsnorm_gated_bf16 (g=8, group_size=512 + odd partial group_size=137)
    if cfg.matches_kernel("laminar_mamba_rmsnorm_gated_bf16") {
        for (case_name, n_toks, n_groups, group_size, gate_stride, gate_offset, eps, suite_tag) in [
            (
                "g8_gs512_t3",
                3usize,
                8usize,
                512usize,
                6144usize,
                0usize,
                1e-5_f32,
                VerifyInputSuite::NormalRandom,
            ),
            (
                "partial_g3_gs137_t2",
                2usize,
                3usize,
                137usize,
                512usize,
                33usize,
                1e-6_f32,
                VerifyInputSuite::PartialTileAndRingWrap,
            ),
        ] {
            if !cfg.stress && suite_tag != VerifyInputSuite::NormalRandom {
                continue;
            }
            let d_inner = n_groups * group_size;
            let y = synth_bf16(
                n_toks * d_inner,
                TestInputSuite::NormalRandom,
                4301 + group_size as u64,
            );
            let z_in = synth_bf16(
                n_toks * gate_stride,
                TestInputSuite::NormalRandom,
                4302 + group_size as u64,
            );
            let w: Vec<f32> = (0..d_inner)
                .map(|i| 0.8 + ((i as f32) * 0.11).sin() * 0.3)
                .collect();
            let expected = ref_mamba_rmsnorm_gated_bf16(
                &y,
                &z_in,
                &w,
                n_toks,
                n_groups,
                group_size,
                gate_stride,
                gate_offset,
                f64::from(eps),
            );
            let bufs = vec![
                GuardedBufArg::input_bf16(&y),
                GuardedBufArg::input_bf16(&z_in),
                GuardedBufArg::input_f32(&w),
                GuardedBufArg::output_bf16(n_toks * d_inner),
            ];
            let steps = vec![DispatchStep {
                symbol: "laminar_mamba_rmsnorm_gated_bf16",
                buf_indices: vec![0, 1, 2, 3],
                scalars: vec![
                    ScalarArg::U32(n_toks as u32),
                    ScalarArg::U32(n_groups as u32),
                    ScalarArg::U32(group_size as u32),
                    ScalarArg::U32(gate_stride as u32),
                    ScalarArg::U32(gate_offset as u32),
                    ScalarArg::F32(eps),
                ],
                grid: [n_groups as u32, n_toks as u32, 1],
                block: [256, 1, 1],
            }];
            let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
            results.push(evaluate_output_contract(
                "laminar_mamba_rmsnorm_gated_bf16",
                case_name,
                suite_tag,
                &backend,
                OutputElemFormat::Bf16,
                &bf16_vec_to_f64(&expected),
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

    Ok(())
}

#[expect(
    clippy::too_many_lines,
    clippy::similar_names,
    reason = "Verifies all 7 canonical DFlash-2 draft, attention, topk, selector, tap-packing, and coupled sampling kernels."
)]
pub(super) fn verify_dflash_suite(
    exec: &mut GpuExecutor,
    cfg: &VerifyConfig,
    results: &mut Vec<VerifyCaseResult>,
) -> anyhow::Result<()> {
    let guard = cfg.guard_canary_bytes;
    let backend = exec.label().to_owned();
    let kind = exec.kind();

    // 30. laminar_dflash_qk_norm_rope_kv_append (weighted QK-norm + RoPE + SWA ring wrap)
    if cfg.matches_kernel("laminar_dflash_qk_norm_rope_kv_append") {
        for (case_name, do_q, write_kv) in [
            ("weighted_ring_wrap_doq1", 1u32, 1u32),
            ("k_only_doq0_writekv1", 0u32, 1u32),
        ] {
            if !cfg.stress && do_q == 0 {
                continue;
            }
            let n_q = 8usize;
            let n_kv = 2usize;
            let head_dim = 128usize;
            let kv_cap = 64usize;
            let pos0 = 62usize; // wraps past 64!
            let n_toks = 4usize;
            let eps = 1e-6_f32;
            let rope_theta = 10_000.0_f32;

            let q = synth_bf16(n_toks * n_q * head_dim, TestInputSuite::NormalRandom, 3001);
            let k = synth_bf16(n_toks * n_kv * head_dim, TestInputSuite::NormalRandom, 3002);
            let v = synth_bf16(n_toks * n_kv * head_dim, TestInputSuite::NormalRandom, 3003);
            let q_norm_w = synth_bf16(head_dim, TestInputSuite::NormalRandom, 3004);
            let k_norm_w = synth_bf16(head_dim, TestInputSuite::NormalRandom, 3005);
            let kv_k = vec![0u16; kv_cap * n_kv * head_dim];
            let kv_v = vec![0u16; kv_cap * n_kv * head_dim];

            let mut ref_q = q.clone();
            let mut ref_k = k.clone();
            let mut ref_kv_k = kv_k.clone();
            let mut ref_kv_v = kv_v.clone();
            ref_dflash_qk_norm_rope_kv_append(
                &mut ref_q,
                &mut ref_k,
                &v,
                &q_norm_w,
                &k_norm_w,
                &mut ref_kv_k,
                &mut ref_kv_v,
                pos0,
                n_toks,
                n_q,
                n_kv,
                head_dim,
                f64::from(eps),
                f64::from(rope_theta),
                kv_cap,
                do_q != 0,
                write_kv != 0,
            );

            let bufs = vec![
                GuardedBufArg::inout_bf16(&q),
                GuardedBufArg::inout_bf16(&k),
                GuardedBufArg::input_bf16(&v),
                GuardedBufArg::input_bf16(&q_norm_w),
                GuardedBufArg::input_bf16(&k_norm_w),
                GuardedBufArg::inout_bf16(&kv_k),
                GuardedBufArg::inout_bf16(&kv_v),
            ];
            let gx = if do_q != 0 {
                (n_q + n_kv) as u32
            } else {
                n_kv as u32
            };
            let steps = vec![DispatchStep {
                symbol: "laminar_dflash_qk_norm_rope_kv_append",
                buf_indices: vec![0, 1, 2, 3, 4, 5, 6],
                scalars: vec![
                    ScalarArg::U32(pos0 as u32),
                    ScalarArg::U32(n_toks as u32),
                    ScalarArg::U32(n_q as u32),
                    ScalarArg::U32(n_kv as u32),
                    ScalarArg::U32(head_dim as u32),
                    ScalarArg::F32(eps),
                    ScalarArg::F32(rope_theta),
                    ScalarArg::U32(kv_cap as u32),
                    ScalarArg::U32(do_q),
                    ScalarArg::U32(write_kv),
                ],
                grid: [gx, n_toks as u32, 1],
                block: [(head_dim / 2) as u32, 1, 1],
            }];
            let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
            let contract = VerifyContract {
                max_abs_err: 0.05,
                max_rel_l2_err: 1.5e-2,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            };
            let q_check = evaluate_output_contract(
                "laminar_dflash_qk_norm_rope_kv_append",
                case_name,
                VerifyInputSuite::PartialTileAndRingWrap,
                &backend,
                OutputElemFormat::Bf16,
                &bf16_vec_to_f64(&ref_q),
                &out.run1[0],
                &out.run2[0],
                out.guard_corrupted,
                &contract,
            );
            let kv_check = evaluate_output_contract(
                "laminar_dflash_qk_norm_rope_kv_append",
                case_name,
                VerifyInputSuite::PartialTileAndRingWrap,
                &backend,
                OutputElemFormat::Bf16,
                &bf16_vec_to_f64(&ref_kv_k),
                &out.run1[5],
                &out.run2[5],
                out.guard_corrupted,
                &contract,
            );
            results.push(if q_check.passed { kv_check } else { q_check });
        }
    }

    // 31. laminar_dflash_conv_apply (side=0 & side=1 grouped 2-tap dynamic convolution)
    if cfg.matches_kernel("laminar_dflash_conv_apply") {
        for (case_name, block_len, hidden, group_size, side) in [
            ("side0_blk6_h320_g32", 6usize, 320usize, 32usize, 0usize),
            ("side1_blk5_h288_g16", 5usize, 288usize, 16usize, 1usize),
        ] {
            if !cfg.stress && side == 1 {
                continue;
            }
            let num_groups = hidden / group_size;
            let x = synth_bf16(block_len * hidden, TestInputSuite::NormalRandom, 3101);
            let base_k = synth_bf16(4 * hidden, TestInputSuite::NormalRandom, 3102);
            let delta = synth_bf16(
                block_len * 4 * num_groups,
                TestInputSuite::NormalRandom,
                3103,
            );
            let ref_y =
                ref_dflash_conv_apply(&x, &base_k, &delta, block_len, hidden, group_size, side);
            let bufs = vec![
                GuardedBufArg::input_bf16(&x),
                GuardedBufArg::input_bf16(&base_k),
                GuardedBufArg::input_bf16(&delta),
                GuardedBufArg::output_bf16(block_len * hidden),
            ];
            let steps = vec![DispatchStep {
                symbol: "laminar_dflash_conv_apply",
                buf_indices: vec![0, 1, 2, 3],
                scalars: vec![
                    ScalarArg::U32(block_len as u32),
                    ScalarArg::U32(hidden as u32),
                    ScalarArg::U32(group_size as u32),
                    ScalarArg::U32(side as u32),
                ],
                grid: [(hidden as u32).div_ceil(256), block_len as u32, 1],
                block: [256, 1, 1],
            }];
            let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
            results.push(evaluate_output_contract(
                "laminar_dflash_conv_apply",
                case_name,
                VerifyInputSuite::PartialTileAndRingWrap,
                &backend,
                OutputElemFormat::Bf16,
                &bf16_vec_to_f64(&ref_y),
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

    // 32. laminar_dflash_attn_bf16 (hybrid SWA ring context + bidirectional block GQA)
    if cfg.matches_kernel("laminar_dflash_attn_bf16") {
        let ctx_len = 70usize; // wraps past kv_cap=64!
        let blk_len = 4usize;
        let n_q = 8usize;
        let n_kv = 2usize;
        let head_dim = 128usize;
        let window = 48usize;
        let kv_cap = 64usize;
        let scale = 1.0_f32 / (head_dim as f32).sqrt();

        let q = synth_bf16(blk_len * n_q * head_dim, TestInputSuite::NormalRandom, 3201);
        let k_blk = synth_bf16(
            blk_len * n_kv * head_dim,
            TestInputSuite::NormalRandom,
            3202,
        );
        let v_blk = synth_bf16(
            blk_len * n_kv * head_dim,
            TestInputSuite::NormalRandom,
            3203,
        );
        let kv_k = synth_bf16(kv_cap * n_kv * head_dim, TestInputSuite::NormalRandom, 3204);
        let kv_v = synth_bf16(kv_cap * n_kv * head_dim, TestInputSuite::NormalRandom, 3205);

        let ref_y = ref_dflash_attn_bf16(
            &q,
            &k_blk,
            &v_blk,
            &kv_k,
            &kv_v,
            ctx_len,
            blk_len,
            n_q,
            n_kv,
            head_dim,
            f64::from(scale),
            window,
            kv_cap,
        );

        let bufs = vec![
            GuardedBufArg::input_bf16(&q),
            GuardedBufArg::input_bf16(&k_blk),
            GuardedBufArg::input_bf16(&v_blk),
            GuardedBufArg::input_bf16(&kv_k),
            GuardedBufArg::input_bf16(&kv_v),
            GuardedBufArg::output_bf16(blk_len * n_q * head_dim),
        ];
        let (grid, block) = match kind {
            ActiveBackendKind::Metal4 | ActiveBackendKind::Metal31 => {
                ([n_q as u32, blk_len as u32, 1], [32, 1, 1])
            }
            ActiveBackendKind::Cuda | ActiveBackendKind::Rocm => {
                ([n_kv as u32, blk_len as u32, 1], [128, 1, 1])
            }
            ActiveBackendKind::Vulkan | ActiveBackendKind::Cpu => {
                ([n_q as u32, blk_len as u32, 1], [128, 1, 1])
            }
        };
        let steps = vec![DispatchStep {
            symbol: "laminar_dflash_attn_bf16",
            buf_indices: vec![0, 1, 2, 3, 4, 5],
            scalars: vec![
                ScalarArg::U32(ctx_len as u32),
                ScalarArg::U32(blk_len as u32),
                ScalarArg::U32(n_q as u32),
                ScalarArg::U32(n_kv as u32),
                ScalarArg::U32(head_dim as u32),
                ScalarArg::F32(scale),
                ScalarArg::U32(window as u32),
                ScalarArg::U32(kv_cap as u32),
            ],
            grid,
            block,
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        results.push(evaluate_output_contract(
            "laminar_dflash_attn_bf16",
            "ctx_swa_ring_plus_bidir_blk4",
            VerifyInputSuite::PartialTileAndRingWrap,
            &backend,
            OutputElemFormat::Bf16,
            &bf16_vec_to_f64(&ref_y),
            &out.run1[5],
            &out.run2[5],
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: 0.05,
                max_rel_l2_err: 1.5e-2,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        ));
    }

    // 33. laminar_dflash_topk_vocab (non-power-of-two vocab=1031 + exact tie breaking)
    if cfg.matches_kernel("laminar_dflash_topk_vocab") {
        let n_rows = 3usize;
        let vocab = 1031usize;
        let k_top = 8usize;
        let mut logits = vec![0.0_f32; n_rows * vocab];
        for r in 0..n_rows {
            for v in 0..vocab {
                logits[r * vocab + v] =
                    (((r * 137 + v * 19) % 997) as f32 - 500.0) * 0.01 + (v as f32) * 1e-5;
            }
        }
        // Plant exact tie in row 1 at indices 77 and 805 -> lower index 77 comes first!
        logits[vocab + 77] = 42.5;
        logits[vocab + 805] = 42.5;
        // Plant top value in row 2 at the very last tail index (1030).
        logits[2 * vocab + 1030] = 55.25;

        let ref_tk = ref_dflash_topk_vocab(&logits, n_rows, vocab, k_top);
        let bufs = vec![
            GuardedBufArg::input_f32(&logits),
            GuardedBufArg::output_u32(n_rows * k_top),
            GuardedBufArg::output_f32(n_rows * k_top),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_dflash_topk_vocab",
            buf_indices: vec![0, 1, 2],
            scalars: vec![
                ScalarArg::U32(n_rows as u32),
                ScalarArg::U32(vocab as u32),
                ScalarArg::U32(k_top as u32),
            ],
            grid: [n_rows as u32, 1, 1],
            block: [256, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        let id_ref: Vec<f64> = ref_tk.top_ids.iter().copied().map(f64::from).collect();
        let val_ref: Vec<f64> = ref_tk.top_vals.iter().copied().map(f64::from).collect();
        let id_res = evaluate_output_contract(
            "laminar_dflash_topk_vocab",
            "rows3_vocab1031_k8_tiebreak",
            VerifyInputSuite::PartialTileAndRingWrap,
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
        let val_res = evaluate_output_contract(
            "laminar_dflash_topk_vocab",
            "rows3_vocab1031_k8_tiebreak",
            VerifyInputSuite::PartialTileAndRingWrap,
            &backend,
            OutputElemFormat::F32,
            &val_ref,
            &out.run1[2],
            &out.run2[2],
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: 1e-6,
                max_rel_l2_err: 1e-6,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        );
        results.push(if id_res.passed { val_res } else { id_res });
    }

    // 34. laminar_dflash_selector_score (bilinear candidate transition lattice scoring)
    if cfg.matches_kernel("laminar_dflash_selector_score") {
        let n_slots = 4usize;
        let top_k = 8usize;
        let rank = 128usize;
        let vocab_cb = 64usize;
        let anchor_tok = 5u32;
        let cand_ids: Vec<u32> = (0..n_slots * top_k)
            .map(|i| ((i * 7 + 3) % vocab_cb) as u32)
            .collect();
        let unary_logits: Vec<f32> = (0..n_slots * top_k)
            .map(|i| ((i as f32) * 0.37).sin() * 2.5)
            .collect();
        let h_proj = synth_bf16(n_slots * rank, TestInputSuite::NormalRandom, 3401);
        let pred_cb = synth_bf16(vocab_cb * rank, TestInputSuite::NormalRandom, 3402);
        let succ_cb = synth_bf16(vocab_cb * rank, TestInputSuite::NormalRandom, 3403);

        let ref_scores = ref_dflash_selector_score(
            &cand_ids,
            &unary_logits,
            &h_proj,
            &pred_cb,
            &succ_cb,
            anchor_tok,
            n_slots,
            top_k,
            rank,
        );
        let ref_f64: Vec<f64> = ref_scores.iter().copied().map(f64::from).collect();
        let bufs = vec![
            GuardedBufArg::input_u32(&cand_ids),
            GuardedBufArg::input_f32(&unary_logits),
            GuardedBufArg::input_bf16(&h_proj),
            GuardedBufArg::input_bf16(&pred_cb),
            GuardedBufArg::input_bf16(&succ_cb),
            GuardedBufArg::output_f32(n_slots * top_k * top_k),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_dflash_selector_score",
            buf_indices: vec![0, 1, 2, 3, 4, 5],
            scalars: vec![
                ScalarArg::U32(anchor_tok),
                ScalarArg::U32(n_slots as u32),
                ScalarArg::U32(top_k as u32),
                ScalarArg::U32(rank as u32),
            ],
            grid: [top_k as u32, n_slots as u32, 1],
            block: [256, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        results.push(evaluate_output_contract(
            "laminar_dflash_selector_score",
            "slots4_k8_rank128",
            VerifyInputSuite::NormalRandom,
            &backend,
            OutputElemFormat::F32,
            &ref_f64,
            &out.run1[5],
            &out.run2[5],
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: 1e-3,
                max_rel_l2_err: 1e-3,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        ));
    }

    // 35. laminar_dflash_pack_taps (5-tap hidden packer, non-mult-of-256 hidden=300)
    if cfg.matches_kernel("laminar_dflash_pack_taps") {
        let n_toks = 4usize;
        let hidden = 300usize;
        let t0 = synth_bf16(n_toks * hidden, TestInputSuite::NormalRandom, 3501);
        let t1 = synth_bf16(n_toks * hidden, TestInputSuite::NormalRandom, 3502);
        let t2 = synth_bf16(n_toks * hidden, TestInputSuite::NormalRandom, 3503);
        let t3 = synth_bf16(n_toks * hidden, TestInputSuite::NormalRandom, 3504);
        let t4 = synth_bf16(n_toks * hidden, TestInputSuite::NormalRandom, 3505);
        let ref_packed = ref_dflash_pack_taps(&[&t0, &t1, &t2, &t3, &t4], n_toks, hidden);

        let bufs = vec![
            GuardedBufArg::input_bf16(&t0),
            GuardedBufArg::input_bf16(&t1),
            GuardedBufArg::input_bf16(&t2),
            GuardedBufArg::input_bf16(&t3),
            GuardedBufArg::input_bf16(&t4),
            GuardedBufArg::output_bf16(n_toks * 5 * hidden),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_dflash_pack_taps",
            buf_indices: vec![0, 1, 2, 3, 4, 5],
            scalars: vec![ScalarArg::U32(n_toks as u32), ScalarArg::U32(hidden as u32)],
            grid: [(hidden as u32).div_ceil(256), n_toks as u32, 1],
            block: [256, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        results.push(evaluate_output_contract(
            "laminar_dflash_pack_taps",
            "taps5_toks4_h300",
            VerifyInputSuite::PartialTileAndRingWrap,
            &backend,
            OutputElemFormat::Bf16,
            &bf16_vec_to_f64(&ref_packed),
            &out.run1[5],
            &out.run2[5],
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: 0.0,
                max_rel_l2_err: 0.0,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        ));
    }

    // 36. laminar_sample_topkp_dflash_f32 (greedy + top-k/top-p/min-p + temp-only full-vocab coupled verify & bonus)
    if cfg.matches_kernel("laminar_sample_topkp_dflash_f32") {
        for (case_name, vocab, temp, top_k, top_p, min_p, suite_tag) in [
            (
                "greedy_temp0_blk5",
                320usize,
                0.0_f32,
                0u32,
                1.0_f32,
                0.0_f32,
                VerifyInputSuite::NormalRandom,
            ),
            (
                "topk16_topp09_minp005",
                320usize,
                0.8_f32,
                16u32,
                0.9_f32,
                0.05_f32,
                VerifyInputSuite::ScaleRescaleStress,
            ),
            (
                "temp_only_full_vocab_minp",
                320usize,
                0.85_f32,
                0u32,
                1.0_f32,
                0.08_f32,
                VerifyInputSuite::PartialTileAndRingWrap,
            ),
        ] {
            if !cfg.stress && suite_tag != VerifyInputSuite::NormalRandom {
                continue;
            }
            let n_slots = 4usize;
            let blk_size = n_slots + 1;
            let k_cand = 4usize;
            // Construct well-separated peaked logits so GPU f32 exp and CPU f64 exp agree identically.
            let mut logits = vec![-8.0_f32; blk_size * vocab];
            for e in 0..blk_size {
                let base = e * vocab;
                let p0 = (13 + e * 37) % vocab;
                let p1 = (57 + e * 41) % vocab;
                let p2 = (113 + e * 29) % vocab;
                let p3 = (211 + e * 17) % vocab;
                logits[base + p0] = 6.0;
                logits[base + p1] = 4.6;
                logits[base + p2] = 3.2;
                logits[base + p3] = 1.5;
            }
            let mut cand_ids = vec![0u32; n_slots * k_cand];
            let mut draft_toks = vec![0u32; n_slots];
            let mut q_rows = vec![0.0_f32; n_slots * k_cand];
            for e in 0..n_slots {
                let p0 = ((13 + e * 37) % vocab) as u32;
                let p1 = ((57 + e * 41) % vocab) as u32;
                let p2 = ((113 + e * 29) % vocab) as u32;
                let p3 = ((211 + e * 17) % vocab) as u32;
                cand_ids[e * k_cand] = p0;
                cand_ids[e * k_cand + 1] = p1;
                cand_ids[e * k_cand + 2] = p2;
                cand_ids[e * k_cand + 3] = p3;
                // Alternate draft choices between top-0 (high accept) and top-2 (reject + residual sample).
                draft_toks[e] = if e.is_multiple_of(2) { p0 } else { p2 };
                q_rows[e * k_cand] = 0.45;
                q_rows[e * k_cand + 1] = 0.25;
                q_rows[e * k_cand + 2] = 0.20;
                q_rows[e * k_cand + 3] = 0.10;
            }
            // Choose rng_u cleanly away from CDF boundaries.
            let rng_u = vec![
                0.25_f32, 0.35, 0.90, 0.42, 0.30, 0.61, 0.85, 0.22, 0.50, 0.17,
            ];

            let ref_s = ref_sample_topkp_dflash_f32(
                &logits,
                &cand_ids,
                &draft_toks,
                &q_rows,
                &rng_u,
                blk_size,
                n_slots,
                vocab,
                k_cand,
                f64::from(temp),
                top_k as usize,
                f64::from(top_p),
                f64::from(min_p),
            );
            let mut expected_all: Vec<f64> = Vec::with_capacity(2 * n_slots + 1);
            expected_all.extend(ref_s.out_accept.iter().copied().map(f64::from));
            expected_all.extend(ref_s.out_corr.iter().copied().map(f64::from));
            expected_all.push(f64::from(ref_s.out_bonus));

            let bufs = vec![
                GuardedBufArg::input_f32(&logits),
                GuardedBufArg::input_u32(&cand_ids),
                GuardedBufArg::input_u32(&draft_toks),
                GuardedBufArg::input_f32(&q_rows),
                GuardedBufArg::input_f32(&rng_u),
                GuardedBufArg::output_u32(n_slots),
                GuardedBufArg::output_u32(n_slots),
                GuardedBufArg::output_u32(1),
            ];
            let steps = vec![DispatchStep {
                symbol: "laminar_sample_topkp_dflash_f32",
                buf_indices: vec![0, 1, 2, 3, 4, 5, 6, 7],
                scalars: vec![
                    ScalarArg::U32(blk_size as u32),
                    ScalarArg::U32(n_slots as u32),
                    ScalarArg::U32(vocab as u32),
                    ScalarArg::U32(k_cand as u32),
                    ScalarArg::F32(temp),
                    ScalarArg::U32(top_k),
                    ScalarArg::F32(top_p),
                    ScalarArg::F32(min_p),
                ],
                grid: [blk_size as u32, 1, 1],
                block: [256, 1, 1],
            }];
            let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
            let g1 = concat_slices(&[&out.run1[5], &out.run1[6], &out.run1[7]]);
            let g2 = concat_slices(&[&out.run2[5], &out.run2[6], &out.run2[7]]);
            results.push(evaluate_output_contract(
                "laminar_sample_topkp_dflash_f32",
                case_name,
                suite_tag,
                &backend,
                OutputElemFormat::U32,
                &expected_all,
                &g1,
                &g2,
                out.guard_corrupted,
                &VerifyContract {
                    max_abs_err: 0.0,
                    max_rel_l2_err: 0.0,
                    guard_canary_bytes: guard,
                    ..VerifyContract::default()
                },
            ));
        }
    }

    Ok(())
}
