//! NVFP4 W4A16 and dense BF16 GEMV/GEMM/prefill/LM-head verification suite.

use laminar_core::dsl::reference_eval::{
    Nvfp4GemmInput, Nvfp4GemmOutput, ref_gemm_bf16, ref_gemm_nvfp4_w4a16,
};

use crate::parity::TestInputSuite;

use super::{
    ActiveBackendKind, DispatchStep, GpuExecutor, GuardedBufArg, OutputElemFormat, ScalarArg,
    VerifyCaseResult, VerifyConfig, VerifyContract, VerifyInputSuite, bf16_vec_to_f64,
    concat_slices, evaluate_output_contract, synth_bf16, synth_nvfp4_weights,
};

#[expect(
    clippy::too_many_lines,
    reason = "Verifies NVFP4 GEMV, small-batch GEMM, and large-tile prefill GEMM under NormalRandom, ScaleRescaleStress, and PartialTile shapes."
)]
pub(super) fn verify_gemm_suite(
    exec: &mut GpuExecutor,
    cfg: &VerifyConfig,
    results: &mut Vec<VerifyCaseResult>,
) -> anyhow::Result<()> {
    let guard = cfg.guard_canary_bytes;
    let backend = exec.label().to_owned();
    let kind = exec.kind();

    // 7. laminar_gemv_nvfp4_bf16 (M=1 GEMV: NormalRandom + ScaleRescaleStress + odd N & odd n_blk)
    if cfg.matches_kernel("laminar_gemv_nvfp4_bf16") {
        for (case_name, n, k, stress, suite_tag) in [
            (
                "normal_n32_k256",
                32usize,
                256usize,
                false,
                VerifyInputSuite::NormalRandom,
            ),
            (
                "scale_rescale_stress_n29_k256",
                29usize,
                256usize,
                true,
                VerifyInputSuite::ScaleRescaleStress,
            ),
            (
                "odd_nblk_n19_k144",
                19usize,
                144usize,
                false,
                VerifyInputSuite::PartialTileAndRingWrap,
            ),
        ] {
            if !cfg.stress && suite_tag != VerifyInputSuite::NormalRandom {
                continue;
            }
            let x = synth_bf16(k, TestInputSuite::NormalRandom, 701 + n as u64);
            let (w_u8, sc_u8, gs2) = synth_nvfp4_weights(n, k, stress, 711 + k as u64);
            let Nvfp4GemmOutput::Bf16(ref_y) = ref_gemm_nvfp4_w4a16(
                &x,
                1,
                k,
                &Nvfp4GemmInput::Single {
                    w_u8: &w_u8,
                    sc_u8: &sc_u8,
                    n,
                    gs2: f64::from(gs2),
                },
            ) else {
                unreachable!()
            };
            let bufs = vec![
                GuardedBufArg::input_bf16(&x),
                GuardedBufArg::input_u8(w_u8),
                GuardedBufArg::input_u8(sc_u8),
                GuardedBufArg::output_bf16(n),
            ];
            let gemv_rows_per_cta = if kind == ActiveBackendKind::Rocm {
                4u32
            } else {
                8u32
            };
            let steps = vec![DispatchStep {
                symbol: "laminar_gemv_nvfp4_bf16",
                buf_indices: vec![0, 1, 2, 3],
                scalars: vec![
                    ScalarArg::F32(gs2),
                    ScalarArg::U32(n as u32),
                    ScalarArg::U32(k as u32),
                ],
                grid: [(n as u32).div_ceil(gemv_rows_per_cta), 1, 1],
                block: [128, 1, 1],
            }];
            let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
            let contract = VerifyContract {
                max_abs_err: if stress { 0.4 } else { 0.15 },
                max_rel_l2_err: 2.0e-2,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            };
            results.push(evaluate_output_contract(
                "laminar_gemv_nvfp4_bf16",
                case_name,
                suite_tag,
                &backend,
                OutputElemFormat::Bf16,
                &bf16_vec_to_f64(&ref_y),
                &out.run1[3],
                &out.run2[3],
                out.guard_corrupted,
                &contract,
            ));
        }
    }

    // 8. laminar_gemm_nvfp4_bf16 (Small-M tiled GEMM: NormalRandom + ScaleRescaleStress + partial M/N)
    let (small_m_bn, small_m_block) = match kind {
        ActiveBackendKind::Metal4 => (16u32, [256, 1, 1]),
        ActiveBackendKind::Metal31 => (16u32, [64, 1, 1]),
        ActiveBackendKind::Cuda => (16u32, [128, 1, 1]),
        ActiveBackendKind::Rocm => (64u32, [128, 1, 1]),
        ActiveBackendKind::Vulkan | ActiveBackendKind::Cpu => (16u32, [16, 16, 1]),
    };
    if cfg.matches_kernel("laminar_gemm_nvfp4_bf16") {
        for (case_name, m, n, k, stress, suite_tag) in [
            (
                "normal_m16_n32_k256",
                16usize,
                32usize,
                256usize,
                false,
                VerifyInputSuite::NormalRandom,
            ),
            (
                "scale_rescale_stress_m12_n24",
                12usize,
                24usize,
                256usize,
                true,
                VerifyInputSuite::ScaleRescaleStress,
            ),
            (
                "partial_m5_n19_k128",
                5usize,
                19usize,
                128usize,
                false,
                VerifyInputSuite::PartialTileAndRingWrap,
            ),
        ] {
            if !cfg.stress && suite_tag != VerifyInputSuite::NormalRandom {
                continue;
            }
            let x = synth_bf16(m * k, TestInputSuite::NormalRandom, 801 + m as u64);
            let (w_u8, sc_u8, gs2) = synth_nvfp4_weights(n, k, stress, 811 + n as u64);
            let Nvfp4GemmOutput::Bf16(ref_y) = ref_gemm_nvfp4_w4a16(
                &x,
                m,
                k,
                &Nvfp4GemmInput::Single {
                    w_u8: &w_u8,
                    sc_u8: &sc_u8,
                    n,
                    gs2: f64::from(gs2),
                },
            ) else {
                unreachable!()
            };
            let bufs = vec![
                GuardedBufArg::input_bf16(&x),
                GuardedBufArg::input_u8(w_u8),
                GuardedBufArg::input_u8(sc_u8),
                GuardedBufArg::output_bf16(m * n),
            ];
            let steps = vec![DispatchStep {
                symbol: "laminar_gemm_nvfp4_bf16",
                buf_indices: vec![0, 1, 2, 3],
                scalars: vec![
                    ScalarArg::F32(gs2),
                    ScalarArg::U32(m as u32),
                    ScalarArg::U32(n as u32),
                    ScalarArg::U32(k as u32),
                ],
                grid: [(n as u32).div_ceil(small_m_bn), (m as u32).div_ceil(16), 1],
                block: small_m_block,
            }];
            let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
            let contract = VerifyContract {
                max_abs_err: if stress { 0.5 } else { 0.15 },
                max_rel_l2_err: 2.0e-2,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            };
            results.push(evaluate_output_contract(
                "laminar_gemm_nvfp4_bf16",
                case_name,
                suite_tag,
                &backend,
                OutputElemFormat::Bf16,
                &bf16_vec_to_f64(&ref_y),
                &out.run1[3],
                &out.run2[3],
                out.guard_corrupted,
                &contract,
            ));
        }
    }

    // 9. laminar_gemm_nvfp4_prefill_bf16 (Large-tile prefill GEMM: Normal + Stress + Partial M/N)
    if cfg.matches_kernel("laminar_gemm_nvfp4_prefill_bf16") {
        for (case_name, m, n, k, stress, suite_tag) in [
            (
                "normal_m128_n64_k128",
                128usize,
                64usize,
                128usize,
                false,
                VerifyInputSuite::NormalRandom,
            ),
            (
                "scale_rescale_stress_m73_n70",
                73usize,
                70usize,
                128usize,
                true,
                VerifyInputSuite::ScaleRescaleStress,
            ),
        ] {
            if !cfg.stress && suite_tag != VerifyInputSuite::NormalRandom {
                continue;
            }
            let x = synth_bf16(m * k, TestInputSuite::NormalRandom, 901 + m as u64);
            let (w_u8, sc_u8, gs2) = synth_nvfp4_weights(n, k, stress, 911 + n as u64);
            let Nvfp4GemmOutput::Bf16(ref_y) = ref_gemm_nvfp4_w4a16(
                &x,
                m,
                k,
                &Nvfp4GemmInput::Single {
                    w_u8: &w_u8,
                    sc_u8: &sc_u8,
                    n,
                    gs2: f64::from(gs2),
                },
            ) else {
                unreachable!()
            };
            let bufs = vec![
                GuardedBufArg::input_bf16(&x),
                GuardedBufArg::input_u8(w_u8),
                GuardedBufArg::input_u8(sc_u8),
                GuardedBufArg::output_bf16(m * n),
            ];
            let (tile_m, tile_n, prefill_block) = match kind {
                ActiveBackendKind::Cuda | ActiveBackendKind::Vulkan | ActiveBackendKind::Cpu => {
                    (64u32, 64u32, [128, 1, 1])
                }
                ActiveBackendKind::Metal4 | ActiveBackendKind::Metal31 => {
                    (128u32, 64u32, [128, 1, 1])
                }
                ActiveBackendKind::Rocm => (128u32, 128u32, [256, 1, 1]),
            };
            let steps = vec![DispatchStep {
                symbol: "laminar_gemm_nvfp4_prefill_bf16",
                buf_indices: vec![0, 1, 2, 3],
                scalars: vec![
                    ScalarArg::F32(gs2),
                    ScalarArg::U32(m as u32),
                    ScalarArg::U32(n as u32),
                    ScalarArg::U32(k as u32),
                ],
                grid: [(n as u32).div_ceil(tile_n), (m as u32).div_ceil(tile_m), 1],
                block: prefill_block,
            }];
            let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
            let contract = VerifyContract {
                max_abs_err: if stress { 0.5 } else { 0.2 },
                max_rel_l2_err: 2.0e-2,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            };
            results.push(evaluate_output_contract(
                "laminar_gemm_nvfp4_prefill_bf16",
                case_name,
                suite_tag,
                &backend,
                OutputElemFormat::Bf16,
                &bf16_vec_to_f64(&ref_y),
                &out.run1[3],
                &out.run2[3],
                out.guard_corrupted,
                &contract,
            ));
        }
    }

    // 10. laminar_gemv_nvfp4_qkvg_bf16 (Fused 4-way Q/K/V/Gate M=1 GEMV)
    if cfg.matches_kernel("laminar_gemv_nvfp4_qkvg_bf16") {
        for (case_name, n_q, n_kv, k, stress, suite_tag) in [
            (
                "normal_nq32_nkv16_k256",
                32usize,
                16usize,
                256usize,
                false,
                VerifyInputSuite::NormalRandom,
            ),
            (
                "scale_stress_nq29_nkv13_k144",
                29usize,
                13usize,
                144usize,
                true,
                VerifyInputSuite::ScaleRescaleStress,
            ),
        ] {
            if !cfg.stress && stress {
                continue;
            }
            let x = synth_bf16(k, TestInputSuite::NormalRandom, 931 + n_q as u64);
            let (w_q, sc_q, gs2_q) = synth_nvfp4_weights(n_q, k, stress, 932);
            let (w_k, sc_k, gs2_k) = synth_nvfp4_weights(n_kv, k, stress, 933);
            let (w_v, sc_v, gs2_v) = synth_nvfp4_weights(n_kv, k, stress, 934);
            let (w_g, sc_g, gs2_g) = synth_nvfp4_weights(n_q, k, stress, 935);
            let Nvfp4GemmOutput::MultiConcat { y_q, y_k, y_v, y_g } = ref_gemm_nvfp4_w4a16(
                &x,
                1,
                k,
                &Nvfp4GemmInput::MultiConcat {
                    w_q: &w_q,
                    sc_q: &sc_q,
                    gs2_q: f64::from(gs2_q),
                    w_k: &w_k,
                    sc_k: &sc_k,
                    gs2_k: f64::from(gs2_k),
                    w_v: &w_v,
                    sc_v: &sc_v,
                    gs2_v: f64::from(gs2_v),
                    w_g: &w_g,
                    sc_g: &sc_g,
                    gs2_g: f64::from(gs2_g),
                    n_q,
                    n_kv,
                },
            ) else {
                unreachable!()
            };
            let mut ref_all = Vec::with_capacity(2 * n_q + 2 * n_kv);
            ref_all.extend_from_slice(&y_q);
            ref_all.extend_from_slice(&y_k);
            ref_all.extend_from_slice(&y_v);
            ref_all.extend_from_slice(&y_g);

            let bufs = vec![
                GuardedBufArg::input_bf16(&x),
                GuardedBufArg::input_u8(w_q),
                GuardedBufArg::input_u8(sc_q),
                GuardedBufArg::input_u8(w_k),
                GuardedBufArg::input_u8(sc_k),
                GuardedBufArg::input_u8(w_v),
                GuardedBufArg::input_u8(sc_v),
                GuardedBufArg::input_u8(w_g),
                GuardedBufArg::input_u8(sc_g),
                GuardedBufArg::output_bf16(n_q),
                GuardedBufArg::output_bf16(n_kv),
                GuardedBufArg::output_bf16(n_kv),
                GuardedBufArg::output_bf16(n_q),
            ];
            let qkvg_rows_per_cta = if kind == ActiveBackendKind::Rocm {
                4u32
            } else {
                8u32
            };
            let bx_total = (n_q as u32).div_ceil(qkvg_rows_per_cta) * 2
                + (n_kv as u32).div_ceil(qkvg_rows_per_cta) * 2;
            let steps = vec![DispatchStep {
                symbol: "laminar_gemv_nvfp4_qkvg_bf16",
                buf_indices: (0..13).collect(),
                scalars: vec![
                    ScalarArg::F32(gs2_q),
                    ScalarArg::F32(gs2_k),
                    ScalarArg::F32(gs2_v),
                    ScalarArg::F32(gs2_g),
                    ScalarArg::U32(n_q as u32),
                    ScalarArg::U32(n_kv as u32),
                    ScalarArg::U32(k as u32),
                ],
                grid: [bx_total, 1, 1],
                block: [128, 1, 1],
            }];
            let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
            let g1 = concat_slices(&[&out.run1[9], &out.run1[10], &out.run1[11], &out.run1[12]]);
            let g2 = concat_slices(&[&out.run2[9], &out.run2[10], &out.run2[11], &out.run2[12]]);
            let contract = VerifyContract {
                max_abs_err: if stress { 0.4 } else { 0.15 },
                max_rel_l2_err: 2.0e-2,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            };
            results.push(evaluate_output_contract(
                "laminar_gemv_nvfp4_qkvg_bf16",
                case_name,
                suite_tag,
                &backend,
                OutputElemFormat::Bf16,
                &bf16_vec_to_f64(&ref_all),
                &g1,
                &g2,
                out.guard_corrupted,
                &contract,
            ));
        }
    }

    // 11. laminar_gemv_nvfp4_gate_up_swiglu_bf16 (Fused M=1 Gate + Up + SwiGLU GEMV)
    if cfg.matches_kernel("laminar_gemv_nvfp4_gate_up_swiglu_bf16") {
        for (case_name, n, k, stress, suite_tag) in [
            (
                "normal_n32_k256",
                32usize,
                256usize,
                false,
                VerifyInputSuite::NormalRandom,
            ),
            (
                "scale_stress_n29_k144",
                29usize,
                144usize,
                true,
                VerifyInputSuite::ScaleRescaleStress,
            ),
        ] {
            if !cfg.stress && stress {
                continue;
            }
            let x = synth_bf16(k, TestInputSuite::NormalRandom, 941 + n as u64);
            let (w_gate, sc_gate, gs2_gate) = synth_nvfp4_weights(n, k, stress, 942);
            let (w_up, sc_up, gs2_up) = synth_nvfp4_weights(n, k, stress, 943);
            let Nvfp4GemmOutput::Bf16(ref_y) = ref_gemm_nvfp4_w4a16(
                &x,
                1,
                k,
                &Nvfp4GemmInput::DualSwiGlu {
                    w_gate: &w_gate,
                    sc_gate: &sc_gate,
                    w_up: &w_up,
                    sc_up: &sc_up,
                    n,
                    gs2_gate: f64::from(gs2_gate),
                    gs2_up: f64::from(gs2_up),
                },
            ) else {
                unreachable!()
            };
            let bufs = vec![
                GuardedBufArg::input_bf16(&x),
                GuardedBufArg::input_u8(w_gate),
                GuardedBufArg::input_u8(sc_gate),
                GuardedBufArg::input_u8(w_up),
                GuardedBufArg::input_u8(sc_up),
                GuardedBufArg::output_bf16(n),
            ];
            let steps = vec![DispatchStep {
                symbol: "laminar_gemv_nvfp4_gate_up_swiglu_bf16",
                buf_indices: vec![0, 1, 2, 3, 4, 5],
                scalars: vec![
                    ScalarArg::F32(gs2_gate),
                    ScalarArg::F32(gs2_up),
                    ScalarArg::U32(n as u32),
                    ScalarArg::U32(k as u32),
                ],
                grid: [(n as u32).div_ceil(4), 1, 1],
                block: [128, 1, 1],
            }];
            let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
            let contract = VerifyContract {
                max_abs_err: if stress { 2.0 } else { 0.4 },
                max_rel_l2_err: 2.5e-2,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            };
            results.push(evaluate_output_contract(
                "laminar_gemv_nvfp4_gate_up_swiglu_bf16",
                case_name,
                suite_tag,
                &backend,
                OutputElemFormat::Bf16,
                &bf16_vec_to_f64(&ref_y),
                &out.run1[5],
                &out.run2[5],
                out.guard_corrupted,
                &contract,
            ));
        }
    }

    // 12. laminar_gemm_nvfp4_qkvg_bf16 (Fused 4-way Q/K/V/Gate small-batch GEMM)
    if cfg.matches_kernel("laminar_gemm_nvfp4_qkvg_bf16") {
        for (case_name, m, n_q, n_kv, k, stress, suite_tag) in [
            (
                "normal_m12_nq32_nkv32_k256",
                12usize,
                32usize,
                32usize,
                256usize,
                false,
                VerifyInputSuite::NormalRandom,
            ),
            (
                "scale_stress_m7_nq24_nkv20",
                7usize,
                24usize,
                20usize,
                128usize,
                true,
                VerifyInputSuite::ScaleRescaleStress,
            ),
        ] {
            if !cfg.stress && stress {
                continue;
            }
            let x = synth_bf16(m * k, TestInputSuite::NormalRandom, 951 + m as u64);
            let (w_q, sc_q, gs2_q) = synth_nvfp4_weights(n_q, k, stress, 952);
            let (w_k, sc_k, gs2_k) = synth_nvfp4_weights(n_kv, k, stress, 953);
            let (w_v, sc_v, gs2_v) = synth_nvfp4_weights(n_kv, k, stress, 954);
            let (w_g, sc_g, gs2_g) = synth_nvfp4_weights(n_q, k, stress, 955);
            let Nvfp4GemmOutput::MultiConcat { y_q, y_k, y_v, y_g } = ref_gemm_nvfp4_w4a16(
                &x,
                m,
                k,
                &Nvfp4GemmInput::MultiConcat {
                    w_q: &w_q,
                    sc_q: &sc_q,
                    gs2_q: f64::from(gs2_q),
                    w_k: &w_k,
                    sc_k: &sc_k,
                    gs2_k: f64::from(gs2_k),
                    w_v: &w_v,
                    sc_v: &sc_v,
                    gs2_v: f64::from(gs2_v),
                    w_g: &w_g,
                    sc_g: &sc_g,
                    gs2_g: f64::from(gs2_g),
                    n_q,
                    n_kv,
                },
            ) else {
                unreachable!()
            };
            let mut ref_all = Vec::with_capacity(m * (2 * n_q + 2 * n_kv));
            ref_all.extend_from_slice(&y_q);
            ref_all.extend_from_slice(&y_k);
            ref_all.extend_from_slice(&y_v);
            ref_all.extend_from_slice(&y_g);

            let bufs = vec![
                GuardedBufArg::input_bf16(&x),
                GuardedBufArg::input_u8(w_q),
                GuardedBufArg::input_u8(sc_q),
                GuardedBufArg::input_u8(w_k),
                GuardedBufArg::input_u8(sc_k),
                GuardedBufArg::input_u8(w_v),
                GuardedBufArg::input_u8(sc_v),
                GuardedBufArg::input_u8(w_g),
                GuardedBufArg::input_u8(sc_g),
                GuardedBufArg::output_bf16(m * n_q),
                GuardedBufArg::output_bf16(m * n_kv),
                GuardedBufArg::output_bf16(m * n_kv),
                GuardedBufArg::output_bf16(m * n_q),
            ];
            let (bn_qkvg, blk_qkvg) = match kind {
                ActiveBackendKind::Metal4 => (16u32, [256, 1, 1]),
                ActiveBackendKind::Metal31 => (32u32, [128, 1, 1]),
                ActiveBackendKind::Cuda => (16u32, [128, 1, 1]),
                ActiveBackendKind::Rocm => (64u32, [128, 1, 1]),
                ActiveBackendKind::Vulkan | ActiveBackendKind::Cpu => (16u32, [16, 16, 1]),
            };
            let bx_total = (n_q as u32).div_ceil(bn_qkvg) * 2 + (n_kv as u32).div_ceil(bn_qkvg) * 2;
            let steps = vec![DispatchStep {
                symbol: "laminar_gemm_nvfp4_qkvg_bf16",
                buf_indices: (0..13).collect(),
                scalars: vec![
                    ScalarArg::F32(gs2_q),
                    ScalarArg::F32(gs2_k),
                    ScalarArg::F32(gs2_v),
                    ScalarArg::F32(gs2_g),
                    ScalarArg::U32(m as u32),
                    ScalarArg::U32(n_q as u32),
                    ScalarArg::U32(n_kv as u32),
                    ScalarArg::U32(k as u32),
                ],
                grid: [bx_total, (m as u32).div_ceil(16), 1],
                block: blk_qkvg,
            }];
            let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
            let g1 = concat_slices(&[&out.run1[9], &out.run1[10], &out.run1[11], &out.run1[12]]);
            let g2 = concat_slices(&[&out.run2[9], &out.run2[10], &out.run2[11], &out.run2[12]]);
            let contract = VerifyContract {
                max_abs_err: if stress { 0.5 } else { 0.15 },
                max_rel_l2_err: 2.0e-2,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            };
            results.push(evaluate_output_contract(
                "laminar_gemm_nvfp4_qkvg_bf16",
                case_name,
                suite_tag,
                &backend,
                OutputElemFormat::Bf16,
                &bf16_vec_to_f64(&ref_all),
                &g1,
                &g2,
                out.guard_corrupted,
                &contract,
            ));
        }
    }

    // 13. laminar_gemm_nvfp4_gate_up_swiglu_bf16 (Fused small-batch Gate + Up + SwiGLU GEMM)
    if cfg.matches_kernel("laminar_gemm_nvfp4_gate_up_swiglu_bf16") {
        for (case_name, m, n, k, stress, suite_tag) in [
            (
                "normal_m16_n32_k256",
                16usize,
                32usize,
                256usize,
                false,
                VerifyInputSuite::NormalRandom,
            ),
            (
                "scale_stress_m9_n27_k128",
                9usize,
                27usize,
                128usize,
                true,
                VerifyInputSuite::ScaleRescaleStress,
            ),
        ] {
            if !cfg.stress && stress {
                continue;
            }
            let x = synth_bf16(m * k, TestInputSuite::NormalRandom, 961 + m as u64);
            let (w_gate, sc_gate, gs2_gate) = synth_nvfp4_weights(n, k, stress, 962);
            let (w_up, sc_up, gs2_up) = synth_nvfp4_weights(n, k, stress, 963);
            let Nvfp4GemmOutput::Bf16(ref_y) = ref_gemm_nvfp4_w4a16(
                &x,
                m,
                k,
                &Nvfp4GemmInput::DualSwiGlu {
                    w_gate: &w_gate,
                    sc_gate: &sc_gate,
                    w_up: &w_up,
                    sc_up: &sc_up,
                    n,
                    gs2_gate: f64::from(gs2_gate),
                    gs2_up: f64::from(gs2_up),
                },
            ) else {
                unreachable!()
            };
            let bufs = vec![
                GuardedBufArg::input_bf16(&x),
                GuardedBufArg::input_u8(w_gate),
                GuardedBufArg::input_u8(sc_gate),
                GuardedBufArg::input_u8(w_up),
                GuardedBufArg::input_u8(sc_up),
                GuardedBufArg::output_bf16(m * n),
            ];
            let (bn_gu, blk_gu) = match kind {
                ActiveBackendKind::Metal4 => (16u32, [256, 1, 1]),
                ActiveBackendKind::Metal31 | ActiveBackendKind::Rocm => (32u32, [128, 1, 1]),
                ActiveBackendKind::Cuda => (16u32, [128, 1, 1]),
                ActiveBackendKind::Vulkan | ActiveBackendKind::Cpu => (16u32, [16, 16, 1]),
            };
            let steps = vec![DispatchStep {
                symbol: "laminar_gemm_nvfp4_gate_up_swiglu_bf16",
                buf_indices: vec![0, 1, 2, 3, 4, 5],
                scalars: vec![
                    ScalarArg::F32(gs2_gate),
                    ScalarArg::F32(gs2_up),
                    ScalarArg::U32(m as u32),
                    ScalarArg::U32(n as u32),
                    ScalarArg::U32(k as u32),
                ],
                grid: [(n as u32).div_ceil(bn_gu), (m as u32).div_ceil(16), 1],
                block: blk_gu,
            }];
            let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
            let contract = VerifyContract {
                max_abs_err: if stress { 2.5 } else { 0.4 },
                max_rel_l2_err: 2.5e-2,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            };
            results.push(evaluate_output_contract(
                "laminar_gemm_nvfp4_gate_up_swiglu_bf16",
                case_name,
                suite_tag,
                &backend,
                OutputElemFormat::Bf16,
                &bf16_vec_to_f64(&ref_y),
                &out.run1[5],
                &out.run2[5],
                out.guard_corrupted,
                &contract,
            ));
        }
    }

    // 14. laminar_gemm_nvfp4_prefill_qkvg_bf16 (Large-tile fused 4-way Q/K/V/Gate prefill GEMM)
    if cfg.matches_kernel("laminar_gemm_nvfp4_prefill_qkvg_bf16") {
        for (case_name, m, n_q, n_kv, k, stress, suite_tag) in [
            (
                "normal_m128_nq64_nkv64_k128",
                128usize,
                64usize,
                64usize,
                128usize,
                false,
                VerifyInputSuite::NormalRandom,
            ),
            (
                "scale_stress_m73_nq70_nkv36",
                73usize,
                70usize,
                36usize,
                128usize,
                true,
                VerifyInputSuite::ScaleRescaleStress,
            ),
        ] {
            if !cfg.stress && stress {
                continue;
            }
            let x = synth_bf16(m * k, TestInputSuite::NormalRandom, 971 + m as u64);
            let (w_q, sc_q, gs2_q) = synth_nvfp4_weights(n_q, k, stress, 972);
            let (w_k, sc_k, gs2_k) = synth_nvfp4_weights(n_kv, k, stress, 973);
            let (w_v, sc_v, gs2_v) = synth_nvfp4_weights(n_kv, k, stress, 974);
            let (w_g, sc_g, gs2_g) = synth_nvfp4_weights(n_q, k, stress, 975);
            let Nvfp4GemmOutput::MultiConcat { y_q, y_k, y_v, y_g } = ref_gemm_nvfp4_w4a16(
                &x,
                m,
                k,
                &Nvfp4GemmInput::MultiConcat {
                    w_q: &w_q,
                    sc_q: &sc_q,
                    gs2_q: f64::from(gs2_q),
                    w_k: &w_k,
                    sc_k: &sc_k,
                    gs2_k: f64::from(gs2_k),
                    w_v: &w_v,
                    sc_v: &sc_v,
                    gs2_v: f64::from(gs2_v),
                    w_g: &w_g,
                    sc_g: &sc_g,
                    gs2_g: f64::from(gs2_g),
                    n_q,
                    n_kv,
                },
            ) else {
                unreachable!()
            };
            let mut ref_all = Vec::with_capacity(m * (2 * n_q + 2 * n_kv));
            ref_all.extend_from_slice(&y_q);
            ref_all.extend_from_slice(&y_k);
            ref_all.extend_from_slice(&y_v);
            ref_all.extend_from_slice(&y_g);

            let bufs = vec![
                GuardedBufArg::input_bf16(&x),
                GuardedBufArg::input_u8(w_q),
                GuardedBufArg::input_u8(sc_q),
                GuardedBufArg::input_u8(w_k),
                GuardedBufArg::input_u8(sc_k),
                GuardedBufArg::input_u8(w_v),
                GuardedBufArg::input_u8(sc_v),
                GuardedBufArg::input_u8(w_g),
                GuardedBufArg::input_u8(sc_g),
                GuardedBufArg::output_bf16(m * n_q),
                GuardedBufArg::output_bf16(m * n_kv),
                GuardedBufArg::output_bf16(m * n_kv),
                GuardedBufArg::output_bf16(m * n_q),
            ];
            let (tile_m, tile_n, qkvg_block) = match kind {
                ActiveBackendKind::Cuda | ActiveBackendKind::Vulkan | ActiveBackendKind::Cpu => {
                    (64u32, 64u32, [128, 1, 1])
                }
                ActiveBackendKind::Metal4 | ActiveBackendKind::Metal31 => {
                    (128u32, 64u32, [128, 1, 1])
                }
                ActiveBackendKind::Rocm => (128u32, 128u32, [256, 1, 1]),
            };
            let bx_total = (n_q as u32).div_ceil(tile_n) * 2 + (n_kv as u32).div_ceil(tile_n) * 2;
            let steps = vec![DispatchStep {
                symbol: "laminar_gemm_nvfp4_prefill_qkvg_bf16",
                buf_indices: (0..13).collect(),
                scalars: vec![
                    ScalarArg::F32(gs2_q),
                    ScalarArg::F32(gs2_k),
                    ScalarArg::F32(gs2_v),
                    ScalarArg::F32(gs2_g),
                    ScalarArg::U32(m as u32),
                    ScalarArg::U32(n_q as u32),
                    ScalarArg::U32(n_kv as u32),
                    ScalarArg::U32(k as u32),
                ],
                grid: [bx_total, (m as u32).div_ceil(tile_m), 1],
                block: qkvg_block,
            }];
            let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
            let g1 = concat_slices(&[&out.run1[9], &out.run1[10], &out.run1[11], &out.run1[12]]);
            let g2 = concat_slices(&[&out.run2[9], &out.run2[10], &out.run2[11], &out.run2[12]]);
            let contract = VerifyContract {
                max_abs_err: if stress { 0.5 } else { 0.2 },
                max_rel_l2_err: 2.0e-2,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            };
            results.push(evaluate_output_contract(
                "laminar_gemm_nvfp4_prefill_qkvg_bf16",
                case_name,
                suite_tag,
                &backend,
                OutputElemFormat::Bf16,
                &bf16_vec_to_f64(&ref_all),
                &g1,
                &g2,
                out.guard_corrupted,
                &contract,
            ));
        }
    }

    // 15. laminar_gemm_nvfp4_prefill_gate_up_swiglu_bf16 (Large-tile fused Gate + Up + SwiGLU prefill GEMM)
    if cfg.matches_kernel("laminar_gemm_nvfp4_prefill_gate_up_swiglu_bf16") {
        for (case_name, m, n, k, stress, suite_tag) in [
            (
                "normal_m128_n64_k128",
                128usize,
                64usize,
                128usize,
                false,
                VerifyInputSuite::NormalRandom,
            ),
            (
                "scale_stress_m73_n70_k128",
                73usize,
                70usize,
                128usize,
                true,
                VerifyInputSuite::ScaleRescaleStress,
            ),
        ] {
            if !cfg.stress && stress {
                continue;
            }
            let x = synth_bf16(m * k, TestInputSuite::NormalRandom, 981 + m as u64);
            let (w_gate, sc_gate, gs2_gate) = synth_nvfp4_weights(n, k, stress, 982);
            let (w_up, sc_up, gs2_up) = synth_nvfp4_weights(n, k, stress, 983);
            let Nvfp4GemmOutput::Bf16(ref_y) = ref_gemm_nvfp4_w4a16(
                &x,
                m,
                k,
                &Nvfp4GemmInput::DualSwiGlu {
                    w_gate: &w_gate,
                    sc_gate: &sc_gate,
                    w_up: &w_up,
                    sc_up: &sc_up,
                    n,
                    gs2_gate: f64::from(gs2_gate),
                    gs2_up: f64::from(gs2_up),
                },
            ) else {
                unreachable!()
            };
            let bufs = vec![
                GuardedBufArg::input_bf16(&x),
                GuardedBufArg::input_u8(w_gate),
                GuardedBufArg::input_u8(sc_gate),
                GuardedBufArg::input_u8(w_up),
                GuardedBufArg::input_u8(sc_up),
                GuardedBufArg::output_bf16(m * n),
            ];
            let tile_m = match kind {
                ActiveBackendKind::Cuda | ActiveBackendKind::Vulkan | ActiveBackendKind::Cpu => {
                    64u32
                }
                ActiveBackendKind::Metal4
                | ActiveBackendKind::Metal31
                | ActiveBackendKind::Rocm => 128u32,
            };
            let steps = vec![DispatchStep {
                symbol: "laminar_gemm_nvfp4_prefill_gate_up_swiglu_bf16",
                buf_indices: vec![0, 1, 2, 3, 4, 5],
                scalars: vec![
                    ScalarArg::F32(gs2_gate),
                    ScalarArg::F32(gs2_up),
                    ScalarArg::U32(m as u32),
                    ScalarArg::U32(n as u32),
                    ScalarArg::U32(k as u32),
                ],
                grid: [(n as u32).div_ceil(64), (m as u32).div_ceil(tile_m), 1],
                block: [256, 1, 1],
            }];
            let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
            let contract = VerifyContract {
                max_abs_err: if stress { 2.5 } else { 0.4 },
                max_rel_l2_err: 2.5e-2,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            };
            results.push(evaluate_output_contract(
                "laminar_gemm_nvfp4_prefill_gate_up_swiglu_bf16",
                case_name,
                suite_tag,
                &backend,
                OutputElemFormat::Bf16,
                &bf16_vec_to_f64(&ref_y),
                &out.run1[5],
                &out.run2[5],
                out.guard_corrupted,
                &contract,
            ));
        }
    }

    // 16. laminar_lm_head_nvfp4_f32 (M=1 GEMV + M>1 tiled LM head with out_mul + tanh softcap)
    if cfg.matches_kernel("laminar_lm_head_nvfp4_f32") {
        for (case_name, m, vocab, k, out_mul, softcap, stress, suite_tag) in [
            (
                "decode_m1_v70_softcap30",
                1usize,
                70usize,
                256usize,
                0.75_f32,
                30.0_f32,
                false,
                VerifyInputSuite::NormalRandom,
            ),
            (
                "scale_stress_m9_v70_softcap30",
                9usize,
                70usize,
                256usize,
                0.75_f32,
                30.0_f32,
                true,
                VerifyInputSuite::ScaleRescaleStress,
            ),
        ] {
            if !cfg.stress && stress {
                continue;
            }
            let x = synth_bf16(m * k, TestInputSuite::NormalRandom, 991 + m as u64);
            let (w_u8, sc_u8, gs2) = synth_nvfp4_weights(vocab, k, stress, 992);
            let Nvfp4GemmOutput::LogitsF32(ref_logits) = ref_gemm_nvfp4_w4a16(
                &x,
                m,
                k,
                &Nvfp4GemmInput::LmHead {
                    w_u8: &w_u8,
                    sc_u8: &sc_u8,
                    vocab,
                    gs2: f64::from(gs2),
                    out_mul: f64::from(out_mul),
                    softcap: f64::from(softcap),
                },
            ) else {
                unreachable!()
            };
            let ref_f64: Vec<f64> = ref_logits.iter().copied().map(f64::from).collect();
            let bufs = vec![
                GuardedBufArg::input_bf16(&x),
                GuardedBufArg::input_u8(w_u8),
                GuardedBufArg::input_u8(sc_u8),
                GuardedBufArg::output_f32(m * vocab),
            ];
            let (grid, block) = if m == 1 {
                match kind {
                    ActiveBackendKind::Metal4
                    | ActiveBackendKind::Metal31
                    | ActiveBackendKind::Cuda => ([(vocab as u32).div_ceil(8), 1, 1], [128, 1, 1]),
                    ActiveBackendKind::Rocm => ([(vocab as u32).div_ceil(4), 1, 1], [128, 1, 1]),
                    ActiveBackendKind::Vulkan | ActiveBackendKind::Cpu => {
                        ([(vocab as u32).div_ceil(16), 1, 1], [16, 16, 1])
                    }
                }
            } else {
                match kind {
                    ActiveBackendKind::Metal4 => (
                        [(vocab as u32).div_ceil(16), (m as u32).div_ceil(16), 1],
                        [256, 1, 1],
                    ),
                    ActiveBackendKind::Metal31 | ActiveBackendKind::Rocm => (
                        [(vocab as u32).div_ceil(64), (m as u32).div_ceil(16), 1],
                        [128, 1, 1],
                    ),
                    ActiveBackendKind::Cuda => (
                        [(vocab as u32).div_ceil(16), (m as u32).div_ceil(16), 1],
                        [128, 1, 1],
                    ),
                    ActiveBackendKind::Vulkan | ActiveBackendKind::Cpu => (
                        [(vocab as u32).div_ceil(16), (m as u32).div_ceil(16), 1],
                        [16, 16, 1],
                    ),
                }
            };
            let steps = vec![DispatchStep {
                symbol: "laminar_lm_head_nvfp4_f32",
                buf_indices: vec![0, 1, 2, 3],
                scalars: vec![
                    ScalarArg::F32(gs2),
                    ScalarArg::F32(out_mul),
                    ScalarArg::F32(softcap),
                    ScalarArg::U32(m as u32),
                    ScalarArg::U32(vocab as u32),
                    ScalarArg::U32(k as u32),
                ],
                grid,
                block,
            }];
            let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
            let contract = VerifyContract {
                max_abs_err: if stress { 0.35 } else { 0.08 },
                max_rel_l2_err: 1.5e-2,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            };
            results.push(evaluate_output_contract(
                "laminar_lm_head_nvfp4_f32",
                case_name,
                suite_tag,
                &backend,
                OutputElemFormat::F32,
                &ref_f64,
                &out.run1[3],
                &out.run2[3],
                out.guard_corrupted,
                &contract,
            ));
        }
    }

    // 17. laminar_gemm_bf16 (M=1 GEMV + tiled M>1 + split-K m<=16 n<=512 k>=1024 path)
    if cfg.matches_kernel("laminar_gemm_bf16") {
        for (case_name, m, n, k, suite_tag) in [
            (
                "m1_gemv_n35_k256",
                1usize,
                35usize,
                256usize,
                VerifyInputSuite::NormalRandom,
            ),
            (
                "tiled_m19_n37_k132",
                19usize,
                37usize,
                132usize,
                VerifyInputSuite::PartialTileAndRingWrap,
            ),
            (
                "splitk_m4_n16_k1024",
                4usize,
                16usize,
                1024usize,
                VerifyInputSuite::PartialTileAndRingWrap,
            ),
        ] {
            if !cfg.stress && suite_tag != VerifyInputSuite::NormalRandom {
                continue;
            }
            let x = synth_bf16(m * k, TestInputSuite::NormalRandom, 1011 + k as u64);
            let w = synth_bf16(n * k, TestInputSuite::NormalRandom, 1012 + n as u64);
            let ref_y = ref_gemm_bf16(&x, &w, m, n, k);
            let bufs = vec![
                GuardedBufArg::input_bf16(&x),
                GuardedBufArg::input_bf16(&w),
                GuardedBufArg::output_bf16(m * n),
            ];
            let grid = match kind {
                ActiveBackendKind::Metal4 | ActiveBackendKind::Metal31 => {
                    if m == 1 {
                        [(n as u32).div_ceil(4), 1, 1]
                    } else if m <= 16 && n <= 512 && k >= 1024 {
                        [n as u32, m as u32, 1]
                    } else {
                        [(n as u32).div_ceil(32), (m as u32).div_ceil(16), 1]
                    }
                }
                ActiveBackendKind::Cuda => {
                    if m == 1 {
                        [(n as u32).div_ceil(4), 1, 1]
                    } else {
                        [(n as u32).div_ceil(16), (m as u32).div_ceil(16), 1]
                    }
                }
                ActiveBackendKind::Rocm => [(n as u32).div_ceil(64), (m as u32).div_ceil(64), 1],
                ActiveBackendKind::Vulkan | ActiveBackendKind::Cpu => {
                    [(n as u32).div_ceil(16), (m as u32).div_ceil(16), 1]
                }
            };
            let steps = vec![DispatchStep {
                symbol: "laminar_gemm_bf16",
                buf_indices: vec![0, 1, 2],
                scalars: vec![
                    ScalarArg::U32(m as u32),
                    ScalarArg::U32(n as u32),
                    ScalarArg::U32(k as u32),
                ],
                grid,
                block: [128, 1, 1],
            }];
            let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
            let contract = VerifyContract {
                max_abs_err: 0.25,
                max_rel_l2_err: 1.5e-2,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            };
            results.push(evaluate_output_contract(
                "laminar_gemm_bf16",
                case_name,
                suite_tag,
                &backend,
                OutputElemFormat::Bf16,
                &bf16_vec_to_f64(&ref_y),
                &out.run1[2],
                &out.run2[2],
                out.guard_corrupted,
                &contract,
            ));
        }
    }

    // 18. laminar_gemm_bf16_small_n (BM=2, BN=4, 8-SG K-reduction, including non-mult-of-4 k=131)
    if cfg.matches_kernel("laminar_gemm_bf16_small_n") {
        for (case_name, m, n, k, suite_tag) in [
            (
                "normal_m6_n12_k256",
                6usize,
                12usize,
                256usize,
                VerifyInputSuite::NormalRandom,
            ),
            (
                "partial_m5_n7_k131",
                5usize,
                7usize,
                131usize,
                VerifyInputSuite::PartialTileAndRingWrap,
            ),
        ] {
            if !cfg.stress && suite_tag != VerifyInputSuite::NormalRandom {
                continue;
            }
            let x = synth_bf16(m * k, TestInputSuite::NormalRandom, 1021 + k as u64);
            let w = synth_bf16(n * k, TestInputSuite::NormalRandom, 1022 + n as u64);
            let ref_y = ref_gemm_bf16(&x, &w, m, n, k);
            let bufs = vec![
                GuardedBufArg::input_bf16(&x),
                GuardedBufArg::input_bf16(&w),
                GuardedBufArg::output_bf16(m * n),
            ];
            let steps = vec![DispatchStep {
                symbol: "laminar_gemm_bf16_small_n",
                buf_indices: vec![0, 1, 2],
                scalars: vec![
                    ScalarArg::U32(m as u32),
                    ScalarArg::U32(n as u32),
                    ScalarArg::U32(k as u32),
                ],
                grid: [(n as u32).div_ceil(4), (m as u32).div_ceil(2), 1],
                block: [256, 1, 1],
            }];
            let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
            let contract = VerifyContract {
                max_abs_err: 0.2,
                max_rel_l2_err: 1.5e-2,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            };
            results.push(evaluate_output_contract(
                "laminar_gemm_bf16_small_n",
                case_name,
                suite_tag,
                &backend,
                OutputElemFormat::Bf16,
                &bf16_vec_to_f64(&ref_y),
                &out.run1[2],
                &out.run2[2],
                out.guard_corrupted,
                &contract,
            ));
        }
    }

    // 19. laminar_gemv_bf16 (cooperative 2-row/CTA 4-warp/row GEMV, M=1 & M=3, K aligned & tail)
    if cfg.matches_kernel("laminar_gemv_bf16") {
        for (case_name, m, n, k, suite_tag) in [
            (
                "m1_n35_k256",
                1usize,
                35usize,
                256usize,
                VerifyInputSuite::NormalRandom,
            ),
            (
                "m3_n17_k131_tail",
                3usize,
                17usize,
                131usize,
                VerifyInputSuite::PartialTileAndRingWrap,
            ),
        ] {
            if !cfg.stress && suite_tag != VerifyInputSuite::NormalRandom {
                continue;
            }
            let x = synth_bf16(m * k, TestInputSuite::NormalRandom, 1031 + k as u64);
            let w = synth_bf16(n * k, TestInputSuite::NormalRandom, 1032 + n as u64);
            let ref_y = ref_gemm_bf16(&x, &w, m, n, k);
            let bufs = vec![
                GuardedBufArg::input_bf16(&x),
                GuardedBufArg::input_bf16(&w),
                GuardedBufArg::output_bf16(m * n),
            ];
            let steps = vec![DispatchStep {
                symbol: "laminar_gemv_bf16",
                buf_indices: vec![0, 1, 2],
                scalars: vec![
                    ScalarArg::U32(m as u32),
                    ScalarArg::U32(n as u32),
                    ScalarArg::U32(k as u32),
                ],
                grid: [(n as u32).div_ceil(2), m as u32, 1],
                block: [256, 1, 1],
            }];
            let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
            let contract = VerifyContract {
                max_abs_err: 0.25,
                max_rel_l2_err: 1.5e-2,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            };
            results.push(evaluate_output_contract(
                "laminar_gemv_bf16",
                case_name,
                suite_tag,
                &backend,
                OutputElemFormat::Bf16,
                &bf16_vec_to_f64(&ref_y),
                &out.run1[2],
                &out.run2[2],
                out.guard_corrupted,
                &contract,
            ));
        }
    }

    // 20. laminar_lm_head_bf16_f32 (cooperative 2-row/CTA LM head -> FP32 with out_mul & softcap)
    if cfg.matches_kernel("laminar_lm_head_bf16_f32") {
        for (case_name, m, n, k, out_mul, softcap, suite_tag) in [
            (
                "m1_n67_k256_plain",
                1usize,
                67usize,
                256usize,
                1.0_f32,
                0.0_f32,
                VerifyInputSuite::NormalRandom,
            ),
            (
                "m3_n33_k131_softcap30",
                3usize,
                33usize,
                131usize,
                0.5_f32,
                30.0_f32,
                VerifyInputSuite::PartialTileAndRingWrap,
            ),
        ] {
            if !cfg.stress && suite_tag != VerifyInputSuite::NormalRandom {
                continue;
            }
            let x = synth_bf16(m * k, TestInputSuite::NormalRandom, 1041 + k as u64);
            let w = synth_bf16(n * k, TestInputSuite::NormalRandom, 1042 + n as u64);
            let mut ref_y = vec![0.0_f64; m * n];
            for r in 0..m {
                for c in 0..n {
                    let mut acc = 0.0_f64;
                    for kk in 0..k {
                        acc += f64::from(f32::from_bits(u32::from(x[r * k + kk]) << 16))
                            * f64::from(f32::from_bits(u32::from(w[c * k + kk]) << 16));
                    }
                    let mut v = acc * f64::from(out_mul);
                    if softcap > 0.0 {
                        let sc = f64::from(softcap);
                        v = sc * (v / sc).tanh();
                    }
                    ref_y[r * n + c] = v;
                }
            }
            let bufs = vec![
                GuardedBufArg::input_bf16(&x),
                GuardedBufArg::input_bf16(&w),
                GuardedBufArg::output_f32(m * n),
            ];
            let steps = vec![DispatchStep {
                symbol: "laminar_lm_head_bf16_f32",
                buf_indices: vec![0, 1, 2],
                scalars: vec![
                    ScalarArg::U32(m as u32),
                    ScalarArg::U32(n as u32),
                    ScalarArg::U32(k as u32),
                    ScalarArg::F32(out_mul),
                    ScalarArg::F32(softcap),
                ],
                grid: [(n as u32).div_ceil(2), m as u32, 1],
                block: [256, 1, 1],
            }];
            let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
            let contract = VerifyContract {
                max_abs_err: 2e-2,
                max_rel_l2_err: 2e-3,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            };
            results.push(evaluate_output_contract(
                "laminar_lm_head_bf16_f32",
                case_name,
                suite_tag,
                &backend,
                OutputElemFormat::F32,
                &ref_y,
                &out.run1[2],
                &out.run2[2],
                out.guard_corrupted,
                &contract,
            ));
        }
    }

    // 21. laminar_gemv_bf16_dual_act (fused gate+up+SwiGLU/GeGLU)
    if cfg.matches_kernel("laminar_gemv_bf16_dual_act") {
        for (case_name, m, n, k, act_kind, suite_tag) in [
            (
                "m1_n35_k256_swiglu",
                1usize,
                35usize,
                256usize,
                0u32,
                VerifyInputSuite::NormalRandom,
            ),
            (
                "m2_n19_k131_geglu_tail",
                2usize,
                19usize,
                131usize,
                1u32,
                VerifyInputSuite::PartialTileAndRingWrap,
            ),
        ] {
            if !cfg.stress && suite_tag != VerifyInputSuite::NormalRandom {
                continue;
            }
            let x = synth_bf16(m * k, TestInputSuite::NormalRandom, 1051 + k as u64);
            let wg = synth_bf16(n * k, TestInputSuite::NormalRandom, 1052 + n as u64);
            let wu = synth_bf16(n * k, TestInputSuite::NormalRandom, 1053 + n as u64);
            let mut ref_y = vec![0.0_f64; m * n];
            for r in 0..m {
                for c in 0..n {
                    let (mut ag, mut au) = (0.0_f64, 0.0_f64);
                    for kk in 0..k {
                        let xv = f64::from(f32::from_bits(u32::from(x[r * k + kk]) << 16));
                        ag += xv * f64::from(f32::from_bits(u32::from(wg[c * k + kk]) << 16));
                        au += xv * f64::from(f32::from_bits(u32::from(wu[c * k + kk]) << 16));
                    }
                    let act = if act_kind == 0 {
                        ag / (1.0 + (-ag).exp())
                    } else {
                        let inner = 0.797_884_560_802_865_4 * (ag + 0.044_715 * ag * ag * ag);
                        0.5 * ag * (1.0 + inner.tanh())
                    };
                    ref_y[r * n + c] = act * au;
                }
            }
            let bufs = vec![
                GuardedBufArg::input_bf16(&x),
                GuardedBufArg::input_bf16(&wg),
                GuardedBufArg::input_bf16(&wu),
                GuardedBufArg::output_bf16(m * n),
            ];
            let steps = vec![DispatchStep {
                symbol: "laminar_gemv_bf16_dual_act",
                buf_indices: vec![0, 1, 2, 3],
                scalars: vec![
                    ScalarArg::U32(m as u32),
                    ScalarArg::U32(n as u32),
                    ScalarArg::U32(k as u32),
                    ScalarArg::U32(act_kind),
                ],
                grid: [(n as u32).div_ceil(2), m as u32, 1],
                block: [256, 1, 1],
            }];
            let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
            let contract = VerifyContract {
                max_abs_err: 0.35,
                max_rel_l2_err: 2.0e-2,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            };
            results.push(evaluate_output_contract(
                "laminar_gemv_bf16_dual_act",
                case_name,
                suite_tag,
                &backend,
                OutputElemFormat::Bf16,
                &ref_y,
                &out.run1[3],
                &out.run2[3],
                out.guard_corrupted,
                &contract,
            ));
        }
    }

    // 22. laminar_gemv_bf16_qkv (fused 3-way Q/K/V + optional inline bias)
    if cfg.matches_kernel("laminar_gemv_bf16_qkv") {
        for (case_name, m, nq, nk, nv, k, has_bias, suite_tag) in [
            (
                "m1_q32_k16_v16_k256_nobias",
                1usize,
                32usize,
                16usize,
                16usize,
                256usize,
                0u32,
                VerifyInputSuite::NormalRandom,
            ),
            (
                "m2_q19_k11_v13_k131_bias_tail",
                2usize,
                19usize,
                11usize,
                13usize,
                131usize,
                1u32,
                VerifyInputSuite::PartialTileAndRingWrap,
            ),
        ] {
            if !cfg.stress && suite_tag != VerifyInputSuite::NormalRandom {
                continue;
            }
            let x = synth_bf16(m * k, TestInputSuite::NormalRandom, 1061 + k as u64);
            let wq = synth_bf16(nq * k, TestInputSuite::NormalRandom, 1062);
            let wk = synth_bf16(nk * k, TestInputSuite::NormalRandom, 1063);
            let wv = synth_bf16(nv * k, TestInputSuite::NormalRandom, 1064);
            let bq = synth_bf16(nq, TestInputSuite::NormalRandom, 1065);
            let bk = synth_bf16(nk, TestInputSuite::NormalRandom, 1066);
            let bv = synth_bf16(nv, TestInputSuite::NormalRandom, 1067);
            let ref_proj = |w: &[u16], b: &[u16], n: usize| -> Vec<f64> {
                let mut out_v = vec![0.0_f64; m * n];
                for r in 0..m {
                    for c in 0..n {
                        let mut acc = 0.0_f64;
                        for kk in 0..k {
                            acc += f64::from(f32::from_bits(u32::from(x[r * k + kk]) << 16))
                                * f64::from(f32::from_bits(u32::from(w[c * k + kk]) << 16));
                        }
                        if has_bias != 0 {
                            acc += f64::from(f32::from_bits(u32::from(b[c]) << 16));
                        }
                        out_v[r * n + c] = acc;
                    }
                }
                out_v
            };
            let ref_q = ref_proj(&wq, &bq, nq);
            let ref_k = ref_proj(&wk, &bk, nk);
            let ref_v = ref_proj(&wv, &bv, nv);
            let bufs = vec![
                GuardedBufArg::input_bf16(&x),
                GuardedBufArg::input_bf16(&wq),
                GuardedBufArg::input_bf16(&wk),
                GuardedBufArg::input_bf16(&wv),
                GuardedBufArg::input_bf16(&bq),
                GuardedBufArg::input_bf16(&bk),
                GuardedBufArg::input_bf16(&bv),
                GuardedBufArg::output_bf16(m * nq),
                GuardedBufArg::output_bf16(m * nk),
                GuardedBufArg::output_bf16(m * nv),
            ];
            let steps = vec![DispatchStep {
                symbol: "laminar_gemv_bf16_qkv",
                buf_indices: vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
                scalars: vec![
                    ScalarArg::U32(m as u32),
                    ScalarArg::U32(nq as u32),
                    ScalarArg::U32(nk as u32),
                    ScalarArg::U32(nv as u32),
                    ScalarArg::U32(k as u32),
                    ScalarArg::U32(has_bias),
                ],
                grid: [((nq + nk + nv) as u32).div_ceil(2), m as u32, 1],
                block: [256, 1, 1],
            }];
            let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
            let contract = VerifyContract {
                max_abs_err: 0.25,
                max_rel_l2_err: 1.5e-2,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            };
            for (suffix, ref_slice, got1, got2) in [
                ("q", &ref_q, &out.run1[7], &out.run2[7]),
                ("k", &ref_k, &out.run1[8], &out.run2[8]),
                ("v", &ref_v, &out.run1[9], &out.run2[9]),
            ] {
                results.push(evaluate_output_contract(
                    "laminar_gemv_bf16_qkv",
                    &format!("{case_name}_{suffix}"),
                    suite_tag,
                    &backend,
                    OutputElemFormat::Bf16,
                    ref_slice,
                    got1,
                    got2,
                    out.guard_corrupted,
                    &contract,
                ));
            }
        }
    }

    Ok(())
}
