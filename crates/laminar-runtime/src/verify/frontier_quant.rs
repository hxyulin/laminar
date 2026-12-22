//! Frontier top-k, quantizer, INT8 GEMV, and AbsVQ-8D MoE verification suite (cases 37..52).

use laminar_core::dsl::reference_eval::{
    bf16_to_f64, dequant_nvfp4_block16, f64_to_bf16, f64_to_f16, ref_dequant_absvq4d256_f64,
    ref_dequant_absvq8d16_f64, ref_dequant_absvq8d256_f64, ref_dequant_absvq4096_f64,
    ref_gemv_int8_rowwise_f32, ref_moe_absvq8d16_gate_up_swiglu,
    ref_moe_absvq8d16_gate_up_swiglu_csr, ref_moe_absvq8d16_w2_combine,
    ref_moe_absvq8d16_w2_combine_csr, ref_moe_absvq8d256_gate_up_swiglu,
    ref_moe_absvq8d256_gate_up_swiglu_csr, ref_moe_absvq8d256_w2_combine,
    ref_moe_absvq8d256_w2_combine_csr, ref_moe_csr_group_u32, ref_moe_qtip_v2_gate_up_swiglu_csr,
    ref_moe_qtip_v2_w2_combine_csr, ref_moe_t16_gate_up_swiglu_csr, ref_moe_t16_w2_combine_csr,
    ref_quant_nvfp4_to_absvq4d256, ref_quant_nvfp4_to_absvq8d16, ref_quant_nvfp4_to_absvq8d256,
    ref_quant_nvfp4_to_absvq4096, ref_quant_pack_nvfp4_b16_bf16, ref_sparse_kv_attn_sink_nvfp4,
    ref_topk_f32_i32,
};

use crate::parity::TestInputSuite;

use super::{
    ABSVQ_4D256_CB, ABSVQ_8D16_CB, ABSVQ_8D256_CB, ABSVQ_8D4096_CB, DispatchStep, GpuExecutor,
    GuardedBufArg, OutputElemFormat, ScalarArg, VerifyCaseResult, VerifyConfig, VerifyContract,
    VerifyInputSuite, evaluate_output_contract, f32_slice_to_bytes, synth_bf16,
};

/// Verifies frontier top-k, NVFP4 sparse attention, quantizers, INT8 GEMV, and AbsVQ-8D MoE operators (cases 37..52).
#[expect(
    clippy::too_many_lines,
    reason = "Verifies frontier top-k, quantizer, INT8 GEMV, and AbsVQ-8D MoE canonical operators (cases 37..52)."
)]
pub(super) fn verify_frontier_quant_suite(
    exec: &mut GpuExecutor,
    cfg: &VerifyConfig,
    results: &mut Vec<VerifyCaseResult>,
) -> anyhow::Result<()> {
    let guard = cfg.guard_canary_bytes;
    let backend = exec.label().to_owned();

    // 37. laminar_topk_f32_i32 (exact radix top-K + lowest-index ties + -inf/NaN + sparse pad)
    if cfg.matches_kernel("laminar_topk_f32_i32") {
        for &(case_name, n_rows, len, score_stride, top_k, index_offset, sparse) in &[
            (
                "rows2_len1536_k64_ties_nan",
                2usize,
                1536usize,
                1600usize,
                64usize,
                128i32,
                false,
            ),
            (
                "rows2_sparse_pad_neg1",
                2usize,
                48usize,
                64usize,
                32usize,
                0i32,
                true,
            ),
        ] {
            let mut scores = vec![f32::NEG_INFINITY; n_rows * score_stride];
            for r in 0..n_rows {
                for i in 0..len {
                    if sparse {
                        if i % 4 == 0 {
                            scores[r * score_stride + i] = ((i as f32) * 0.13 - (r as f32)).sin();
                        }
                    } else {
                        let v = if i % 29 == 0 {
                            f32::NEG_INFINITY
                        } else if i % 43 == 0 {
                            f32::NAN
                        } else if i % 17 == 0 {
                            // Deliberate boundary ties
                            2.5_f32
                        } else if i % 31 == 0 {
                            -0.0_f32
                        } else {
                            let h = ((r * 131 + i * 73 + 17) % 997) as f32;
                            (h - 500.0_f32) * 0.01_f32
                        };
                        scores[r * score_stride + i] = v;
                    }
                }
            }
            let expected_i32 =
                ref_topk_f32_i32(&scores, n_rows, len, score_stride, top_k, index_offset);
            let expected_u32_f64: Vec<f64> = expected_i32
                .iter()
                .map(|&v| f64::from(v.cast_unsigned()))
                .collect();
            let bufs = vec![
                GuardedBufArg::input_f32(&scores),
                GuardedBufArg::output_u32(n_rows * top_k),
            ];
            let steps = vec![DispatchStep {
                symbol: "laminar_topk_f32_i32",
                buf_indices: vec![0, 1],
                scalars: vec![
                    ScalarArg::U32(n_rows as u32),
                    ScalarArg::U32(len as u32),
                    ScalarArg::U32(score_stride as u32),
                    ScalarArg::U32(top_k as u32),
                    ScalarArg::U32(index_offset.cast_unsigned()),
                ],
                grid: [n_rows as u32, 1, 1],
                block: [256, 1, 1],
            }];
            let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
            results.push(evaluate_output_contract(
                "laminar_topk_f32_i32",
                case_name,
                VerifyInputSuite::PartialTileAndRingWrap,
                &backend,
                OutputElemFormat::U32,
                &expected_u32_f64,
                &out.run1[1],
                &out.run2[1],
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

    // 38. laminar_sparse_kv_attn_sink_nvfp4 (shared packed NVFP4 KV + attention sink + -1/OOB sentinel)
    if cfg.matches_kernel("laminar_sparse_kv_attn_sink_nvfp4") {
        struct SparseNvfp4Case {
            name: &'static str,
            n_tokens: usize,
            n_heads: usize,
            head_dim: usize,
            kv_len: usize,
            max_k: usize,
            topk_idxs: Vec<i32>,
        }
        let cases = [
            SparseNvfp4Case {
                name: "d512_k6_sink_masked",
                n_tokens: 2,
                n_heads: 4,
                head_dim: 512,
                kv_len: 12,
                max_k: 6,
                topk_idxs: vec![0, 3, 5, 7, 11, -1, 1, 2, 4, -1, 9, 10],
            },
            SparseNvfp4Case {
                name: "d576_k21_sink_4key_oob",
                n_tokens: 2,
                n_heads: 4,
                head_dim: 576,
                kv_len: 24,
                max_k: 21,
                topk_idxs: vec![
                    0, 3, 5, 7, 11, 13, 17, 19, 2, 4, 6, 8, 10, 12, 14, 16, 18, -1, 24, 21, 23,
                    // token 1
                    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, -1, 18, 25, 20, -2,
                ],
            },
            SparseNvfp4Case {
                name: "d576_zero_valid_out0",
                n_tokens: 2,
                n_heads: 4,
                head_dim: 576,
                kv_len: 16,
                max_k: 8,
                topk_idxs: vec![
                    -1, 16, -5, 99, -1, -1, 17, -1, // token 0: all invalid
                    -1, -1, 20, -3, 16, -1, -1, -1, // token 1: all invalid
                ],
            },
            SparseNvfp4Case {
                name: "d576_k0_out0",
                n_tokens: 2,
                n_heads: 4,
                head_dim: 576,
                kv_len: 16,
                max_k: 0,
                topk_idxs: vec![],
            },
            SparseNvfp4Case {
                name: "d128_k10_generic_b16",
                n_tokens: 2,
                n_heads: 4,
                head_dim: 128,
                kv_len: 16,
                max_k: 10,
                topk_idxs: vec![
                    0, 2, 4, -1, 8, 10, 12, 14, 15, 16, // token 0
                    1, 3, 5, 7, -1, 11, 13, 0, 9, -2, // token 1
                ],
            },
        ];
        for (case_idx, case) in cases.iter().enumerate() {
            let (case_name, n_tokens, n_heads, head_dim, kv_len, max_k, topk_idxs) = (
                case.name,
                case.n_tokens,
                case.n_heads,
                case.head_dim,
                case.kv_len,
                case.max_k,
                &case.topk_idxs,
            );
            let q = synth_bf16(
                n_tokens * n_heads * head_dim,
                TestInputSuite::NormalRandom,
                6210 + (case_idx as u64) * 10,
            );
            let kv_bf16 = synth_bf16(
                kv_len * head_dim,
                TestInputSuite::NormalRandom,
                6211 + (case_idx as u64) * 10,
            );
            let (kv_q, kv_s) = ref_quant_pack_nvfp4_b16_bf16(&kv_bf16, kv_len, head_dim);
            let topk_u32: Vec<u32> = if topk_idxs.is_empty() {
                vec![0u32]
            } else {
                topk_idxs.iter().map(|&v| v.cast_unsigned()).collect()
            };
            let attn_sink = vec![-0.25_f32, 0.5, -1.0, 0.125];
            let softmax_scale = 1.0_f32 / (head_dim as f32).sqrt();
            let expected: Vec<f64> = ref_sparse_kv_attn_sink_nvfp4(
                &q,
                &kv_q,
                &kv_s,
                topk_idxs,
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
                GuardedBufArg::input_u8(kv_q),
                GuardedBufArg::input_u8(kv_s),
                GuardedBufArg::input_u32(&topk_u32),
                GuardedBufArg::input_f32(&attn_sink),
                GuardedBufArg::output_bf16(n_tokens * n_heads * head_dim),
            ];
            let steps = vec![DispatchStep {
                symbol: "laminar_sparse_kv_attn_sink_nvfp4",
                buf_indices: vec![0, 1, 2, 3, 4, 5],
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
                "laminar_sparse_kv_attn_sink_nvfp4",
                case_name,
                VerifyInputSuite::NormalRandom,
                &backend,
                OutputElemFormat::Bf16,
                &expected,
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
    }

    // 39. laminar_quant_pack_nvfp4_b16_bf16 (block-16 E2M1 + E4M3 with 6*2^-9 floor)
    if cfg.matches_kernel("laminar_quant_pack_nvfp4_b16_bf16") {
        let (n_rows, dim) = (4usize, 512usize);
        let mut src = synth_bf16(n_rows * dim, TestInputSuite::NormalRandom, 6215);
        // Zero out one block to verify the 6*2^-9 amax floor cleanly.
        for slot in src.iter_mut().take(16) {
            *slot = f64_to_bf16(0.0);
        }
        let (ref_q, ref_s) = ref_quant_pack_nvfp4_b16_bf16(&src, n_rows, dim);
        let bufs = vec![
            GuardedBufArg::input_bf16(&src),
            GuardedBufArg::output_u8(n_rows * (dim / 2)),
            GuardedBufArg::output_u8(n_rows * (dim / 16)),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_quant_pack_nvfp4_b16_bf16",
            buf_indices: vec![0, 1, 2],
            scalars: vec![ScalarArg::U32(n_rows as u32), ScalarArg::U32(dim as u32)],
            grid: [n_rows as u32, 1, 1],
            block: [64, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        let decode_packed = |q_b: &[u8], s_b: &[u8]| -> Vec<f64> {
            let n_blk = dim / 16;
            let mut vals = Vec::with_capacity(n_rows * dim);
            for r in 0..n_rows {
                for b in 0..n_blk {
                    vals.extend_from_slice(&dequant_nvfp4_block16(
                        &q_b[r * (dim / 2) + b * 8..r * (dim / 2) + (b + 1) * 8],
                        s_b[r * n_blk + b],
                        1.0,
                    ));
                }
            }
            vals
        };
        let ref_deq = decode_packed(&ref_q, &ref_s);
        let g1_deq: Vec<f32> = decode_packed(&out.run1[1], &out.run1[2])
            .into_iter()
            .map(|v| v as f32)
            .collect();
        let g2_deq: Vec<f32> = decode_packed(&out.run2[1], &out.run2[2])
            .into_iter()
            .map(|v| v as f32)
            .collect();
        let exact_det = out.run1[1] == out.run2[1] && out.run1[2] == out.run2[2];
        let mut r = evaluate_output_contract(
            "laminar_quant_pack_nvfp4_b16_bf16",
            "rows4_d512_floor",
            VerifyInputSuite::NormalRandom,
            &backend,
            OutputElemFormat::F32,
            &ref_deq,
            &f32_slice_to_bytes(&g1_deq),
            &f32_slice_to_bytes(&g2_deq),
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: 0.05,
                max_rel_l2_err: 1e-2,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        );
        if !exact_det {
            r.deterministic = false;
            r.passed = false;
            r.failure_reason = Some("nondeterministic packed nvfp4 bytes".to_owned());
        }
        results.push(r);
    }

    // 40. laminar_gemv_int8_rowwise_f32 (16-aligned T_TILE=4 + softcap AND unaligned tail)
    if cfg.matches_kernel("laminar_gemv_int8_rowwise_f32") {
        for &(case_name, m, n, k, out_mul, softcap) in &[
            ("m1_n37_k1040", 1usize, 37usize, 1040usize, 1.0_f32, 0.0_f32),
            (
                "m6_n32_k256_softcap",
                6usize,
                32usize,
                256usize,
                0.5_f32,
                30.0_f32,
            ),
            (
                "m2_n17_k130_tail",
                2usize,
                17usize,
                130usize,
                1.0_f32,
                0.0_f32,
            ),
        ] {
            let x = synth_bf16(m * k, TestInputSuite::NormalRandom, 6220 + k as u64);
            let weights_i8: Vec<i8> = (0..n * k)
                .map(|i| {
                    let raw = ((i.wrapping_mul(37).wrapping_add(11)) % 255) as u8;
                    i8::try_from(i16::from(raw) - 127).unwrap_or(0)
                })
                .collect();
            let weights_bytes: Vec<u8> = weights_i8.iter().map(|&v| v.cast_unsigned()).collect();
            let w_scale: Vec<f32> = (0..n)
                .map(|i| 0.008_f32 + 0.003_f32 * ((i % 7) as f32))
                .collect();
            let expected: Vec<f64> = ref_gemv_int8_rowwise_f32(
                &x,
                &weights_i8,
                &w_scale,
                m,
                n,
                k,
                f64::from(out_mul),
                f64::from(softcap),
            )
            .into_iter()
            .map(f64::from)
            .collect();
            let bufs = vec![
                GuardedBufArg::input_bf16(&x),
                GuardedBufArg::input_u8(weights_bytes),
                GuardedBufArg::input_f32(&w_scale),
                GuardedBufArg::output_f32(m * n),
            ];
            let steps = vec![DispatchStep {
                symbol: "laminar_gemv_int8_rowwise_f32",
                buf_indices: vec![0, 1, 2, 3],
                scalars: vec![
                    ScalarArg::U32(m as u32),
                    ScalarArg::U32(n as u32),
                    ScalarArg::U32(k as u32),
                    ScalarArg::F32(out_mul),
                    ScalarArg::F32(softcap),
                ],
                grid: [(n as u32).div_ceil(4), (m as u32).div_ceil(4), 1],
                block: [128, 1, 1],
            }];
            let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
            results.push(evaluate_output_contract(
                "laminar_gemv_int8_rowwise_f32",
                case_name,
                VerifyInputSuite::PartialTileAndRingWrap,
                &backend,
                OutputElemFormat::F32,
                &expected,
                &out.run1[3],
                &out.run2[3],
                out.guard_corrupted,
                &VerifyContract {
                    max_abs_err: 2e-3,
                    max_rel_l2_err: 1e-3,
                    guard_canary_bytes: guard,
                    ..VerifyContract::default()
                },
            ));
        }
    }

    let build_synth_absvq4d256_cb = || -> Vec<u8> { ABSVQ_4D256_CB.to_vec() };
    let build_synth_absvq4096_cb = || -> Vec<u8> { ABSVQ_8D4096_CB.to_vec() };
    let bytes_to_u16_vec = |b: &[u8]| -> Vec<u16> {
        b.as_chunks::<2>()
            .0
            .iter()
            .map(|&c| u16::from_le_bytes(c))
            .collect()
    };
    let compute_sqnr_db = |orig: &[f64], recon: &[f64]| -> f64 {
        let mut sig = 0.0_f64;
        let mut err = 0.0_f64;
        for (&a, &b) in orig.iter().zip(recon) {
            sig += a * a;
            let d = a - b;
            err += d * d;
        }
        10.0 * (sig / err.max(1e-30)).log10()
    };

    // 41. laminar_quant_nvfp4_to_absvq4d256 (H_256 FWHT + GRID=9, CD=2 + SQNR > 16 dB)
    if cfg.matches_kernel("laminar_quant_nvfp4_to_absvq4d256") {
        let (rows, k, rows_per_expert, group_shift) = (8usize, 512usize, 4usize, 7usize);
        let n_chunks = k / 256;
        let row_scales = k >> group_shift;
        // Build realistic Gaussian-distributed NVFP4 weights (matching absvq.rs SQNR benchmark)
        let mut st = 0x243f_6a88_85a3_08d3_u64;
        let mut next_gauss = || -> f64 {
            let mut sum = 0.0_f64;
            for _ in 0..12 {
                st ^= st << 13;
                st ^= st >> 7;
                st ^= st << 17;
                sum += ((st >> 40) as f64) * (1.0 / 16_777_216.0);
            }
            sum - 6.0
        };
        let mut src_bf16 = Vec::with_capacity(rows * k);
        for _ in 0..(rows * k) {
            src_bf16.push(f64_to_bf16(next_gauss()));
        }
        let (w_q, w_s) = ref_quant_pack_nvfp4_b16_bf16(&src_bf16, rows, k);
        let gs2 = vec![1.0_f32, 0.75_f32];
        let cb_u8 = build_synth_absvq4d256_cb();
        let (ref_codes, ref_scales) = ref_quant_nvfp4_to_absvq4d256(
            &w_q,
            &w_s,
            &gs2,
            &cb_u8,
            rows,
            k,
            rows_per_expert,
            group_shift as u32,
        );
        let ref_recon = ref_dequant_absvq4d256_f64(
            &ref_codes,
            &ref_scales,
            &cb_u8,
            rows,
            k,
            group_shift as u32,
        );
        // Compute original dequantized NVFP4 matrix for SQNR check
        let mut orig_nvfp4 = Vec::with_capacity(rows * k);
        for r in 0..rows {
            let gs = f64::from(gs2[r / rows_per_expert]);
            for b in 0..(k / 16) {
                orig_nvfp4.extend_from_slice(&dequant_nvfp4_block16(
                    &w_q[r * (k / 2) + b * 8..r * (k / 2) + (b + 1) * 8],
                    w_s[r * (k / 16) + b],
                    gs,
                ));
            }
        }
        let bufs = vec![
            GuardedBufArg::input_u8(w_q),
            GuardedBufArg::input_u8(w_s),
            GuardedBufArg::input_f32(&gs2),
            GuardedBufArg::input_u8(cb_u8.clone()),
            GuardedBufArg::output_u8(rows * n_chunks * 96),
            GuardedBufArg::output_u8(rows * row_scales * 2),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_quant_nvfp4_to_absvq4d256",
            buf_indices: vec![0, 1, 2, 3, 4, 5],
            scalars: vec![
                ScalarArg::U32(rows as u32),
                ScalarArg::U32(k as u32),
                ScalarArg::U32(rows_per_expert as u32),
                ScalarArg::U32(group_shift as u32),
            ],
            grid: [((rows * n_chunks) as u32).div_ceil(4), 1, 1],
            block: [128, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        let g1_scales = bytes_to_u16_vec(&out.run1[5]);
        let g2_scales = bytes_to_u16_vec(&out.run2[5]);
        let g1_recon_f64 = ref_dequant_absvq4d256_f64(
            &out.run1[4],
            &g1_scales,
            &cb_u8,
            rows,
            k,
            group_shift as u32,
        );
        let g2_recon_f64 = ref_dequant_absvq4d256_f64(
            &out.run2[4],
            &g2_scales,
            &cb_u8,
            rows,
            k,
            group_shift as u32,
        );
        let sqnr_gpu = compute_sqnr_db(&orig_nvfp4, &g1_recon_f64);
        let sqnr_ref = compute_sqnr_db(&orig_nvfp4, &ref_recon);
        let g1_f32: Vec<f32> = g1_recon_f64.iter().map(|&v| v as f32).collect();
        let g2_f32: Vec<f32> = g2_recon_f64.iter().map(|&v| v as f32).collect();
        let exact_det = out.run1[4] == out.run2[4] && out.run1[5] == out.run2[5];
        let mut r = evaluate_output_contract(
            "laminar_quant_nvfp4_to_absvq4d256",
            "rows4_k512_g128_sqnr",
            VerifyInputSuite::NormalRandom,
            &backend,
            OutputElemFormat::F32,
            &ref_recon,
            &f32_slice_to_bytes(&g1_f32),
            &f32_slice_to_bytes(&g2_f32),
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: 0.35,
                max_rel_l2_err: 3e-2,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        );
        if !exact_det {
            r.deterministic = false;
            r.passed = false;
            r.failure_reason = Some("nondeterministic absvq4d256 quant output".to_owned());
        } else if sqnr_gpu < 16.0 || (sqnr_gpu - sqnr_ref).abs() > 0.25 {
            r.passed = false;
            r.failure_reason = Some(format!(
                "AbsVQ-4D-256 SQNR check failed: gpu={sqnr_gpu:.2} dB, ref={sqnr_ref:.2} dB (need >16.0 dB)"
            ));
        }
        results.push(r);
    }

    // 42. laminar_quant_nvfp4_to_absvq4096 (H_256 FWHT + GRID=9, CD=2 + SQNR > 13 dB)
    if cfg.matches_kernel("laminar_quant_nvfp4_to_absvq4096") {
        let (rows, k, rows_per_expert, group_shift) = (2usize, 512usize, 1usize, 7usize);
        let n_chunks = k / 256;
        let row_scales = k >> group_shift;
        let src_bf16 = synth_bf16(rows * k, TestInputSuite::NormalRandom, 6235);
        let (w_q, w_s) = ref_quant_pack_nvfp4_b16_bf16(&src_bf16, rows, k);
        let gs2 = vec![1.0_f32, 0.8_f32];
        let cb_u8 = build_synth_absvq4096_cb();
        let (ref_codes, ref_scales) = ref_quant_nvfp4_to_absvq4096(
            &w_q,
            &w_s,
            &gs2,
            &cb_u8,
            rows,
            k,
            rows_per_expert,
            group_shift as u32,
        );
        let ref_recon =
            ref_dequant_absvq4096_f64(&ref_codes, &ref_scales, &cb_u8, rows, k, group_shift as u32);
        let mut orig_nvfp4 = Vec::with_capacity(rows * k);
        for r in 0..rows {
            let gs = f64::from(gs2[r / rows_per_expert]);
            for b in 0..(k / 16) {
                orig_nvfp4.extend_from_slice(&dequant_nvfp4_block16(
                    &w_q[r * (k / 2) + b * 8..r * (k / 2) + (b + 1) * 8],
                    w_s[r * (k / 16) + b],
                    gs,
                ));
            }
        }
        let bufs = vec![
            GuardedBufArg::input_u8(w_q),
            GuardedBufArg::input_u8(w_s),
            GuardedBufArg::input_f32(&gs2),
            GuardedBufArg::input_u8(cb_u8.clone()),
            GuardedBufArg::output_u8(rows * n_chunks * 80),
            GuardedBufArg::output_u8(rows * row_scales * 2),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_quant_nvfp4_to_absvq4096",
            buf_indices: vec![0, 1, 2, 3, 4, 5],
            scalars: vec![
                ScalarArg::U32(rows as u32),
                ScalarArg::U32(k as u32),
                ScalarArg::U32(rows_per_expert as u32),
                ScalarArg::U32(group_shift as u32),
            ],
            grid: [((rows * n_chunks) as u32).div_ceil(4), 1, 1],
            block: [128, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        let g1_scales = bytes_to_u16_vec(&out.run1[5]);
        let g2_scales = bytes_to_u16_vec(&out.run2[5]);
        let g1_recon_f64 = ref_dequant_absvq4096_f64(
            &out.run1[4],
            &g1_scales,
            &cb_u8,
            rows,
            k,
            group_shift as u32,
        );
        let g2_recon_f64 = ref_dequant_absvq4096_f64(
            &out.run2[4],
            &g2_scales,
            &cb_u8,
            rows,
            k,
            group_shift as u32,
        );
        let sqnr_gpu = compute_sqnr_db(&orig_nvfp4, &g1_recon_f64);
        let sqnr_ref = compute_sqnr_db(&orig_nvfp4, &ref_recon);
        let g1_f32: Vec<f32> = g1_recon_f64.iter().map(|&v| v as f32).collect();
        let g2_f32: Vec<f32> = g2_recon_f64.iter().map(|&v| v as f32).collect();
        let exact_det = out.run1[4] == out.run2[4] && out.run1[5] == out.run2[5];
        let mut r = evaluate_output_contract(
            "laminar_quant_nvfp4_to_absvq4096",
            "rows2_k512_g128_sqnr",
            VerifyInputSuite::NormalRandom,
            &backend,
            OutputElemFormat::F32,
            &ref_recon,
            &f32_slice_to_bytes(&g1_f32),
            &f32_slice_to_bytes(&g2_f32),
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: 0.45,
                max_rel_l2_err: 4e-2,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        );
        if !exact_det {
            r.deterministic = false;
            r.passed = false;
            r.failure_reason = Some("nondeterministic absvq4096 quant output".to_owned());
        } else if sqnr_gpu < 13.0 || (sqnr_gpu - sqnr_ref).abs() > 0.25 {
            r.passed = false;
            r.failure_reason = Some(format!(
                "AbsVQ-8D-4096 SQNR check failed: gpu={sqnr_gpu:.2} dB, ref={sqnr_ref:.2} dB (need >13.0 dB)"
            ));
        }
        results.push(r);
    }

    // 43. laminar_quant_nvfp4_to_absvq8d256 (H_256 FWHT + GRID=9, CD=2 + SQNR > 9.5 dB, g256)
    if cfg.matches_kernel("laminar_quant_nvfp4_to_absvq8d256") {
        let (rows, k, rows_per_expert, group_shift) = (4usize, 512usize, 2usize, 8usize);
        let n_chunks = k / 256;
        let row_scales = k >> group_shift;
        let src_bf16 = synth_bf16(rows * k, TestInputSuite::NormalRandom, 6236);
        let (w_q, w_s) = ref_quant_pack_nvfp4_b16_bf16(&src_bf16, rows, k);
        let gs2 = vec![1.0_f32, 0.85_f32];
        let cb_u8 = ABSVQ_8D256_CB.to_vec();
        let (ref_codes, ref_scales) = ref_quant_nvfp4_to_absvq8d256(
            &w_q,
            &w_s,
            &gs2,
            &cb_u8,
            rows,
            k,
            rows_per_expert,
            group_shift as u32,
        );
        let ref_recon = ref_dequant_absvq8d256_f64(
            &ref_codes,
            &ref_scales,
            &cb_u8,
            rows,
            k,
            group_shift as u32,
        );
        let mut orig_nvfp4 = Vec::with_capacity(rows * k);
        for r in 0..rows {
            let gs = f64::from(gs2[r / rows_per_expert]);
            for b in 0..(k / 16) {
                orig_nvfp4.extend_from_slice(&dequant_nvfp4_block16(
                    &w_q[r * (k / 2) + b * 8..r * (k / 2) + (b + 1) * 8],
                    w_s[r * (k / 16) + b],
                    gs,
                ));
            }
        }
        let bufs = vec![
            GuardedBufArg::input_u8(w_q),
            GuardedBufArg::input_u8(w_s),
            GuardedBufArg::input_f32(&gs2),
            GuardedBufArg::input_u8(cb_u8.clone()),
            GuardedBufArg::output_u8(rows * n_chunks * 64),
            GuardedBufArg::output_u8(rows * row_scales * 2),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_quant_nvfp4_to_absvq8d256",
            buf_indices: vec![0, 1, 2, 3, 4, 5],
            scalars: vec![
                ScalarArg::U32(rows as u32),
                ScalarArg::U32(k as u32),
                ScalarArg::U32(rows_per_expert as u32),
                ScalarArg::U32(group_shift as u32),
            ],
            grid: [((rows * n_chunks) as u32).div_ceil(4), 1, 1],
            block: [128, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        let g1_scales = bytes_to_u16_vec(&out.run1[5]);
        let g2_scales = bytes_to_u16_vec(&out.run2[5]);
        let g1_recon_f64 = ref_dequant_absvq8d256_f64(
            &out.run1[4],
            &g1_scales,
            &cb_u8,
            rows,
            k,
            group_shift as u32,
        );
        let g2_recon_f64 = ref_dequant_absvq8d256_f64(
            &out.run2[4],
            &g2_scales,
            &cb_u8,
            rows,
            k,
            group_shift as u32,
        );
        let sqnr_gpu = compute_sqnr_db(&orig_nvfp4, &g1_recon_f64);
        let sqnr_ref = compute_sqnr_db(&orig_nvfp4, &ref_recon);
        let g1_f32: Vec<f32> = g1_recon_f64.iter().map(|&v| v as f32).collect();
        let g2_f32: Vec<f32> = g2_recon_f64.iter().map(|&v| v as f32).collect();
        let exact_det = out.run1[4] == out.run2[4] && out.run1[5] == out.run2[5];
        let mut r = evaluate_output_contract(
            "laminar_quant_nvfp4_to_absvq8d256",
            "rows4_k512_g256_sqnr",
            VerifyInputSuite::NormalRandom,
            &backend,
            OutputElemFormat::F32,
            &ref_recon,
            &f32_slice_to_bytes(&g1_f32),
            &f32_slice_to_bytes(&g2_f32),
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: 0.45,
                max_rel_l2_err: 5e-2,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        );
        if !exact_det {
            r.deterministic = false;
            r.passed = false;
            r.failure_reason = Some("nondeterministic absvq8d256 quant output".to_owned());
        } else if sqnr_gpu < 9.5 || (sqnr_gpu - sqnr_ref).abs() > 0.25 {
            r.passed = false;
            r.failure_reason = Some(format!(
                "AbsVQ-8D-256 SQNR check failed: gpu={sqnr_gpu:.2} dB, ref={sqnr_ref:.2} dB (need >9.5 dB)"
            ));
        }
        results.push(r);
    }

    // 44. laminar_quant_nvfp4_to_absvq8d16 (H_256 FWHT + GRID=9, CD=2 + SQNR > 6.5 dB, g256)
    if cfg.matches_kernel("laminar_quant_nvfp4_to_absvq8d16") {
        let (rows, k, rows_per_expert, group_shift) = (4usize, 512usize, 2usize, 8usize);
        let n_chunks = k / 256;
        let row_scales = k >> group_shift;
        let src_bf16 = synth_bf16(rows * k, TestInputSuite::NormalRandom, 6237);
        let (w_q, w_s) = ref_quant_pack_nvfp4_b16_bf16(&src_bf16, rows, k);
        let gs2 = vec![1.0_f32, 0.9_f32];
        let cb_u8 = ABSVQ_8D16_CB.to_vec();
        let (ref_codes, ref_scales) = ref_quant_nvfp4_to_absvq8d16(
            &w_q,
            &w_s,
            &gs2,
            &cb_u8,
            rows,
            k,
            rows_per_expert,
            group_shift as u32,
        );
        let ref_recon =
            ref_dequant_absvq8d16_f64(&ref_codes, &ref_scales, &cb_u8, rows, k, group_shift as u32);
        let mut orig_nvfp4 = Vec::with_capacity(rows * k);
        for r in 0..rows {
            let gs = f64::from(gs2[r / rows_per_expert]);
            for b in 0..(k / 16) {
                orig_nvfp4.extend_from_slice(&dequant_nvfp4_block16(
                    &w_q[r * (k / 2) + b * 8..r * (k / 2) + (b + 1) * 8],
                    w_s[r * (k / 16) + b],
                    gs,
                ));
            }
        }
        let bufs = vec![
            GuardedBufArg::input_u8(w_q),
            GuardedBufArg::input_u8(w_s),
            GuardedBufArg::input_f32(&gs2),
            GuardedBufArg::input_u8(cb_u8.clone()),
            GuardedBufArg::output_u8(rows * n_chunks * 48),
            GuardedBufArg::output_u8(rows * row_scales * 2),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_quant_nvfp4_to_absvq8d16",
            buf_indices: vec![0, 1, 2, 3, 4, 5],
            scalars: vec![
                ScalarArg::U32(rows as u32),
                ScalarArg::U32(k as u32),
                ScalarArg::U32(rows_per_expert as u32),
                ScalarArg::U32(group_shift as u32),
            ],
            grid: [((rows * n_chunks) as u32).div_ceil(4), 1, 1],
            block: [128, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        let g1_scales = bytes_to_u16_vec(&out.run1[5]);
        let g2_scales = bytes_to_u16_vec(&out.run2[5]);
        let g1_recon_f64 = ref_dequant_absvq8d16_f64(
            &out.run1[4],
            &g1_scales,
            &cb_u8,
            rows,
            k,
            group_shift as u32,
        );
        let g2_recon_f64 = ref_dequant_absvq8d16_f64(
            &out.run2[4],
            &g2_scales,
            &cb_u8,
            rows,
            k,
            group_shift as u32,
        );
        let sqnr_gpu = compute_sqnr_db(&orig_nvfp4, &g1_recon_f64);
        let sqnr_ref = compute_sqnr_db(&orig_nvfp4, &ref_recon);
        let g1_f32: Vec<f32> = g1_recon_f64.iter().map(|&v| v as f32).collect();
        let g2_f32: Vec<f32> = g2_recon_f64.iter().map(|&v| v as f32).collect();
        let exact_det = out.run1[4] == out.run2[4] && out.run1[5] == out.run2[5];
        let mut r = evaluate_output_contract(
            "laminar_quant_nvfp4_to_absvq8d16",
            "rows4_k512_g256_sqnr",
            VerifyInputSuite::NormalRandom,
            &backend,
            OutputElemFormat::F32,
            &ref_recon,
            &f32_slice_to_bytes(&g1_f32),
            &f32_slice_to_bytes(&g2_f32),
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: 0.50,
                max_rel_l2_err: 5e-2,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        );
        if !exact_det {
            r.deterministic = false;
            r.passed = false;
            r.failure_reason = Some("nondeterministic absvq8d16 quant output".to_owned());
        } else if sqnr_gpu < 6.5 || (sqnr_gpu - sqnr_ref).abs() > 0.25 {
            r.passed = false;
            r.failure_reason = Some(format!(
                "AbsVQ-8D-16 SQNR check failed: gpu={sqnr_gpu:.2} dB, ref={sqnr_ref:.2} dB (need >6.5 dB)"
            ));
        }
        results.push(r);
    }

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

    // 45-52. Canonical AbsVQ-8D-256 (64 B/chunk) & AbsVQ-8D-16 (48 B/chunk) MoE kernels
    // (non-CSR & CSR Gate+Up+SwiGLU and W2+Combine, round-trip encoded via ref_quant_nvfp4_to_absvq8d{256,16}
    //  using the real ABSVQ_8D256_CB / ABSVQ_8D16_CB codebooks across g128/g256, multi-burst chunks,
    //  partial-CTA N=13/D=13, >12 chunk streaming fallback, and CSR pre_rotated=0/1).
    for &(is_8d16, gu_sym, w2_sym, gu_csr_sym, w2_csr_sym) in &[
        (
            false,
            "laminar_moe_absvq8d256_gate_up_swiglu",
            "laminar_moe_absvq8d256_w2_combine",
            "laminar_moe_absvq8d256_gate_up_swiglu_csr",
            "laminar_moe_absvq8d256_w2_combine_csr",
        ),
        (
            true,
            "laminar_moe_absvq8d16_gate_up_swiglu",
            "laminar_moe_absvq8d16_w2_combine",
            "laminar_moe_absvq8d16_gate_up_swiglu_csr",
            "laminar_moe_absvq8d16_w2_combine_csr",
        ),
    ] {
        let cb_u8: Vec<u8> = if is_8d16 {
            ABSVQ_8D16_CB.to_vec()
        } else {
            ABSVQ_8D256_CB.to_vec()
        };
        let u16_to_bytes =
            |s: &[u16]| -> Vec<u8> { s.iter().flat_map(|v| v.to_le_bytes()).collect() };
        let synth_nvfp4_and_encode = |rows: usize,
                                      k: usize,
                                      rpe: usize,
                                      group_shift: u32,
                                      seed: u64|
         -> (Vec<u8>, Vec<u16>) {
            let mut st = seed;
            let mut next_u8 = || -> u8 {
                st ^= st << 13;
                st ^= st >> 7;
                st ^= st << 17;
                (st & 0xFF) as u8
            };
            let w_q: Vec<u8> = (0..rows * (k / 2)).map(|_| next_u8()).collect();
            let w_s: Vec<u8> = (0..rows * (k / 16))
                .map(|i| 0x20u8 + ((i * 7 + (next_u8() as usize)) % 24) as u8)
                .collect();
            let n_exp = rows.div_ceil(rpe).max(1);
            let gs2: Vec<f32> = (0..n_exp).map(|e| 0.08 + 0.015 * (e as f32)).collect();
            if is_8d16 {
                ref_quant_nvfp4_to_absvq8d16(&w_q, &w_s, &gs2, &cb_u8, rows, k, rpe, group_shift)
            } else {
                ref_quant_nvfp4_to_absvq8d256(&w_q, &w_s, &gs2, &cb_u8, rows, k, rpe, group_shift)
            }
        };

        // Non-CSR Gate+Up+SwiGLU: unclamped, clamped, multi-burst 9 chunks (2304), 11 chunks (2816) + partial CTA
        if cfg.matches_kernel(gu_sym) {
            for &(case_name, hidden_dim, inter_dim, group_shift, swiglu_limit) in &[
                ("h256_g128_unclamped", 256usize, 12usize, 7usize, 0.0_f32),
                ("h256_g256_clamped7", 256usize, 12usize, 8usize, 7.0_f32),
                (
                    "h2304_n13_g256_clamped7",
                    2304usize,
                    13usize,
                    8usize,
                    7.0_f32,
                ),
                (
                    "h2816_n13_g128_clamped7",
                    2816usize,
                    13usize,
                    7usize,
                    7.0_f32,
                ),
            ] {
                let (num_tokens, num_experts, topk) = (2usize, 4usize, 2usize);
                let x = synth_bf16(num_tokens * hidden_dim, TestInputSuite::NormalRandom, 7101);
                let topk_ids = vec![1u32, 3, 2, 0];
                let (w_gate_q, w_gate_s) = synth_nvfp4_and_encode(
                    num_experts * inter_dim,
                    hidden_dim,
                    inter_dim,
                    group_shift as u32,
                    0xA511_u64.wrapping_add(hidden_dim as u64),
                );
                let (w_up_q, w_up_s) = synth_nvfp4_and_encode(
                    num_experts * inter_dim,
                    hidden_dim,
                    inter_dim,
                    group_shift as u32,
                    0xB723_u64.wrapping_add(hidden_dim as u64),
                );
                let expected: Vec<f64> = if is_8d16 {
                    ref_moe_absvq8d16_gate_up_swiglu(
                        &x,
                        &topk_ids,
                        &w_gate_q,
                        &w_gate_s,
                        &w_up_q,
                        &w_up_s,
                        &cb_u8,
                        num_tokens,
                        topk,
                        hidden_dim,
                        inter_dim,
                        group_shift,
                        f64::from(swiglu_limit),
                    )
                } else {
                    ref_moe_absvq8d256_gate_up_swiglu(
                        &x,
                        &topk_ids,
                        &w_gate_q,
                        &w_gate_s,
                        &w_up_q,
                        &w_up_s,
                        &cb_u8,
                        num_tokens,
                        topk,
                        hidden_dim,
                        inter_dim,
                        group_shift,
                        f64::from(swiglu_limit),
                    )
                }
                .into_iter()
                .map(bf16_to_f64)
                .collect();
                let bufs = vec![
                    GuardedBufArg::input_bf16(&x),
                    GuardedBufArg::input_u32(&topk_ids),
                    GuardedBufArg::input_u8(w_gate_q),
                    GuardedBufArg::input_u8(u16_to_bytes(&w_gate_s)),
                    GuardedBufArg::input_u8(w_up_q),
                    GuardedBufArg::input_u8(u16_to_bytes(&w_up_s)),
                    GuardedBufArg::input_u8(cb_u8.clone()),
                    GuardedBufArg::output_bf16(num_tokens * topk * inter_dim),
                ];
                let steps = vec![DispatchStep {
                    symbol: gu_sym,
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
                    gu_sym,
                    case_name,
                    VerifyInputSuite::NormalRandom,
                    &backend,
                    OutputElemFormat::Bf16,
                    &expected,
                    &out.run1[7],
                    &out.run2[7],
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

        // Non-CSR W2+Combine: 1-chunk, 9-chunk (<=12 SMEM cache), 13-chunk (>12 streaming fallback)
        if cfg.matches_kernel(w2_sym) {
            for &(case_name, latent_dim, hidden_dim, group_shift) in &[
                ("h256_d12_g128", 12usize, 256usize, 7usize),
                ("h2304_d13_g256", 13usize, 2304usize, 8usize),
                ("h3328_d13_g256", 13usize, 3328usize, 8usize),
            ] {
                let (num_tokens, num_experts, topk) = (2usize, 4usize, 2usize);
                let eh = synth_bf16(
                    num_tokens * topk * hidden_dim,
                    TestInputSuite::NormalRandom,
                    7105,
                );
                let topk_ids = vec![2u32, 0, 3, 1];
                let topk_weights = vec![0.6_f32, 0.4, 0.35, 0.65];
                let (w2_q, w2_s) = synth_nvfp4_and_encode(
                    num_experts * latent_dim,
                    hidden_dim,
                    latent_dim,
                    group_shift as u32,
                    0xC937_u64.wrapping_add(hidden_dim as u64),
                );
                let expected: Vec<f64> = if is_8d16 {
                    ref_moe_absvq8d16_w2_combine(
                        &eh,
                        &topk_ids,
                        &topk_weights,
                        &w2_q,
                        &w2_s,
                        &cb_u8,
                        num_tokens,
                        topk,
                        latent_dim,
                        hidden_dim,
                        group_shift,
                    )
                } else {
                    ref_moe_absvq8d256_w2_combine(
                        &eh,
                        &topk_ids,
                        &topk_weights,
                        &w2_q,
                        &w2_s,
                        &cb_u8,
                        num_tokens,
                        topk,
                        latent_dim,
                        hidden_dim,
                        group_shift,
                    )
                }
                .into_iter()
                .map(bf16_to_f64)
                .collect();
                let bufs = vec![
                    GuardedBufArg::input_bf16(&eh),
                    GuardedBufArg::input_u32(&topk_ids),
                    GuardedBufArg::input_f32(&topk_weights),
                    GuardedBufArg::input_u8(w2_q),
                    GuardedBufArg::input_u8(u16_to_bytes(&w2_s)),
                    GuardedBufArg::input_u8(cb_u8.clone()),
                    GuardedBufArg::output_bf16(num_tokens * latent_dim),
                ];
                let steps = vec![DispatchStep {
                    symbol: w2_sym,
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
                    w2_sym,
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

        // CSR Gate+Up+SwiGLU and W2+Combine (pre_rotated = 0 & 1, 1-chunk & 9-chunk & 13-chunk, partial CTA)
        if cfg.matches_kernel(gu_csr_sym) || cfg.matches_kernel(w2_csr_sym) {
            for &(dim_tag, hidden_dim, inter_dim, latent_dim, group_shift) in &[
                ("h256_g128", 256usize, 12usize, 12usize, 7usize),
                ("h2304_n13_g256", 2304usize, 13usize, 13usize, 8usize),
                ("h3328_n13_g256", 3328usize, 13usize, 13usize, 8usize),
            ] {
                let x = synth_bf16(
                    csr_num_tokens * hidden_dim,
                    TestInputSuite::NormalRandom,
                    7200,
                );
                let eh = synth_bf16(
                    csr_num_tokens * csr_topk * hidden_dim,
                    TestInputSuite::NormalRandom,
                    7201,
                );
                let (w_gate_q, w_gate_s) = synth_nvfp4_and_encode(
                    csr_num_experts * inter_dim,
                    hidden_dim,
                    inter_dim,
                    group_shift as u32,
                    0xD111_u64.wrapping_add(hidden_dim as u64),
                );
                let (w_up_q, w_up_s) = synth_nvfp4_and_encode(
                    csr_num_experts * inter_dim,
                    hidden_dim,
                    inter_dim,
                    group_shift as u32,
                    0xE222_u64.wrapping_add(hidden_dim as u64),
                );
                let (w2_q, w2_s) = synth_nvfp4_and_encode(
                    csr_num_experts * latent_dim,
                    hidden_dim,
                    latent_dim,
                    group_shift as u32,
                    0xF333_u64.wrapping_add(hidden_dim as u64),
                );
                for &(rot_tag, pre_rot) in &[("csr_rot0", 0u32), ("csr_prerot1", 1u32)] {
                    let case_name = format!("{dim_tag}_{rot_tag}");
                    if cfg.matches_kernel(gu_csr_sym) {
                        let expected_gu: Vec<f64> = if is_8d16 {
                            ref_moe_absvq8d16_gate_up_swiglu_csr(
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
                        } else {
                            ref_moe_absvq8d256_gate_up_swiglu_csr(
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
                        }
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
                            GuardedBufArg::input_u8(u16_to_bytes(&w_gate_s)),
                            GuardedBufArg::input_u8(w_up_q.clone()),
                            GuardedBufArg::input_u8(u16_to_bytes(&w_up_s)),
                            GuardedBufArg::input_u8(cb_u8.clone()),
                            GuardedBufArg::output_bf16(csr_num_tokens * csr_topk * inter_dim),
                        ];
                        let steps_gu = vec![DispatchStep {
                            symbol: gu_csr_sym,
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
                            gu_csr_sym,
                            &case_name,
                            VerifyInputSuite::PartialTileAndRingWrap,
                            &backend,
                            OutputElemFormat::Bf16,
                            &expected_gu,
                            &out_gu.run1[10],
                            &out_gu.run2[10],
                            out_gu.guard_corrupted,
                            &VerifyContract {
                                max_abs_err: 0.25,
                                max_rel_l2_err: 1.5e-2,
                                guard_canary_bytes: guard,
                                ..VerifyContract::default()
                            },
                        ));
                    }

                    if cfg.matches_kernel(w2_csr_sym) {
                        let expected_w2: Vec<f64> = if is_8d16 {
                            ref_moe_absvq8d16_w2_combine_csr(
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
                        } else {
                            ref_moe_absvq8d256_w2_combine_csr(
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
                        }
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
                            GuardedBufArg::input_u8(u16_to_bytes(&w2_s)),
                            GuardedBufArg::input_u8(cb_u8.clone()),
                            GuardedBufArg::output_bf16(csr_num_tokens * latent_dim),
                        ];
                        let steps_w2 = vec![DispatchStep {
                            symbol: w2_csr_sym,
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
                            w2_csr_sym,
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
    }

    // 53-58. Canonical QTIP V=2 (K in {3, 4, 5}, S=6, 512 B Gaussian LUT) CSR MoE kernels.
    let u16_to_bytes = |s: &[u16]| -> Vec<u8> { s.iter().flat_map(|v| v.to_le_bytes()).collect() };
    let dummy_cb = vec![0u8; 16];
    for &(k_bits, gu_csr_sym, w2_csr_sym) in &[
        (
            3u32,
            "laminar_moe_qtip_v2_k3_gate_up_swiglu_csr",
            "laminar_moe_qtip_v2_k3_w2_combine_csr",
        ),
        (
            4u32,
            "laminar_moe_qtip_v2_k4_gate_up_swiglu_csr",
            "laminar_moe_qtip_v2_k4_w2_combine_csr",
        ),
        (
            5u32,
            "laminar_moe_qtip_v2_k5_gate_up_swiglu_csr",
            "laminar_moe_qtip_v2_k5_w2_combine_csr",
        ),
        (
            6u32,
            "laminar_moe_qtip_v2_k6_gate_up_swiglu_csr",
            "laminar_moe_qtip_v2_k6_w2_combine_csr",
        ),
        (
            7u32,
            "laminar_moe_qtip_v2_k7_gate_up_swiglu_csr",
            "laminar_moe_qtip_v2_k7_w2_combine_csr",
        ),
    ] {
        if !cfg.matches_kernel(gu_csr_sym) && !cfg.matches_kernel(w2_csr_sym) {
            continue;
        }
        let ch_bytes = 16 * (k_bits as usize);
        let synth_qtip =
            |rows: usize, k: usize, group_shift: usize, seed: u64| -> (Vec<u8>, Vec<u16>) {
                let mut st = seed;
                let mut next_u8 = || -> u8 {
                    st ^= st << 13;
                    st ^= st >> 7;
                    st ^= st << 17;
                    (st & 0xFF) as u8
                };
                let q: Vec<u8> = (0..rows * (k / 256) * ch_bytes)
                    .map(|_| next_u8())
                    .collect();
                let s: Vec<u16> = (0..rows * (k >> group_shift))
                    .map(|i| f64_to_f16(0.05 + 0.01 * ((i % 7) as f64)))
                    .collect();
                (q, s)
            };
        for &(dim_tag, hidden_dim, inter_dim, latent_dim, group_shift) in &[
            ("h256_n13_g256", 256usize, 13usize, 13usize, 8usize),
            ("h2304_n5_g128", 2304usize, 5usize, 5usize, 7usize),
        ] {
            let x: Vec<u16> = (0..csr_num_tokens * hidden_dim)
                .map(|i| f64_to_bf16(((i * 19 + 5) % 41) as f64 * 0.03 - 0.6))
                .collect();
            let eh: Vec<u16> = (0..csr_num_tokens * csr_topk * hidden_dim)
                .map(|i| f64_to_bf16(((i * 23 + 3) % 37) as f64 * 0.03 - 0.55))
                .collect();
            let (w_gate_q, w_gate_s) = synth_qtip(
                csr_num_experts * inter_dim,
                hidden_dim,
                group_shift,
                0xA100_u64.wrapping_add(u64::from(k_bits) * 97 + hidden_dim as u64),
            );
            let (w_up_q, w_up_s) = synth_qtip(
                csr_num_experts * inter_dim,
                hidden_dim,
                group_shift,
                0xB200_u64.wrapping_add(u64::from(k_bits) * 97 + hidden_dim as u64),
            );
            let (w2_q, w2_s) = synth_qtip(
                csr_num_experts * latent_dim,
                hidden_dim,
                group_shift,
                0xC300_u64.wrapping_add(u64::from(k_bits) * 97 + hidden_dim as u64),
            );
            for &(rot_tag, pre_rot) in &[("csr_rot0", 0u32), ("csr_prerot1", 1u32)] {
                let case_name = format!("{dim_tag}_{rot_tag}");
                if cfg.matches_kernel(gu_csr_sym) {
                    let expected_gu: Vec<f64> = ref_moe_qtip_v2_gate_up_swiglu_csr(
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
                        k_bits,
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
                        GuardedBufArg::input_u8(u16_to_bytes(&w_gate_s)),
                        GuardedBufArg::input_u8(w_up_q.clone()),
                        GuardedBufArg::input_u8(u16_to_bytes(&w_up_s)),
                        GuardedBufArg::input_u8(dummy_cb.clone()),
                        GuardedBufArg::output_bf16(csr_num_tokens * csr_topk * inter_dim),
                    ];
                    let steps_gu = vec![DispatchStep {
                        symbol: gu_csr_sym,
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
                        gu_csr_sym,
                        &case_name,
                        VerifyInputSuite::PartialTileAndRingWrap,
                        &backend,
                        OutputElemFormat::Bf16,
                        &expected_gu,
                        &out_gu.run1[10],
                        &out_gu.run2[10],
                        out_gu.guard_corrupted,
                        &VerifyContract {
                            max_abs_err: 0.25,
                            max_rel_l2_err: 1.5e-2,
                            guard_canary_bytes: guard,
                            ..VerifyContract::default()
                        },
                    ));
                }
                if cfg.matches_kernel(w2_csr_sym) {
                    let expected_w2: Vec<f64> = ref_moe_qtip_v2_w2_combine_csr(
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
                        k_bits,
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
                        GuardedBufArg::input_u8(u16_to_bytes(&w2_s)),
                        GuardedBufArg::input_u8(dummy_cb.clone()),
                        GuardedBufArg::output_bf16(csr_num_tokens * latent_dim),
                    ];
                    let steps_w2 = vec![DispatchStep {
                        symbol: w2_csr_sym,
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
                        w2_csr_sym,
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

    // 59-72. Canonical T16 Lookup-Free INT8 Trellis (K in {2..=8}, S=10, 0 B LUT, __dp4a) CSR MoE kernels.
    for &(k_bits, gu_csr_sym, w2_csr_sym) in &[
        (
            2u32,
            "laminar_moe_t16_k2_gate_up_swiglu_csr",
            "laminar_moe_t16_k2_w2_combine_csr",
        ),
        (
            3u32,
            "laminar_moe_t16_k3_gate_up_swiglu_csr",
            "laminar_moe_t16_k3_w2_combine_csr",
        ),
        (
            4u32,
            "laminar_moe_t16_k4_gate_up_swiglu_csr",
            "laminar_moe_t16_k4_w2_combine_csr",
        ),
        (
            5u32,
            "laminar_moe_t16_k5_gate_up_swiglu_csr",
            "laminar_moe_t16_k5_w2_combine_csr",
        ),
        (
            6u32,
            "laminar_moe_t16_k6_gate_up_swiglu_csr",
            "laminar_moe_t16_k6_w2_combine_csr",
        ),
        (
            7u32,
            "laminar_moe_t16_k7_gate_up_swiglu_csr",
            "laminar_moe_t16_k7_w2_combine_csr",
        ),
        (
            8u32,
            "laminar_moe_t16_k8_gate_up_swiglu_csr",
            "laminar_moe_t16_k8_w2_combine_csr",
        ),
    ] {
        if !cfg.matches_kernel(gu_csr_sym) && !cfg.matches_kernel(w2_csr_sym) {
            continue;
        }
        let ch_bytes = 16 * (k_bits as usize);
        let synth_t16 =
            |rows: usize, k: usize, group_shift: usize, seed: u64| -> (Vec<u8>, Vec<u16>) {
                let mut st = seed;
                let mut next_u8 = || -> u8 {
                    st ^= st << 13;
                    st ^= st >> 7;
                    st ^= st << 17;
                    (st & 0xFF) as u8
                };
                let q: Vec<u8> = (0..rows * (k / 256) * ch_bytes)
                    .map(|_| next_u8())
                    .collect();
                let s: Vec<u16> = (0..rows * (k >> group_shift))
                    .map(|i| f64_to_f16(0.05 + 0.01 * ((i % 7) as f64)))
                    .collect();
                (q, s)
            };
        for &(dim_tag, hidden_dim, inter_dim, latent_dim, group_shift) in &[
            ("h256_n13_g256", 256usize, 13usize, 13usize, 8usize),
            ("h2304_n5_g128", 2304usize, 5usize, 5usize, 7usize),
        ] {
            let x: Vec<u16> = (0..csr_num_tokens * hidden_dim)
                .map(|i| f64_to_bf16(((i * 19 + 5) % 41) as f64 * 0.03 - 0.6))
                .collect();
            let eh: Vec<u16> = (0..csr_num_tokens * csr_topk * hidden_dim)
                .map(|i| f64_to_bf16(((i * 23 + 3) % 37) as f64 * 0.03 - 0.55))
                .collect();
            let (w_gate_q, w_gate_s) = synth_t16(
                csr_num_experts * inter_dim,
                hidden_dim,
                group_shift,
                0xD100_u64.wrapping_add(u64::from(k_bits) * 97 + hidden_dim as u64),
            );
            let (w_up_q, w_up_s) = synth_t16(
                csr_num_experts * inter_dim,
                hidden_dim,
                group_shift,
                0xE200_u64.wrapping_add(u64::from(k_bits) * 97 + hidden_dim as u64),
            );
            let (w2_q, w2_s) = synth_t16(
                csr_num_experts * latent_dim,
                hidden_dim,
                group_shift,
                0xF300_u64.wrapping_add(u64::from(k_bits) * 97 + hidden_dim as u64),
            );
            for &(rot_tag, pre_rot) in &[("csr_rot0", 0u32), ("csr_prerot1", 1u32)] {
                let case_name = format!("{dim_tag}_{rot_tag}");
                if cfg.matches_kernel(gu_csr_sym) {
                    let expected_gu: Vec<f64> = ref_moe_t16_gate_up_swiglu_csr(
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
                        k_bits,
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
                        GuardedBufArg::input_u8(u16_to_bytes(&w_gate_s)),
                        GuardedBufArg::input_u8(w_up_q.clone()),
                        GuardedBufArg::input_u8(u16_to_bytes(&w_up_s)),
                        GuardedBufArg::input_u8(dummy_cb.clone()),
                        GuardedBufArg::output_bf16(csr_num_tokens * csr_topk * inter_dim),
                    ];
                    let steps_gu = vec![DispatchStep {
                        symbol: gu_csr_sym,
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
                        gu_csr_sym,
                        &case_name,
                        VerifyInputSuite::PartialTileAndRingWrap,
                        &backend,
                        OutputElemFormat::Bf16,
                        &expected_gu,
                        &out_gu.run1[10],
                        &out_gu.run2[10],
                        out_gu.guard_corrupted,
                        &VerifyContract {
                            max_abs_err: 0.25,
                            max_rel_l2_err: 3.0e-2,
                            guard_canary_bytes: guard,
                            ..VerifyContract::default()
                        },
                    ));
                }
                if cfg.matches_kernel(w2_csr_sym) {
                    let expected_w2: Vec<f64> = ref_moe_t16_w2_combine_csr(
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
                        k_bits,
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
                        GuardedBufArg::input_u8(u16_to_bytes(&w2_s)),
                        GuardedBufArg::input_u8(dummy_cb.clone()),
                        GuardedBufArg::output_bf16(csr_num_tokens * latent_dim),
                    ];
                    let steps_w2 = vec![DispatchStep {
                        symbol: w2_csr_sym,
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
                        w2_csr_sym,
                        &case_name,
                        VerifyInputSuite::PartialTileAndRingWrap,
                        &backend,
                        OutputElemFormat::Bf16,
                        &expected_w2,
                        &out_w2.run1[9],
                        &out_w2.run2[9],
                        out_w2.guard_corrupted,
                        &VerifyContract {
                            max_abs_err: 0.15,
                            max_rel_l2_err: 2.0e-2,
                            guard_canary_bytes: guard,
                            ..VerifyContract::default()
                        },
                    ));
                }
            }
        }
    }

    Ok(())
}
