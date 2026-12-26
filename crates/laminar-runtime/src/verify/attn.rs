//! QK-norm/RoPE/KV-append and GQA attention (monolithic & Split-K) verification suite.

use laminar_core::dsl::reference_eval::{
    bf16_to_f64, dequant_nvfp4_block16, f64_to_bf16, f64_to_fp8_e4m3, ref_gqa_attn_bf16,
    ref_gqa_attn_bf16_batched, ref_gqa_attn_nvfp4, ref_gqa_attn_nvfp4_batched,
    ref_qk_norm_kv_append_nvfp4, ref_qk_norm_kv_append_nvfp4_batched,
    ref_qk_norm_rope_kv_append_bf16, ref_qk_norm_rope_kv_append_bf16_batched,
};

use crate::parity::TestInputSuite;

use super::{
    ActiveBackendKind, DispatchStep, GpuExecutor, GuardedBufArg, OutputElemFormat, ScalarArg,
    VerifyCaseResult, VerifyConfig, VerifyContract, VerifyInputSuite, bf16_vec_to_f64,
    evaluate_output_contract, f32_slice_to_bytes, synth_bf16, synth_nvfp4_weights,
};

/// Runs `laminar_rope_kv_append_bf16` and checks Q, in-place K, the K cache, and bit-exact V cache.
fn verify_rope_kv_append(
    exec: &mut GpuExecutor,
    guard: usize,
    case: &str,
    pos0: usize,
    kv_cap: usize,
    is_ring: bool,
) -> anyhow::Result<[VerifyCaseResult; 4]> {
    const SYMBOL: &str = "laminar_rope_kv_append_bf16";
    let (n_q, n_kv, head_dim, n_toks) = (6usize, 2usize, 128usize, 4usize);
    let rope_theta = 500_000.0_f32;
    let backend = exec.label().to_owned();

    let q = synth_bf16(n_toks * n_q * head_dim, TestInputSuite::NormalRandom, 1011);
    let k = synth_bf16(n_toks * n_kv * head_dim, TestInputSuite::NormalRandom, 1012);
    let v = synth_bf16(n_toks * n_kv * head_dim, TestInputSuite::NormalRandom, 1013);
    // Nonzero sentinels ensure untouched cache rows are not overwritten.
    let kv_k = synth_bf16(kv_cap * n_kv * head_dim, TestInputSuite::NormalRandom, 1014);
    let kv_v = synth_bf16(kv_cap * n_kv * head_dim, TestInputSuite::NormalRandom, 1015);

    let half = head_dim / 2;
    let rotate = |x: &[u16], heads: usize| -> Vec<f64> {
        let mut out = bf16_vec_to_f64(x);
        for (i, head) in out.chunks_exact_mut(head_dim).enumerate() {
            let pos = (pos0 + i / heads) as f64;
            for d in 0..half {
                let angle = pos * f64::from(rope_theta).powf(-((2 * d) as f64) / head_dim as f64);
                let (sin, cos) = angle.sin_cos();
                let (x0, x1) = (head[d], head[d + half]);
                head[d] = x0 * cos - x1 * sin;
                head[d + half] = x1 * cos + x0 * sin;
            }
        }
        out
    };
    let row_w = n_kv * head_dim;
    let to_cache = |init: &[u16], rows: &[f64]| -> Vec<f64> {
        let mut cache = bf16_vec_to_f64(init);
        for (t, row) in rows.chunks_exact(row_w).enumerate() {
            let slot = if is_ring {
                (pos0 + t) % kv_cap
            } else {
                pos0 + t
            };
            cache[slot * row_w..(slot + 1) * row_w].copy_from_slice(row);
        }
        cache
    };

    let bufs = vec![
        GuardedBufArg::inout_bf16(&q),
        GuardedBufArg::inout_bf16(&k),
        GuardedBufArg::input_bf16(&v),
        GuardedBufArg::inout_bf16(&kv_k),
        GuardedBufArg::inout_bf16(&kv_v),
    ];
    let steps = vec![DispatchStep {
        symbol: SYMBOL,
        buf_indices: vec![0, 1, 2, 3, 4],
        scalars: vec![
            ScalarArg::U32(pos0 as u32),
            ScalarArg::U32(n_toks as u32),
            ScalarArg::U32(n_q as u32),
            ScalarArg::U32(n_kv as u32),
            ScalarArg::U32(head_dim as u32),
            ScalarArg::F32(rope_theta),
            ScalarArg::U32(kv_cap as u32),
            ScalarArg::U32(u32::from(is_ring)),
        ],
        grid: [(n_q + n_kv) as u32, n_toks as u32, 1],
        block: [half as u32, 1, 1],
    }];
    let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
    let contract = VerifyContract {
        max_abs_err: 0.05,
        max_rel_l2_err: 1.5e-2,
        guard_canary_bytes: guard,
        ..VerifyContract::default()
    };
    let exact_contract = VerifyContract {
        max_abs_err: 0.0,
        max_rel_l2_err: 0.0,
        guard_canary_bytes: guard,
        ..VerifyContract::default()
    };
    let check = |name: &str, want: &[f64], buf: usize, c: &VerifyContract| {
        evaluate_output_contract(
            SYMBOL,
            &format!("{case}_{name}"),
            VerifyInputSuite::PartialTileAndRingWrap,
            &backend,
            OutputElemFormat::Bf16,
            want,
            &out.run1[buf],
            &out.run2[buf],
            out.guard_corrupted,
            c,
        )
    };
    let rot_k = rotate(&k, n_kv);
    Ok([
        check("q", &rotate(&q, n_q), 0, &contract),
        check("k", &rot_k, 1, &contract),
        check("kv_k", &to_cache(&kv_k, &rot_k), 3, &contract),
        check(
            "kv_v",
            &to_cache(&kv_v, &bf16_vec_to_f64(&v)),
            4,
            &exact_contract,
        ),
    ])
}

/// Runs `laminar_rope_kv_append_bf16_batched` or `laminar_weighted_qk_norm_rope_kv_append_bf16_batched`
/// and checks Q, in-place K, the per-slot K cache, and bit-exact V cache.
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "verifies batched plain-RoPE and weighted QK-norm + RoPE across linear and wrapped rings"
)]
fn verify_rope_kv_append_batched(
    exec: &mut GpuExecutor,
    guard: usize,
    symbol: &'static str,
    weighted: bool,
    case: &str,
    pos_ids: &[u32],
    head_dim: usize,
    kv_cap: usize,
    is_ring: bool,
) -> anyhow::Result<[VerifyCaseResult; 4]> {
    let (n_q, n_kv, batch) = (6usize, 2usize, pos_ids.len());
    let rope_theta = 500_000.0_f32;
    let eps = 1e-6_f32;
    let backend = exec.label().to_owned();
    let row_w = n_kv * head_dim;
    let slot_kv_stride = kv_cap * row_w;

    let q = synth_bf16(batch * n_q * head_dim, TestInputSuite::NormalRandom, 1031);
    let k = synth_bf16(batch * n_kv * head_dim, TestInputSuite::NormalRandom, 1032);
    let v = synth_bf16(batch * n_kv * head_dim, TestInputSuite::NormalRandom, 1033);
    let q_w = synth_bf16(head_dim, TestInputSuite::NormalRandom, 1034);
    let k_w = synth_bf16(head_dim, TestInputSuite::NormalRandom, 1035);
    let kv_k = synth_bf16(batch * slot_kv_stride, TestInputSuite::NormalRandom, 1036);
    let kv_v = synth_bf16(batch * slot_kv_stride, TestInputSuite::NormalRandom, 1037);

    let half = head_dim / 2;
    let transform = |x: &[u16], w: &[u16], heads: usize| -> Vec<f64> {
        let mut out = bf16_vec_to_f64(x);
        let wf = bf16_vec_to_f64(w);
        for (i, head) in out.chunks_exact_mut(head_dim).enumerate() {
            let row = i / heads;
            let pos = f64::from(pos_ids[row]);
            let inv = if weighted {
                let ss: f64 = head.iter().map(|&v| v * v).sum();
                1.0 / (ss / head_dim as f64 + f64::from(eps)).sqrt()
            } else {
                1.0
            };
            for d in 0..half {
                let angle = pos * f64::from(rope_theta).powf(-((2 * d) as f64) / head_dim as f64);
                let (sin, cos) = angle.sin_cos();
                let mut x0 = head[d] * inv;
                let mut x1 = head[d + half] * inv;
                if weighted {
                    x0 *= wf[d];
                    x1 *= wf[d + half];
                }
                head[d] = x0 * cos - x1 * sin;
                head[d + half] = x1 * cos + x0 * sin;
            }
        }
        out
    };
    let to_cache = |init: &[u16], rows: &[f64]| -> Vec<f64> {
        let mut cache = bf16_vec_to_f64(init);
        for (b, row) in rows.chunks_exact(row_w).enumerate() {
            let pos = pos_ids[b] as usize;
            let slot = if is_ring { pos % kv_cap } else { pos };
            let off = b * slot_kv_stride + slot * row_w;
            cache[off..off + row_w].copy_from_slice(row);
        }
        cache
    };

    let pos_bytes: Vec<u8> = pos_ids.iter().flat_map(|p| p.to_le_bytes()).collect();
    let (bufs, buf_indices, scalars, k_cache_idx, v_cache_idx) = if weighted {
        (
            vec![
                GuardedBufArg::inout_bf16(&q),
                GuardedBufArg::inout_bf16(&k),
                GuardedBufArg::input_bf16(&v),
                GuardedBufArg::input_bf16(&q_w),
                GuardedBufArg::input_bf16(&k_w),
                GuardedBufArg::inout_bf16(&kv_k),
                GuardedBufArg::inout_bf16(&kv_v),
                GuardedBufArg::input_u8(pos_bytes),
            ],
            vec![0, 1, 2, 3, 4, 5, 6, 7],
            vec![
                ScalarArg::U32(batch as u32),
                ScalarArg::U32(n_q as u32),
                ScalarArg::U32(n_kv as u32),
                ScalarArg::U32(head_dim as u32),
                ScalarArg::F32(eps),
                ScalarArg::F32(rope_theta),
                ScalarArg::U32(kv_cap as u32),
                ScalarArg::U32(u32::from(is_ring)),
                ScalarArg::U32(slot_kv_stride as u32),
            ],
            5,
            6,
        )
    } else {
        (
            vec![
                GuardedBufArg::inout_bf16(&q),
                GuardedBufArg::inout_bf16(&k),
                GuardedBufArg::input_bf16(&v),
                GuardedBufArg::inout_bf16(&kv_k),
                GuardedBufArg::inout_bf16(&kv_v),
                GuardedBufArg::input_u8(pos_bytes),
            ],
            vec![0, 1, 2, 3, 4, 5],
            vec![
                ScalarArg::U32(batch as u32),
                ScalarArg::U32(n_q as u32),
                ScalarArg::U32(n_kv as u32),
                ScalarArg::U32(head_dim as u32),
                ScalarArg::F32(rope_theta),
                ScalarArg::U32(kv_cap as u32),
                ScalarArg::U32(u32::from(is_ring)),
                ScalarArg::U32(slot_kv_stride as u32),
            ],
            3,
            4,
        )
    };
    let steps = vec![DispatchStep {
        symbol,
        buf_indices,
        scalars,
        grid: [(n_q + n_kv) as u32, batch as u32, 1],
        block: [64, 1, 1],
    }];
    let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
    let contract = VerifyContract {
        max_abs_err: 0.08,
        max_rel_l2_err: 2.0e-2,
        guard_canary_bytes: guard,
        ..VerifyContract::default()
    };
    let exact_contract = VerifyContract {
        max_abs_err: 0.0,
        max_rel_l2_err: 0.0,
        guard_canary_bytes: guard,
        ..VerifyContract::default()
    };
    let check = |name: &str, want: &[f64], buf: usize, c: &VerifyContract| {
        evaluate_output_contract(
            symbol,
            &format!("{case}_{name}"),
            VerifyInputSuite::PartialTileAndRingWrap,
            &backend,
            OutputElemFormat::Bf16,
            want,
            &out.run1[buf],
            &out.run2[buf],
            out.guard_corrupted,
            c,
        )
    };
    let rot_k = transform(&k, &k_w, n_kv);
    Ok([
        check("q", &transform(&q, &q_w, n_q), 0, &contract),
        check("k", &rot_k, 1, &contract),
        check("kv_k", &to_cache(&kv_k, &rot_k), k_cache_idx, &contract),
        check(
            "kv_v",
            &to_cache(&kv_v, &bf16_vec_to_f64(&v)),
            v_cache_idx,
            &exact_contract,
        ),
    ])
}

type GqaAttnCase<'a> = (
    &'a str,
    usize,
    usize,
    usize,
    usize,
    usize,
    bool,
    VerifyInputSuite,
);

#[expect(
    clippy::too_many_lines,
    clippy::similar_names,
    reason = "Verifies QK-norm/RoPE/KV-append (BF16 & NVFP4), monolithic GQA BF16, Split-K GQA BF16, and Split-K GQA NVFP4 across ring wraps, partial tiles, and ScaleRescaleStress."
)]
pub(super) fn verify_attn_suite(
    exec: &mut GpuExecutor,
    cfg: &VerifyConfig,
    results: &mut Vec<VerifyCaseResult>,
) -> anyhow::Result<()> {
    let guard = cfg.guard_canary_bytes;
    let backend = exec.label().to_owned();
    let kind = exec.kind();

    // 10. laminar_qk_norm_rope_kv_append_bf16 (with SWA ring wrap: kv_cap = 2080, pos0 = 2140!)
    if cfg.matches_kernel("laminar_qk_norm_rope_kv_append_bf16") {
        let n_q = 8usize;
        let n_kv = 2usize;
        let head_dim = 128usize;
        let kv_cap = 2080usize;
        let pos0 = 2140usize;
        let n_toks = 4usize;
        let eps = 1e-6_f32;
        let rope_theta = 10_000.0_f32;

        let q = synth_bf16(n_toks * n_q * head_dim, TestInputSuite::NormalRandom, 1001);
        let k = synth_bf16(n_toks * n_kv * head_dim, TestInputSuite::NormalRandom, 1002);
        let v = synth_bf16(n_toks * n_kv * head_dim, TestInputSuite::NormalRandom, 1003);
        let kv_k = vec![0u16; kv_cap * n_kv * head_dim];
        let kv_v = vec![0u16; kv_cap * n_kv * head_dim];

        let mut ref_q = q.clone();
        let mut ref_k = k.clone();
        let mut ref_kv_k = kv_k.clone();
        let mut ref_kv_v = kv_v.clone();
        ref_qk_norm_rope_kv_append_bf16(
            &mut ref_q,
            &mut ref_k,
            &v,
            &mut ref_kv_k,
            &mut ref_kv_v,
            pos0,
            n_toks,
            n_q,
            n_kv,
            head_dim,
            f64::from(eps),
            f64::from(rope_theta),
            true,
            kv_cap,
            true,
        );

        let bufs = vec![
            GuardedBufArg::inout_bf16(&q),
            GuardedBufArg::inout_bf16(&k),
            GuardedBufArg::input_bf16(&v),
            GuardedBufArg::inout_bf16(&kv_k),
            GuardedBufArg::inout_bf16(&kv_v),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_qk_norm_rope_kv_append_bf16",
            buf_indices: vec![0, 1, 2, 3, 4],
            scalars: vec![
                ScalarArg::U32(pos0 as u32),
                ScalarArg::U32(n_toks as u32),
                ScalarArg::U32(n_q as u32),
                ScalarArg::U32(n_kv as u32),
                ScalarArg::U32(head_dim as u32),
                ScalarArg::F32(eps),
                ScalarArg::F32(rope_theta),
                ScalarArg::U32(1),
                ScalarArg::U32(kv_cap as u32),
                ScalarArg::U32(1),
            ],
            grid: [(n_q + n_kv) as u32, n_toks as u32, 1],
            block: [(head_dim / 2) as u32, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        let contract = VerifyContract {
            max_abs_err: 0.05,
            max_rel_l2_err: 1.5e-2,
            guard_canary_bytes: guard,
            ..VerifyContract::default()
        };
        // Check both rotated Q and ring-wrapped kv_k!
        let q_check = evaluate_output_contract(
            "laminar_qk_norm_rope_kv_append_bf16",
            "ring_wrap_pos2140_q",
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
            "laminar_qk_norm_rope_kv_append_bf16",
            "ring_wrap_pos2140_kv_k",
            VerifyInputSuite::PartialTileAndRingWrap,
            &backend,
            OutputElemFormat::Bf16,
            &bf16_vec_to_f64(&ref_kv_k),
            &out.run1[3],
            &out.run2[3],
            out.guard_corrupted,
            &contract,
        );
        results.push(if q_check.passed { kv_check } else { q_check });
    }

    // 10b. laminar_rope_kv_append_bf16 against closed-form `f64` RoPE (linear cache, SWA ring, long pos)
    if cfg.matches_kernel("laminar_rope_kv_append_bf16") {
        for (case, pos0, kv_cap, is_ring) in [
            ("linear_pos12", 12usize, 16usize, false),
            ("ring_wrap_pos4158", 4158, 2080, true),
            ("ring_long_pos65534", 65534, 2080, true),
        ] {
            results.extend(verify_rope_kv_append(
                exec, guard, case, pos0, kv_cap, is_ring,
            )?);
        }
    }

    // 10c. laminar_rope_kv_append_bf16_batched (linear + wrapped ring, hd=64 & hd=128)
    if cfg.matches_kernel("laminar_rope_kv_append_bf16_batched") {
        for (case, pos_ids, head_dim, kv_cap, is_ring) in [
            ("linear_hd128", &[2u32, 7, 13][..], 128usize, 16usize, false),
            ("ring_wrap_hd64", &[5u32, 67, 131][..], 64, 32, true),
        ] {
            results.extend(verify_rope_kv_append_batched(
                exec,
                guard,
                "laminar_rope_kv_append_bf16_batched",
                false,
                case,
                pos_ids,
                head_dim,
                kv_cap,
                is_ring,
            )?);
        }
    }

    // 10c2. laminar_rope_partial_kv_append_bf16 (Pythia rot=16/hd=64 + proportional freq_dim=64)
    if cfg.matches_kernel("laminar_rope_partial_kv_append_bf16") {
        let (n_q, n_kv, head_dim, rot_dim, freq_dim, n_toks, pos0, kv_cap) = (
            4usize, 2usize, 64usize, 16usize, 16usize, 3usize, 10usize, 16usize,
        );
        let rope_theta = 10_000.0_f32;
        let q = synth_bf16(n_toks * n_q * head_dim, TestInputSuite::NormalRandom, 1071);
        let k = synth_bf16(n_toks * n_kv * head_dim, TestInputSuite::NormalRandom, 1072);
        let v = synth_bf16(n_toks * n_kv * head_dim, TestInputSuite::NormalRandom, 1073);
        let kv_k = vec![0x3f80u16; kv_cap * n_kv * head_dim];
        let kv_v = vec![0x3f80u16; kv_cap * n_kv * head_dim];
        let half_r = rot_dim / 2;
        let rotate_partial = |src: &[u16], heads: usize| -> Vec<f64> {
            let mut out = bf16_vec_to_f64(src);
            for t in 0..n_toks {
                let pos = (pos0 + t) as f64;
                for h in 0..heads {
                    let base = (t * heads + h) * head_dim;
                    for d in 0..half_r {
                        let ang =
                            pos * f64::from(rope_theta).powf(-((2 * d) as f64) / freq_dim as f64);
                        let (sin_a, cos_a) = ang.sin_cos();
                        let (x0, x1) = (out[base + d], out[base + d + half_r]);
                        out[base + d] = x0 * cos_a - x1 * sin_a;
                        out[base + d + half_r] = x1 * cos_a + x0 * sin_a;
                    }
                }
            }
            out
        };
        let rot_k = rotate_partial(&k, n_kv);
        let row_w = n_kv * head_dim;
        let mut want_kv_k = bf16_vec_to_f64(&kv_k);
        for (t, row) in rot_k.chunks_exact(row_w).enumerate() {
            let slot = pos0 + t;
            want_kv_k[slot * row_w..(slot + 1) * row_w].copy_from_slice(row);
        }
        let bufs = vec![
            GuardedBufArg::inout_bf16(&q),
            GuardedBufArg::inout_bf16(&k),
            GuardedBufArg::input_bf16(&v),
            GuardedBufArg::inout_bf16(&kv_k),
            GuardedBufArg::inout_bf16(&kv_v),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_rope_partial_kv_append_bf16",
            buf_indices: vec![0, 1, 2, 3, 4],
            scalars: vec![
                ScalarArg::U32(pos0 as u32),
                ScalarArg::U32(n_toks as u32),
                ScalarArg::U32(n_q as u32),
                ScalarArg::U32(n_kv as u32),
                ScalarArg::U32(head_dim as u32),
                ScalarArg::U32(rot_dim as u32),
                ScalarArg::U32(freq_dim as u32),
                ScalarArg::F32(rope_theta),
                ScalarArg::U32(kv_cap as u32),
                ScalarArg::U32(0),
            ],
            grid: [(n_q + n_kv) as u32, n_toks as u32, 1],
            block: [64, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        let contract = VerifyContract {
            max_abs_err: 0.05,
            max_rel_l2_err: 1.5e-2,
            guard_canary_bytes: guard,
            ..VerifyContract::default()
        };
        results.push(evaluate_output_contract(
            "laminar_rope_partial_kv_append_bf16",
            "partial_rot16_hd64_q",
            VerifyInputSuite::NormalRandom,
            &backend,
            OutputElemFormat::Bf16,
            &rotate_partial(&q, n_q),
            &out.run1[0],
            &out.run2[0],
            out.guard_corrupted,
            &contract,
        ));
        results.push(evaluate_output_contract(
            "laminar_rope_partial_kv_append_bf16",
            "partial_rot16_hd64_kv_k",
            VerifyInputSuite::NormalRandom,
            &backend,
            OutputElemFormat::Bf16,
            &want_kv_k,
            &out.run1[3],
            &out.run2[3],
            out.guard_corrupted,
            &contract,
        ));
    }

    // 10c3. laminar_rope_partial_kv_append_bf16_batched (multi-stream partial RoPE)
    if cfg.matches_kernel("laminar_rope_partial_kv_append_bf16_batched") {
        let pos_ids = [2u32, 7, 13];
        let (batch, n_q, n_kv, head_dim, rot_dim, freq_dim, kv_cap) = (
            pos_ids.len(),
            4usize,
            2usize,
            64usize,
            16usize,
            64usize,
            16usize,
        );
        let rope_theta = 10_000.0_f32;
        let slot_kv_stride = kv_cap * n_kv * head_dim;
        let q = synth_bf16(batch * n_q * head_dim, TestInputSuite::NormalRandom, 1081);
        let k = synth_bf16(batch * n_kv * head_dim, TestInputSuite::NormalRandom, 1082);
        let v = synth_bf16(batch * n_kv * head_dim, TestInputSuite::NormalRandom, 1083);
        let kv_k = vec![0x3f80u16; batch * slot_kv_stride];
        let kv_v = vec![0x3f80u16; batch * slot_kv_stride];
        let half_r = rot_dim / 2;
        let rotate_partial = |src: &[u16], heads: usize| -> Vec<f64> {
            let mut out = bf16_vec_to_f64(src);
            for (b, &p) in pos_ids.iter().enumerate() {
                let pos = f64::from(p);
                for h in 0..heads {
                    let base = (b * heads + h) * head_dim;
                    for d in 0..half_r {
                        let ang =
                            pos * f64::from(rope_theta).powf(-((2 * d) as f64) / freq_dim as f64);
                        let (sin_a, cos_a) = ang.sin_cos();
                        let (x0, x1) = (out[base + d], out[base + d + half_r]);
                        out[base + d] = x0 * cos_a - x1 * sin_a;
                        out[base + d + half_r] = x1 * cos_a + x0 * sin_a;
                    }
                }
            }
            out
        };
        let rot_k = rotate_partial(&k, n_kv);
        let row_w = n_kv * head_dim;
        let mut want_kv_k = bf16_vec_to_f64(&kv_k);
        for (b, &p) in pos_ids.iter().enumerate() {
            let dst = b * slot_kv_stride + (p as usize) * row_w;
            want_kv_k[dst..dst + row_w].copy_from_slice(&rot_k[b * row_w..(b + 1) * row_w]);
        }
        let pos_bytes: Vec<u8> = pos_ids.iter().flat_map(|p| p.to_le_bytes()).collect();
        let bufs = vec![
            GuardedBufArg::inout_bf16(&q),
            GuardedBufArg::inout_bf16(&k),
            GuardedBufArg::input_bf16(&v),
            GuardedBufArg::inout_bf16(&kv_k),
            GuardedBufArg::inout_bf16(&kv_v),
            GuardedBufArg::input_u8(pos_bytes),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_rope_partial_kv_append_bf16_batched",
            buf_indices: vec![0, 1, 2, 3, 4, 5],
            scalars: vec![
                ScalarArg::U32(batch as u32),
                ScalarArg::U32(n_q as u32),
                ScalarArg::U32(n_kv as u32),
                ScalarArg::U32(head_dim as u32),
                ScalarArg::U32(rot_dim as u32),
                ScalarArg::U32(freq_dim as u32),
                ScalarArg::F32(rope_theta),
                ScalarArg::U32(kv_cap as u32),
                ScalarArg::U32(0),
                ScalarArg::U32(slot_kv_stride as u32),
            ],
            grid: [(n_q + n_kv) as u32, batch as u32, 1],
            block: [64, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        let contract = VerifyContract {
            max_abs_err: 0.05,
            max_rel_l2_err: 1.5e-2,
            guard_canary_bytes: guard,
            ..VerifyContract::default()
        };
        results.push(evaluate_output_contract(
            "laminar_rope_partial_kv_append_bf16_batched",
            "batched_rot16_hd64_freq64_kv_k",
            VerifyInputSuite::NormalRandom,
            &backend,
            OutputElemFormat::Bf16,
            &want_kv_k,
            &out.run1[3],
            &out.run2[3],
            out.guard_corrupted,
            &contract,
        ));
    }

    // 10d. laminar_weighted_qk_norm_rope_kv_append_bf16_batched (linear + wrapped ring, hd=128 & hd=256)
    if cfg.matches_kernel("laminar_weighted_qk_norm_rope_kv_append_bf16_batched") {
        for (case, pos_ids, head_dim, kv_cap, is_ring) in [
            ("linear_hd128", &[3u32, 9, 14][..], 128usize, 16usize, false),
            ("ring_wrap_hd256", &[7u32, 71, 139][..], 256, 32, true),
        ] {
            results.extend(verify_rope_kv_append_batched(
                exec,
                guard,
                "laminar_weighted_qk_norm_rope_kv_append_bf16_batched",
                true,
                case,
                pos_ids,
                head_dim,
                kv_cap,
                is_ring,
            )?);
        }
    }

    // 11. laminar_qk_norm_kv_append_nvfp4 (including ScaleRescaleStress V magnitudes 24..448!)
    if cfg.matches_kernel("laminar_qk_norm_kv_append_nvfp4") {
        let n_q = 8usize;
        let n_kv = 2usize;
        let head_dim = 128usize;
        let pos0 = 12usize;
        let n_toks = 4usize;
        let max_pos = pos0 + n_toks;
        let eps = 1e-6_f32;

        let q = synth_bf16(n_toks * n_q * head_dim, TestInputSuite::NormalRandom, 1101);
        let k = synth_bf16(n_toks * n_kv * head_dim, TestInputSuite::NormalRandom, 1102);
        // Stress V with magnitudes in 24..384 (forces E4M3 scales >= 4.0 up to 64.0) + subnormal values.
        let mut v = synth_bf16(n_toks * n_kv * head_dim, TestInputSuite::NormalRandom, 1103);
        if cfg.stress {
            for (i, item) in v.iter_mut().enumerate() {
                let blk = (i / 16) % 4;
                let scale = match blk {
                    0 => 48.0,  // sc = 8.0
                    1 => 300.0, // sc = 52.0
                    2 => 0.002, // subnormal 1/512
                    _ => 28.0,  // sc = 4.5 (>= 4.0)
                };
                *item = f64_to_bf16(bf16_to_f64(*item) * scale);
            }
        }
        let mut ref_q = q.clone();
        let mut ref_k = k.clone();
        let mut ref_kv_k_u8 = vec![0u8; max_pos * n_kv * (head_dim / 2)];
        let mut ref_kv_k_sc = vec![0u8; max_pos * n_kv * (head_dim / 16)];
        let mut ref_kv_v_u8 = vec![0u8; max_pos * n_kv * (head_dim / 2)];
        let mut ref_kv_v_sc = vec![0u8; max_pos * n_kv * (head_dim / 16)];
        ref_qk_norm_kv_append_nvfp4(
            &mut ref_q,
            &mut ref_k,
            &v,
            &mut ref_kv_k_u8,
            &mut ref_kv_k_sc,
            &mut ref_kv_v_u8,
            &mut ref_kv_v_sc,
            pos0,
            n_toks,
            n_q,
            n_kv,
            head_dim,
            f64::from(eps),
        );

        let bufs = vec![
            GuardedBufArg::inout_bf16(&q),
            GuardedBufArg::inout_bf16(&k),
            GuardedBufArg::input_bf16(&v),
            GuardedBufArg::output_u8(ref_kv_k_u8.len()),
            GuardedBufArg::output_u8(ref_kv_k_sc.len()),
            GuardedBufArg::output_u8(ref_kv_v_u8.len()),
            GuardedBufArg::output_u8(ref_kv_v_sc.len()),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_qk_norm_kv_append_nvfp4",
            buf_indices: vec![0, 1, 2, 3, 4, 5, 6],
            scalars: vec![
                ScalarArg::U32(pos0 as u32),
                ScalarArg::U32(n_toks as u32),
                ScalarArg::U32(n_q as u32),
                ScalarArg::U32(n_kv as u32),
                ScalarArg::U32(head_dim as u32),
                ScalarArg::F32(eps),
            ],
            grid: [(n_q + n_kv) as u32, n_toks as u32, 1],
            block: [head_dim as u32, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;

        // Dequantize GPU-written NVFP4 V cache and compare against ref-dequantized V cache.
        let decode_all = |u8_b: &[u8], sc_b: &[u8]| -> Vec<f64> {
            let n_blks = sc_b.len();
            let mut vals = Vec::with_capacity(n_blks * 16);
            for b in 0..n_blks {
                vals.extend_from_slice(&dequant_nvfp4_block16(
                    &u8_b[b * 8..(b + 1) * 8],
                    sc_b[b],
                    1.0,
                ));
            }
            vals
        };
        let ref_v_deq = decode_all(&ref_kv_v_u8, &ref_kv_v_sc);
        let gpu_v_deq_r1: Vec<f32> = decode_all(&out.run1[5], &out.run1[6])
            .into_iter()
            .map(|x| x as f32)
            .collect();
        let gpu_v_deq_r2: Vec<f32> = decode_all(&out.run2[5], &out.run2[6])
            .into_iter()
            .map(|x| x as f32)
            .collect();
        let det_all = out.run1[0] == out.run2[0]
            && out.run1[3] == out.run2[3]
            && out.run1[4] == out.run2[4]
            && out.run1[5] == out.run2[5]
            && out.run1[6] == out.run2[6];
        let contract = VerifyContract {
            max_abs_err: if cfg.stress { 16.0 } else { 0.1 },
            max_rel_l2_err: 5.0e-2,
            guard_canary_bytes: guard,
            ..VerifyContract::default()
        };
        let mut res = evaluate_output_contract(
            "laminar_qk_norm_kv_append_nvfp4",
            if cfg.stress {
                "scale_stress_vmax300"
            } else {
                "normal_kv_quant"
            },
            if cfg.stress {
                VerifyInputSuite::ScaleRescaleStress
            } else {
                VerifyInputSuite::NormalRandom
            },
            &backend,
            OutputElemFormat::F32,
            &ref_v_deq,
            &f32_slice_to_bytes(&gpu_v_deq_r1),
            &f32_slice_to_bytes(&gpu_v_deq_r2),
            out.guard_corrupted,
            &contract,
        );
        if !det_all {
            res.deterministic = false;
            res.passed = false;
            res.failure_reason = Some("non-deterministic Q/KV output bytes".to_owned());
        }
        results.push(res);
    }

    // 12. laminar_gqa_attn_bf16:
    //     - Partial tile steps (step = 1, 15, 63, 64, 127) with 0x7FC0 qNaN guard canary!
    //     - EXACT SWA ring-buffer wraparound (kv_cap = 2080, window = 2048, pos0 = 2143) with
    //       0x7FC0 qNaN immediately after logical KV buffer!
    let attn_cases: &[GqaAttnCase<'_>] = &[
        (
            "partial_step1",
            0,
            1,
            16,
            0,
            0,
            false,
            VerifyInputSuite::PartialTileAndRingWrap,
        ),
        (
            "partial_step15",
            14,
            2,
            16,
            0,
            0,
            false,
            VerifyInputSuite::PartialTileAndRingWrap,
        ),
        (
            "partial_step63_64",
            62,
            2,
            64,
            0,
            0,
            false,
            VerifyInputSuite::PartialTileAndRingWrap,
        ),
        (
            "partial_step127_gated",
            126,
            2,
            128,
            0,
            0,
            false,
            VerifyInputSuite::PartialTileAndRingWrap,
        ),
        (
            "swa_ring_wrap_2080_pos2143",
            2143,
            2,
            2080,
            2048,
            2080,
            true,
            VerifyInputSuite::PartialTileAndRingWrap,
        ),
    ];
    if cfg.matches_kernel("laminar_gqa_attn_bf16") {
        for &(case_name, pos0, n_toks, kv_slots, window, kv_cap, is_ring, suite_tag) in attn_cases {
            if !cfg.stress
                && case_name != "partial_step15"
                && case_name != "swa_ring_wrap_2080_pos2143"
            {
                continue;
            }
            let n_q = 16usize;
            let n_kv = 2usize;
            let head_dim = 128usize;
            let scale = 1.0_f32 / (head_dim as f32).sqrt();
            let use_gate = 1u32;

            let q = synth_bf16(
                n_toks * n_q * head_dim,
                TestInputSuite::NormalRandom,
                1201 + pos0 as u64,
            );
            let kv_k = synth_bf16(
                kv_slots * n_kv * head_dim,
                TestInputSuite::NormalRandom,
                1202 + pos0 as u64,
            );
            let kv_v = synth_bf16(
                kv_slots * n_kv * head_dim,
                TestInputSuite::NormalRandom,
                1203 + pos0 as u64,
            );
            let gate = synth_bf16(
                n_toks * n_q * head_dim,
                TestInputSuite::NormalRandom,
                1204 + pos0 as u64,
            );

            let ref_y = ref_gqa_attn_bf16(
                &q,
                &kv_k,
                &kv_v,
                Some(&gate),
                pos0,
                n_toks,
                n_q,
                n_kv,
                head_dim,
                f64::from(scale),
                window,
                kv_cap,
                is_ring,
            );

            let bufs = vec![
                GuardedBufArg::input_bf16(&q),
                GuardedBufArg::input_bf16(&kv_k),
                GuardedBufArg::input_bf16(&kv_v),
                GuardedBufArg::input_bf16(&gate),
                GuardedBufArg::output_bf16(n_toks * n_q * head_dim),
            ];
            let (grid, block) = match kind {
                ActiveBackendKind::Metal4 => {
                    ([n_kv as u32, (n_toks as u32).div_ceil(2), 1], [64, 1, 1])
                }
                ActiveBackendKind::Metal31 => {
                    ([n_kv as u32, (n_toks as u32).div_ceil(2), 1], [128, 1, 1])
                }
                ActiveBackendKind::Cuda => ([n_kv as u32, n_toks as u32, 1], [128, 1, 1]),
                ActiveBackendKind::Rocm | ActiveBackendKind::Vulkan | ActiveBackendKind::Cpu => {
                    ([n_q as u32, n_toks as u32, 1], [128, 1, 1])
                }
            };
            let steps = vec![DispatchStep {
                symbol: "laminar_gqa_attn_bf16",
                buf_indices: vec![0, 1, 2, 3, 4],
                scalars: vec![
                    ScalarArg::U32(pos0 as u32),
                    ScalarArg::U32(n_toks as u32),
                    ScalarArg::U32(n_q as u32),
                    ScalarArg::U32(n_kv as u32),
                    ScalarArg::U32(head_dim as u32),
                    ScalarArg::F32(scale),
                    ScalarArg::U32(window as u32),
                    ScalarArg::U32(kv_cap as u32),
                    ScalarArg::U32(u32::from(is_ring)),
                    ScalarArg::U32(use_gate),
                ],
                grid,
                block,
            }];
            let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
            let contract = VerifyContract {
                max_abs_err: 0.05,
                max_rel_l2_err: 2.0e-2,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            };
            results.push(evaluate_output_contract(
                "laminar_gqa_attn_bf16",
                case_name,
                suite_tag,
                &backend,
                OutputElemFormat::Bf16,
                &bf16_vec_to_f64(&ref_y),
                &out.run1[4],
                &out.run2[4],
                out.guard_corrupted,
                &contract,
            ));
        }

        // Generalized non-128 head_dim (64, 256) and wide-sharing (gqa=24) verification cases.
        for (case_name, n_q, n_kv, head_dim, pos0, n_toks, kv_cap, window, is_ring) in [
            (
                "hd64_smollm2",
                6usize,
                2usize,
                64usize,
                12usize,
                4usize,
                16usize,
                0usize,
                false,
            ),
            ("hd256_gemma3_ring", 4, 2, 256, 38, 3, 24, 16, true),
            ("gqa24_wide_sharing", 24, 1, 128, 10, 2, 16, 0, false),
        ] {
            let scale = 1.0_f32 / (head_dim as f32).sqrt();
            let q = synth_bf16(
                n_toks * n_q * head_dim,
                TestInputSuite::NormalRandom,
                1251 + head_dim as u64,
            );
            let kv_k = synth_bf16(
                kv_cap * n_kv * head_dim,
                TestInputSuite::NormalRandom,
                1252 + head_dim as u64,
            );
            let kv_v = synth_bf16(
                kv_cap * n_kv * head_dim,
                TestInputSuite::NormalRandom,
                1253 + head_dim as u64,
            );
            let gate = synth_bf16(
                n_toks * n_q * head_dim,
                TestInputSuite::NormalRandom,
                1254 + head_dim as u64,
            );
            let ref_y = ref_gqa_attn_bf16(
                &q,
                &kv_k,
                &kv_v,
                Some(&gate),
                pos0,
                n_toks,
                n_q,
                n_kv,
                head_dim,
                f64::from(scale),
                window,
                kv_cap,
                is_ring,
            );
            let bufs = vec![
                GuardedBufArg::input_bf16(&q),
                GuardedBufArg::input_bf16(&kv_k),
                GuardedBufArg::input_bf16(&kv_v),
                GuardedBufArg::input_bf16(&gate),
                GuardedBufArg::output_bf16(n_toks * n_q * head_dim),
            ];
            let (grid, block) = match kind {
                ActiveBackendKind::Metal4 => {
                    ([n_kv as u32, (n_toks as u32).div_ceil(2), 1], [64, 1, 1])
                }
                ActiveBackendKind::Metal31 => {
                    ([n_kv as u32, (n_toks as u32).div_ceil(2), 1], [128, 1, 1])
                }
                ActiveBackendKind::Cuda => ([n_kv as u32, n_toks as u32, 1], [128, 1, 1]),
                ActiveBackendKind::Rocm | ActiveBackendKind::Vulkan | ActiveBackendKind::Cpu => {
                    ([n_q as u32, n_toks as u32, 1], [128, 1, 1])
                }
            };
            let steps = vec![DispatchStep {
                symbol: "laminar_gqa_attn_bf16",
                buf_indices: vec![0, 1, 2, 3, 4],
                scalars: vec![
                    ScalarArg::U32(pos0 as u32),
                    ScalarArg::U32(n_toks as u32),
                    ScalarArg::U32(n_q as u32),
                    ScalarArg::U32(n_kv as u32),
                    ScalarArg::U32(head_dim as u32),
                    ScalarArg::F32(scale),
                    ScalarArg::U32(window as u32),
                    ScalarArg::U32(kv_cap as u32),
                    ScalarArg::U32(u32::from(is_ring)),
                    ScalarArg::U32(1),
                ],
                grid,
                block,
            }];
            let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
            let contract = VerifyContract {
                max_abs_err: 0.05,
                max_rel_l2_err: 2.0e-2,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            };
            results.push(evaluate_output_contract(
                "laminar_gqa_attn_bf16",
                case_name,
                VerifyInputSuite::PartialTileAndRingWrap,
                &backend,
                OutputElemFormat::Bf16,
                &bf16_vec_to_f64(&ref_y),
                &out.run1[4],
                &out.run2[4],
                out.guard_corrupted,
                &contract,
            ));
        }
    }

    // 13. laminar_gqa_attn_bf16_splitk + laminar_gqa_attn_splitk_reduce
    //     Covers BOTH n_toks=1 (decode) AND n_toks=4 (Metal 4 BKV=64 + sTail) + SWA ring wrap!
    if cfg.matches_kernel("laminar_gqa_attn_bf16_splitk") {
        for (case_name, pos0, n_toks, kv_slots, window, kv_cap, is_ring, n_splits) in [
            (
                "decode_ring_wrap_2080_sp4",
                2143usize,
                1usize,
                2080usize,
                2048usize,
                2080usize,
                true,
                4usize,
            ),
            (
                "verify4_ring_wrap_2080_sp4",
                2140usize,
                4usize,
                2080usize,
                2048usize,
                2080usize,
                true,
                4usize,
            ),
        ] {
            if !cfg.stress && n_toks == 4 {
                continue;
            }
            let n_q = 16usize;
            let n_kv = 2usize;
            let head_dim = 128usize;
            let scale = 1.0_f32 / (head_dim as f32).sqrt();
            let use_gate = 1u32;

            let q = synth_bf16(
                n_toks * n_q * head_dim,
                TestInputSuite::NormalRandom,
                1301 + n_toks as u64,
            );
            let kv_k = synth_bf16(
                kv_slots * n_kv * head_dim,
                TestInputSuite::NormalRandom,
                1302,
            );
            let kv_v = synth_bf16(
                kv_slots * n_kv * head_dim,
                TestInputSuite::NormalRandom,
                1303,
            );
            let gate = synth_bf16(
                n_toks * n_q * head_dim,
                TestInputSuite::NormalRandom,
                1304 + n_toks as u64,
            );

            let ref_y = ref_gqa_attn_bf16(
                &q,
                &kv_k,
                &kv_v,
                Some(&gate),
                pos0,
                n_toks,
                n_q,
                n_kv,
                head_dim,
                f64::from(scale),
                window,
                kv_cap,
                is_ring,
            );

            let part_o_elems = n_toks * n_q * n_splits * head_dim;
            let part_ml_elems = n_toks * n_q * n_splits * 2;
            let bufs = vec![
                GuardedBufArg::input_bf16(&q),
                GuardedBufArg::input_bf16(&kv_k),
                GuardedBufArg::input_bf16(&kv_v),
                GuardedBufArg::output_f32(part_o_elems),
                GuardedBufArg::output_f32(part_ml_elems),
                GuardedBufArg::input_bf16(&gate),
                GuardedBufArg::output_bf16(n_toks * n_q * head_dim),
            ];

            let (sk_grid, sk_block, red_block) = match kind {
                ActiveBackendKind::Metal4 => {
                    let gy = if n_toks >= 4 {
                        (n_toks as u32).div_ceil(4)
                    } else {
                        n_toks as u32
                    };
                    ([n_kv as u32, gy, n_splits as u32], [128, 1, 1], [32, 1, 1])
                }
                ActiveBackendKind::Metal31 => (
                    [n_kv as u32, n_toks as u32, n_splits as u32],
                    [128, 1, 1],
                    [32, 1, 1],
                ),
                ActiveBackendKind::Cuda => (
                    [n_q as u32, n_toks as u32, n_splits as u32],
                    [32, 1, 1],
                    [head_dim as u32, 1, 1],
                ),
                ActiveBackendKind::Rocm | ActiveBackendKind::Vulkan | ActiveBackendKind::Cpu => (
                    [n_q as u32, n_toks as u32, n_splits as u32],
                    [128, 1, 1],
                    [128, 1, 1],
                ),
            };
            let steps = vec![
                DispatchStep {
                    symbol: "laminar_gqa_attn_bf16_splitk",
                    buf_indices: vec![0, 1, 2, 3, 4],
                    scalars: vec![
                        ScalarArg::U32(pos0 as u32),
                        ScalarArg::U32(n_toks as u32),
                        ScalarArg::U32(n_q as u32),
                        ScalarArg::U32(n_kv as u32),
                        ScalarArg::U32(head_dim as u32),
                        ScalarArg::F32(scale),
                        ScalarArg::U32(window as u32),
                        ScalarArg::U32(kv_cap as u32),
                        ScalarArg::U32(u32::from(is_ring)),
                        ScalarArg::U32(n_splits as u32),
                    ],
                    grid: sk_grid,
                    block: sk_block,
                },
                DispatchStep {
                    symbol: "laminar_gqa_attn_splitk_reduce",
                    buf_indices: vec![3, 4, 5, 6],
                    scalars: vec![
                        ScalarArg::U32(n_toks as u32),
                        ScalarArg::U32(n_q as u32),
                        ScalarArg::U32(head_dim as u32),
                        ScalarArg::U32(n_splits as u32),
                        ScalarArg::U32(use_gate),
                    ],
                    grid: [n_q as u32, n_toks as u32, 1],
                    block: red_block,
                },
            ];
            let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
            let contract = VerifyContract {
                max_abs_err: 0.05,
                max_rel_l2_err: 2.0e-2,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            };
            results.push(evaluate_output_contract(
                "laminar_gqa_attn_bf16_splitk",
                case_name,
                VerifyInputSuite::PartialTileAndRingWrap,
                &backend,
                OutputElemFormat::Bf16,
                &bf16_vec_to_f64(&ref_y),
                &out.run1[6],
                &out.run2[6],
                out.guard_corrupted,
                &contract,
            ));
        }
    }

    // 14. laminar_gqa_attn_nvfp4_splitk + laminar_gqa_attn_splitk_reduce
    //     DIRECTLY stresses the FP16 fast-math overflow bug: E4M3 scales >= 4.0 up to 448.0
    //     (v_max = 24..2688) AND subnormal 1/512 scales, across BOTH decode (n_toks=1) and
    //     Metal 4 Mode A (n_toks=4) with partial KV tail steps (pos0=127)!
    if cfg.matches_kernel("laminar_gqa_attn_nvfp4_splitk") {
        for (case_name, pos0, n_toks, n_splits, stress, suite_tag) in [
            (
                "decode_normal_pos63_sp4",
                63usize,
                1usize,
                4usize,
                false,
                VerifyInputSuite::NormalRandom,
            ),
            (
                "scale_stress_vmax448_t1",
                63usize,
                1usize,
                4usize,
                true,
                VerifyInputSuite::ScaleRescaleStress,
            ),
            (
                "scale_stress_vmax448_t4_oob",
                127usize,
                4usize,
                4usize,
                true,
                VerifyInputSuite::ScaleRescaleStress,
            ),
        ] {
            if !cfg.stress && stress {
                continue;
            }
            let n_q = 16usize;
            let n_kv = 2usize;
            let head_dim = 128usize;
            let kv_len = pos0 + n_toks;
            let scale = 1.0_f32 / (head_dim as f32).sqrt();
            let use_gate = 1u32;

            // Keep Q modest in ScaleRescaleStress so Q*K stays well-conditioned while K/V scales
            // directly stress E4M3 >= 4.0 (4.0, 16.0, 64.0, 448.0) and subnormal 1/512!
            let mut q = synth_bf16(
                n_toks * n_q * head_dim,
                TestInputSuite::NormalRandom,
                1401 + pos0 as u64,
            );
            if stress {
                for item in &mut q {
                    *item = f64_to_bf16(bf16_to_f64(*item) * 0.05);
                }
            }
            let gate = synth_bf16(
                n_toks * n_q * head_dim,
                TestInputSuite::NormalRandom,
                1402 + n_toks as u64,
            );

            let kv_rows = kv_len * n_kv;
            let (kv_k_u8, mut kv_k_sc, _) = synth_nvfp4_weights(kv_rows, head_dim, false, 1403);
            let (kv_v_u8, kv_v_sc, _) = synth_nvfp4_weights(kv_rows, head_dim, stress, 1404);
            if stress {
                // Stress K scales with >= 4.0 (4.0, 8.0, 16.0) + subnormal 1/512 so BOTH K and V
                // unpackers hit the s0 >= 4.0h FP16 fast-math stress regime!
                let k_stress = [
                    f64_to_fp8_e4m3(4.0),
                    f64_to_fp8_e4m3(8.0),
                    f64_to_fp8_e4m3(16.0),
                    f64_to_fp8_e4m3(1.0 / 512.0),
                ];
                for (i, s) in kv_k_sc.iter_mut().enumerate() {
                    *s = k_stress[i % k_stress.len()];
                }
            }

            let ref_y = ref_gqa_attn_nvfp4(
                &q,
                &kv_k_u8,
                &kv_k_sc,
                &kv_v_u8,
                &kv_v_sc,
                Some(&gate),
                pos0,
                n_toks,
                n_q,
                n_kv,
                head_dim,
                f64::from(scale),
            );

            let part_o_elems = n_toks * n_q * n_splits * head_dim;
            let part_ml_elems = n_toks * n_q * n_splits * 2;
            let bufs = vec![
                GuardedBufArg::input_bf16(&q),
                GuardedBufArg::input_u8(kv_k_u8),
                GuardedBufArg::input_u8(kv_k_sc),
                GuardedBufArg::input_u8(kv_v_u8),
                GuardedBufArg::input_u8(kv_v_sc),
                GuardedBufArg::output_f32(part_o_elems),
                GuardedBufArg::output_f32(part_ml_elems),
                GuardedBufArg::input_bf16(&gate),
                GuardedBufArg::output_bf16(n_toks * n_q * head_dim),
            ];

            let (sk_grid, red_block) = match kind {
                ActiveBackendKind::Metal4 => {
                    let gy = if n_toks >= 4 {
                        (n_toks as u32).div_ceil(4)
                    } else {
                        n_toks as u32
                    };
                    ([n_kv as u32, gy, n_splits as u32], [32, 1, 1])
                }
                ActiveBackendKind::Metal31 => {
                    ([n_kv as u32, n_toks as u32, n_splits as u32], [32, 1, 1])
                }
                ActiveBackendKind::Cuda => (
                    [n_kv as u32, n_toks as u32, n_splits as u32],
                    [head_dim as u32, 1, 1],
                ),
                ActiveBackendKind::Rocm | ActiveBackendKind::Vulkan | ActiveBackendKind::Cpu => {
                    ([n_q as u32, n_toks as u32, n_splits as u32], [128, 1, 1])
                }
            };
            let steps = vec![
                DispatchStep {
                    symbol: "laminar_gqa_attn_nvfp4_splitk",
                    buf_indices: vec![0, 1, 2, 3, 4, 5, 6],
                    scalars: vec![
                        ScalarArg::U32(pos0 as u32),
                        ScalarArg::U32(n_toks as u32),
                        ScalarArg::U32(n_q as u32),
                        ScalarArg::U32(n_kv as u32),
                        ScalarArg::U32(head_dim as u32),
                        ScalarArg::F32(scale),
                        ScalarArg::U32(n_splits as u32),
                    ],
                    grid: sk_grid,
                    block: [128, 1, 1],
                },
                DispatchStep {
                    symbol: "laminar_gqa_attn_splitk_reduce",
                    buf_indices: vec![5, 6, 7, 8],
                    scalars: vec![
                        ScalarArg::U32(n_toks as u32),
                        ScalarArg::U32(n_q as u32),
                        ScalarArg::U32(head_dim as u32),
                        ScalarArg::U32(n_splits as u32),
                        ScalarArg::U32(use_gate),
                    ],
                    grid: [n_q as u32, n_toks as u32, 1],
                    block: red_block,
                },
            ];
            let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
            // Under ScaleRescaleStress V reaches ~2688 (BF16 ULP ~ 16.0); relative L2 stays tight (~2.5%).
            let contract = VerifyContract {
                max_abs_err: if stress { 32.0 } else { 0.1 },
                max_rel_l2_err: 2.5e-2,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            };
            results.push(evaluate_output_contract(
                "laminar_gqa_attn_nvfp4_splitk",
                case_name,
                suite_tag,
                &backend,
                OutputElemFormat::Bf16,
                &bf16_vec_to_f64(&ref_y),
                &out.run1[8],
                &out.run2[8],
                out.guard_corrupted,
                &contract,
            ));
        }
    }

    // 15. laminar_qk_norm_rope_kv_append_bf16_batched (multi-stream SWA ring wrap)
    if cfg.matches_kernel("laminar_qk_norm_rope_kv_append_bf16_batched") {
        let batch = 3usize;
        let n_q = 8usize;
        let n_kv = 2usize;
        let head_dim = 128usize;
        let kv_cap = 64usize;
        let slot_kv_stride = kv_cap * n_kv * head_dim;
        let pos_ids = vec![5u32, 67u32, 2143u32];
        let eps = 1e-6_f32;
        let rope_theta = 10_000.0_f32;

        let q = synth_bf16(batch * n_q * head_dim, TestInputSuite::NormalRandom, 1501);
        let k = synth_bf16(batch * n_kv * head_dim, TestInputSuite::NormalRandom, 1502);
        let v = synth_bf16(batch * n_kv * head_dim, TestInputSuite::NormalRandom, 1503);
        let kv_k = vec![0u16; batch * slot_kv_stride];
        let kv_v = vec![0u16; batch * slot_kv_stride];

        let mut ref_q = q.clone();
        let mut ref_k = k.clone();
        let mut ref_kv_k = kv_k.clone();
        let mut ref_kv_v = kv_v.clone();
        ref_qk_norm_rope_kv_append_bf16_batched(
            &mut ref_q,
            &mut ref_k,
            &v,
            &mut ref_kv_k,
            &mut ref_kv_v,
            &pos_ids,
            batch,
            n_q,
            n_kv,
            head_dim,
            f64::from(eps),
            f64::from(rope_theta),
            true,
            kv_cap,
            true,
            slot_kv_stride,
        );

        let bufs = vec![
            GuardedBufArg::inout_bf16(&q),
            GuardedBufArg::inout_bf16(&k),
            GuardedBufArg::input_bf16(&v),
            GuardedBufArg::inout_bf16(&kv_k),
            GuardedBufArg::inout_bf16(&kv_v),
            GuardedBufArg::input_u32(&pos_ids),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_qk_norm_rope_kv_append_bf16_batched",
            buf_indices: vec![0, 1, 2, 3, 4, 5],
            scalars: vec![
                ScalarArg::U32(batch as u32),
                ScalarArg::U32(n_q as u32),
                ScalarArg::U32(n_kv as u32),
                ScalarArg::U32(head_dim as u32),
                ScalarArg::F32(eps),
                ScalarArg::F32(rope_theta),
                ScalarArg::U32(1),
                ScalarArg::U32(kv_cap as u32),
                ScalarArg::U32(1),
                ScalarArg::U32(slot_kv_stride as u32),
            ],
            grid: [(n_q + n_kv) as u32, batch as u32, 1],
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
            "laminar_qk_norm_rope_kv_append_bf16_batched",
            "batched_b3_ring_wrap_q",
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
            "laminar_qk_norm_rope_kv_append_bf16_batched",
            "batched_b3_ring_wrap_kv",
            VerifyInputSuite::PartialTileAndRingWrap,
            &backend,
            OutputElemFormat::Bf16,
            &bf16_vec_to_f64(&ref_kv_k),
            &out.run1[3],
            &out.run2[3],
            out.guard_corrupted,
            &contract,
        );
        results.push(if q_check.passed { kv_check } else { q_check });
    }

    // 16. laminar_qk_norm_kv_append_nvfp4_batched (multi-stream indirect offsets + V scale stress)
    if cfg.matches_kernel("laminar_qk_norm_kv_append_nvfp4_batched") {
        let batch = 3usize;
        let n_q = 8usize;
        let n_kv = 2usize;
        let head_dim = 128usize;
        let pos_ids = vec![3u32, 7u32, 11u32];
        let slot_tok_offsets = vec![0u32, 16u32, 32u32];
        let total_tok_slots = 48usize;
        let eps = 1e-6_f32;

        let q = synth_bf16(batch * n_q * head_dim, TestInputSuite::NormalRandom, 1601);
        let k = synth_bf16(batch * n_kv * head_dim, TestInputSuite::NormalRandom, 1602);
        let mut v = synth_bf16(batch * n_kv * head_dim, TestInputSuite::NormalRandom, 1603);
        if cfg.stress {
            for (i, item) in v.iter_mut().enumerate() {
                let scale = match (i / 16) % 4 {
                    0 => 48.0,
                    1 => 256.0,
                    2 => 0.002,
                    _ => 24.0,
                };
                *item = f64_to_bf16(bf16_to_f64(*item) * scale);
            }
        }
        let mut ref_q = q.clone();
        let mut ref_k = k.clone();
        let mut ref_kv_k_u8 = vec![0u8; total_tok_slots * n_kv * (head_dim / 2)];
        let mut ref_kv_k_sc = vec![0u8; total_tok_slots * n_kv * (head_dim / 16)];
        let mut ref_kv_v_u8 = vec![0u8; total_tok_slots * n_kv * (head_dim / 2)];
        let mut ref_kv_v_sc = vec![0u8; total_tok_slots * n_kv * (head_dim / 16)];
        ref_qk_norm_kv_append_nvfp4_batched(
            &mut ref_q,
            &mut ref_k,
            &v,
            &mut ref_kv_k_u8,
            &mut ref_kv_k_sc,
            &mut ref_kv_v_u8,
            &mut ref_kv_v_sc,
            &pos_ids,
            &slot_tok_offsets,
            batch,
            n_q,
            n_kv,
            head_dim,
            f64::from(eps),
        );

        let bufs = vec![
            GuardedBufArg::inout_bf16(&q),
            GuardedBufArg::inout_bf16(&k),
            GuardedBufArg::input_bf16(&v),
            GuardedBufArg::output_u8(ref_kv_k_u8.len()),
            GuardedBufArg::output_u8(ref_kv_k_sc.len()),
            GuardedBufArg::output_u8(ref_kv_v_u8.len()),
            GuardedBufArg::output_u8(ref_kv_v_sc.len()),
            GuardedBufArg::input_u32(&pos_ids),
            GuardedBufArg::input_u32(&slot_tok_offsets),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_qk_norm_kv_append_nvfp4_batched",
            buf_indices: (0..9).collect(),
            scalars: vec![
                ScalarArg::U32(batch as u32),
                ScalarArg::U32(n_q as u32),
                ScalarArg::U32(n_kv as u32),
                ScalarArg::U32(head_dim as u32),
                ScalarArg::F32(eps),
            ],
            grid: [(n_q + n_kv) as u32, batch as u32, 1],
            block: [head_dim as u32, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;

        let decode_all = |u8_b: &[u8], sc_b: &[u8]| -> Vec<f64> {
            let n_blks = sc_b.len();
            let mut vals = Vec::with_capacity(n_blks * 16);
            for b in 0..n_blks {
                vals.extend_from_slice(&dequant_nvfp4_block16(
                    &u8_b[b * 8..(b + 1) * 8],
                    sc_b[b],
                    1.0,
                ));
            }
            vals
        };
        let ref_v_deq = decode_all(&ref_kv_v_u8, &ref_kv_v_sc);
        let g1_v: Vec<f32> = decode_all(&out.run1[5], &out.run1[6])
            .into_iter()
            .map(|x| x as f32)
            .collect();
        let g2_v: Vec<f32> = decode_all(&out.run2[5], &out.run2[6])
            .into_iter()
            .map(|x| x as f32)
            .collect();
        let det_all = out.run1[0] == out.run2[0]
            && out.run1[3] == out.run2[3]
            && out.run1[4] == out.run2[4]
            && out.run1[5] == out.run2[5]
            && out.run1[6] == out.run2[6];
        let contract = VerifyContract {
            max_abs_err: if cfg.stress { 16.0 } else { 0.1 },
            max_rel_l2_err: 5.0e-2,
            guard_canary_bytes: guard,
            ..VerifyContract::default()
        };
        let mut res = evaluate_output_contract(
            "laminar_qk_norm_kv_append_nvfp4_batched",
            if cfg.stress {
                "batched_b3_scale_stress"
            } else {
                "batched_b3_normal"
            },
            if cfg.stress {
                VerifyInputSuite::ScaleRescaleStress
            } else {
                VerifyInputSuite::NormalRandom
            },
            &backend,
            OutputElemFormat::F32,
            &ref_v_deq,
            &f32_slice_to_bytes(&g1_v),
            &f32_slice_to_bytes(&g2_v),
            out.guard_corrupted,
            &contract,
        );
        if !det_all {
            res.deterministic = false;
            res.passed = false;
            res.failure_reason = Some("non-deterministic batched NVFP4 KV outputs".to_owned());
        }
        results.push(res);
    }

    // 17. laminar_gqa_attn_bf16_batched (multi-stream SWA ring wrap + sigmoid gate)
    if cfg.matches_kernel("laminar_gqa_attn_bf16_batched") {
        let batch = 3usize;
        let n_q = 16usize;
        let n_kv = 2usize;
        let head_dim = 128usize;
        let kv_cap = 64usize;
        let window = 48usize;
        let slot_kv_stride = kv_cap * n_kv * head_dim;
        let pos_ids = vec![7u32, 35u32, 95u32]; // stream 2 wraps ring buffer
        let scale = 1.0_f32 / (head_dim as f32).sqrt();

        let q = synth_bf16(batch * n_q * head_dim, TestInputSuite::NormalRandom, 1701);
        let kv_k = synth_bf16(batch * slot_kv_stride, TestInputSuite::NormalRandom, 1702);
        let kv_v = synth_bf16(batch * slot_kv_stride, TestInputSuite::NormalRandom, 1703);
        let gate = synth_bf16(batch * n_q * head_dim, TestInputSuite::NormalRandom, 1704);

        let ref_y = ref_gqa_attn_bf16_batched(
            &q,
            &kv_k,
            &kv_v,
            Some(&gate),
            &pos_ids,
            batch,
            n_q,
            n_kv,
            head_dim,
            f64::from(scale),
            window,
            kv_cap,
            true,
            slot_kv_stride,
        );

        let bufs = vec![
            GuardedBufArg::input_bf16(&q),
            GuardedBufArg::input_bf16(&kv_k),
            GuardedBufArg::input_bf16(&kv_v),
            GuardedBufArg::input_bf16(&gate),
            GuardedBufArg::output_bf16(batch * n_q * head_dim),
            GuardedBufArg::input_u32(&pos_ids),
        ];
        let (grid, block) = match kind {
            ActiveBackendKind::Metal4 | ActiveBackendKind::Metal31 => {
                ([n_kv as u32, batch as u32, 1], [256, 1, 1])
            }
            ActiveBackendKind::Cuda => ([n_kv as u32, batch as u32, 1], [128, 1, 1]),
            ActiveBackendKind::Rocm | ActiveBackendKind::Vulkan | ActiveBackendKind::Cpu => {
                ([n_q as u32, batch as u32, 1], [128, 1, 1])
            }
        };
        let steps = vec![DispatchStep {
            symbol: "laminar_gqa_attn_bf16_batched",
            buf_indices: vec![0, 1, 2, 3, 4, 5],
            scalars: vec![
                ScalarArg::U32(batch as u32),
                ScalarArg::U32(n_q as u32),
                ScalarArg::U32(n_kv as u32),
                ScalarArg::U32(head_dim as u32),
                ScalarArg::F32(scale),
                ScalarArg::U32(window as u32),
                ScalarArg::U32(kv_cap as u32),
                ScalarArg::U32(1),
                ScalarArg::U32(1),
                ScalarArg::U32(slot_kv_stride as u32),
            ],
            grid,
            block,
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        let contract = VerifyContract {
            max_abs_err: 0.05,
            max_rel_l2_err: 2.0e-2,
            guard_canary_bytes: guard,
            ..VerifyContract::default()
        };
        results.push(evaluate_output_contract(
            "laminar_gqa_attn_bf16_batched",
            "batched_b3_swa_ring_wrap",
            VerifyInputSuite::PartialTileAndRingWrap,
            &backend,
            OutputElemFormat::Bf16,
            &bf16_vec_to_f64(&ref_y),
            &out.run1[4],
            &out.run2[4],
            out.guard_corrupted,
            &contract,
        ));
    }

    // 18. laminar_gqa_attn_bf16_batched_splitk (+ laminar_gqa_attn_splitk_reduce)
    if cfg.matches_kernel("laminar_gqa_attn_bf16_batched_splitk") {
        let batch = 3usize;
        let n_q = 16usize;
        let n_kv = 2usize;
        let head_dim = 128usize;
        let kv_cap = 64usize;
        let window = 48usize;
        let n_splits = 4usize;
        let slot_kv_stride = kv_cap * n_kv * head_dim;
        let pos_ids = vec![7u32, 35u32, 95u32];
        let scale = 1.0_f32 / (head_dim as f32).sqrt();

        let q = synth_bf16(batch * n_q * head_dim, TestInputSuite::NormalRandom, 1801);
        let kv_k = synth_bf16(batch * slot_kv_stride, TestInputSuite::NormalRandom, 1802);
        let kv_v = synth_bf16(batch * slot_kv_stride, TestInputSuite::NormalRandom, 1803);
        let gate = synth_bf16(batch * n_q * head_dim, TestInputSuite::NormalRandom, 1804);

        let ref_y = ref_gqa_attn_bf16_batched(
            &q,
            &kv_k,
            &kv_v,
            Some(&gate),
            &pos_ids,
            batch,
            n_q,
            n_kv,
            head_dim,
            f64::from(scale),
            window,
            kv_cap,
            true,
            slot_kv_stride,
        );

        let part_o_elems = batch * n_q * n_splits * head_dim;
        let part_ml_elems = batch * n_q * n_splits * 2;
        let bufs = vec![
            GuardedBufArg::input_bf16(&q),
            GuardedBufArg::input_bf16(&kv_k),
            GuardedBufArg::input_bf16(&kv_v),
            GuardedBufArg::output_f32(part_o_elems),
            GuardedBufArg::output_f32(part_ml_elems),
            GuardedBufArg::input_u32(&pos_ids),
            GuardedBufArg::input_bf16(&gate),
            GuardedBufArg::output_bf16(batch * n_q * head_dim),
        ];
        let (sk_grid, sk_block, red_block) = match kind {
            ActiveBackendKind::Metal4 | ActiveBackendKind::Metal31 => (
                [n_kv as u32, batch as u32, n_splits as u32],
                [128, 1, 1],
                [32, 1, 1],
            ),
            ActiveBackendKind::Cuda => (
                [n_q as u32, batch as u32, n_splits as u32],
                [32, 1, 1],
                [head_dim as u32, 1, 1],
            ),
            ActiveBackendKind::Rocm | ActiveBackendKind::Vulkan | ActiveBackendKind::Cpu => (
                [n_q as u32, batch as u32, n_splits as u32],
                [128, 1, 1],
                [128, 1, 1],
            ),
        };
        let steps = vec![
            DispatchStep {
                symbol: "laminar_gqa_attn_bf16_batched_splitk",
                buf_indices: vec![0, 1, 2, 3, 4, 5],
                scalars: vec![
                    ScalarArg::U32(batch as u32),
                    ScalarArg::U32(n_q as u32),
                    ScalarArg::U32(n_kv as u32),
                    ScalarArg::U32(head_dim as u32),
                    ScalarArg::F32(scale),
                    ScalarArg::U32(window as u32),
                    ScalarArg::U32(kv_cap as u32),
                    ScalarArg::U32(1),
                    ScalarArg::U32(n_splits as u32),
                    ScalarArg::U32(slot_kv_stride as u32),
                ],
                grid: sk_grid,
                block: sk_block,
            },
            DispatchStep {
                symbol: "laminar_gqa_attn_splitk_reduce",
                buf_indices: vec![3, 4, 6, 7],
                scalars: vec![
                    ScalarArg::U32(batch as u32),
                    ScalarArg::U32(n_q as u32),
                    ScalarArg::U32(head_dim as u32),
                    ScalarArg::U32(n_splits as u32),
                    ScalarArg::U32(1),
                ],
                grid: [n_q as u32, batch as u32, 1],
                block: red_block,
            },
        ];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        let contract = VerifyContract {
            max_abs_err: 0.05,
            max_rel_l2_err: 2.0e-2,
            guard_canary_bytes: guard,
            ..VerifyContract::default()
        };
        results.push(evaluate_output_contract(
            "laminar_gqa_attn_bf16_batched_splitk",
            "batched_b3_ring_sp4",
            VerifyInputSuite::PartialTileAndRingWrap,
            &backend,
            OutputElemFormat::Bf16,
            &bf16_vec_to_f64(&ref_y),
            &out.run1[7],
            &out.run2[7],
            out.guard_corrupted,
            &contract,
        ));
    }

    // 19. laminar_gqa_attn_nvfp4_splitk_batched (+ ScaleRescaleStress on K/V)
    if cfg.matches_kernel("laminar_gqa_attn_nvfp4_splitk_batched") {
        let batch = 3usize;
        let n_q = 16usize;
        let n_kv = 2usize;
        let head_dim = 128usize;
        let n_splits = 4usize;
        let pos_ids = vec![15u32, 31u32, 23u32];
        let slot_tok_offsets = vec![0u32, 32u32, 64u32];
        let total_tok_slots = 96usize;
        let scale = 1.0_f32 / (head_dim as f32).sqrt();
        let stress = cfg.stress;

        let mut q = synth_bf16(batch * n_q * head_dim, TestInputSuite::NormalRandom, 1901);
        if stress {
            for item in &mut q {
                *item = f64_to_bf16(bf16_to_f64(*item) * 0.05);
            }
        }
        let gate = synth_bf16(batch * n_q * head_dim, TestInputSuite::NormalRandom, 1902);
        let kv_rows = total_tok_slots * n_kv;
        let (kv_k_u8, mut kv_k_sc, _) = synth_nvfp4_weights(kv_rows, head_dim, false, 1903);
        let (kv_v_u8, kv_v_sc, _) = synth_nvfp4_weights(kv_rows, head_dim, stress, 1904);
        if stress {
            let k_stress = [
                f64_to_fp8_e4m3(4.0),
                f64_to_fp8_e4m3(8.0),
                f64_to_fp8_e4m3(16.0),
                f64_to_fp8_e4m3(1.0 / 512.0),
            ];
            for (i, s) in kv_k_sc.iter_mut().enumerate() {
                *s = k_stress[i % k_stress.len()];
            }
        }

        let ref_y = ref_gqa_attn_nvfp4_batched(
            &q,
            &kv_k_u8,
            &kv_k_sc,
            &kv_v_u8,
            &kv_v_sc,
            Some(&gate),
            &pos_ids,
            &slot_tok_offsets,
            batch,
            n_q,
            n_kv,
            head_dim,
            f64::from(scale),
        );

        let part_o_elems = batch * n_q * n_splits * head_dim;
        let part_ml_elems = batch * n_q * n_splits * 2;
        let bufs = vec![
            GuardedBufArg::input_bf16(&q),
            GuardedBufArg::input_u8(kv_k_u8),
            GuardedBufArg::input_u8(kv_k_sc),
            GuardedBufArg::input_u8(kv_v_u8),
            GuardedBufArg::input_u8(kv_v_sc),
            GuardedBufArg::output_f32(part_o_elems),
            GuardedBufArg::output_f32(part_ml_elems),
            GuardedBufArg::input_u32(&pos_ids),
            GuardedBufArg::input_u32(&slot_tok_offsets),
            GuardedBufArg::input_bf16(&gate),
            GuardedBufArg::output_bf16(batch * n_q * head_dim),
        ];
        let (sk_grid, red_block) = match kind {
            ActiveBackendKind::Metal4 | ActiveBackendKind::Metal31 => {
                ([n_kv as u32, batch as u32, n_splits as u32], [32, 1, 1])
            }
            ActiveBackendKind::Cuda => (
                [n_kv as u32, batch as u32, n_splits as u32],
                [head_dim as u32, 1, 1],
            ),
            ActiveBackendKind::Rocm | ActiveBackendKind::Vulkan | ActiveBackendKind::Cpu => {
                ([n_q as u32, batch as u32, n_splits as u32], [128, 1, 1])
            }
        };
        let steps = vec![
            DispatchStep {
                symbol: "laminar_gqa_attn_nvfp4_splitk_batched",
                buf_indices: vec![0, 1, 2, 3, 4, 5, 6, 7, 8],
                scalars: vec![
                    ScalarArg::U32(batch as u32),
                    ScalarArg::U32(n_q as u32),
                    ScalarArg::U32(n_kv as u32),
                    ScalarArg::U32(head_dim as u32),
                    ScalarArg::F32(scale),
                    ScalarArg::U32(n_splits as u32),
                ],
                grid: sk_grid,
                block: [128, 1, 1],
            },
            DispatchStep {
                symbol: "laminar_gqa_attn_splitk_reduce",
                buf_indices: vec![5, 6, 9, 10],
                scalars: vec![
                    ScalarArg::U32(batch as u32),
                    ScalarArg::U32(n_q as u32),
                    ScalarArg::U32(head_dim as u32),
                    ScalarArg::U32(n_splits as u32),
                    ScalarArg::U32(1),
                ],
                grid: [n_q as u32, batch as u32, 1],
                block: red_block,
            },
        ];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        let contract = VerifyContract {
            max_abs_err: if stress { 32.0 } else { 0.1 },
            max_rel_l2_err: 2.5e-2,
            guard_canary_bytes: guard,
            ..VerifyContract::default()
        };
        results.push(evaluate_output_contract(
            "laminar_gqa_attn_nvfp4_splitk_batched",
            if stress {
                "batched_b3_scale_stress_sp4"
            } else {
                "batched_b3_normal_sp4"
            },
            if stress {
                VerifyInputSuite::ScaleRescaleStress
            } else {
                VerifyInputSuite::NormalRandom
            },
            &backend,
            OutputElemFormat::Bf16,
            &bf16_vec_to_f64(&ref_y),
            &out.run1[10],
            &out.run2[10],
            out.guard_corrupted,
            &contract,
        ));
    }

    // 20. laminar_gqa_attn_splitk_reduce (standalone direct LSE reduction with empty split + gate)
    if cfg.matches_kernel("laminar_gqa_attn_splitk_reduce") {
        let n_toks = 2usize;
        let n_q = 8usize;
        let head_dim = 128usize;
        let n_splits = 4usize;
        let mut part_o = vec![0.0_f32; n_toks * n_q * n_splits * head_dim];
        let mut part_ml = vec![0.0_f32; n_toks * n_q * n_splits * 2];
        for t in 0..n_toks {
            for qh in 0..n_q {
                for sp in 0..n_splits {
                    let slot = (t * n_q + qh) * n_splits + sp;
                    if sp == 3 {
                        // Empty split (l == 0) must be safely ignored.
                        part_ml[slot * 2] = -1e30;
                        part_ml[slot * 2 + 1] = 0.0;
                    } else {
                        part_ml[slot * 2] = (sp as f32) * 0.7 - 0.5 + (qh as f32) * 0.03;
                        part_ml[slot * 2 + 1] = 1.5 + (sp as f32) * 0.4;
                        for d in 0..head_dim {
                            part_o[slot * head_dim + d] =
                                (((slot * 19 + d) as f32) * 0.17).sin() * 2.0;
                        }
                    }
                }
            }
        }
        let gate = synth_bf16(n_toks * n_q * head_dim, TestInputSuite::NormalRandom, 2001);
        let mut ref_y = vec![0u16; n_toks * n_q * head_dim];
        for t in 0..n_toks {
            for qh in 0..n_q {
                let base = (t * n_q + qh) * n_splits;
                let mut m_max = f64::NEG_INFINITY;
                for sp in 0..n_splits {
                    if part_ml[(base + sp) * 2 + 1] > 0.0 {
                        m_max = m_max.max(f64::from(part_ml[(base + sp) * 2]));
                    }
                }
                let mut acc = vec![0.0_f64; head_dim];
                let mut l_tot = 0.0_f64;
                for sp in 0..n_splits {
                    let l_sp = f64::from(part_ml[(base + sp) * 2 + 1]);
                    if l_sp > 0.0 {
                        let w = (f64::from(part_ml[(base + sp) * 2]) - m_max).exp();
                        l_tot += l_sp * w;
                        for d in 0..head_dim {
                            acc[d] += f64::from(part_o[(base + sp) * head_dim + d]) * w;
                        }
                    }
                }
                let q_off = (t * n_q + qh) * head_dim;
                for d in 0..head_dim {
                    let g = 1.0 / (1.0 + (-bf16_to_f64(gate[q_off + d])).exp());
                    ref_y[q_off + d] = f64_to_bf16((acc[d] / l_tot) * g);
                }
            }
        }
        let red_block = match kind {
            ActiveBackendKind::Metal4 | ActiveBackendKind::Metal31 => [32, 1, 1],
            ActiveBackendKind::Cuda
            | ActiveBackendKind::Rocm
            | ActiveBackendKind::Vulkan
            | ActiveBackendKind::Cpu => [head_dim as u32, 1, 1],
        };
        let bufs = vec![
            GuardedBufArg::input_f32(&part_o),
            GuardedBufArg::input_f32(&part_ml),
            GuardedBufArg::input_bf16(&gate),
            GuardedBufArg::output_bf16(n_toks * n_q * head_dim),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_gqa_attn_splitk_reduce",
            buf_indices: vec![0, 1, 2, 3],
            scalars: vec![
                ScalarArg::U32(n_toks as u32),
                ScalarArg::U32(n_q as u32),
                ScalarArg::U32(head_dim as u32),
                ScalarArg::U32(n_splits as u32),
                ScalarArg::U32(1),
            ],
            grid: [n_q as u32, n_toks as u32, 1],
            block: red_block,
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        let contract = VerifyContract {
            max_abs_err: 0.03,
            max_rel_l2_err: 1.5e-2,
            guard_canary_bytes: guard,
            ..VerifyContract::default()
        };
        results.push(evaluate_output_contract(
            "laminar_gqa_attn_splitk_reduce",
            "standalone_lse_reduce_gated",
            VerifyInputSuite::NormalRandom,
            &backend,
            OutputElemFormat::Bf16,
            &bf16_vec_to_f64(&ref_y),
            &out.run1[3],
            &out.run2[3],
            out.guard_corrupted,
            &contract,
        ));
    }

    Ok(())
}
