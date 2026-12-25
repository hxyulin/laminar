//! Apple10 Metal 4 Flash-MLA fast prefill (`m4_32h_fast`) and Split-KV multi-head decode
//! (`m4_32h_splitk` + `laminar_mla_splitk_reduce_bf16`) FP64 oracle parity tests.

use laminar_core::dsl::{
    CanonicalBundleSpec, CanonicalWeightPrecision, LaminarMlaSparseKvShareSplitKParams,
    LaminarMlaSplitKReduceParams, emit_canonical_metal4_fast_paths_source,
};
use laminar_runtime::{KernelCache, MetalLanguageVersion, MetalRuntime};

use super::common::{
    Rng, as_bytes, assert_bf16_close, bf16_bits_to_f64, f32_to_bf16_bits, read_bf16_f64,
    upload_slice,
};

#[repr(C)]
#[derive(Clone, Copy)]
struct MlaSparseParams {
    n_tokens: u32,
    n_heads: u32,
    qk_dim: u32,
    v_dim: u32,
    kv_len: u32,
    topk: u32,
    q_pos0: u32,
    causal: u32,
    softmax_scale: f32,
}

#[expect(
    clippy::too_many_arguments,
    reason = "Independent FP64 attention reference oracle takes all problem dimensions and slices directly."
)]
fn mla_sparse_fp64_reference(
    q_bf: &[u16],
    kv_bf: &[u16],
    idx: &[i32],
    sink: &[f32],
    n_tokens: usize,
    n_heads: usize,
    kv_len: usize,
    topk: usize,
    q_pos0: usize,
    causal: bool,
    scale: f32,
) -> Vec<f64> {
    const QK_DIM: usize = 576;
    const V_DIM: usize = 512;
    let mut expected = vec![0.0f64; n_tokens * n_heads * V_DIM];
    for t in 0..n_tokens {
        let max_pos = q_pos0 + t;
        for h in 0..n_heads {
            let mut scores = Vec::new();
            for j in 0..topk {
                let Ok(row) = usize::try_from(idx[t * topk + j]) else {
                    continue;
                };
                if row >= kv_len || (causal && row > max_pos) {
                    continue;
                }
                let mut dot = 0.0f64;
                for d in 0..QK_DIM {
                    let qv = bf16_bits_to_f64(q_bf[(t * n_heads + h) * QK_DIM + d]);
                    let kv = bf16_bits_to_f64(kv_bf[row * QK_DIM + d]);
                    dot += qv * kv;
                }
                scores.push((row, dot * f64::from(scale)));
            }
            if scores.is_empty() {
                continue;
            }
            let mut m = f64::from(sink[h]);
            for &(_, sc) in &scores {
                m = m.max(sc);
            }
            let mut denom = (f64::from(sink[h]) - m).exp();
            for &(_, sc) in &scores {
                denom += (sc - m).exp();
            }
            for &(row, sc) in &scores {
                let w = (sc - m).exp() / denom;
                for d in 0..V_DIM {
                    expected[(t * n_heads + h) * V_DIM + d] +=
                        w * bf16_bits_to_f64(kv_bf[row * QK_DIM + d]);
                }
            }
        }
    }
    expected
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    reason = "Test index generator produces small bounded i32 KV positions."
)]
fn build_mixed_sparse_indices(
    n_tokens: usize,
    kv_len: usize,
    topk: usize,
    q_pos0: usize,
    causal: bool,
    rng: &mut Rng,
) -> Vec<i32> {
    let mut idx = vec![-1i32; n_tokens * topk];
    for t in 0..n_tokens {
        // Leave last row completely masked when M > 1 to exercise valid == 0 zero-fill path.
        if n_tokens > 1 && t == n_tokens - 1 {
            continue;
        }
        let valid_cap = if causal {
            (q_pos0 + t + 1).min(kv_len)
        } else {
            kv_len
        };
        for j in 0..topk {
            // Exercise all-valid 128-tile (first tile [0..128) when t % 2 == 0 and valid_cap > 0),
            // all-invalid middle 128-tile ([128..256) when topk >= 384 and t == 0),
            // and partial-invalid tiles (mix of -1, OOB >= kv_len, causally masked, valid).
            if topk >= 384 && t == 0 && (128..256).contains(&j) {
                idx[t * topk + j] = -1;
            } else if t % 2 == 0 && j < 128 && valid_cap > 0 {
                idx[t * topk + j] = (rng.next_u32() as usize % valid_cap) as i32;
            } else if j % 7 == 0 {
                idx[t * topk + j] = -1;
            } else {
                idx[t * topk + j] = (rng.next_u32() as usize % (kv_len + 6)) as i32;
            }
        }
    }
    idx
}

#[test]
#[expect(
    clippy::too_many_lines,
    clippy::cast_possible_truncation,
    reason = "Comprehensive FP64 oracle parity test matrix for m4_32h_fast across M, H, topk, and causal modes."
)]
fn metal4_mla_32h_fast_prefill_fp64_parity() {
    let dir = tempfile::tempdir().expect("tempdir");
    let cache = KernelCache::new(dir.path()).expect("KernelCache::new");
    if !MetalRuntime::is_available(&cache) {
        return;
    }
    let rt = MetalRuntime::new(&cache).expect("MetalRuntime::new");
    if !rt.supports_metal4_mpp() {
        return;
    }

    let mut spec = CanonicalBundleSpec::default();
    spec.weight_precisions.push(CanonicalWeightPrecision::Bf16);
    spec.include_frontier_ops = true;
    let src = emit_canonical_metal4_fast_paths_source(&spec).expect("emit standalone fast paths");
    let lib = rt
        .compile_library_with_version(&src, MetalLanguageVersion::Auto)
        .expect("compile Metal 4 fast paths");
    let pipe = rt
        .library_pipeline(&lib, "laminar_mla_sparse_kv_share_attn_sink_m4_32h_fast")
        .expect("m4_32h_fast pipeline");

    let mut rng = Rng::new(0x2026_1225_00fa_5701);
    let scale = 1.0f32 / (576.0f32).sqrt();

    // Cover M=1, 16, 64; H=32 & H=64; causal=0/1; topk=256/512 (plus non-128-multiple 192).
    let cases: &[(usize, usize, usize, usize, usize, bool)] = &[
        (1, 32, 320, 256, 260, true),
        (1, 64, 320, 256, 200, false),
        (16, 32, 600, 512, 420, true),
        (16, 64, 600, 256, 400, false),
        (64, 32, 600, 512, 480, true),
        (64, 64, 300, 192, 210, true),
    ];

    for &(m, h, kv_len, topk, q_pos0, causal) in cases {
        let q_host: Vec<u16> = (0..m * h * 576)
            .map(|_| f32_to_bf16_bits(rng.next_f32(-0.35, 0.35)))
            .collect();
        let kv_host: Vec<u16> = (0..kv_len * 576)
            .map(|_| f32_to_bf16_bits(rng.next_f32(-0.35, 0.35)))
            .collect();
        let sink: Vec<f32> = (0..h).map(|_| rng.next_f32(-2.0, 1.5)).collect();
        let idx = build_mixed_sparse_indices(m, kv_len, topk, q_pos0, causal, &mut rng);

        let expected = mla_sparse_fp64_reference(
            &q_host, &kv_host, &idx, &sink, m, h, kv_len, topk, q_pos0, causal, scale,
        );

        let q_buf = upload_slice(&rt, &q_host);
        let kv_buf = upload_slice(&rt, &kv_host);
        let idx_buf = upload_slice(&rt, &idx);
        let sk_buf = upload_slice(&rt, &sink);
        let mut out_buf = rt.alloc_buffer(m * h * 512 * 2).expect("out_buf");
        out_buf.as_bytes_mut().fill(0x55);

        let params = MlaSparseParams {
            n_tokens: m as u32,
            n_heads: h as u32,
            qk_dim: 576,
            v_dim: 512,
            kv_len: kv_len as u32,
            topk: topk as u32,
            q_pos0: q_pos0 as u32,
            causal: u32::from(causal),
            softmax_scale: scale,
        };
        rt.dispatch_device_buffers(
            &pipe,
            &[&q_buf, &kv_buf, &idx_buf, &sk_buf, &out_buf],
            as_bytes(&params),
            [(h / 32) as u32, m as u32, 1],
            [128, 1, 1],
            1,
        )
        .expect("dispatch m4_32h_fast");

        let got = read_bf16_f64(&out_buf, m * h * 512);
        let label = format!("m4_32h_fast(M={m},H={h},topk={topk},causal={causal})");
        assert_bf16_close(&label, &got, &expected, 2.0e-2, 1.5e-2);
    }

    // Explicit all-invalid single-row edge case (M=1, all -1 indices -> exact zero output).
    {
        let (m, h, kv_len, topk) = (1usize, 32usize, 64usize, 256usize);
        let q_host = vec![f32_to_bf16_bits(0.25); m * h * 576];
        let kv_host = vec![f32_to_bf16_bits(0.5); kv_len * 576];
        let idx = vec![-1i32; m * topk];
        let sink = vec![0.5f32; h];
        let expected = vec![0.0f64; m * h * 512];

        let q_buf = upload_slice(&rt, &q_host);
        let kv_buf = upload_slice(&rt, &kv_host);
        let idx_buf = upload_slice(&rt, &idx);
        let sk_buf = upload_slice(&rt, &sink);
        let mut out_buf = rt.alloc_buffer(m * h * 512 * 2).expect("out_buf");
        out_buf.as_bytes_mut().fill(0x55);

        let params = MlaSparseParams {
            n_tokens: 1,
            n_heads: 32,
            qk_dim: 576,
            v_dim: 512,
            kv_len: kv_len as u32,
            topk: topk as u32,
            q_pos0: 0,
            causal: 1,
            softmax_scale: scale,
        };
        rt.dispatch_device_buffers(
            &pipe,
            &[&q_buf, &kv_buf, &idx_buf, &sk_buf, &out_buf],
            as_bytes(&params),
            [1, 1, 1],
            [128, 1, 1],
            1,
        )
        .expect("dispatch m4_32h_fast all-invalid");

        let got = read_bf16_f64(&out_buf, m * h * 512);
        assert_bf16_close("m4_32h_fast_all_invalid", &got, &expected, 1e-6, 1e-6);
    }
}

type SplitKCase = (usize, usize, usize, usize, usize, bool, &'static [u32]);

#[test]
#[expect(
    clippy::too_many_lines,
    clippy::cast_possible_truncation,
    reason = "Comprehensive FP64 oracle parity test matrix for m4_32h_splitk + mla_splitk_reduce_bf16 across M, H, n_splits, and empty-split cases."
)]
fn metal4_mla_32h_splitk_decode_fp64_parity() {
    let dir = tempfile::tempdir().expect("tempdir");
    let cache = KernelCache::new(dir.path()).expect("KernelCache::new");
    if !MetalRuntime::is_available(&cache) {
        return;
    }
    let rt = MetalRuntime::new(&cache).expect("MetalRuntime::new");
    if !rt.supports_metal4_mpp() {
        return;
    }

    let mut spec = CanonicalBundleSpec::default();
    spec.weight_precisions.push(CanonicalWeightPrecision::Bf16);
    spec.include_frontier_ops = true;
    let src = emit_canonical_metal4_fast_paths_source(&spec).expect("emit standalone fast paths");
    let lib = rt
        .compile_library_with_version(&src, MetalLanguageVersion::Auto)
        .expect("compile Metal 4 fast paths");
    let pipe_s1 = rt
        .library_pipeline(&lib, "laminar_mla_sparse_kv_share_attn_sink_m4_32h_splitk")
        .expect("m4_32h_splitk pipeline");
    let pipe_s2 = rt
        .library_pipeline(&lib, "laminar_mla_splitk_reduce_bf16")
        .expect("mla_splitk_reduce_bf16 pipeline");

    let mut rng = Rng::new(0x2026_1225_5917_cafe);
    let scale = 1.0f32 / (576.0f32).sqrt();

    // Cover M=1, 6; H=32 & H=64; n_splits=1 (multi-tile), 4 (128 or 64), 8 (64 + empty splits!),
    // causal=1 & attn_sink.
    let cases: &[SplitKCase] = &[
        (1, 32, 320, 256, 260, true, &[1, 4, 8]),
        (1, 64, 600, 512, 480, true, &[1, 4, 8]),
        (6, 32, 600, 512, 450, true, &[1, 4, 8]),
        (6, 64, 320, 256, 200, true, &[1, 4, 8]),
        // topk=192 with n_splits=8 guarantees empty splits (j_lo >= j_hi) AND span<=64 splits!
        (6, 32, 240, 192, 180, true, &[1, 2, 4, 8]),
    ];

    for &(m, h, kv_len, topk, q_pos0, causal, splits_list) in cases {
        let q_host: Vec<u16> = (0..m * h * 576)
            .map(|_| f32_to_bf16_bits(rng.next_f32(-0.35, 0.35)))
            .collect();
        let kv_host: Vec<u16> = (0..kv_len * 576)
            .map(|_| f32_to_bf16_bits(rng.next_f32(-0.35, 0.35)))
            .collect();
        let sink: Vec<f32> = (0..h).map(|_| rng.next_f32(-2.0, 1.5)).collect();
        let idx = build_mixed_sparse_indices(m, kv_len, topk, q_pos0, causal, &mut rng);

        let expected = mla_sparse_fp64_reference(
            &q_host, &kv_host, &idx, &sink, m, h, kv_len, topk, q_pos0, causal, scale,
        );

        let q_buf = upload_slice(&rt, &q_host);
        let kv_buf = upload_slice(&rt, &kv_host);
        let idx_buf = upload_slice(&rt, &idx);
        let sk_buf = upload_slice(&rt, &sink);

        for &n_splits in splits_list {
            let ns = n_splits as usize;
            let mut part_o = rt.alloc_buffer(ns * m * h * 512 * 4).expect("part_o");
            let mut part_ml = rt.alloc_buffer(ns * m * h * 2 * 4).expect("part_ml");
            let mut out_buf = rt.alloc_buffer(m * h * 512 * 2).expect("out_buf");
            // Poison part_o with qNaN bytes (0x7f) to prove empty splits with l_s == 0 are never read!
            part_o.as_bytes_mut().fill(0x7f);
            part_ml.as_bytes_mut().fill(0x7f);
            out_buf.as_bytes_mut().fill(0x55);

            let p_s1 = LaminarMlaSparseKvShareSplitKParams {
                n_tokens: m as u32,
                n_heads: h as u32,
                qk_dim: 576,
                v_dim: 512,
                kv_len: kv_len as u32,
                topk: topk as u32,
                q_pos0: q_pos0 as u32,
                causal: u32::from(causal),
                softmax_scale: scale,
                n_splits,
            };
            rt.dispatch_device_buffers(
                &pipe_s1,
                &[&q_buf, &kv_buf, &idx_buf, &part_o, &part_ml],
                as_bytes(&p_s1),
                [(h / 32) as u32, m as u32, n_splits],
                [128, 1, 1],
                1,
            )
            .expect("dispatch m4_32h_splitk");

            let p_s2 = LaminarMlaSplitKReduceParams {
                n_tokens: m as u32,
                n_heads: h as u32,
                n_splits,
            };
            rt.dispatch_device_buffers(
                &pipe_s2,
                &[&part_o, &part_ml, &sk_buf, &out_buf],
                as_bytes(&p_s2),
                [h as u32, m as u32, 1],
                [128, 1, 1],
                1,
            )
            .expect("dispatch mla_splitk_reduce_bf16");

            let got = read_bf16_f64(&out_buf, m * h * 512);
            let label = format!("m4_32h_splitk(M={m},H={h},topk={topk},ns={n_splits})");
            assert_bf16_close(&label, &got, &expected, 2.0e-2, 1.5e-2);
        }
    }

    // Exercise Stage 2 reduce fallback path for n_splits > 64 (n_splits = 70 with empty splits).
    {
        let (m, h, ns) = (2usize, 32usize, 70usize);
        let mut part_o_host = vec![f32::NAN; ns * m * h * 512];
        let mut part_ml_host = vec![0.0f32; ns * m * h * 2];
        let sink: Vec<f32> = (0..h).map(|_| rng.next_f32(-1.5, 1.0)).collect();
        let mut expected = vec![0.0f64; m * h * 512];

        for t in 0..m {
            for (hi, &sink_h) in sink.iter().enumerate() {
                let th = t * h + hi;
                let mut m_max = f64::from(sink_h) * std::f64::consts::LOG2_E;
                let mut any = false;
                for s in 0..ns {
                    // Leave every 3rd split empty (and leave t==1 completely empty).
                    if t == 1 || s % 3 == 0 {
                        part_ml_host[(s * m * h + th) * 2] = -1.0e30;
                        part_ml_host[(s * m * h + th) * 2 + 1] = 0.0;
                        continue;
                    }
                    any = true;
                    let ms = rng.next_f32(-2.0, 2.0);
                    let ls = rng.next_f32(0.5, 4.0);
                    part_ml_host[(s * m * h + th) * 2] = ms;
                    part_ml_host[(s * m * h + th) * 2 + 1] = ls;
                    m_max = m_max.max(f64::from(ms));
                    for d in 0..512 {
                        part_o_host[(s * m * h + th) * 512 + d] = rng.next_f32(-0.5, 0.5);
                    }
                }
                if !any {
                    continue;
                }
                let mut denom = (f64::from(sink_h) * std::f64::consts::LOG2_E - m_max).exp2();
                for s in 0..ns {
                    let ls = f64::from(part_ml_host[(s * m * h + th) * 2 + 1]);
                    if ls > 0.0 {
                        let ms = f64::from(part_ml_host[(s * m * h + th) * 2]);
                        let w = (ms - m_max).exp2();
                        denom += ls * w;
                        for d in 0..512 {
                            expected[th * 512 + d] +=
                                w * f64::from(part_o_host[(s * m * h + th) * 512 + d]);
                        }
                    }
                }
                for d in 0..512 {
                    expected[th * 512 + d] /= denom;
                }
            }
        }

        let po_buf = upload_slice(&rt, &part_o_host);
        let pml_buf = upload_slice(&rt, &part_ml_host);
        let sk_buf = upload_slice(&rt, &sink);
        let mut out_buf = rt.alloc_buffer(m * h * 512 * 2).expect("out_buf");
        out_buf.as_bytes_mut().fill(0x55);
        let p_s2 = LaminarMlaSplitKReduceParams {
            n_tokens: m as u32,
            n_heads: h as u32,
            n_splits: ns as u32,
        };
        rt.dispatch_device_buffers(
            &pipe_s2,
            &[&po_buf, &pml_buf, &sk_buf, &out_buf],
            as_bytes(&p_s2),
            [h as u32, m as u32, 1],
            [128, 1, 1],
            1,
        )
        .expect("dispatch reduce ns=70");

        let got = read_bf16_f64(&out_buf, m * h * 512);
        assert_bf16_close("mla_splitk_reduce_ns70", &got, &expected, 2.0e-2, 1.5e-2);
    }
}
