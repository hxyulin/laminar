//! Live Apple Silicon MSL 3.1+ & Apple10 Metal 4 (`mpp::tensor_ops::matmul2d`) FP64 oracle
//! parity tests for the prefill & long-context fast paths:
//! - Compressed Indexer Group Scoring (`laminar_compressed_indexer_group_score_m4_prefill` &
//!   `laminar_compressed_indexer_group_score_fast_m2_8`),
//! - Multi-Group Register-Resident Top-K MoE Router (`laminar_moe_router_group_topk_grouped_fast`),
//! - Wide Prefill INT4-G128 MoE CSR (`laminar_moe_int4_g128_{gu,dn}_csr_m4_prefill`), and
//! - 64x64x64 Strided BF16 BMM (`laminar_bmm_strided_bf16_m4_64x64x64`).

use laminar_core::dsl::{CanonicalBundleSpec, emit_canonical_metal4_fast_paths_source};
use laminar_runtime::{KernelCache, MetalLanguageVersion, MetalPipelineOptions, MetalRuntime};

use super::common::{
    BmmDims, MoeDnDims, MoeGuDims, Rng, as_bytes, assert_bf16_close, bf16_bits_to_f64,
    f32_to_bf16_bits, read_bf16_f64, read_f32, read_u32, upload_slice,
};

#[repr(C)]
#[derive(Clone, Copy)]
struct CompressedIndexerScoreParams {
    n_queries: u32,
    n_groups: u32,
    n_heads: u32,
    head_dim: u32,
    scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RouterGroupTopkParams {
    n_tokens: u32,
    num_experts: u32,
    top_k: u32,
    n_group: u32,
    topk_group: u32,
    scoring_mode: u32,
    has_bias: u32,
    renorm: u32,
    routed_scaling_factor: f32,
}

struct RouterCase {
    label: &'static str,
    n_tokens: usize,
    num_experts: usize,
    top_k: usize,
    n_group: usize,
    topk_group: usize,
    scale: f32,
}

struct MoeCase {
    label: &'static str,
    nt: usize,
    tk: usize,
    ne: usize,
    hd: usize,
    id: usize,
    swiglu_lim: f32,
    explicit_counts: &'static [usize],
}

#[expect(
    clippy::too_many_arguments,
    reason = "Matches canonical laminar_moe_router_group_topk ABI for FP64 oracle verification."
)]
fn ref_router_group_topk_fp64(
    logits: &[f32],
    bias: &[f32],
    n_tokens: usize,
    num_experts: usize,
    top_k: usize,
    n_group: usize,
    topk_group: usize,
    scoring_mode: u32,
    has_bias: bool,
    renorm: bool,
    routed_scaling_factor: f64,
) -> (Vec<u32>, Vec<f64>) {
    let mut exp_ids = Vec::with_capacity(n_tokens * top_k);
    let mut exp_wts = Vec::with_capacity(n_tokens * top_k);
    for t in 0..n_tokens {
        let row = &logits[t * num_experts..(t + 1) * num_experts];
        let mut scores = vec![0.0f64; num_experts];
        if scoring_mode == 0 {
            let rmax = f64::from(row.iter().copied().fold(f32::NEG_INFINITY, f32::max));
            let mut sum = 0.0f64;
            for (e, &lv) in row.iter().enumerate() {
                let ex = (f64::from(lv) - rmax).exp();
                scores[e] = ex;
                sum += ex;
            }
            let inv_s = 1.0 / (sum + 1e-20);
            for s in &mut scores {
                *s *= inv_s;
            }
        } else if scoring_mode == 1 {
            for (e, &lv) in row.iter().enumerate() {
                scores[e] = 1.0 / (1.0 + (-f64::from(lv)).exp());
            }
        } else {
            for (e, &lv) in row.iter().enumerate() {
                let lf = f64::from(lv);
                let sp = if lf > 20.0 { lf } else { (1.0 + lf.exp()).ln() };
                scores[e] = sp.max(0.0).sqrt();
            }
        }

        let mut sel: Vec<f64> = (0..num_experts)
            .map(|e| scores[e] + if has_bias { f64::from(bias[e]) } else { 0.0 })
            .collect();

        if n_group > 1 && topk_group < n_group {
            let gs = num_experts / n_group;
            let mut grp_scores = vec![0.0f64; n_group];
            for (g, gs_slot) in grp_scores.iter_mut().enumerate() {
                let mut b1 = -1.0e30f64;
                let mut b2 = -1.0e30f64;
                for j in 0..gs {
                    let v = sel[g * gs + j];
                    if v > b1 {
                        b2 = b1;
                        b1 = v;
                    } else if v > b2 {
                        b2 = v;
                    }
                }
                *gs_slot = if gs >= 2 { b1 + b2 } else { b1 };
            }
            let mut grp_ok = vec![false; n_group];
            for _ in 0..topk_group {
                let mut best_v = f64::NEG_INFINITY;
                let mut best_g = 0usize;
                for g in 0..n_group {
                    if !grp_ok[g] && grp_scores[g] > best_v {
                        best_v = grp_scores[g];
                        best_g = g;
                    }
                }
                grp_ok[best_g] = true;
            }
            for (e, s) in sel.iter_mut().enumerate() {
                if !grp_ok[e / gs] {
                    *s = -1.0e30;
                }
            }
        }

        let mut order: Vec<(usize, f64)> = sel.into_iter().enumerate().collect();
        order.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let wsum: f64 = order[..top_k].iter().map(|&(e, _)| scores[e]).sum();
        let scale = if renorm {
            routed_scaling_factor / (wsum + 1e-20)
        } else {
            routed_scaling_factor
        };
        for &(e, _) in &order[..top_k] {
            exp_ids.push(e as u32);
            exp_wts.push(scores[e] * scale);
        }
    }
    (exp_ids, exp_wts)
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "Tests both MSL 3.1+ m2_8 and Metal 4 prefill compressed indexer kernels across edge shapes."
)]
fn compressed_indexer_group_score_prefill_and_m2_8_fp64_parity() {
    let cache = KernelCache::default_dir().expect("cache");
    let Ok(rt) = MetalRuntime::new(&cache) else {
        return;
    };
    let spec = CanonicalBundleSpec::dense_bf16_decoder();
    let src = emit_canonical_metal4_fast_paths_source(&spec).expect("emit dense BF16 fast paths");
    let lib = rt
        .compile_library_with_version(&src, MetalLanguageVersion::Auto)
        .expect("compile dense BF16 library");
    let has_m4 = rt.supports_metal4_mpp();

    let pipe_m2_8 = rt
        .library_pipeline(&lib, "laminar_compressed_indexer_group_score_fast_m2_8")
        .expect("laminar_compressed_indexer_group_score_fast_m2_8");
    let pipe_m4 = if has_m4 {
        Some(
            rt.library_pipeline(&lib, "laminar_compressed_indexer_group_score_m4_prefill")
                .expect("laminar_compressed_indexer_group_score_m4_prefill"),
        )
    } else {
        None
    };

    let mut rng = Rng::new(0x1D3C_5C04_E001);
    let cases: &[(&str, usize, usize, usize, f32)] = &[
        ("minimal_1x1x1", 1, 1, 1, 1.0),
        ("odd_h3_m2", 2, 17, 3, 0.125),
        ("verify_m6_g131_h32", 6, 131, 32, 0.088_388_35),
        ("verify_m8_g259_h64", 8, 259, 64, 0.088_388_35),
        ("multi_chunk_m11_g37_h19", 11, 37, 19, 0.25),
        ("prefill_unaligned_m67_g131_h32", 67, 131, 32, 0.088_388_35),
    ];

    for &(label, n_queries, n_groups, n_heads, scale) in cases {
        let head_dim = 128usize;
        let q: Vec<f32> = (0..n_queries * n_heads * head_dim)
            .map(|_| rng.next_f32(-0.5, 0.5))
            .collect();
        let kg: Vec<f32> = (0..n_groups * head_dim)
            .map(|_| rng.next_f32(-0.5, 0.5))
            .collect();
        let w: Vec<f32> = (0..n_queries * n_heads)
            .map(|_| rng.next_f32(0.01, 0.5))
            .collect();

        let mut expected = vec![0.0f64; n_queries * n_groups];
        for qi in 0..n_queries {
            for g in 0..n_groups {
                let mut tot = 0.0f64;
                for h in 0..n_heads {
                    let mut d = 0.0f64;
                    let qb = (qi * n_heads + h) * head_dim;
                    let kb = g * head_dim;
                    for c in 0..head_dim {
                        d += f64::from(q[qb + c]) * f64::from(kg[kb + c]);
                    }
                    tot += d.max(0.0) * f64::from(w[qi * n_heads + h]) * f64::from(scale);
                }
                expected[qi * n_groups + g] = tot;
            }
        }

        let q_buf = upload_slice(&rt, &q);
        let k_buf = upload_slice(&rt, &kg);
        let w_buf = upload_slice(&rt, &w);
        let p = CompressedIndexerScoreParams {
            n_queries: n_queries as u32,
            n_groups: n_groups as u32,
            n_heads: n_heads as u32,
            head_dim: head_dim as u32,
            scale,
        };

        // Test MSL 3.1+ fast_m2_8 (also exercises multi-chunk q0 += 8 when n_queries > 8)
        {
            let o_buf = rt.alloc_buffer(n_queries * n_groups * 4).expect("o_buf");
            rt.dispatch_device_buffers(
                &pipe_m2_8,
                &[&q_buf, &k_buf, &w_buf, &o_buf],
                as_bytes(&p),
                [(n_groups as u32).div_ceil(2), 1, 1],
                [128, 1, 1],
                1,
            )
            .expect("dispatch fast_m2_8");
            let got: Vec<f64> = read_f32(&o_buf, n_queries * n_groups)
                .into_iter()
                .map(f64::from)
                .collect();
            assert_bf16_close(
                &format!("idx_score_fast_m2_8/{label}"),
                &got,
                &expected,
                1e-4,
                1e-4,
            );
        }

        // Test Metal 4 prefill kernel
        if let Some(ref pipe) = pipe_m4 {
            let o_buf = rt.alloc_buffer(n_queries * n_groups * 4).expect("o_buf");
            rt.dispatch_device_buffers(
                pipe,
                &[&q_buf, &k_buf, &w_buf, &o_buf],
                as_bytes(&p),
                [
                    (n_groups as u32).div_ceil(32),
                    (n_queries as u32).div_ceil(16),
                    1,
                ],
                [128, 1, 1],
                1,
            )
            .expect("dispatch m4_prefill");
            let got: Vec<f64> = read_f32(&o_buf, n_queries * n_groups)
                .into_iter()
                .map(f64::from)
                .collect();
            assert_bf16_close(
                &format!("idx_score_m4_prefill/{label}"),
                &got,
                &expected,
                1e-4,
                1e-4,
            );
        }
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "Tests grouped register-resident MoE router across all n_group paths, scoring modes, bias/renorm flags, and ties."
)]
fn moe_router_group_topk_grouped_fast_fp64_parity() {
    let cache = KernelCache::default_dir().expect("cache");
    let Ok(rt) = MetalRuntime::new(&cache) else {
        return;
    };
    let spec = CanonicalBundleSpec::dense_bf16_decoder();
    let src = emit_canonical_metal4_fast_paths_source(&spec).expect("emit dense BF16 fast paths");
    let lib = rt
        .compile_library_with_version(&src, MetalLanguageVersion::Auto)
        .expect("compile dense BF16 library");
    let pipe = rt
        .library_pipeline(&lib, "laminar_moe_router_group_topk_grouped_fast")
        .expect("laminar_moe_router_group_topk_grouped_fast");

    let mut rng = Rng::new(0x9007_E460_0001);

    let shapes = [
        RouterCase {
            label: "e256_g1_f4",
            n_tokens: 7,
            num_experts: 256,
            top_k: 8,
            n_group: 1,
            topk_group: 1,
            scale: 2.5,
        },
        RouterCase {
            label: "e256_g4_tg2_f4",
            n_tokens: 8,
            num_experts: 256,
            top_k: 8,
            n_group: 4,
            topk_group: 2,
            scale: 1.75,
        },
        RouterCase {
            label: "e256_g8_tg4_f4",
            n_tokens: 16,
            num_experts: 256,
            top_k: 8,
            n_group: 8,
            topk_group: 4,
            scale: 2.5,
        },
        RouterCase {
            label: "e256_g16_tg4_f4",
            n_tokens: 8,
            num_experts: 256,
            top_k: 8,
            n_group: 16,
            topk_group: 4,
            scale: 1.5,
        },
        RouterCase {
            label: "e512_g8_tg4_a1",
            n_tokens: 6,
            num_experts: 512,
            top_k: 16,
            n_group: 8,
            topk_group: 4,
            scale: 2.0,
        },
        RouterCase {
            label: "e256_g32_tg8_a2",
            n_tokens: 6,
            num_experts: 256,
            top_k: 8,
            n_group: 32,
            topk_group: 8,
            scale: 1.0,
        },
        RouterCase {
            label: "e128_g64_tg16_a2_gt32",
            n_tokens: 5,
            num_experts: 128,
            top_k: 8,
            n_group: 64,
            topk_group: 16,
            scale: 3.0,
        },
        RouterCase {
            label: "e64_g64_tg8_gs1",
            n_tokens: 4,
            num_experts: 64,
            top_k: 6,
            n_group: 64,
            topk_group: 8,
            scale: 2.25,
        },
        RouterCase {
            label: "e120_g10_tg4_nonpow2",
            n_tokens: 6,
            num_experts: 120,
            top_k: 6,
            n_group: 10,
            topk_group: 4,
            scale: 2.0,
        },
    ];

    for sc in shapes {
        // Use distinct random logits spaced enough to avoid FP32/FP64 1-ULP boundary flips,
        // and test exact deterministic ties separately below.
        let logits: Vec<f32> = (0..sc.n_tokens * sc.num_experts)
            .map(|_| rng.next_f32(-3.0, 3.0))
            .collect();
        let bias: Vec<f32> = (0..sc.num_experts)
            .map(|_| rng.next_f32(-0.25, 0.25))
            .collect();
        let l_buf = upload_slice(&rt, &logits);
        let b_buf = upload_slice(&rt, &bias);

        for scoring_mode in 0u32..=2u32 {
            for has_bias in [false, true] {
                for renorm in [false, true] {
                    // Exhaustively sweep all flag combos on the flagship e256_g8_tg4_f4 shape and
                    // sweep scoring_mode + alternating bias/renorm on every other shape.
                    if sc.label != "e256_g8_tg4_f4" && has_bias != renorm {
                        continue;
                    }
                    let ids_buf = rt.alloc_buffer(sc.n_tokens * sc.top_k * 4).expect("ids");
                    let wts_buf = rt.alloc_buffer(sc.n_tokens * sc.top_k * 4).expect("wts");
                    let p = RouterGroupTopkParams {
                        n_tokens: sc.n_tokens as u32,
                        num_experts: sc.num_experts as u32,
                        top_k: sc.top_k as u32,
                        n_group: sc.n_group as u32,
                        topk_group: sc.topk_group as u32,
                        scoring_mode,
                        has_bias: u32::from(has_bias),
                        renorm: u32::from(renorm),
                        routed_scaling_factor: sc.scale,
                    };
                    rt.dispatch_device_buffers(
                        &pipe,
                        &[&l_buf, &b_buf, &ids_buf, &wts_buf],
                        as_bytes(&p),
                        [sc.n_tokens as u32, 1, 1],
                        [32, 1, 1],
                        1,
                    )
                    .expect("dispatch router_grouped_fast");

                    let got_ids = read_u32(&ids_buf, sc.n_tokens * sc.top_k);
                    let got_wts: Vec<f64> = read_f32(&wts_buf, sc.n_tokens * sc.top_k)
                        .into_iter()
                        .map(f64::from)
                        .collect();
                    let (exp_ids, exp_wts) = ref_router_group_topk_fp64(
                        &logits,
                        &bias,
                        sc.n_tokens,
                        sc.num_experts,
                        sc.top_k,
                        sc.n_group,
                        sc.topk_group,
                        scoring_mode,
                        has_bias,
                        renorm,
                        f64::from(sc.scale),
                    );
                    let tag = format!(
                        "router_grouped_fast/{}/m{scoring_mode}_b{}_r{}",
                        sc.label,
                        u8::from(has_bias),
                        u8::from(renorm)
                    );
                    assert_eq!(got_ids, exp_ids, "{tag}: topk_ids mismatch");
                    assert_bf16_close(&tag, &got_wts, &exp_wts, 1e-4, 1e-5);
                }
            }
        }
    }

    // Explicit exact tie-breaking test (all-equal logits -> lowest group IDs & lowest expert IDs win).
    for &(num_experts, n_group, topk_group, top_k) in &[
        (256usize, 8usize, 4usize, 8usize),
        (256usize, 16usize, 4usize, 8usize),
        (120usize, 10usize, 3usize, 6usize),
    ] {
        let logits = vec![0.5f32; num_experts];
        let bias = vec![0.0f32; num_experts];
        let l_buf = upload_slice(&rt, &logits);
        let b_buf = upload_slice(&rt, &bias);
        let ids_buf = rt.alloc_buffer(top_k * 4).expect("ids");
        let wts_buf = rt.alloc_buffer(top_k * 4).expect("wts");
        let p = RouterGroupTopkParams {
            n_tokens: 1,
            num_experts: num_experts as u32,
            top_k: top_k as u32,
            n_group: n_group as u32,
            topk_group: topk_group as u32,
            scoring_mode: 1,
            has_bias: 0,
            renorm: 1,
            routed_scaling_factor: 1.0,
        };
        rt.dispatch_device_buffers(
            &pipe,
            &[&l_buf, &b_buf, &ids_buf, &wts_buf],
            as_bytes(&p),
            [1, 1, 1],
            [32, 1, 1],
            1,
        )
        .expect("dispatch tie-break");
        let got_ids = read_u32(&ids_buf, top_k);
        let expected_ids: Vec<u32> = (0..top_k as u32).collect();
        assert_eq!(
            got_ids, expected_ids,
            "tie-break E={num_experts} G={n_group} TG={topk_group}"
        );
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    clippy::similar_names,
    reason = "Verifies Metal 4 adaptive BM=16/32/64 INT4-G128 MoE CSR GU/DN prefill kernels against FP64 oracle."
)]
fn moe_int4_g128_csr_m4_prefill_fp64_parity() {
    let cache = KernelCache::default_dir().expect("cache");
    let Ok(rt) = MetalRuntime::new(&cache) else {
        return;
    };
    if !rt.supports_metal4_mpp() {
        return;
    }
    let spec = CanonicalBundleSpec::dense_bf16_decoder();
    let src = emit_canonical_metal4_fast_paths_source(&spec).expect("emit dense BF16 fast paths");
    let lib = rt
        .compile_library_with_version(&src, MetalLanguageVersion::Auto)
        .expect("compile dense BF16 library");
    let opts = MetalPipelineOptions {
        tg_size_multiple_of_simd: true,
        max_total_threads_per_tg: 128,
        immutable_buffer_mask: 0b0111_1111,
        function_constants: &[],
    };
    let pipe_gu = rt
        .library_pipeline_with_options(&lib, "laminar_moe_int4_g128_gu_csr_m4_prefill", &opts)
        .expect("laminar_moe_int4_g128_gu_csr_m4_prefill");
    let pipe_dn = rt
        .library_pipeline_with_options(&lib, "laminar_moe_int4_g128_dn_csr_m4_prefill", &opts)
        .expect("laminar_moe_int4_g128_dn_csr_m4_prefill");

    let mut rng = Rng::new(0x40E1_943F_1100);

    let cases = [
        MoeCase {
            label: "prefill_bm16_32_64_u4_lim7",
            nt: 256,
            tk: 2,
            ne: 16,
            hd: 256,
            id: 128,
            swiglu_lim: 7.0,
            explicit_counts: &[1, 7, 16, 17, 32, 33, 48, 64, 71],
        },
        MoeCase {
            label: "prefill_bm32_64_u4_lim0",
            nt: 128,
            tk: 2,
            ne: 12,
            hd: 192,
            id: 160,
            swiglu_lim: 0.0,
            explicit_counts: &[16, 32, 64, 35, 19],
        },
        MoeCase {
            label: "fallback_odd_kw_and_tail_bn64",
            nt: 96,
            tk: 2,
            ne: 8,
            hd: 136,
            id: 88,
            swiglu_lim: 6.5,
            explicit_counts: &[5, 16, 29, 37, 65],
        },
    ];

    for c in cases {
        let total_slots = c.nt * c.tk;
        let kw_h = c.hd / 8;
        let kg_h = c.hd.div_ceil(128);
        let kw_i = c.id / 8;
        let kg_i = c.id.div_ceil(128);

        let mut topk_ids = vec![0u32; total_slots];
        let mut slot_cursor = 0usize;
        for (eid, &cnt) in c.explicit_counts.iter().enumerate() {
            for _ in 0..cnt {
                topk_ids[slot_cursor] = eid as u32;
                slot_cursor += 1;
            }
        }
        let empty_eid = c.explicit_counts.len();
        let mut next_eid = empty_eid + 1;
        while slot_cursor < total_slots {
            let e = if next_eid < c.ne {
                next_eid
            } else {
                (slot_cursor % c.ne).max(empty_eid + 1).min(c.ne - 1)
            };
            topk_ids[slot_cursor] = e as u32;
            slot_cursor += 1;
            next_eid = if next_eid + 1 < c.ne {
                next_eid + 1
            } else {
                empty_eid + 1
            };
        }

        let mut buckets: Vec<Vec<u32>> = vec![Vec::new(); c.ne];
        for (slot, &e) in topk_ids.iter().enumerate() {
            buckets[e as usize].push(slot as u32);
        }
        let mut uniq = Vec::new();
        let mut offs = vec![0u32];
        let mut srt = Vec::with_capacity(total_slots);
        for (e, b) in buckets.iter().enumerate() {
            if !b.is_empty() {
                uniq.push(e as u32);
                srt.extend_from_slice(b);
                offs.push(srt.len() as u32);
            }
        }
        let num_u = uniq.len() as u32;

        let x_bf: Vec<u16> = (0..c.nt * c.hd)
            .map(|_| f32_to_bf16_bits(rng.next_f32(-0.5, 0.5)))
            .collect();
        let mut gu_p = vec![0u32; c.ne * 2 * c.id * kw_h];
        let mut gu_s = vec![0u16; c.ne * 2 * c.id * kg_h];
        for r in 0..c.ne * 2 * c.id {
            for g in 0..kg_h {
                gu_s[r * kg_h + g] = f32_to_bf16_bits(rng.next_f32(0.02, 0.15));
            }
            for w in 0..kw_h {
                let mut pack = 0u32;
                for nib in 0..8 {
                    let q = (rng.next_u32() % 15) + 1;
                    pack |= (q & 0xFu32) << (nib * 4);
                }
                gu_p[r * kw_h + w] = pack;
            }
        }
        let mut dn_p = vec![0u32; c.ne * c.hd * kw_i];
        let mut dn_s = vec![0u16; c.ne * c.hd * kg_i];
        for r in 0..c.ne * c.hd {
            for g in 0..kg_i {
                dn_s[r * kg_i + g] = f32_to_bf16_bits(rng.next_f32(0.02, 0.15));
            }
            for w in 0..kw_i {
                let mut pack = 0u32;
                for nib in 0..8 {
                    let q = (rng.next_u32() % 15) + 1;
                    pack |= (q & 0xFu32) << (nib * 4);
                }
                dn_p[r * kw_i + w] = pack;
            }
        }

        let x_buf = upload_slice(&rt, &x_bf);
        let gu_p_buf = upload_slice(&rt, &gu_p);
        let gu_s_buf = upload_slice(&rt, &gu_s);
        let dn_p_buf = upload_slice(&rt, &dn_p);
        let dn_s_buf = upload_slice(&rt, &dn_s);
        let uniq_buf = upload_slice(&rt, &uniq);
        let offs_buf = upload_slice(&rt, &offs);
        let srt_buf = upload_slice(&rt, &srt);
        let num_u_buf = upload_slice(&rt, &[num_u]);
        let y_gu_buf = rt.alloc_buffer(total_slots * c.id * 2).expect("y_gu");
        let y_dn_buf = rt.alloc_buffer(total_slots * c.hd * 2).expect("y_dn");

        let gp = MoeGuDims {
            nt: c.nt as u32,
            tk: c.tk as u32,
            hd: c.hd as u32,
            id: c.id as u32,
            ne: c.ne as u32,
            lim: c.swiglu_lim,
        };
        rt.dispatch_device_buffers(
            &pipe_gu,
            &[
                &x_buf, &gu_p_buf, &gu_s_buf, &uniq_buf, &offs_buf, &srt_buf, &num_u_buf, &y_gu_buf,
            ],
            as_bytes(&gp),
            [(c.id as u32).div_ceil(32), num_u, 1],
            [128, 1, 1],
            1,
        )
        .expect("dispatch moe_int4_g128_gu_csr_m4_prefill");

        let dp = MoeDnDims {
            nt: c.nt as u32,
            tk: c.tk as u32,
            hd: c.hd as u32,
            id: c.id as u32,
            ne: c.ne as u32,
        };
        rt.dispatch_device_buffers(
            &pipe_dn,
            &[
                &y_gu_buf, &dn_p_buf, &dn_s_buf, &uniq_buf, &offs_buf, &srt_buf, &num_u_buf,
                &y_dn_buf,
            ],
            as_bytes(&dp),
            [(c.hd as u32).div_ceil(64), num_u, 1],
            [128, 1, 1],
            1,
        )
        .expect("dispatch moe_int4_g128_dn_csr_m4_prefill");

        // FP64 oracle for Gate+Up+SwiGLU
        let mut exp_gu = vec![0.0f64; total_slots * c.id];
        for (slot, &e) in topk_ids.iter().enumerate() {
            let tok = slot / c.tk;
            let eid = e as usize;
            for col in 0..c.id {
                let gr = eid * 2 * c.id + col;
                let ur = gr + c.id;
                let mut sg = 0.0f64;
                let mut su = 0.0f64;
                for ci in 0..c.hd {
                    let xv = bf16_bits_to_f64(x_bf[tok * c.hd + ci]);
                    let w_idx = ci / 8;
                    let nib = (ci % 8) * 4;
                    let g_idx = ci / 128;
                    let qg = ((gu_p[gr * kw_h + w_idx] >> nib) & 0xFu32).cast_signed() - 8;
                    let qu = ((gu_p[ur * kw_h + w_idx] >> nib) & 0xFu32).cast_signed() - 8;
                    sg += xv * f64::from(qg) * bf16_bits_to_f64(gu_s[gr * kg_h + g_idx]);
                    su += xv * f64::from(qu) * bf16_bits_to_f64(gu_s[ur * kg_h + g_idx]);
                }
                let lim = f64::from(c.swiglu_lim);
                if lim > 0.0 {
                    sg = sg.min(lim);
                    su = su.clamp(-lim, lim);
                }
                exp_gu[slot * c.id + col] = (sg / (1.0 + (-sg).exp())) * su;
            }
        }
        let got_gu = read_bf16_f64(&y_gu_buf, total_slots * c.id);
        assert_bf16_close(
            &format!("moe_int4_g128_gu_csr_m4_prefill/{}", c.label),
            &got_gu,
            &exp_gu,
            2e-2,
            2e-2,
        );

        // FP64 oracle for Down-Proj using GPU BF16 intermediate `got_gu`
        let mut exp_dn = vec![0.0f64; total_slots * c.hd];
        for (slot, &e) in topk_ids.iter().enumerate() {
            let eid = e as usize;
            for col in 0..c.hd {
                let dr = eid * c.hd + col;
                let mut sum = 0.0f64;
                for ci in 0..c.id {
                    let hv = got_gu[slot * c.id + ci];
                    let w_idx = ci / 8;
                    let nib = (ci % 8) * 4;
                    let g_idx = ci / 128;
                    let qd = ((dn_p[dr * kw_i + w_idx] >> nib) & 0xFu32).cast_signed() - 8;
                    sum += hv * f64::from(qd) * bf16_bits_to_f64(dn_s[dr * kg_i + g_idx]);
                }
                exp_dn[slot * c.hd + col] = sum;
            }
        }
        let got_dn = read_bf16_f64(&y_dn_buf, total_slots * c.hd);
        assert_bf16_close(
            &format!("moe_int4_g128_dn_csr_m4_prefill/{}", c.label),
            &got_dn,
            &exp_dn,
            2e-2,
            2e-2,
        );
    }
}

#[test]
fn bmm_strided_bf16_m4_64x64x64_fp64_parity() {
    let cache = KernelCache::default_dir().expect("cache");
    let Ok(rt) = MetalRuntime::new(&cache) else {
        return;
    };
    if !rt.supports_metal4_mpp() {
        return;
    }
    let spec = CanonicalBundleSpec::dense_bf16_decoder();
    let src = emit_canonical_metal4_fast_paths_source(&spec).expect("emit dense BF16 fast paths");
    let lib = rt
        .compile_library_with_version(&src, MetalLanguageVersion::Auto)
        .expect("compile dense BF16 library");
    let pipe = rt
        .library_pipeline(&lib, "laminar_bmm_strided_bf16_m4_64x64x64")
        .expect("laminar_bmm_strided_bf16_m4_64x64x64");

    let mut rng = Rng::new(0xB440_6464_6401);
    let cases: &[(&str, usize, usize, usize, usize, usize, usize)] = &[
        ("aligned_k128_n256", 128, 4, 256, 128, 128, 256),
        ("aligned_k256_n128", 128, 4, 128, 256, 256, 128),
        ("unaligned_strided_tail", 71, 3, 77, 128, 144, 96),
    ];

    for &(label, m, h, n, k, sx, sy) in cases {
        let x_data: Vec<u16> = (0..m * h * sx)
            .map(|_| f32_to_bf16_bits(rng.next_f32(-0.5, 0.5)))
            .collect();
        let w_data: Vec<u16> = (0..h * n * k)
            .map(|_| f32_to_bf16_bits(rng.next_f32(-0.5, 0.5)))
            .collect();
        let x_buf = upload_slice(&rt, &x_data);
        let w_buf = upload_slice(&rt, &w_data);
        let y_buf = rt.alloc_buffer(m * h * sy * 2).expect("y_buf");

        let p = BmmDims {
            m: m as u32,
            h: h as u32,
            n: n as u32,
            k: k as u32,
            sx: sx as u32,
            sy: sy as u32,
        };
        rt.dispatch_device_buffers(
            &pipe,
            &[&x_buf, &w_buf, &y_buf],
            as_bytes(&p),
            [(n as u32).div_ceil(64), h as u32, (m as u32).div_ceil(64)],
            [128, 1, 1],
            1,
        )
        .expect("dispatch bmm_64x64x64");

        let got_all = read_bf16_f64(&y_buf, m * h * sy);
        let mut got = Vec::with_capacity(m * h * n);
        let mut expected = Vec::with_capacity(m * h * n);
        for mi in 0..m {
            for hi in 0..h {
                for ni in 0..n {
                    let mut sum = 0.0f64;
                    let xb = (mi * h + hi) * sx;
                    let wb = (hi * n + ni) * k;
                    for ci in 0..k {
                        sum +=
                            bf16_bits_to_f64(x_data[xb + ci]) * bf16_bits_to_f64(w_data[wb + ci]);
                    }
                    got.push(got_all[(mi * h + hi) * sy + ni]);
                    expected.push(sum);
                }
            }
        }
        assert_bf16_close(
            &format!("bmm_strided_bf16_m4_64x64x64/{label}"),
            &got,
            &expected,
            2e-2,
            2e-2,
        );
    }
}
