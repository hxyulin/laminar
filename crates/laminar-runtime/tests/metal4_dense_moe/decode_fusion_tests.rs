//! Live Apple Silicon Metal 3.1+ & Metal 4 FP64/exact oracle parity tests for
//! `metal4_decode_fusion.rs`:
//! - `laminar_moe_int4_g128_dn_combine_fast_m1`
//! - `laminar_ihc_post_inject_add_pre_mix_rmsnorm_{bf16_fast_f4,split_s1_f4,split_s2_f4}`
//! - `laminar_indexer_rmsnorm_tok_k_append_f32_fast`
//! - `laminar_compressed_indexer_q_rope_f32_fast`
//! - `laminar_compressed_indexer_select_expand_topk_i32_fast`
//! - `laminar_dfly_mtp_fusion_bf16_fast_bf4`
//! - `laminar_dfly_mtp_slot_add_bf16_fast_bf4`
//! - `laminar_dfly_build_draft_idx_i32_fast_i4`

use laminar_core::dsl::{
    Metal4FastPathFlags, lower_metal::emit_canonical_metal4_fast_paths_source,
};
use laminar_runtime::{KernelCache, MetalLibrary, MetalPipelineOptions, MetalRuntime};

use super::common::{
    MoeDnDims, Rng, as_bytes, assert_bf16_close, bf16_bits_to_f64, f32_to_bf16_bits, read_bf16_f64,
    read_f32, read_u32, upload_slice,
};

fn read_i32(buf: &laminar_runtime::MetalBuffer, len: usize) -> Vec<i32> {
    read_u32(buf, len)
        .into_iter()
        .map(u32::cast_signed)
        .collect()
}

fn init_metal_and_lib() -> Option<(MetalRuntime, MetalLibrary)> {
    let cache = KernelCache::default_dir().expect("cache");
    let Ok(rt) = MetalRuntime::new(&cache) else {
        eprintln!("SKIP: no Metal device");
        return None;
    };
    let flags = Metal4FastPathFlags {
        dense_moe_fast: true,
        ..Metal4FastPathFlags::default()
    };
    let src = emit_canonical_metal4_fast_paths_source(flags);
    let lib = rt
        .compile_library(&src)
        .expect("compile decode_fusion Metal library");
    Some((rt, lib))
}

#[test]
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::too_many_lines,
    clippy::similar_names,
    reason = "Verifies M=1 INT4-G128 MoE DN+Combine fast path across multiple shapes against FP64 oracle."
)]
fn metal4_moe_int4_dn_combine_fast_m1_matches_fp64_oracle() {
    let Some((rt, lib)) = init_metal_and_lib() else {
        return;
    };
    let mut rng = Rng::new(0x004D_3144_4E46_5553);
    let opts = MetalPipelineOptions {
        tg_size_multiple_of_simd: true,
        max_total_threads_per_tg: 256,
        immutable_buffer_mask: 0b01_1111,
        function_constants: &[],
    };
    let pipe = rt
        .library_pipeline_with_options(&lib, "laminar_moe_int4_g128_dn_combine_fast_m1", &opts)
        .expect("dn_combine_fast_m1");

    // Covers: (1) Hy4.1 specialized kw4==48 & topk==8, (2) odd hidden_dim & topk==12 loop,
    // (3) general kw4!=48 fallback & M=2 with out-of-range expert sentinel.
    for (label, nt, tk, hd, id_dim, ne) in [
        (
            "hy41_kw48_tk8",
            1usize,
            8usize,
            256usize,
            1536usize,
            16usize,
        ),
        ("odd_hd_tk12", 1usize, 12usize, 131usize, 1536usize, 16usize),
        (
            "gen_kw16_m2_oob",
            2usize,
            6usize,
            128usize,
            512usize,
            10usize,
        ),
    ] {
        let kw = id_dim / 8;
        let kg = id_dim / 128;
        let h_bf: Vec<u16> = (0..nt * tk * id_dim)
            .map(|_| f32_to_bf16_bits(rng.next_f32(-0.4, 0.4)))
            .collect();
        let dn_p: Vec<u32> = (0..ne * hd * kw).map(|_| rng.next_u32()).collect();
        let dn_s: Vec<u16> = (0..ne * hd * kg)
            .map(|_| f32_to_bf16_bits(rng.next_f32(0.01, 0.08)))
            .collect();
        let mut topk_ids = vec![0u32; nt * tk];
        let mut topk_w = vec![0.0f32; nt * tk];
        for tok in 0..nt {
            for s in 0..tk {
                topk_ids[tok * tk + s] = ((tok * 5 + s * 3) % ne) as u32;
                topk_w[tok * tk + s] = 0.05 + 0.03 * (s as f32);
            }
        }
        if nt == 2 {
            // Exercise invalid expert sentinel (>= num_experts)
            topk_ids[tk + 2] = ne as u32;
        }

        let mut expected = vec![0.0f64; nt * hd];
        for tok in 0..nt {
            for c in 0..hd {
                let mut tot = 0.0f64;
                for s in 0..tk {
                    let eid = topk_ids[tok * tk + s] as usize;
                    if eid >= ne {
                        continue;
                    }
                    let wt = f64::from(topk_w[tok * tk + s]);
                    let mut acc = 0.0f64;
                    for g in 0..kg {
                        let sc = bf16_bits_to_f64(dn_s[(eid * hd + c) * kg + g]);
                        let mut gd = 0.0f64;
                        for w in 0..16 {
                            let word = dn_p[(eid * hd + c) * kw + g * 16 + w];
                            for nib in 0..8 {
                                let q = (((word >> (nib * 4)) & 0xf) as i32) - 8;
                                let hv = bf16_bits_to_f64(
                                    h_bf[(tok * tk + s) * id_dim + g * 128 + w * 8 + nib],
                                );
                                gd += hv * f64::from(q);
                            }
                        }
                        acc += gd * sc;
                    }
                    tot += wt * acc;
                }
                expected[tok * hd + c] = tot;
            }
        }

        let h_buf = upload_slice(&rt, &h_bf);
        let dnp_buf = upload_slice(&rt, &dn_p);
        let dns_buf = upload_slice(&rt, &dn_s);
        let ids_buf = upload_slice(&rt, &topk_ids);
        let w_buf = upload_slice(&rt, &topk_w);
        let out_buf = rt.alloc_buffer(nt * hd * 2).expect("out_buf");
        let pd = MoeDnDims {
            nt: nt as u32,
            tk: tk as u32,
            hd: hd as u32,
            id: id_dim as u32,
            ne: ne as u32,
        };
        rt.dispatch_device_buffers(
            &pipe,
            &[&h_buf, &dnp_buf, &dns_buf, &ids_buf, &w_buf, &out_buf],
            as_bytes(&pd),
            [(hd as u32).div_ceil(2), nt as u32, 1],
            [256, 1, 1],
            1,
        )
        .expect(label);
        let got = read_bf16_f64(&out_buf, nt * hd);
        assert_bf16_close(
            &format!("dn_combine_fast_m1_{label}"),
            &got,
            &expected,
            2.5e-2,
            2.5e-2,
        );
    }
}

#[test]
#[expect(
    clippy::cast_possible_truncation,
    clippy::too_many_lines,
    clippy::similar_names,
    reason = "Verifies AddResidual + Double-Norm iHC single-TG and split-8 kernels against FP64 oracle."
)]
fn metal4_ihc_add_pre_mix_rmsnorm_matches_fp64_oracle() {
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct IhcFusedParams {
        n_tokens: u32,
        num_streams: u32,
        dim: u32,
        rms_eps: f32,
        hc_eps: f32,
        hc_mag: f32,
        norm_eps: f32,
        plus_one: u32,
        n_splits: u32,
        post_eps: f32,
        post_plus_one: u32,
        has_post_norm: u32,
    }

    let Some((rt, lib)) = init_metal_and_lib() else {
        return;
    };
    let mut rng = Rng::new(0x1C4A_DD00_2026_0001);

    let n_tokens = 3usize;
    let dim = 256usize;
    let flat = 4 * dim;
    let rms_eps = 1e-6f32;
    let hc_eps = 1e-4f32;
    let hc_mag = 2.0f32;
    let norm_eps = 1e-6f32;
    let post_eps = 1e-6f32;

    let st_bf: Vec<u16> = (0..n_tokens * flat)
        .map(|_| f32_to_bf16_bits(rng.next_f32(-0.5, 0.5)))
        .collect();
    let blk_bf: Vec<u16> = (0..n_tokens * dim)
        .map(|_| f32_to_bf16_bits(rng.next_f32(-0.4, 0.4)))
        .collect();
    let rhs_bf: Vec<u16> = (0..n_tokens * dim)
        .map(|_| f32_to_bf16_bits(rng.next_f32(-0.4, 0.4)))
        .collect();
    let prev_post: Vec<f32> = (0..n_tokens * 4).map(|_| rng.next_f32(0.1, 1.5)).collect();
    let fn_w: Vec<f32> = (0..8 * flat).map(|_| rng.next_f32(-0.05, 0.05)).collect();
    let base_f: Vec<f32> = (0..8).map(|_| rng.next_f32(-0.2, 0.2)).collect();
    let scale_f = [0.7f32, 0.9f32];
    let norm_w: Vec<u16> = (0..dim)
        .map(|_| f32_to_bf16_bits(rng.next_f32(0.5, 1.5)))
        .collect();
    let post_norm_w: Vec<u16> = (0..dim)
        .map(|_| f32_to_bf16_bits(rng.next_f32(0.5, 1.5)))
        .collect();

    let blk_buf = upload_slice(&rt, &blk_bf);
    let rhs_buf = upload_slice(&rt, &rhs_bf);
    let pp_buf = upload_slice(&rt, &prev_post);
    let fw_buf = upload_slice(&rt, &fn_w);
    let ba_buf = upload_slice(&rt, &base_f);
    let sc_buf = upload_slice(&rt, &scale_f);
    let nw_buf = upload_slice(&rt, &norm_w);
    let pnw_buf = upload_slice(&rt, &post_norm_w);

    let p_single = rt
        .library_pipeline(
            &lib,
            "laminar_ihc_post_inject_add_pre_mix_rmsnorm_bf16_fast_f4",
        )
        .expect("ihc_add_single");
    let p_s1 = rt
        .library_pipeline(
            &lib,
            "laminar_ihc_post_inject_add_pre_mix_rmsnorm_split_s1_f4",
        )
        .expect("ihc_add_s1");
    let p_s2 = rt
        .library_pipeline(
            &lib,
            "laminar_ihc_post_inject_add_pre_mix_rmsnorm_split_s2_f4",
        )
        .expect("ihc_add_s2");

    for (has_post_norm, plus_one, post_plus_one) in [(0u32, 0u32, 0u32), (1u32, 1u32, 1u32)] {
        let mut exp_streams = vec![0.0f64; n_tokens * flat];
        let mut exp_hidden = vec![0.0f64; n_tokens * dim];
        let mut exp_normed = vec![0.0f64; n_tokens * dim];
        let mut exp_post = vec![0.0f64; n_tokens * 4];
        for t in 0..n_tokens {
            let mut bin = vec![0.0f64; dim];
            for i in 0..dim {
                let sum_bf = f32_to_bf16_bits(
                    (bf16_bits_to_f64(blk_bf[t * dim + i]) + bf16_bits_to_f64(rhs_bf[t * dim + i]))
                        as f32,
                );
                bin[i] = bf16_bits_to_f64(sum_bf);
            }
            if has_post_norm != 0 {
                let psq: f64 = bin.iter().map(|&v| v * v).sum();
                let inv_p = 1.0 / (psq / (dim as f64) + f64::from(post_eps)).sqrt();
                for i in 0..dim {
                    let pw = if post_plus_one != 0 {
                        1.0 + bf16_bits_to_f64(post_norm_w[i])
                    } else {
                        bf16_bits_to_f64(post_norm_w[i])
                    };
                    bin[i] = bf16_bits_to_f64(f32_to_bf16_bits((bin[i] * inv_p * pw) as f32));
                }
            }
            let mut st = vec![0.0f64; flat];
            let mut ssq = 0.0f64;
            let mut dots = [0.0f64; 8];
            for s in 0..4 {
                let pp = f64::from(prev_post[t * 4 + s]);
                for (i, &b_val) in bin.iter().enumerate().take(dim) {
                    let o = s * dim + i;
                    let v = bf16_bits_to_f64(f32_to_bf16_bits(
                        (pp * b_val + bf16_bits_to_f64(st_bf[t * flat + o])) as f32,
                    ));
                    st[o] = v;
                    exp_streams[t * flat + o] = v;
                    ssq += v * v;
                    for (r, slot) in dots.iter_mut().enumerate() {
                        *slot += f64::from(fn_w[r * flat + o]) * v;
                    }
                }
            }
            let inv_r = 1.0 / (ssq / (flat as f64) + f64::from(rms_eps)).sqrt();
            let pre_sc = f64::from(scale_f[0]) * inv_r;
            let post_sc = f64::from(scale_f[1]) * inv_r;
            let pre: [f64; 4] = std::array::from_fn(|r| {
                1.0 / (1.0 + (-(dots[r] * pre_sc + f64::from(base_f[r]))).exp()) + f64::from(hc_eps)
            });
            for r in 0..4 {
                exp_post[t * 4 + r] = f64::from(hc_mag)
                    / (1.0 + (-(dots[4 + r] * post_sc + f64::from(base_f[4 + r]))).exp())
                    + f64::from(hc_eps);
            }
            let mut nsq = 0.0f64;
            for i in 0..dim {
                let mv = pre[0] * st[i]
                    + pre[1] * st[dim + i]
                    + pre[2] * st[2 * dim + i]
                    + pre[3] * st[3 * dim + i];
                let mbf = bf16_bits_to_f64(f32_to_bf16_bits(mv as f32));
                exp_hidden[t * dim + i] = mbf;
                nsq += mbf * mbf;
            }
            let inv_n = 1.0 / (nsq / (dim as f64) + f64::from(norm_eps)).sqrt();
            for i in 0..dim {
                let nw = if plus_one != 0 {
                    1.0 + bf16_bits_to_f64(norm_w[i])
                } else {
                    bf16_bits_to_f64(norm_w[i])
                };
                exp_normed[t * dim + i] = exp_hidden[t * dim + i] * inv_n * nw;
            }
        }

        // Single-TG path
        {
            let st1 = upload_slice(&rt, &st_bf);
            let oh1 = rt.alloc_buffer(n_tokens * dim * 2).expect("oh1");
            let op1 = rt.alloc_buffer(n_tokens * 4 * 4).expect("op1");
            let on1 = rt.alloc_buffer(n_tokens * dim * 2).expect("on1");
            let p1 = IhcFusedParams {
                n_tokens: n_tokens as u32,
                num_streams: 4,
                dim: dim as u32,
                rms_eps,
                hc_eps,
                hc_mag,
                norm_eps,
                plus_one,
                n_splits: 1,
                post_eps,
                post_plus_one,
                has_post_norm,
            };
            rt.dispatch_device_buffers(
                &p_single,
                &[
                    &st1, &blk_buf, &pp_buf, &fw_buf, &ba_buf, &sc_buf, &oh1, &op1, &nw_buf, &on1,
                    &pnw_buf, &rhs_buf,
                ],
                as_bytes(&p1),
                [n_tokens as u32, 1, 1],
                [512, 1, 1],
                1,
            )
            .expect("ihc_add_single");
            assert_bf16_close(
                &format!("ihc_add_single_streams hpn={has_post_norm}"),
                &read_bf16_f64(&st1, n_tokens * flat),
                &exp_streams,
                2.0e-2,
                2.0e-2,
            );
            assert_bf16_close(
                &format!("ihc_add_single_hidden hpn={has_post_norm}"),
                &read_bf16_f64(&oh1, n_tokens * dim),
                &exp_hidden,
                2.0e-2,
                2.0e-2,
            );
            assert_bf16_close(
                &format!("ihc_add_single_normed hpn={has_post_norm}"),
                &read_bf16_f64(&on1, n_tokens * dim),
                &exp_normed,
                2.5e-2,
                2.5e-2,
            );
            let got_post: Vec<f64> = read_f32(&op1, n_tokens * 4)
                .into_iter()
                .map(f64::from)
                .collect();
            assert_bf16_close(
                &format!("ihc_add_single_post hpn={has_post_norm}"),
                &got_post,
                &exp_post,
                1.0e-4,
                1.0e-4,
            );
        }

        // Split-8 path
        {
            let st2 = upload_slice(&rt, &st_bf);
            let part = rt.alloc_buffer(n_tokens * 8 * 9 * 4).expect("part");
            let oh2 = rt.alloc_buffer(n_tokens * dim * 2).expect("oh2");
            let op2 = rt.alloc_buffer(n_tokens * 4 * 4).expect("op2");
            let on2 = rt.alloc_buffer(n_tokens * dim * 2).expect("on2");
            let p2 = IhcFusedParams {
                n_tokens: n_tokens as u32,
                num_streams: 4,
                dim: dim as u32,
                rms_eps,
                hc_eps,
                hc_mag,
                norm_eps,
                plus_one,
                n_splits: 8,
                post_eps,
                post_plus_one,
                has_post_norm,
            };
            rt.dispatch_device_buffers(
                &p_s1,
                &[&st2, &blk_buf, &pp_buf, &fw_buf, &part, &pnw_buf, &rhs_buf],
                as_bytes(&p2),
                [8, n_tokens as u32, 1],
                [128, 1, 1],
                1,
            )
            .expect("ihc_add_s1");
            rt.dispatch_device_buffers(
                &p_s2,
                &[&st2, &part, &ba_buf, &sc_buf, &oh2, &op2, &nw_buf, &on2],
                as_bytes(&p2),
                [n_tokens as u32, 1, 1],
                [256, 1, 1],
                1,
            )
            .expect("ihc_add_s2");
            assert_bf16_close(
                &format!("ihc_add_split8_hidden hpn={has_post_norm}"),
                &read_bf16_f64(&oh2, n_tokens * dim),
                &exp_hidden,
                2.0e-2,
                2.0e-2,
            );
            assert_bf16_close(
                &format!("ihc_add_split8_normed hpn={has_post_norm}"),
                &read_bf16_f64(&on2, n_tokens * dim),
                &exp_normed,
                2.5e-2,
                2.5e-2,
            );
            let got_post: Vec<f64> = read_f32(&op2, n_tokens * 4)
                .into_iter()
                .map(f64::from)
                .collect();
            assert_bf16_close(
                &format!("ihc_add_split8_post hpn={has_post_norm}"),
                &got_post,
                &exp_post,
                1.0e-4,
                1.0e-4,
            );
        }
    }
}

#[test]
#[expect(
    clippy::cast_possible_truncation,
    clippy::too_many_lines,
    clippy::similar_names,
    reason = "Verifies fused Indexer RMSNorm + TokK Append and vectorized Q RoPE kernels against FP64 oracle."
)]
fn metal4_indexer_rmsnorm_tok_k_append_and_q_rope_match_fp64_oracle() {
    let Some((rt, lib)) = init_metal_and_lib() else {
        return;
    };
    let mut rng = Rng::new(0x1D38_0001_5200_7777);

    // 1. Fused Indexer RMSNorm + TokK Append (head_dim=128 fast path & head_dim=256 general path)
    {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct Params {
            n_toks: u32,
            head_dim: u32,
            dst_pos0: u32,
            eps: f32,
        }
        let pipe = rt
            .library_pipeline(&lib, "laminar_indexer_rmsnorm_tok_k_append_f32_fast")
            .expect("indexer_rmsnorm_tok_k_append");
        for head_dim in [128usize, 256usize] {
            let n_toks = 6usize;
            let dst_pos0 = 7usize;
            let total_rows = dst_pos0 + n_toks + 3;
            let eps = 1e-6f32;
            let x_bf: Vec<u16> = (0..n_toks * head_dim)
                .map(|_| f32_to_bf16_bits(rng.next_f32(-1.0, 1.0)))
                .collect();
            let w_bf: Vec<u16> = (0..head_dim)
                .map(|_| f32_to_bf16_bits(rng.next_f32(0.5, 1.5)))
                .collect();
            let init_dst: Vec<f32> = (0..total_rows * head_dim)
                .map(|i| -3.25 + ((i % 17) as f32) * 0.125)
                .collect();
            let mut expected: Vec<f64> = init_dst.iter().map(|&v| f64::from(v)).collect();
            for t in 0..n_toks {
                let mut ssq = 0.0f64;
                for d in 0..head_dim {
                    let v = bf16_bits_to_f64(x_bf[t * head_dim + d]);
                    ssq += v * v;
                }
                let inv = 1.0 / (ssq / (head_dim as f64) + f64::from(eps)).sqrt();
                for d in 0..head_dim {
                    let val =
                        bf16_bits_to_f64(x_bf[t * head_dim + d]) * inv * bf16_bits_to_f64(w_bf[d]);
                    expected[(dst_pos0 + t) * head_dim + d] =
                        bf16_bits_to_f64(f32_to_bf16_bits(val as f32));
                }
            }
            let x_buf = upload_slice(&rt, &x_bf);
            let w_buf = upload_slice(&rt, &w_bf);
            let dst_buf = upload_slice(&rt, &init_dst);
            let p = Params {
                n_toks: n_toks as u32,
                head_dim: head_dim as u32,
                dst_pos0: dst_pos0 as u32,
                eps,
            };
            rt.dispatch_device_buffers(
                &pipe,
                &[&x_buf, &w_buf, &dst_buf],
                as_bytes(&p),
                [n_toks as u32, 1, 1],
                [32, 1, 1],
                1,
            )
            .expect("dispatch indexer_rmsnorm_tok_k_append");
            let got: Vec<f64> = read_f32(&dst_buf, total_rows * head_dim)
                .into_iter()
                .map(f64::from)
                .collect();
            assert_bf16_close(
                &format!("indexer_rmsnorm_tok_k_append_hd{head_dim}"),
                &got,
                &expected,
                1.5e-2,
                1.5e-2,
            );
        }
    }

    // 2. Fast Compressed Indexer Q RoPE F32 (hd=128 nope=64 rope=64 & hd=160 with tail)
    {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct QRopeParams {
            n_queries: u32,
            n_heads: u32,
            head_dim: u32,
            rope_offset: u32,
            rope_dim: u32,
            pos0: u32,
            rope_theta: f32,
        }
        let pipe = rt
            .library_pipeline(&lib, "laminar_compressed_indexer_q_rope_f32_fast")
            .expect("compressed_indexer_q_rope_f32_fast");
        for (n_queries, n_heads, head_dim, rope_offset, rope_dim, pos0) in [
            (4usize, 16usize, 128usize, 64usize, 64usize, 2051usize),
            (3usize, 8usize, 160usize, 32usize, 64usize, 1029usize),
        ] {
            let rope_theta = 1_000_000.0f32;
            let q_in: Vec<u16> = (0..n_queries * n_heads * head_dim)
                .map(|_| f32_to_bf16_bits(rng.next_f32(-1.0, 1.0)))
                .collect();
            let w_in: Vec<u16> = (0..n_queries * n_heads)
                .map(|_| f32_to_bf16_bits(rng.next_f32(-1.0, 1.0)))
                .collect();
            let mut exp_q = vec![0.0f64; n_queries * n_heads * head_dim];
            let mut exp_w = vec![0.0f64; n_queries * n_heads];
            for q_idx in 0..n_queries {
                let pos = (pos0 + q_idx) as f64;
                for h in 0..n_heads {
                    exp_w[q_idx * n_heads + h] = bf16_bits_to_f64(w_in[q_idx * n_heads + h]);
                    let base = (q_idx * n_heads + h) * head_dim;
                    for d in 0..rope_offset {
                        exp_q[base + d] = bf16_bits_to_f64(q_in[base + d]);
                    }
                    for i in 0..(rope_dim / 2) {
                        let ang =
                            pos * f64::from(rope_theta).powf(-((2 * i) as f64) / (rope_dim as f64));
                        let (cs, sn) = (ang.cos(), ang.sin());
                        let x0 = bf16_bits_to_f64(q_in[base + rope_offset + 2 * i]);
                        let x1 = bf16_bits_to_f64(q_in[base + rope_offset + 2 * i + 1]);
                        exp_q[base + rope_offset + 2 * i] = x0 * cs - x1 * sn;
                        exp_q[base + rope_offset + 2 * i + 1] = x0 * sn + x1 * cs;
                    }
                    for d in (rope_offset + rope_dim)..head_dim {
                        exp_q[base + d] = bf16_bits_to_f64(q_in[base + d]);
                    }
                }
            }
            let qi_buf = upload_slice(&rt, &q_in);
            let wi_buf = upload_slice(&rt, &w_in);
            let qo_buf = rt
                .alloc_buffer(n_queries * n_heads * head_dim * 4)
                .expect("qo_buf");
            let wo_buf = rt.alloc_buffer(n_queries * n_heads * 4).expect("wo_buf");
            let qp = QRopeParams {
                n_queries: n_queries as u32,
                n_heads: n_heads as u32,
                head_dim: head_dim as u32,
                rope_offset: rope_offset as u32,
                rope_dim: rope_dim as u32,
                pos0: pos0 as u32,
                rope_theta,
            };
            rt.dispatch_device_buffers(
                &pipe,
                &[&qi_buf, &wi_buf, &qo_buf, &wo_buf],
                as_bytes(&qp),
                [n_heads as u32, n_queries as u32, 1],
                [32, 1, 1],
                1,
            )
            .expect("dispatch q_rope_fast");
            let got_q: Vec<f64> = read_f32(&qo_buf, n_queries * n_heads * head_dim)
                .into_iter()
                .map(f64::from)
                .collect();
            let got_w: Vec<f64> = read_f32(&wo_buf, n_queries * n_heads)
                .into_iter()
                .map(f64::from)
                .collect();
            assert_bf16_close(
                &format!("compressed_indexer_q_rope_fast_hd{head_dim}_q"),
                &got_q,
                &exp_q,
                2.0e-3,
                2.0e-3,
            );
            assert_bf16_close(
                &format!("compressed_indexer_q_rope_fast_hd{head_dim}_w"),
                &got_w,
                &exp_w,
                1.0e-6,
                1.0e-6,
            );
        }
    }
}

#[test]
#[expect(
    clippy::cast_possible_truncation,
    reason = "Test dimensions fit comfortably in u32."
)]
fn metal4_compressed_indexer_select_expand_topk_exact_parity() {
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct SelectTopkParams {
        n_queries: u32,
        n_groups: u32,
        pos0: u32,
        kpool: u32,
        index_topk: u32,
    }

    let Some((rt, lib)) = init_metal_and_lib() else {
        return;
    };
    let mut rng = Rng::new(0x5E1E_C770_9999_4444);

    let pipe = rt
        .library_pipeline(
            &lib,
            "laminar_compressed_indexer_select_expand_topk_i32_fast",
        )
        .expect("select_expand_topk_fast");

    // 5 comprehensive test cases covering:
    // - avail <= take (sort_n = 32)
    // - Hy4.1 full shape (kpool=4, index_topk=2048 -> take=511, sort_n=512, n_groups=1200)
    // - heavy exact ties + negative zero vs positive zero total order
    // - take == 0 (own-group causal tail only)
    // - non-4 kpool (kpool=6, scalar expansion fallback)
    let cases: [(&str, usize, usize, usize, usize, usize, bool); 5] = [
        ("avail_le_take_k4", 4, 64, 18, 4, 24, false),
        ("hy41_full_topk2048_k4", 4, 1200, 4796, 4, 2048, false),
        ("heavy_ties_negzero_k4", 3, 256, 600, 4, 64, true),
        ("take_zero_own_only", 2, 16, 2, 4, 16, false),
        ("non4_kpool6", 3, 96, 420, 6, 40, false),
    ];

    for (name, nq, ng, pos0, kpool, index_topk, inject_ties) in cases {
        let mut scores: Vec<f32> = (0..nq * ng).map(|_| rng.next_f32(-8.0, 8.0)).collect();
        if inject_ties {
            for g in (5..120).step_by(4) {
                scores[ng + g] = 5.5f32;
            }
            for g in 0..ng {
                scores[2 * ng + g] = if g % 3 == 0 { 0.0f32 } else { -0.0f32 };
            }
        }
        let mut expected = vec![-1i32; nq * index_topk];
        for q_idx in 0..nq {
            let pos = pos0 + q_idx;
            let own_group = pos / kpool;
            let prior_budget = index_topk.saturating_sub(kpool);
            let prior_group_budget = prior_budget / kpool;
            let row_sc = &scores[q_idx * ng..(q_idx + 1) * ng];
            let mut cursor = 0usize;
            if own_group > 0 && prior_group_budget > 0 {
                let avail = own_group.min(ng);
                let take = prior_group_budget.min(avail);
                let mut order: Vec<usize> = (0..avail).collect();
                order.sort_by(|&a, &b| row_sc[b].total_cmp(&row_sc[a]).then_with(|| a.cmp(&b)));
                for &g in order.iter().take(take) {
                    for r in 0..kpool {
                        if cursor < prior_budget && cursor < index_topk {
                            expected[q_idx * index_topk + cursor] =
                                i32::try_from(g * kpool + r).expect("i32");
                            cursor += 1;
                        }
                    }
                }
            }
            let own_start = own_group * kpool;
            for r in 0..kpool {
                let tok_pos = own_start + r;
                let slot = prior_budget + r;
                if tok_pos <= pos && slot < index_topk {
                    expected[q_idx * index_topk + slot] = i32::try_from(tok_pos).expect("i32");
                }
            }
        }

        let sc_buf = upload_slice(&rt, &scores);
        let out_buf = rt.alloc_buffer(nq * index_topk * 4).expect("out_buf");
        let p = SelectTopkParams {
            n_queries: nq as u32,
            n_groups: ng as u32,
            pos0: pos0 as u32,
            kpool: kpool as u32,
            index_topk: index_topk as u32,
        };
        rt.dispatch_device_buffers(
            &pipe,
            &[&sc_buf, &out_buf],
            as_bytes(&p),
            [nq as u32, 1, 1],
            [256, 1, 1],
            1,
        )
        .expect(name);
        let got = read_i32(&out_buf, nq * index_topk);
        assert_eq!(got, expected, "select_expand_topk mismatch on case {name}");
        eprintln!("  PASS select_expand_topk_{name}: exact 0-diff match ({nq}x{index_topk})");
    }
}

#[test]
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::too_many_lines,
    clippy::similar_names,
    reason = "Verifies vectorized DFly2.1 MTP fusion, slot-add, and draft-index kernels against FP64/exact oracle."
)]
fn metal4_dfly21_backbone_fast_ops_match_fp64_oracle() {
    let Some((rt, lib)) = init_metal_and_lib() else {
        return;
    };
    let mut rng = Rng::new(0xDF17_2100_8888_0001);

    // 1. laminar_dfly_mtp_fusion_bf16_fast_bf4 (tests both register-cached dim=4096 & reload dim=5120)
    {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct Params {
            n_rows: u32,
            dim: u32,
            eps: f32,
            gate_e_scale: f32,
            gate_h_scale: f32,
        }
        let pipe = rt
            .library_pipeline(&lib, "laminar_dfly_mtp_fusion_bf16_fast_bf4")
            .expect("dfly_mtp_fusion_fast");
        for dim in [512usize, 5120usize] {
            let n_rows = 4usize;
            let eps = 1e-6f32;
            let ge_s = 0.85f32;
            let gh_s = 1.15f32;
            let emb: Vec<u16> = (0..n_rows * dim)
                .map(|_| f32_to_bf16_bits(rng.next_f32(-1.0, 1.0)))
                .collect();
            let hid: Vec<u16> = (0..n_rows * dim)
                .map(|_| f32_to_bf16_bits(rng.next_f32(-1.0, 1.0)))
                .collect();
            let ew: Vec<u16> = (0..dim)
                .map(|_| f32_to_bf16_bits(rng.next_f32(0.5, 1.5)))
                .collect();
            let hw: Vec<u16> = (0..dim)
                .map(|_| f32_to_bf16_bits(rng.next_f32(0.5, 1.5)))
                .collect();
            let ge: Vec<f32> = (0..dim).map(|_| rng.next_f32(-1.2, 1.2)).collect();
            let gh: Vec<f32> = (0..dim).map(|_| rng.next_f32(-1.2, 1.2)).collect();
            let mut expected = vec![0.0f64; n_rows * 2 * dim];
            for r in 0..n_rows {
                let mut se = 0.0f64;
                let mut sh = 0.0f64;
                for d in 0..dim {
                    let ev = bf16_bits_to_f64(emb[r * dim + d]);
                    let hv = bf16_bits_to_f64(hid[r * dim + d]);
                    se += ev * ev;
                    sh += hv * hv;
                }
                let ie = 1.0 / (se / (dim as f64) + f64::from(eps)).sqrt();
                let ih = 1.0 / (sh / (dim as f64) + f64::from(eps)).sqrt();
                for d in 0..dim {
                    let ev = bf16_bits_to_f64(emb[r * dim + d]) * ie * bf16_bits_to_f64(ew[d]);
                    let hv = bf16_bits_to_f64(hid[r * dim + d]) * ih * bf16_bits_to_f64(hw[d]);
                    expected[r * 2 * dim + d] = ev * f64::from(ge[d]) * f64::from(ge_s);
                    expected[r * 2 * dim + dim + d] = hv * f64::from(gh[d]) * f64::from(gh_s);
                }
            }
            let e_buf = upload_slice(&rt, &emb);
            let h_buf = upload_slice(&rt, &hid);
            let ew_buf = upload_slice(&rt, &ew);
            let hw_buf = upload_slice(&rt, &hw);
            let ge_buf = upload_slice(&rt, &ge);
            let gh_buf = upload_slice(&rt, &gh);
            let out_buf = rt.alloc_buffer(n_rows * 2 * dim * 2).expect("out_buf");
            let p = Params {
                n_rows: n_rows as u32,
                dim: dim as u32,
                eps,
                gate_e_scale: ge_s,
                gate_h_scale: gh_s,
            };
            rt.dispatch_device_buffers(
                &pipe,
                &[&e_buf, &h_buf, &ew_buf, &hw_buf, &ge_buf, &gh_buf, &out_buf],
                as_bytes(&p),
                [n_rows as u32, 1, 1],
                [256, 1, 1],
                1,
            )
            .expect("dispatch dfly_mtp_fusion");
            let got = read_bf16_f64(&out_buf, n_rows * 2 * dim);
            assert_bf16_close(
                &format!("dfly_mtp_fusion_fast_d{dim}"),
                &got,
                &expected,
                2.0e-2,
                2.0e-2,
            );
        }
    }

    // 2. laminar_dfly_mtp_slot_add_bf16_fast_bf4
    {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct Params {
            n_slots: u32,
            n_gated: u32,
            dim: u32,
        }
        let pipe = rt
            .library_pipeline(&lib, "laminar_dfly_mtp_slot_add_bf16_fast_bf4")
            .expect("dfly_mtp_slot_add_fast");
        let (n_slots, n_gated, dim) = (6usize, 3usize, 512usize);
        let emb: Vec<u16> = (0..n_slots * dim)
            .map(|_| f32_to_bf16_bits(rng.next_f32(-1.0, 1.0)))
            .collect();
        let fused: Vec<u16> = (0..dim)
            .map(|_| f32_to_bf16_bits(rng.next_f32(-1.0, 1.0)))
            .collect();
        let gates: Vec<f32> = (0..n_gated * dim)
            .map(|_| rng.next_f32(-0.5, 0.5))
            .collect();
        let mut expected = vec![0.0f64; n_slots * dim];
        for s in 0..n_slots {
            for d in 0..dim {
                let e = bf16_bits_to_f64(emb[s * dim + d]);
                expected[s * dim + d] = if s < n_gated {
                    f64::from(gates[s * dim + d]) * bf16_bits_to_f64(fused[d]) + e
                } else {
                    e
                };
            }
        }
        let e_buf = upload_slice(&rt, &emb);
        let f_buf = upload_slice(&rt, &fused);
        let g_buf = upload_slice(&rt, &gates);
        let out_buf = rt.alloc_buffer(n_slots * dim * 2).expect("out_buf");
        let p = Params {
            n_slots: n_slots as u32,
            n_gated: n_gated as u32,
            dim: dim as u32,
        };
        rt.dispatch_device_buffers(
            &pipe,
            &[&e_buf, &f_buf, &g_buf, &out_buf],
            as_bytes(&p),
            [n_slots as u32, 1, 1],
            [256, 1, 1],
            1,
        )
        .expect("dispatch dfly_mtp_slot_add");
        let got = read_bf16_f64(&out_buf, n_slots * dim);
        assert_bf16_close("dfly_mtp_slot_add_fast", &got, &expected, 2.0e-2, 2.0e-2);
    }

    // 3. laminar_dfly_build_draft_idx_i32_fast_i4
    {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct Params {
            block_size: u32,
            ctx_len: u32,
            ctx_k_len: u32,
            row_idx: u32,
            stride: u32,
            causal_block: u32,
            use_identity: u32,
        }
        let pipe = rt
            .library_pipeline(&lib, "laminar_dfly_build_draft_idx_i32_fast_i4")
            .expect("dfly_build_draft_idx_fast");
        for (case, block_size, ctx_len, ctx_k_len, row_idx, stride, causal, use_id) in [
            (
                "hy41_topk_causal",
                6usize,
                4096usize,
                2048usize,
                2usize,
                2048usize,
                1u32,
                0u32,
            ),
            (
                "unaligned_id_full",
                6usize,
                24usize,
                30usize,
                1usize,
                30usize,
                0u32,
                1u32,
            ),
            (
                "unaligned_topk_oob",
                5usize,
                40usize,
                18usize,
                1usize,
                18usize,
                1u32,
                0u32,
            ),
        ] {
            let total_k = ctx_k_len + block_size;
            let slab: Vec<i32> = (0..4 * stride)
                .map(|i| {
                    if i % 11 == 0 {
                        -1
                    } else if i % 13 == 0 {
                        (ctx_len + 5) as i32
                    } else {
                        (i % ctx_len) as i32
                    }
                })
                .collect();
            let slab_u32: Vec<u32> = slab.iter().map(|&v| v.cast_unsigned()).collect();
            let mut expected = vec![-1i32; block_size * total_k];
            for s in 0..block_size {
                let dlim = if causal != 0 { s + 1 } else { block_size };
                for j in 0..total_k {
                    expected[s * total_k + j] = if j < ctx_k_len {
                        if use_id != 0 {
                            if j < ctx_len { j as i32 } else { -1 }
                        } else {
                            let raw = slab[row_idx * stride + j];
                            if raw >= 0 && (raw as usize) < ctx_len {
                                raw
                            } else {
                                -1
                            }
                        }
                    } else {
                        let d = j - ctx_k_len;
                        if d < dlim { (ctx_len + d) as i32 } else { -1 }
                    };
                }
            }
            let in_buf = upload_slice(&rt, &slab_u32);
            let out_buf = rt.alloc_buffer(block_size * total_k * 4).expect("out_buf");
            let p = Params {
                block_size: block_size as u32,
                ctx_len: ctx_len as u32,
                ctx_k_len: ctx_k_len as u32,
                row_idx: row_idx as u32,
                stride: stride as u32,
                causal_block: causal,
                use_identity: use_id,
            };
            rt.dispatch_device_buffers(
                &pipe,
                &[&in_buf, &out_buf],
                as_bytes(&p),
                [block_size as u32, 1, 1],
                [512, 1, 1],
                1,
            )
            .expect(case);
            let got = read_i32(&out_buf, block_size * total_k);
            assert_eq!(got, expected, "dfly_build_draft_idx mismatch on {case}");
            eprintln!("  PASS dfly_build_draft_idx_{case}: exact 0-diff match");
        }
    }
}
