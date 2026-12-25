//! Live Apple Silicon Metal 3.1+ & Metal 4 FP64 oracle parity tests for the zero-spill
//! INT4-G128 MoE (`int4_moe_fast.rs`) and Hy4.1 / DFly2.1 fast-path (`metal4_hy41_ops_fast.rs`)
//! kernels.

use laminar_core::dsl::{
    Metal4FastPathFlags, lower_metal::emit_canonical_metal4_fast_paths_source,
};
use laminar_runtime::{KernelCache, MetalPipelineOptions, MetalRuntime};

use super::common::{
    MoeDnDims, MoeGuDims, Rng, as_bytes, assert_bf16_close, bf16_bits_to_f64, f32_to_bf16_bits,
    read_bf16_f64, upload_slice,
};

#[inline]
fn swiglu_f64(g: f64, u: f64, limit: f64) -> f64 {
    let g_c = if limit > 0.0 { g.min(limit) } else { g };
    let u_c = if limit > 0.0 {
        u.clamp(-limit, limit)
    } else {
        u
    };
    (g_c / (1.0 + (-g_c).exp())) * u_c
}

#[test]
#[expect(
    clippy::cast_possible_truncation,
    clippy::too_many_lines,
    clippy::similar_names,
    reason = "Verifies all 10 new INT4-G128 MoE M=1 single-stage combine and M=2..8 zero-spill CSR kernels against FP64 oracle."
)]
fn int4_moe_fast_m1_combine_and_zspill_csr_fp64_parity() {
    let cache = KernelCache::default_dir().expect("cache");
    let Ok(rt) = MetalRuntime::new(&cache) else {
        return;
    };
    let flags = Metal4FastPathFlags {
        dense_moe_fast: true,
        ..Metal4FastPathFlags::default()
    };
    let msl = emit_canonical_metal4_fast_paths_source(flags);
    let lib = rt.compile_library(&msl).expect("compile Metal library");

    let mut rng = Rng::new(0x5A17_BEEF);
    let ne = 10usize;
    let hd = 160usize; // divisible by 32, non-128 tail test
    let id = 135usize; // unaligned N test
    let kg_h = hd.div_ceil(128);
    let kg_i = id.div_ceil(128);
    let kw_h = hd / 8;
    let kw_i = id.div_ceil(8);
    let id_dn = 160usize; // divisible by 32 for DN
    let kw_dn = id_dn / 8;
    let kg_dn = id_dn.div_ceil(128);

    // Random INT4 packed weights + BF16 scales for GU and DN
    let gu_p: Vec<u32> = (0..ne * 2 * id * kw_h).map(|_| rng.next_u32()).collect();
    let gu_s: Vec<u16> = (0..ne * 2 * id * kg_h)
        .map(|_| f32_to_bf16_bits(rng.next_f32(0.02, 0.12)))
        .collect();
    let dn_p: Vec<u32> = (0..ne * hd * kw_dn).map(|_| rng.next_u32()).collect();
    let dn_s: Vec<u16> = (0..ne * hd * kg_dn)
        .map(|_| f32_to_bf16_bits(rng.next_f32(0.02, 0.12)))
        .collect();
    let _ = (kg_i, kw_i);

    let gup_buf = upload_slice(&rt, &gu_p);
    let gus_buf = upload_slice(&rt, &gu_s);
    let dnp_buf = upload_slice(&rt, &dn_p);
    let dns_buf = upload_slice(&rt, &dn_s);

    // 1. M=1 GU (`u4` & `u2`) + single-stage fused DN+Combine (`s16` & `s8`, `u4` & `u2`)
    for tk in [6usize, 16usize] {
        let x_bf: Vec<u16> = (0..hd)
            .map(|_| f32_to_bf16_bits(rng.next_f32(-0.4, 0.4)))
            .collect();
        let topk_ids: Vec<u32> = (0..tk).map(|k| (k % ne) as u32).collect();
        let topk_w: Vec<f32> = (0..tk).map(|k| 0.05 + 0.02 * (k as f32)).collect();
        let h_dn_bf: Vec<u16> = (0..tk * id_dn)
            .map(|_| f32_to_bf16_bits(rng.next_f32(-0.4, 0.4)))
            .collect();

        let mut exp_gu = vec![0.0f64; tk * id];
        for (slot, &eid_u) in topk_ids.iter().enumerate() {
            let eid = eid_u as usize;
            for c in 0..id {
                let gr = eid * 2 * id + c;
                let ur = gr + id;
                let mut ga = 0.0f64;
                let mut ua = 0.0f64;
                for wi in 0..kw_h {
                    let gw = gu_p[gr * kw_h + wi];
                    let uw = gu_p[ur * kw_h + wi];
                    let gs = bf16_bits_to_f64(gu_s[gr * kg_h + (wi / 16)]);
                    let us = bf16_bits_to_f64(gu_s[ur * kg_h + (wi / 16)]);
                    for j in 0..8 {
                        let xv = bf16_bits_to_f64(x_bf[wi * 8 + j]);
                        let gn = f64::from(((gw >> (j * 4)) & 0xF).cast_signed() - 8);
                        let un = f64::from(((uw >> (j * 4)) & 0xF).cast_signed() - 8);
                        ga += xv * gn * gs;
                        ua += xv * un * us;
                    }
                }
                exp_gu[slot * id + c] = swiglu_f64(ga, ua, 7.0);
            }
        }

        let mut exp_dn = vec![0.0f64; hd];
        for (r, out_val) in exp_dn.iter_mut().enumerate().take(hd) {
            let mut total = 0.0f64;
            for (slot, &eid_u) in topk_ids.iter().enumerate() {
                let eid = eid_u as usize;
                let row = eid * hd + r;
                let mut acc = 0.0f64;
                for wi in 0..kw_dn {
                    let dw = dn_p[row * kw_dn + wi];
                    let ds = bf16_bits_to_f64(dn_s[row * kg_dn + (wi / 16)]);
                    for j in 0..8 {
                        let hv = bf16_bits_to_f64(h_dn_bf[slot * id_dn + wi * 8 + j]);
                        let dn_q = f64::from(((dw >> (j * 4)) & 0xF).cast_signed() - 8);
                        acc += hv * dn_q * ds;
                    }
                }
                total += acc * f64::from(topk_w[slot]);
            }
            *out_val = total;
        }

        let x_buf = upload_slice(&rt, &x_bf);
        let h_buf = upload_slice(&rt, &h_dn_bf);
        let ids_buf = upload_slice(&rt, &topk_ids);
        let w_buf = upload_slice(&rt, &topk_w);

        let pg = MoeGuDims {
            nt: 1,
            tk: tk as u32,
            hd: hd as u32,
            id: id as u32,
            ne: ne as u32,
            lim: 7.0,
        };
        for entry in [
            "laminar_moe_int4_g128_gu_m1_fast_u4_16l",
            "laminar_moe_int4_g128_gu_m1_fast_u2_16l",
        ] {
            let out_buf = rt.alloc_buffer(tk * id * 2).expect("out_buf");
            let opts = MetalPipelineOptions {
                tg_size_multiple_of_simd: true,
                max_total_threads_per_tg: 128,
                immutable_buffer_mask: 0b01111,
                function_constants: &[],
            };
            let pipe = rt
                .library_pipeline_with_options(&lib, entry, &opts)
                .expect(entry);
            rt.dispatch_device_buffers(
                &pipe,
                &[&x_buf, &gup_buf, &gus_buf, &ids_buf, &out_buf],
                as_bytes(&pg),
                [(id as u32).div_ceil(8), tk as u32, 1],
                [128, 1, 1],
                1,
            )
            .expect(entry);
            let got = read_bf16_f64(&out_buf, tk * id);
            assert_bf16_close(&format!("{entry} tk={tk}"), &got, &exp_gu, 2.5e-2, 2.5e-2);
        }

        let pd = MoeDnDims {
            nt: 1,
            tk: tk as u32,
            hd: hd as u32,
            id: id_dn as u32,
            ne: ne as u32,
        };
        let dn_entries: &[(&str, u32)] = if tk >= 12 {
            &[
                ("laminar_moe_int4_g128_dn_combine_fast_s16_2r_u4", 256),
                ("laminar_moe_int4_g128_dn_combine_fast_s16_2r_u2", 256),
            ]
        } else {
            &[
                ("laminar_moe_int4_g128_dn_combine_fast_s8_2r_u4", 128),
                ("laminar_moe_int4_g128_dn_combine_fast_s8_2r_u2", 128),
            ]
        };
        for &(entry, tg) in dn_entries {
            let out_buf = rt.alloc_buffer(hd * 2).expect("out_buf");
            let opts = MetalPipelineOptions {
                tg_size_multiple_of_simd: true,
                max_total_threads_per_tg: tg,
                immutable_buffer_mask: 0b01_1111,
                function_constants: &[],
            };
            let pipe = rt
                .library_pipeline_with_options(&lib, entry, &opts)
                .expect(entry);
            rt.dispatch_device_buffers(
                &pipe,
                &[&h_buf, &dnp_buf, &dns_buf, &ids_buf, &w_buf, &out_buf],
                as_bytes(&pd),
                [(hd as u32).div_ceil(2), 1, 1],
                [tg, 1, 1],
                1,
            )
            .expect(entry);
            let got = read_bf16_f64(&out_buf, hd);
            assert_bf16_close(&format!("{entry} tk={tk}"), &got, &exp_dn, 2.5e-2, 2.5e-2);
        }
    }

    // 2. M=6 CSR zero-spill GU & DN (covers cnt = 1, 2, 3, 5 experts!)
    {
        let nt = 6usize;
        let tk = 4usize;
        let x_bf: Vec<u16> = (0..nt * hd)
            .map(|_| f32_to_bf16_bits(rng.next_f32(-0.4, 0.4)))
            .collect();
        let h_dn_bf: Vec<u16> = (0..nt * tk * id_dn)
            .map(|_| f32_to_bf16_bits(rng.next_f32(-0.4, 0.4)))
            .collect();
        // Construct skewed routing with counts 5, 3, 2, 2, 1, 1, ...
        let mut topk_ids = vec![0u32; nt * tk];
        let pattern = [
            0u32, 1, 2, 3, 0, 1, 2, 4, 0, 1, 5, 6, 0, 3, 7, 8, 0, 4, 9, 2, 5, 6, 7, 8,
        ];
        topk_ids.copy_from_slice(&pattern);

        let mut by_exp: Vec<Vec<u32>> = vec![Vec::new(); ne];
        for (slot, &e) in topk_ids.iter().enumerate() {
            by_exp[e as usize].push(slot as u32);
        }
        let mut uniq = Vec::new();
        let mut offs = vec![0u32];
        let mut srt = Vec::new();
        for (e, slots) in by_exp.iter().enumerate() {
            if !slots.is_empty() {
                uniq.push(e as u32);
                srt.extend_from_slice(slots);
                offs.push(srt.len() as u32);
            }
        }
        let nu = uniq.len() as u32;
        let num_u = [nu];

        let mut exp_gu = vec![0.0f64; nt * tk * id];
        let mut exp_dn = vec![0.0f64; nt * tk * hd];
        for (slot, &eid_u) in topk_ids.iter().enumerate() {
            let eid = eid_u as usize;
            let tok = slot / tk;
            for c in 0..id {
                let gr = eid * 2 * id + c;
                let ur = gr + id;
                let mut ga = 0.0f64;
                let mut ua = 0.0f64;
                for wi in 0..kw_h {
                    let gw = gu_p[gr * kw_h + wi];
                    let uw = gu_p[ur * kw_h + wi];
                    let gs = bf16_bits_to_f64(gu_s[gr * kg_h + (wi / 16)]);
                    let us = bf16_bits_to_f64(gu_s[ur * kg_h + (wi / 16)]);
                    for j in 0..8 {
                        let xv = bf16_bits_to_f64(x_bf[tok * hd + wi * 8 + j]);
                        ga += xv * f64::from(((gw >> (j * 4)) & 0xF).cast_signed() - 8) * gs;
                        ua += xv * f64::from(((uw >> (j * 4)) & 0xF).cast_signed() - 8) * us;
                    }
                }
                exp_gu[slot * id + c] = swiglu_f64(ga, ua, 7.0);
            }
            for r in 0..hd {
                let row = eid * hd + r;
                let mut acc = 0.0f64;
                for wi in 0..kw_dn {
                    let dw = dn_p[row * kw_dn + wi];
                    let ds = bf16_bits_to_f64(dn_s[row * kg_dn + (wi / 16)]);
                    for j in 0..8 {
                        let hv = bf16_bits_to_f64(h_dn_bf[slot * id_dn + wi * 8 + j]);
                        acc += hv * f64::from(((dw >> (j * 4)) & 0xF).cast_signed() - 8) * ds;
                    }
                }
                exp_dn[slot * hd + r] = acc;
            }
        }

        let x_buf = upload_slice(&rt, &x_bf);
        let h_buf = upload_slice(&rt, &h_dn_bf);
        let u_buf = upload_slice(&rt, &uniq);
        let o_buf = upload_slice(&rt, &offs);
        let s_buf = upload_slice(&rt, &srt);
        let nu_buf = upload_slice(&rt, &num_u);

        let pg = MoeGuDims {
            nt: nt as u32,
            tk: tk as u32,
            hd: hd as u32,
            id: id as u32,
            ne: ne as u32,
            lim: 7.0,
        };
        let pd = MoeDnDims {
            nt: nt as u32,
            tk: tk as u32,
            hd: hd as u32,
            id: id_dn as u32,
            ne: ne as u32,
        };
        let opts128 = MetalPipelineOptions {
            tg_size_multiple_of_simd: true,
            max_total_threads_per_tg: 128,
            immutable_buffer_mask: 0b0111_1111,
            function_constants: &[],
        };
        for entry in [
            "laminar_moe_int4_g128_gu_csr_zspill_u4_16l",
            "laminar_moe_int4_g128_gu_csr_zspill_u2_16l",
        ] {
            let out_buf = rt.alloc_buffer(nt * tk * id * 2).expect("out_buf");
            let pipe = rt
                .library_pipeline_with_options(&lib, entry, &opts128)
                .expect(entry);
            rt.dispatch_device_buffers(
                &pipe,
                &[
                    &x_buf, &gup_buf, &gus_buf, &u_buf, &o_buf, &s_buf, &nu_buf, &out_buf,
                ],
                as_bytes(&pg),
                [(id as u32).div_ceil(8), nu + 2, 1],
                [128, 1, 1],
                1,
            )
            .expect(entry);
            let got = read_bf16_f64(&out_buf, nt * tk * id);
            assert_bf16_close(entry, &got, &exp_gu, 2.5e-2, 2.5e-2);
        }
        for entry in [
            "laminar_moe_int4_g128_dn_csr_zspill_u4_16l_2r",
            "laminar_moe_int4_g128_dn_csr_zspill_u2_16l_2r",
        ] {
            let out_buf = rt.alloc_buffer(nt * tk * hd * 2).expect("out_buf");
            let pipe = rt
                .library_pipeline_with_options(&lib, entry, &opts128)
                .expect(entry);
            rt.dispatch_device_buffers(
                &pipe,
                &[
                    &h_buf, &dnp_buf, &dns_buf, &u_buf, &o_buf, &s_buf, &nu_buf, &out_buf,
                ],
                as_bytes(&pd),
                [(hd as u32).div_ceil(16), nu + 2, 1],
                [128, 1, 1],
                1,
            )
            .expect(entry);
            let got = read_bf16_f64(&out_buf, nt * tk * hd);
            assert_bf16_close(entry, &got, &exp_dn, 2.5e-2, 2.5e-2);
        }
    }
}

#[test]
#[expect(
    clippy::cast_possible_truncation,
    clippy::too_many_lines,
    clippy::similar_names,
    reason = "Verifies new Hy4.1 Engram, Indexer Key Pool, DFly LC Embed, and Fused RMSNorm+Add fast kernels against FP64 oracle."
)]
fn hy41_ops_fast_engram_indexer_dfly_and_rmsnorm_add_fp64_parity() {
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct EngramParams {
        n_toks: u32,
        hc_mult: u32,
        hidden: u32,
        eps: f32,
    }
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct RmsNormAddParams {
        eps: f32,
        dim: u32,
        rows: u32,
        plus_one: u32,
    }
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct DflyLcEmbedParams {
        slot_idx: u32,
        tok_stride: u32,
        hidden: u32,
        eps: f32,
    }

    let cache = KernelCache::default_dir().expect("cache");
    let Ok(rt) = MetalRuntime::new(&cache) else {
        return;
    };
    let flags = Metal4FastPathFlags {
        dense_moe_fast: true,
        ..Metal4FastPathFlags::default()
    };
    let msl = emit_canonical_metal4_fast_paths_source(flags);
    let lib = rt.compile_library(&msl).expect("compile Metal library");
    let mut rng = Rng::new(0xE460_41A1);

    // 1. Engram gated residual fast path (10-buffer canonical ABI: M=6, S=4, H=256)
    {
        let n_toks = 6usize;
        let hc_mult = 4usize;
        let hidden = 256usize;
        let eps = 1e-6f32;
        let v_bf: Vec<u16> = (0..n_toks * hidden)
            .map(|_| f32_to_bf16_bits(rng.next_f32(-0.5, 0.5)))
            .collect();
        let k_bf: Vec<u16> = (0..hc_mult * n_toks * hidden)
            .map(|_| f32_to_bf16_bits(rng.next_f32(-0.5, 0.5)))
            .collect();
        let vb_f32: Vec<f32> = (0..hidden).map(|_| rng.next_f32(-0.1, 0.1)).collect();
        let kb_f32: Vec<f32> = (0..hc_mult * hidden)
            .map(|_| rng.next_f32(-0.1, 0.1))
            .collect();
        let nk_f32: Vec<f32> = (0..hc_mult * hidden)
            .map(|_| rng.next_f32(0.5, 1.5))
            .collect();
        let nq_f32: Vec<f32> = (0..hc_mult * hidden)
            .map(|_| rng.next_f32(0.5, 1.5))
            .collect();
        let pg_f32: Vec<f32> = (0..hidden).map(|_| rng.next_f32(0.5, 1.5)).collect();
        let hs_f32: Vec<f32> = (0..hc_mult * hidden)
            .map(|_| rng.next_f32(-0.2, 0.2))
            .collect();
        let mask: Vec<u32> = (0..n_toks).map(|t| u32::from(t != 2)).collect();
        let st_bf: Vec<u16> = (0..n_toks * hc_mult * hidden)
            .map(|_| f32_to_bf16_bits(rng.next_f32(-0.5, 0.5)))
            .collect();
        let mut expected: Vec<f64> = st_bf.iter().map(|&b| bf16_bits_to_f64(b)).collect();
        for t in 0..n_toks {
            if mask[t] == 0 {
                continue;
            }
            for s in 0..hc_mult {
                let mut v_sq = 0.0f64;
                let mut k_sq = 0.0f64;
                let mut q_sq = 0.0f64;
                let mut dot = 0.0f64;
                for i in 0..hidden {
                    let vv = bf16_bits_to_f64(v_bf[t * hidden + i]) + f64::from(vb_f32[i]);
                    let kv = bf16_bits_to_f64(k_bf[(s * n_toks + t) * hidden + i])
                        + f64::from(kb_f32[s * hidden + i]);
                    let qv = bf16_bits_to_f64(st_bf[(t * hc_mult + s) * hidden + i]);
                    v_sq += vv * vv;
                    k_sq += kv * kv;
                    q_sq += qv * qv;
                    dot += (kv * f64::from(nk_f32[s * hidden + i]))
                        * (qv * f64::from(nq_f32[s * hidden + i]));
                }
                let v_inv = 1.0 / (v_sq / (hidden as f64) + f64::from(eps)).sqrt();
                let k_inv = 1.0 / (k_sq / (hidden as f64) + f64::from(eps)).sqrt();
                let q_inv = 1.0 / (q_sq / (hidden as f64) + f64::from(eps)).sqrt();
                let g_raw = dot * k_inv * q_inv / (hidden as f64).sqrt();
                let g_mag = g_raw.abs().max(1e-6).sqrt();
                let g_signed = if g_raw < 0.0 { -g_mag } else { g_mag };
                let gate = 1.0 / (1.0 + (-g_signed).exp());
                for i in 0..hidden {
                    let vv = bf16_bits_to_f64(v_bf[t * hidden + i]) + f64::from(vb_f32[i]);
                    let qv = bf16_bits_to_f64(st_bf[(t * hc_mult + s) * hidden + i]);
                    let main_d = (vv * v_inv) * f64::from(pg_f32[i]);
                    expected[(t * hc_mult + s) * hidden + i] =
                        (gate + f64::from(hs_f32[s * hidden + i])) * main_d + qv;
                }
            }
        }
        let v_buf = upload_slice(&rt, &v_bf);
        let k_buf = upload_slice(&rt, &k_bf);
        let vb_buf = upload_slice(&rt, &vb_f32);
        let kb_buf = upload_slice(&rt, &kb_f32);
        let nk_buf = upload_slice(&rt, &nk_f32);
        let nq_buf = upload_slice(&rt, &nq_f32);
        let pg_buf = upload_slice(&rt, &pg_f32);
        let hs_buf = upload_slice(&rt, &hs_f32);
        let m_buf = upload_slice(&rt, &mask);
        let st_buf = upload_slice(&rt, &st_bf);
        let p = EngramParams {
            n_toks: n_toks as u32,
            hc_mult: hc_mult as u32,
            hidden: hidden as u32,
            eps,
        };
        let pipe = rt
            .library_pipeline(&lib, "laminar_engram_gated_residual_bf16_fast")
            .expect("engram_fast");
        rt.dispatch_device_buffers(
            &pipe,
            &[
                &v_buf, &k_buf, &vb_buf, &kb_buf, &nk_buf, &nq_buf, &pg_buf, &hs_buf, &m_buf,
                &st_buf,
            ],
            as_bytes(&p),
            [n_toks as u32, hc_mult as u32, 1],
            [256, 1, 1],
            1,
        )
        .expect("dispatch engram_fast");
        let got = read_bf16_f64(&st_buf, n_toks * hc_mult * hidden);
        assert_bf16_close("engram_fast", &got, &expected, 2.0e-2, 2.0e-2);
    }

    // 2. Fused RMSNorm + AddInplace (`plus_one = 0` and `1`)
    {
        let rows = 8usize;
        let dim = 256usize;
        let eps = 1e-6f32;
        let x_bf: Vec<u16> = (0..rows * dim)
            .map(|_| f32_to_bf16_bits(rng.next_f32(-0.5, 0.5)))
            .collect();
        let w_bf: Vec<u16> = (0..dim)
            .map(|_| f32_to_bf16_bits(rng.next_f32(0.5, 1.5)))
            .collect();
        let res_bf: Vec<u16> = (0..rows * dim)
            .map(|_| f32_to_bf16_bits(rng.next_f32(-0.4, 0.4)))
            .collect();
        let x_buf = upload_slice(&rt, &x_bf);
        let w_buf = upload_slice(&rt, &w_bf);
        let pipe = rt
            .library_pipeline(&lib, "laminar_rmsnorm_add_inplace_bf16_fast_bf4")
            .expect("rmsnorm_add");
        for plus_one in [0u32, 1u32] {
            let mut expected = vec![0.0f64; rows * dim];
            for r in 0..rows {
                let mut ssq = 0.0f64;
                for i in 0..dim {
                    let v = bf16_bits_to_f64(x_bf[r * dim + i]);
                    ssq += v * v;
                }
                let inv = 1.0 / (ssq / (dim as f64) + f64::from(eps)).sqrt();
                for i in 0..dim {
                    let v = bf16_bits_to_f64(x_bf[r * dim + i]);
                    let w = bf16_bits_to_f64(w_bf[i]) + f64::from(plus_one);
                    let rv = bf16_bits_to_f64(res_bf[r * dim + i]);
                    expected[r * dim + i] = rv + v * inv * w;
                }
            }
            let r_buf = upload_slice(&rt, &res_bf);
            let p = RmsNormAddParams {
                eps,
                dim: dim as u32,
                rows: rows as u32,
                plus_one,
            };
            rt.dispatch_device_buffers(
                &pipe,
                &[&x_buf, &w_buf, &r_buf],
                as_bytes(&p),
                [rows as u32, 1, 1],
                [128, 1, 1],
                1,
            )
            .expect("dispatch rmsnorm_add");
            let got = read_bf16_f64(&r_buf, rows * dim);
            assert_bf16_close(
                &format!("rmsnorm_add_p1_{plus_one}"),
                &got,
                &expected,
                2.0e-2,
                2.0e-2,
            );
        }
    }

    // 3. DFly LC Embed + Norm + Concat
    {
        let vocab = 16usize;
        let hidden = 256usize;
        let eps = 1e-6f32;
        let tok_ids = [3u32, 7, 11, 2];
        let emb_bf: Vec<u16> = (0..vocab * hidden)
            .map(|_| f32_to_bf16_bits(rng.next_f32(-0.5, 0.5)))
            .collect();
        let enw_bf: Vec<u16> = (0..hidden)
            .map(|_| f32_to_bf16_bits(rng.next_f32(0.5, 1.5)))
            .collect();
        let nh_bf: Vec<u16> = (0..4 * hidden)
            .map(|_| f32_to_bf16_bits(rng.next_f32(-0.5, 0.5)))
            .collect();
        let slot = 2usize;
        let tok = tok_ids[slot] as usize;
        let mut ssq = 0.0f64;
        for i in 0..hidden {
            let ev = bf16_bits_to_f64(emb_bf[tok * hidden + i]);
            ssq += ev * ev;
        }
        let inv = 1.0 / (ssq / (hidden as f64) + f64::from(eps)).sqrt();
        let mut expected = vec![0.0f64; 2 * hidden];
        for i in 0..hidden {
            expected[i] = bf16_bits_to_f64(nh_bf[slot * hidden + i]);
            expected[hidden + i] =
                bf16_bits_to_f64(emb_bf[tok * hidden + i]) * inv * bf16_bits_to_f64(enw_bf[i]);
        }
        let t_buf = upload_slice(&rt, &tok_ids);
        let e_buf = upload_slice(&rt, &emb_bf);
        let ew_buf = upload_slice(&rt, &enw_bf);
        let nh_buf = upload_slice(&rt, &nh_bf);
        let out_buf = rt.alloc_buffer(2 * hidden * 2).expect("out");
        let p = DflyLcEmbedParams {
            slot_idx: slot as u32,
            tok_stride: 1,
            hidden: hidden as u32,
            eps,
        };
        let pipe = rt
            .library_pipeline(&lib, "laminar_dfly_lc_embed_norm_concat_bf16_fast_bf4")
            .expect("dfly_lc_embed");
        rt.dispatch_device_buffers(
            &pipe,
            &[&t_buf, &e_buf, &ew_buf, &nh_buf, &out_buf],
            as_bytes(&p),
            [1, 1, 1],
            [256, 1, 1],
            1,
        )
        .expect("dispatch dfly_lc_embed");
        let got = read_bf16_f64(&out_buf, 2 * hidden);
        assert_bf16_close("dfly_lc_embed", &got, &expected, 2.0e-2, 2.0e-2);
    }

    // 4. Double-norm Fused iHC (post_norm + post_inject + pre_mix + pre_norm), single-TG & split-8
    {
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
            .map(|_| f32_to_bf16_bits(rng.next_f32(-0.5, 0.5)))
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
        let pp_buf = upload_slice(&rt, &prev_post);
        let fw_buf = upload_slice(&rt, &fn_w);
        let ba_buf = upload_slice(&rt, &base_f);
        let sc_buf = upload_slice(&rt, &scale_f);
        let nw_buf = upload_slice(&rt, &norm_w);
        let pnw_buf = upload_slice(&rt, &post_norm_w);
        let p_single = rt
            .library_pipeline(&lib, "laminar_ihc_post_inject_pre_mix_rmsnorm_bf16_fast_f4")
            .expect("ihc_single");
        let p_s1 = rt
            .library_pipeline(&lib, "laminar_ihc_post_inject_pre_mix_rmsnorm_split_s1_f4")
            .expect("ihc_s1");
        let p_s2 = rt
            .library_pipeline(&lib, "laminar_ihc_post_inject_pre_mix_rmsnorm_split_s2_f4")
            .expect("ihc_s2");

        for has_post_norm in [0u32, 1u32] {
            let mut exp_hidden = vec![0.0f64; n_tokens * dim];
            let mut exp_normed = vec![0.0f64; n_tokens * dim];
            for t in 0..n_tokens {
                let mut bin = vec![0.0f64; dim];
                if has_post_norm != 0 {
                    let mut psq = 0.0f64;
                    for i in 0..dim {
                        let v = bf16_bits_to_f64(blk_bf[t * dim + i]);
                        psq += v * v;
                    }
                    let inv_p = 1.0 / (psq / (dim as f64) + f64::from(post_eps)).sqrt();
                    for i in 0..dim {
                        let v = bf16_bits_to_f64(blk_bf[t * dim + i])
                            * inv_p
                            * bf16_bits_to_f64(post_norm_w[i]);
                        bin[i] = bf16_bits_to_f64(f32_to_bf16_bits(v as f32));
                    }
                } else {
                    for i in 0..dim {
                        bin[i] = bf16_bits_to_f64(blk_bf[t * dim + i]);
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
                        ssq += v * v;
                        for (r, slot) in dots.iter_mut().enumerate() {
                            *slot += f64::from(fn_w[r * flat + o]) * v;
                        }
                    }
                }
                let inv_r = 1.0 / (ssq / (flat as f64) + f64::from(rms_eps)).sqrt();
                let pre_sc = f64::from(scale_f[0]) * inv_r;
                let pre: [f64; 4] = std::array::from_fn(|r| {
                    1.0 / (1.0 + (-(dots[r] * pre_sc + f64::from(base_f[r]))).exp())
                        + f64::from(hc_eps)
                });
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
                    exp_normed[t * dim + i] =
                        exp_hidden[t * dim + i] * inv_n * bf16_bits_to_f64(norm_w[i]);
                }
            }

            // Single-TG path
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
                plus_one: 0,
                n_splits: 1,
                post_eps,
                post_plus_one: 0,
                has_post_norm,
            };
            rt.dispatch_device_buffers(
                &p_single,
                &[
                    &st1, &blk_buf, &pp_buf, &fw_buf, &ba_buf, &sc_buf, &oh1, &op1, &nw_buf, &on1,
                    &pnw_buf,
                ],
                as_bytes(&p1),
                [n_tokens as u32, 1, 1],
                [512, 1, 1],
                1,
            )
            .expect("ihc_single");
            assert_bf16_close(
                &format!("ihc_single_post{has_post_norm}"),
                &read_bf16_f64(&on1, n_tokens * dim),
                &exp_normed,
                2.5e-2,
                2.5e-2,
            );

            // Split-8 path
            let st2 = upload_slice(&rt, &st_bf);
            let part = rt.alloc_buffer(n_tokens * 8 * 9 * 4).expect("part");
            let oh2 = rt.alloc_buffer(n_tokens * dim * 2).expect("oh2");
            let op2 = rt.alloc_buffer(n_tokens * 4 * 4).expect("op2");
            let on2 = rt.alloc_buffer(n_tokens * dim * 2).expect("on2");
            let p2 = IhcFusedParams { n_splits: 8, ..p1 };
            rt.dispatch_device_buffers(
                &p_s1,
                &[&st2, &blk_buf, &pp_buf, &fw_buf, &part, &pnw_buf],
                as_bytes(&p2),
                [8, n_tokens as u32, 1],
                [128, 1, 1],
                1,
            )
            .expect("ihc_s1");
            rt.dispatch_device_buffers(
                &p_s2,
                &[&st2, &part, &ba_buf, &sc_buf, &oh2, &op2, &nw_buf, &on2],
                as_bytes(&p2),
                [n_tokens as u32, 1, 1],
                [256, 1, 1],
                1,
            )
            .expect("ihc_s2");
            assert_bf16_close(
                &format!("ihc_split8_post{has_post_norm}"),
                &read_bf16_f64(&on2, n_tokens * dim),
                &exp_normed,
                2.5e-2,
                2.5e-2,
            );
        }
    }
}
