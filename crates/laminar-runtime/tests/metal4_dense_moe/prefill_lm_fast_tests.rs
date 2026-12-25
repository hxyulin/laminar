//! Live Apple Silicon Metal 3.1+ & Metal 4 (`mpp::tensor_ops::matmul2d`) FP64 oracle parity
//! tests for Apple10 high-bandwidth NVFP4 LM Head (`laminar_lm_head_nvfp4_f32_fast_{m1,m2_8}`),
//! vectorized single-TG argmax (`laminar_argmax_f32_fast_f4`), and Split-K prefill routed
//! INT4-G128 MoE CSR (`laminar_moe_int4_g128_{gu,dn}_csr_m4_fast`).

use laminar_core::dsl::{
    CanonicalBundleSpec, LaminarArgmaxF32Params, LaminarLmHeadNvfp4Params,
    emit_canonical_metal4_fast_paths_source,
};
use laminar_runtime::{KernelCache, MetalLanguageVersion, MetalPipelineOptions, MetalRuntime};

use super::common::{
    MoeDnDims, MoeGuDims, Rng, as_bytes, assert_bf16_close, bf16_bits_to_f64, f32_to_bf16_bits,
    read_bf16_f64, read_f32, read_u32, upload_slice,
};

fn e4m3_to_f64(bits: u8) -> f64 {
    let sign = if (bits & 0x80) != 0 { -1.0 } else { 1.0 };
    let exp = (bits >> 3) & 0x0F;
    let mant = bits & 0x07;
    if exp == 0x0F && mant == 0x07 {
        return 0.0;
    }
    let val = if exp == 0 {
        f64::from(mant) * 2.0f64.powi(-9)
    } else {
        (1.0 + f64::from(mant) / 8.0) * 2.0f64.powi(i32::from(exp) - 7)
    };
    sign * val
}

fn e2m1_nib_to_f64(nib: u8) -> f64 {
    const LUT: [f64; 16] = [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ];
    LUT[usize::from(nib & 0x0F)]
}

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

fn assert_f32_close(label: &str, got: &[f32], expected: &[f64], rel_tol: f64, abs_tol: f64) {
    assert_eq!(got.len(), expected.len(), "{label}: length mismatch");
    let mut max_abs = 0.0f64;
    let mut max_rel = 0.0f64;
    for (i, (&g32, &e)) in got.iter().zip(expected.iter()).enumerate() {
        let g = f64::from(g32);
        assert!(g.is_finite(), "{label}[{i}]: non-finite output {g}");
        let err = (g - e).abs();
        let rel = err / e.abs().max(1e-6);
        max_abs = max_abs.max(err);
        max_rel = max_rel.max(rel);
        assert!(
            err <= abs_tol.max(rel_tol * e.abs()),
            "{label}[{i}]: got={g} expected={e} abs_err={err:.4e} rel_err={rel:.4e}"
        );
    }
    eprintln!("  PASS {label}: max_abs={max_abs:.3e} max_rel={max_rel:.3e}");
}

fn ref_lm_head_nvfp4_f64(
    x_bf16: &[u16],
    w_u8: &[u8],
    sc_u8: &[u8],
    p: &LaminarLmHeadNvfp4Params,
) -> Vec<f64> {
    let m = p.m as usize;
    let vocab = p.vocab as usize;
    let k = p.k as usize;
    let half_k = k / 2;
    let n_blk = k / 16;
    let x_f64: Vec<f64> = x_bf16.iter().map(|&b| bf16_bits_to_f64(b)).collect();
    let mut out = vec![0.0f64; m * vocab];
    for v in 0..vocab {
        let mut w_row = vec![0.0f64; k];
        for blk in 0..n_blk {
            let sf = e4m3_to_f64(sc_u8[v * n_blk + blk]) * f64::from(p.gs2);
            let wb = v * half_k + blk * 8;
            let k0 = blk * 16;
            for j in 0..8 {
                let byte = w_u8[wb + j];
                w_row[k0 + j * 2] = e2m1_nib_to_f64(byte & 0x0F) * sf;
                w_row[k0 + j * 2 + 1] = e2m1_nib_to_f64(byte >> 4) * sf;
            }
        }
        for mi in 0..m {
            let mut sum = 0.0f64;
            for ki in 0..k {
                sum += x_f64[mi * k + ki] * w_row[ki];
            }
            let mut y = sum * f64::from(p.out_mul);
            if p.softcap > 0.0 {
                let sc = f64::from(p.softcap);
                y = sc * (y / sc).tanh();
            }
            out[mi * vocab + v] = y;
        }
    }
    out
}

#[test]
#[expect(
    clippy::cast_possible_truncation,
    clippy::too_many_lines,
    reason = "Verifies M=1 and M=2..8+ NVFP4 LM head fast paths across aligned/unaligned K, out_mul, and softcap."
)]
fn lm_head_nvfp4_f32_fast_fp64_parity() {
    let cache = KernelCache::default_dir().expect("cache");
    let Ok(rt) = MetalRuntime::new(&cache) else {
        return;
    };
    let has_m4 = rt.supports_metal4_mpp();
    let spec = CanonicalBundleSpec::full();
    let src = emit_canonical_metal4_fast_paths_source(&spec).expect("emit full Metal 4 fast paths");
    let lib = rt
        .compile_library_with_version(&src, MetalLanguageVersion::Auto)
        .expect("compile full Metal 4 library");

    let opts256 = MetalPipelineOptions {
        tg_size_multiple_of_simd: true,
        max_total_threads_per_tg: 256,
        immutable_buffer_mask: 0b0111,
        function_constants: &[],
    };
    let pipe_m1 = rt
        .library_pipeline_with_options(&lib, "laminar_lm_head_nvfp4_f32_fast_m1", &opts256)
        .expect("laminar_lm_head_nvfp4_f32_fast_m1");

    let mut rng = Rng::new(0x1337_5090_A101);
    let gs2 = 0.03125f32;
    let epilogues: &[(f32, f32)] = &[(1.0, 0.0), (0.75, 0.0), (1.0, 30.0), (1.375, 5.0)];

    // 1. M=1 fast path: aligned 16B (K=512) and unaligned-32 / fallback-16 (K=80, K=112), odd vocab.
    for &(vocab, k) in &[(131usize, 512usize), (67, 80), (53, 112)] {
        let x_host: Vec<u16> = (0..k)
            .map(|_| f32_to_bf16_bits(rng.next_f32(-0.5, 0.5)))
            .collect();
        let w_u8: Vec<u8> = (0..vocab * (k / 2))
            .map(|_| (rng.next_u32() & 0xFF) as u8)
            .collect();
        let sc_u8: Vec<u8> = (0..vocab * (k / 16))
            .map(|_| (0x20 + (rng.next_u32() % 44)) as u8)
            .collect();
        let x_buf = upload_slice(&rt, &x_host);
        let w_buf = upload_slice(&rt, &w_u8);
        let s_buf = upload_slice(&rt, &sc_u8);
        let out_buf = rt.alloc_buffer(vocab * 4).expect("out_buf");

        for &(out_mul, softcap) in epilogues {
            let p = LaminarLmHeadNvfp4Params {
                gs2,
                out_mul,
                softcap,
                m: 1,
                vocab: vocab as u32,
                k: k as u32,
            };
            let expected = ref_lm_head_nvfp4_f64(&x_host, &w_u8, &sc_u8, &p);
            rt.dispatch_device_buffers(
                &pipe_m1,
                &[&x_buf, &w_buf, &s_buf, &out_buf],
                as_bytes(&p),
                [(vocab as u32).div_ceil(16), 1, 1],
                [256, 1, 1],
                1,
            )
            .expect("dispatch lm_head_nvfp4_f32_fast_m1");
            let got = read_f32(&out_buf, vocab);
            assert_f32_close(
                &format!("lm_head_fast_m1 v={vocab} k={k} mul={out_mul} cap={softcap}"),
                &got,
                &expected,
                5e-4,
                5e-4,
            );
        }
    }

    // 2. Metal 4 M=1, 2, 4, 6, 8, 10 (tests both single-tile M<=8 and multi-tile tgid.y>0).
    if has_m4 {
        let opts192 = MetalPipelineOptions {
            tg_size_multiple_of_simd: true,
            max_total_threads_per_tg: 192,
            immutable_buffer_mask: 0b0111,
            function_constants: &[],
        };
        let pipe_m2_8 = rt
            .library_pipeline_with_options(&lib, "laminar_lm_head_nvfp4_f32_fast_m2_8", &opts192)
            .expect("laminar_lm_head_nvfp4_f32_fast_m2_8");

        for &(m, vocab, k, out_mul, softcap) in &[
            (1usize, 131usize, 512usize, 1.25f32, 30.0f32),
            (2, 131, 512, 1.375, 0.0),
            (4, 131, 512, 0.75, 5.0),
            (6, 131, 512, 1.125, 30.0),
            (8, 131, 512, 0.875, 0.0),
            (10, 67, 80, 1.5, 4.0),
            (4, 53, 112, 0.625, 0.0),
        ] {
            let x_host: Vec<u16> = (0..m * k)
                .map(|_| f32_to_bf16_bits(rng.next_f32(-0.5, 0.5)))
                .collect();
            let w_u8: Vec<u8> = (0..vocab * (k / 2))
                .map(|_| (rng.next_u32() & 0xFF) as u8)
                .collect();
            let sc_u8: Vec<u8> = (0..vocab * (k / 16))
                .map(|_| (0x20 + (rng.next_u32() % 44)) as u8)
                .collect();
            let p = LaminarLmHeadNvfp4Params {
                gs2,
                out_mul,
                softcap,
                m: m as u32,
                vocab: vocab as u32,
                k: k as u32,
            };
            let expected = ref_lm_head_nvfp4_f64(&x_host, &w_u8, &sc_u8, &p);
            let x_buf = upload_slice(&rt, &x_host);
            let w_buf = upload_slice(&rt, &w_u8);
            let s_buf = upload_slice(&rt, &sc_u8);
            let out_buf = rt.alloc_buffer(m * vocab * 4).expect("out_buf");
            rt.dispatch_device_buffers(
                &pipe_m2_8,
                &[&x_buf, &w_buf, &s_buf, &out_buf],
                as_bytes(&p),
                [(vocab as u32).div_ceil(16), (m as u32).div_ceil(8), 1],
                [192, 1, 1],
                1,
            )
            .expect("dispatch lm_head_nvfp4_f32_fast_m2_8");
            let got = read_f32(&out_buf, m * vocab);
            assert_f32_close(
                &format!("lm_head_fast_m2_8 m={m} v={vocab} k={k} mul={out_mul} cap={softcap}"),
                &got,
                &expected,
                1.5e-3,
                1.5e-3,
            );
        }
    }
}

#[test]
#[expect(
    clippy::cast_possible_truncation,
    reason = "Verifies vectorized single-TG argmax across aligned/unaligned vocab, ties, and negative rows."
)]
fn argmax_f32_fast_f4_exact_parity() {
    let cache = KernelCache::default_dir().expect("cache");
    let Ok(rt) = MetalRuntime::new(&cache) else {
        return;
    };
    let spec = CanonicalBundleSpec::dense_bf16_decoder();
    let src = emit_canonical_metal4_fast_paths_source(&spec).expect("emit dense BF16 fast paths");
    let lib = rt
        .compile_library_with_version(&src, MetalLanguageVersion::Auto)
        .expect("compile dense BF16 library");
    let opts = MetalPipelineOptions {
        tg_size_multiple_of_simd: true,
        max_total_threads_per_tg: 1024,
        immutable_buffer_mask: 0b01,
        function_constants: &[],
    };
    let pipe = rt
        .library_pipeline_with_options(&lib, "laminar_argmax_f32_fast_f4", &opts)
        .expect("laminar_argmax_f32_fast_f4");

    let mut rng = Rng::new(0xA46A_5F32);
    for &(n_rows, vocab) in &[(1usize, 120_832usize), (4, 4096), (8, 1027), (3, 1), (2, 0)] {
        let mut logits = vec![0.0f32; n_rows * vocab];
        let mut expected = vec![0u32; n_rows];

        if vocab > 0 {
            for r in 0..n_rows {
                let row = &mut logits[r * vocab..(r + 1) * vocab];
                for val in row.iter_mut() {
                    *val = rng.next_f32(-50.0, -1.0);
                }
                // Inject deterministic edge cases per row.
                match r {
                    0 if vocab > 10 => {
                        // Exact tie across distant indices: lowest index must win.
                        row[7] = 12.5;
                        row[vocab - 1] = 12.5;
                        row[vocab / 2] = 12.5;
                    }
                    1 => {
                        // Winner in unaligned tail element (last index).
                        row[vocab - 1] = -0.25;
                    }
                    2 if vocab > 5 => {
                        // All-negative values with tie inside the same float4 vector.
                        row[1] = -0.125;
                        row[3] = -0.125;
                    }
                    _ => {
                        let win = (rng.next_u32() as usize) % vocab;
                        row[win] = 17.25;
                    }
                }
                let mut best_v = f32::NEG_INFINITY;
                let mut best_i = 0u32;
                for (idx, &v) in row.iter().enumerate() {
                    if v > best_v {
                        best_v = v;
                        best_i = idx as u32;
                    }
                }
                expected[r] = best_i;
            }
        }

        let logits_buf = upload_slice(&rt, &logits);
        let out_buf = rt.alloc_buffer(n_rows * 4).expect("out_buf");
        let p = LaminarArgmaxF32Params {
            n_rows: n_rows as u32,
            vocab: vocab as u32,
        };
        rt.dispatch_device_buffers(
            &pipe,
            &[&logits_buf, &out_buf],
            as_bytes(&p),
            [n_rows as u32, 1, 1],
            [1024, 1, 1],
            1,
        )
        .expect("dispatch laminar_argmax_f32_fast_f4");
        let got = read_u32(&out_buf, n_rows);
        assert_eq!(
            got, expected,
            "laminar_argmax_f32_fast_f4 mismatch for n_rows={n_rows} vocab={vocab}"
        );
        eprintln!("  PASS argmax_f32_fast_f4 n_rows={n_rows} vocab={vocab}: exact match");
    }
}

struct MoeCsrCaseSpec {
    label: &'static str,
    nt: usize,
    tk: usize,
    ne: usize,
    hd: usize,
    id: usize,
    swiglu_lim: f32,
    explicit_counts: &'static [usize],
}

#[test]
#[expect(
    clippy::cast_possible_truncation,
    clippy::too_many_lines,
    clippy::similar_names,
    reason = "Verifies Metal 4 Split-K INT4-G128 MoE CSR GU/DN on M=512 skewed routing (cnt=1,4,8,12,20) and fallback shapes."
)]
fn moe_int4_g128_csr_m4_fast_fp64_parity() {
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
        .library_pipeline_with_options(&lib, "laminar_moe_int4_g128_gu_csr_m4_fast", &opts)
        .expect("laminar_moe_int4_g128_gu_csr_m4_fast");
    let pipe_dn = rt
        .library_pipeline_with_options(&lib, "laminar_moe_int4_g128_dn_csr_m4_fast", &opts)
        .expect("laminar_moe_int4_g128_dn_csr_m4_fast");

    let mut rng = Rng::new(0x40E0_F457_5120);

    // Case A: M=512 skewed routing with explicit counts cnt = 1, 4, 8, 12, 20 (+ remaining experts),
    // aligned-16 uint4 fast path (H=256, I=128) and both swiglu_limit=7.0 and swiglu_limit=0.0.
    // Case B: Non-64-K / odd-N fallback path (H=136, I=88 -> kw=17 & kw=11, odd kw + tail N).
    let cases = [
        MoeCsrCaseSpec {
            label: "m512_skewed_u4_lim7",
            nt: 512,
            tk: 2,
            ne: 128,
            hd: 256,
            id: 128,
            swiglu_lim: 7.0,
            explicit_counts: &[1, 4, 8, 12, 20, 16, 9, 7, 24],
        },
        MoeCsrCaseSpec {
            label: "m512_skewed_u4_lim0",
            nt: 512,
            tk: 2,
            ne: 128,
            hd: 192,
            id: 144,
            swiglu_lim: 0.0,
            explicit_counts: &[1, 4, 8, 12, 20],
        },
        MoeCsrCaseSpec {
            label: "fallback_odd_kw_and_n_tail",
            nt: 32,
            tk: 3,
            ne: 16,
            hd: 136,
            id: 88,
            swiglu_lim: 6.5,
            explicit_counts: &[1, 4, 8, 12, 20],
        },
    ];

    for c in cases {
        let total_slots = c.nt * c.tk;
        let kw_h = c.hd / 8;
        let kg_h = c.hd.div_ceil(128);
        let kw_i = c.id / 8;
        let kg_i = c.id.div_ceil(128);

        // Assign slots so explicit_counts appear verbatim on experts 0..explicit_counts.len(),
        // leave expert `explicit_counts.len()` completely empty (cnt=0), and distribute the rest.
        let mut topk_ids = vec![0u32; total_slots];
        let mut slot_cursor = 0usize;
        for (eid, &cnt) in c.explicit_counts.iter().enumerate() {
            for _ in 0..cnt {
                assert!(slot_cursor < total_slots);
                topk_ids[slot_cursor] = eid as u32;
                slot_cursor += 1;
            }
        }
        let base_e = c.explicit_counts.len() + 1; // skip one expert to leave it cnt=0
        let rem_e = c.ne - base_e;
        let mut idx = 0usize;
        while slot_cursor < total_slots {
            topk_ids[slot_cursor] = (base_e + (idx % rem_e)) as u32;
            slot_cursor += 1;
            idx += 1;
        }
        // Deterministically permute slot assignments so token indices are scrambled.
        for i in (1..total_slots).rev() {
            let j = (rng.next_u32() as usize) % (i + 1);
            topk_ids.swap(i, j);
        }

        // Build CSR buffers: uniq, offs, srt, num_u.
        let mut by_exp: Vec<Vec<u32>> = vec![Vec::new(); c.ne];
        for (slot, &e) in topk_ids.iter().enumerate() {
            by_exp[e as usize].push(slot as u32);
        }
        for (eid, &expected_cnt) in c.explicit_counts.iter().enumerate() {
            assert_eq!(by_exp[eid].len(), expected_cnt);
        }
        assert_eq!(by_exp[c.explicit_counts.len()].len(), 0);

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

        let x_bf: Vec<u16> = (0..c.nt * c.hd)
            .map(|_| f32_to_bf16_bits(rng.next_f32(-0.35, 0.35)))
            .collect();
        let h_bf: Vec<u16> = (0..total_slots * c.id)
            .map(|_| f32_to_bf16_bits(rng.next_f32(-0.35, 0.35)))
            .collect();
        let gu_p: Vec<u32> = (0..c.ne * 2 * c.id * kw_h)
            .map(|_| rng.next_u32())
            .collect();
        let gu_s: Vec<u16> = (0..c.ne * 2 * c.id * kg_h)
            .map(|_| f32_to_bf16_bits(rng.next_f32(0.02, 0.1)))
            .collect();
        let dn_p: Vec<u32> = (0..c.ne * c.hd * kw_i).map(|_| rng.next_u32()).collect();
        let dn_s: Vec<u16> = (0..c.ne * c.hd * kg_i)
            .map(|_| f32_to_bf16_bits(rng.next_f32(0.02, 0.1)))
            .collect();

        // Dispatch GU and DN on GPU.
        let x_buf = upload_slice(&rt, &x_bf);
        let h_buf = upload_slice(&rt, &h_bf);
        let gup_buf = upload_slice(&rt, &gu_p);
        let gus_buf = upload_slice(&rt, &gu_s);
        let dnp_buf = upload_slice(&rt, &dn_p);
        let dns_buf = upload_slice(&rt, &dn_s);
        let uniq_buf = upload_slice(&rt, &uniq);
        let offs_buf = upload_slice(&rt, &offs);
        let srt_buf = upload_slice(&rt, &srt);
        let num_u_buf = upload_slice(&rt, &num_u);
        let y_gu_buf = rt.alloc_buffer(total_slots * c.id * 2).expect("y_gu_buf");
        let y_dn_buf = rt.alloc_buffer(total_slots * c.hd * 2).expect("y_dn_buf");

        let pg = MoeGuDims {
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
                &x_buf, &gup_buf, &gus_buf, &uniq_buf, &offs_buf, &srt_buf, &num_u_buf, &y_gu_buf,
            ],
            as_bytes(&pg),
            [(c.id as u32).div_ceil(16), nu, 1],
            [128, 1, 1],
            1,
        )
        .expect("dispatch moe_int4_g128_gu_csr_m4_fast");

        let pd = MoeDnDims {
            nt: c.nt as u32,
            tk: c.tk as u32,
            hd: c.hd as u32,
            id: c.id as u32,
            ne: c.ne as u32,
        };
        rt.dispatch_device_buffers(
            &pipe_dn,
            &[
                &h_buf, &dnp_buf, &dns_buf, &uniq_buf, &offs_buf, &srt_buf, &num_u_buf, &y_dn_buf,
            ],
            as_bytes(&pd),
            [(c.hd as u32).div_ceil(32), nu, 1],
            [128, 1, 1],
            1,
        )
        .expect("dispatch moe_int4_g128_dn_csr_m4_fast");

        let got_gu = read_bf16_f64(&y_gu_buf, total_slots * c.id);
        let got_dn = read_bf16_f64(&y_dn_buf, total_slots * c.hd);

        // Verify ALL slots belonging to explicit-count experts (cnt=1,4,8,12,20,...) plus a sample
        // of remaining slots (or all slots for small cases) against an exact FP64 oracle.
        let mut check_slots = Vec::new();
        for slots in by_exp.iter().take(c.explicit_counts.len()) {
            check_slots.extend_from_slice(slots);
        }
        for slot in (0..total_slots).step_by(if total_slots > 128 { 17 } else { 1 }) {
            check_slots.push(slot as u32);
        }
        check_slots.sort_unstable();
        check_slots.dedup();

        let mut exp_gu_sub = Vec::with_capacity(check_slots.len() * c.id);
        let mut got_gu_sub = Vec::with_capacity(check_slots.len() * c.id);
        let mut exp_dn_sub = Vec::with_capacity(check_slots.len() * c.hd);
        let mut got_dn_sub = Vec::with_capacity(check_slots.len() * c.hd);

        for &slot_u in &check_slots {
            let slot = slot_u as usize;
            let eid = topk_ids[slot] as usize;
            let tok = slot / c.tk;

            for col in 0..c.id {
                let gr = eid * 2 * c.id + col;
                let ur = gr + c.id;
                let mut ga = 0.0f64;
                let mut ua = 0.0f64;
                for wi in 0..kw_h {
                    let gw = gu_p[gr * kw_h + wi];
                    let uw = gu_p[ur * kw_h + wi];
                    let gs = bf16_bits_to_f64(gu_s[gr * kg_h + (wi / 16)]);
                    let us = bf16_bits_to_f64(gu_s[ur * kg_h + (wi / 16)]);
                    for j in 0..8 {
                        let xv = bf16_bits_to_f64(x_bf[tok * c.hd + wi * 8 + j]);
                        ga += xv * f64::from(((gw >> (j * 4)) & 0xF).cast_signed() - 8) * gs;
                        ua += xv * f64::from(((uw >> (j * 4)) & 0xF).cast_signed() - 8) * us;
                    }
                }
                exp_gu_sub.push(swiglu_f64(ga, ua, f64::from(c.swiglu_lim)));
                got_gu_sub.push(got_gu[slot * c.id + col]);
            }

            for row_out in 0..c.hd {
                let wr = eid * c.hd + row_out;
                let mut acc = 0.0f64;
                for wi in 0..kw_i {
                    let dw = dn_p[wr * kw_i + wi];
                    let ds = bf16_bits_to_f64(dn_s[wr * kg_i + (wi / 16)]);
                    for j in 0..8 {
                        let hv = bf16_bits_to_f64(h_bf[slot * c.id + wi * 8 + j]);
                        acc += hv * f64::from(((dw >> (j * 4)) & 0xF).cast_signed() - 8) * ds;
                    }
                }
                exp_dn_sub.push(acc);
                got_dn_sub.push(got_dn[slot * c.hd + row_out]);
            }
        }

        assert_bf16_close(
            &format!("moe_int4_g128_gu_csr_m4_fast/{}", c.label),
            &got_gu_sub,
            &exp_gu_sub,
            2.5e-2,
            2.5e-2,
        );
        assert_bf16_close(
            &format!("moe_int4_g128_dn_csr_m4_fast/{}", c.label),
            &got_dn_sub,
            &exp_dn_sub,
            2.5e-2,
            2.5e-2,
        );
    }
}
