//! Live in-process `keel-jit` compilation, execution, and FP64 reference-oracle parity tests
//! for ALL `BlockIr`-lowered canonical kernels from `stdlib/core/mod.lam` (including spatial ops
//! Mistral 5 SIMT kernels + generalized F16/FP8 Attention kernels).
//!
//! Runs natively on Apple Silicon arm64 (macOS) and Linux x86-64 via:
//! `cargo test --manifest-path crates/laminar-keel/Cargo.toml`.

use laminar_core::dsl::{
    AttentionBatchMode, AttentionMaskKind, AttentionOp, AttentionSpec,
    BLOCK_IR_CANONICAL_KERNEL_NAMES, BLOCK_IR_SPATIAL_KERNEL_NAMES, KernelBuilder, KernelProgram,
    NormWeightMode, OutputGateKind, PosEncKind, QkNormKind, QuantEncoding, canonical_core_programs,
    reference_eval::{
        MoeRouterInput, bf16_to_f64, dequant_nvfp4_block16, f64_to_bf16, fp8_e4m3_to_f64,
        ref_add_inplace_bf16, ref_argmax_f32, ref_dflash_conv_apply, ref_dflash_pack_taps,
        ref_dflash_qk_norm_rope_kv_append, ref_dflash_selector_score, ref_dflash_topk_vocab,
        ref_embed_nvfp4_bf16, ref_gemm_bf16, ref_moe_router_topk, ref_post_norm_add_rmsnorm_bf16,
        ref_qk_norm_kv_append_nvfp4, ref_qk_norm_kv_append_nvfp4_batched,
        ref_qk_norm_rope_kv_append_bf16, ref_qk_norm_rope_kv_append_bf16_batched,
        ref_quant_act_fp8_e4m3, ref_quant_act_nvfp4, ref_relu2_bf16, ref_rmsnorm_bf16,
        ref_swiglu_bf16,
    },
    stdlib::mistral5_suite_programs,
    try_lower_to_block_ir,
};
use laminar_keel::{KeelJitRuntime, KeelScalar};

fn synth_bf16(len: usize, seed: u64) -> Vec<u16> {
    let mut s = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
    (0..len)
        .map(|_| {
            s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let u = ((s >> 33) as f64) / f64::from(1u32 << 31);
            f64_to_bf16(u * 2.0 - 1.0)
        })
        .collect()
}

fn synth_f32(len: usize, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
    (0..len)
        .map(|_| {
            s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let u = ((s >> 33) as f64) / f64::from(1u32 << 31);
            (u * 2.0 - 1.0) as f32
        })
        .collect()
}

fn u16_to_bytes(v: &[u16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 2);
    for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn bytes_to_u16(b: &[u8]) -> Vec<u16> {
    b.as_chunks::<2>()
        .0
        .iter()
        .map(|&c| u16::from_le_bytes(c))
        .collect()
}

fn u32_to_bytes(v: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 4);
    for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn bytes_to_u32(b: &[u8]) -> Vec<u32> {
    b.as_chunks::<4>()
        .0
        .iter()
        .map(|&c| u32::from_le_bytes(c))
        .collect()
}

fn f32_to_bytes(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 4);
    for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn bytes_to_f32(b: &[u8]) -> Vec<f32> {
    b.as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect()
}

fn f16_bits_to_f64(bits: u16) -> f64 {
    let sign = if (bits & 0x8000) != 0 {
        -1.0_f64
    } else {
        1.0_f64
    };
    let exp = (bits >> 10) & 0x1F;
    let mant = bits & 0x3FF;
    if exp == 0 {
        sign * f64::from(mant) * 2.0_f64.powi(-24)
    } else if exp == 31 {
        if mant == 0 {
            sign * f64::INFINITY
        } else {
            f64::NAN
        }
    } else {
        sign * (1.0 + f64::from(mant) / 1024.0) * 2.0_f64.powi(i32::from(exp) - 15)
    }
}

fn f64_to_f16_bits(val: f64) -> u16 {
    let bits = (val as f32).to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF).cast_signed();
    let mant = bits & 0x7F_FFFF;
    if exp == 255 {
        return sign | if mant != 0 { 0x7E00 } else { 0x7C00 };
    }
    let exp_unbiased = exp - 112;
    if exp_unbiased >= 31 {
        return sign | 0x7C00;
    }
    if exp_unbiased <= 0 {
        if exp_unbiased < -10 {
            return sign;
        }
        let significand = mant | 0x80_0000;
        let shift = (14 - exp_unbiased).cast_unsigned();
        let half = 1u32 << (shift - 1);
        let lsb = (significand >> shift) & 1;
        let rounded = (significand + half - 1 + lsb) >> shift;
        return sign | (rounded as u16);
    }
    let lsb = (mant >> 13) & 1;
    let m10 = (mant + 0xFFF + lsb) >> 13;
    let combined = (exp_unbiased.cast_unsigned() << 10) + m10;
    sign | (combined.min(0x7C00) as u16)
}

fn max_abs_and_rel_l2(actual: &[f64], expected: &[f64]) -> (f64, f64) {
    assert_eq!(actual.len(), expected.len());
    let mut max_abs = 0.0_f64;
    let mut diff_sq = 0.0_f64;
    let mut ref_sq = 0.0_f64;
    for (&a, &e) in actual.iter().zip(expected) {
        assert!(a.is_finite(), "non-finite actual value {a}");
        let d = (a - e).abs();
        if d > max_abs {
            max_abs = d;
        }
        diff_sq += d * d;
        ref_sq += e * e;
    }
    let rel_l2 = diff_sq.sqrt() / ref_sq.sqrt().max(1e-12);
    (max_abs, rel_l2)
}

fn bf16_err(actual_bytes: &[u8], expected_bf16: &[u16]) -> (f64, f64) {
    let a: Vec<f64> = bytes_to_u16(actual_bytes)
        .into_iter()
        .map(bf16_to_f64)
        .collect();
    let e: Vec<f64> = expected_bf16.iter().copied().map(bf16_to_f64).collect();
    max_abs_and_rel_l2(&a, &e)
}

fn f32_err(actual_bytes: &[u8], expected_f32: &[f32]) -> (f64, f64) {
    let a: Vec<f64> = bytes_to_f32(actual_bytes)
        .into_iter()
        .map(f64::from)
        .collect();
    let e: Vec<f64> = expected_f32.iter().copied().map(f64::from).collect();
    max_abs_and_rel_l2(&a, &e)
}

fn ue8m0_to_f64(bits: u8) -> f64 {
    if bits == 0 {
        f64::from(f32::from_bits(0x0040_0000))
    } else {
        f64::from(f32::from_bits(u32::from(bits) << 23))
    }
}

#[expect(
    clippy::too_many_lines,
    clippy::similar_names,
    clippy::many_single_char_names,
    reason = "Live end-to-end Keel JIT compile + execute + FP64 parity test for all 22 canonical BlockIr kernels."
)]
#[test]
fn keel_jit_live_all_22_canonical_block_ir_kernels_fp64_parity() {
    let all_progs = canonical_core_programs();
    let block_progs: Vec<KernelProgram> = BLOCK_IR_CANONICAL_KERNEL_NAMES
        .iter()
        .map(|&name| {
            all_progs
                .iter()
                .find(|p| p.name == name)
                .unwrap_or_else(|| panic!("missing canonical kernel `{name}`"))
                .clone()
        })
        .collect();

    let mut rt = KeelJitRuntime::new().expect("init KeelJitRuntime");
    let stats = rt
        .compile_bundle(&block_progs)
        .expect("compile_bundle for all 22 canonical BlockIr kernels");
    assert_eq!(stats.len(), BLOCK_IR_CANONICAL_KERNEL_NAMES.len());

    let mut parity_rows: Vec<(&'static str, f64, f64)> = Vec::new();
    let mut record = |name: &'static str, max_abs: f64, rel_l2: f64, lim_abs: f64, lim_l2: f64| {
        assert!(
            max_abs <= lim_abs && rel_l2 <= lim_l2,
            "Keel JIT parity failure on `{name}`: max_abs={max_abs:.3e} (lim {lim_abs:.3e}), rel_l2={rel_l2:.3e} (lim {lim_l2:.3e})"
        );
        parity_rows.push((name, max_abs, rel_l2));
    };

    // 1. laminar_rmsnorm_bf16
    {
        let (rows, dim, eps) = (4usize, 130usize, 1e-6_f32);
        let x = synth_bf16(rows * dim, 101);
        let w = synth_bf16(dim, 102);
        let ref_y = ref_rmsnorm_bf16(
            &x,
            Some(&w),
            rows,
            dim,
            f64::from(eps),
            NormWeightMode::Standard,
        );
        let mut bx = u16_to_bytes(&x);
        let mut bw = u16_to_bytes(&w);
        let mut by = vec![0u8; rows * dim * 2];
        rt.launch(
            "laminar_rmsnorm_bf16",
            &mut [&mut bx, &mut bw, &mut by],
            &[
                KeelScalar::F32(eps),
                KeelScalar::U32(dim as u32),
                KeelScalar::U32(rows as u32),
                KeelScalar::U32(0),
            ],
            [rows as u32, 1, 1],
        )
        .unwrap();
        let (ma, rl) = bf16_err(&by, &ref_y);
        record("laminar_rmsnorm_bf16", ma, rl, 0.05, 1.5e-2);
    }

    // 2. laminar_post_norm_add_rmsnorm_bf16
    {
        let (rows, dim, post_eps, next_eps) = (3usize, 130usize, 1e-6_f32, 1e-5_f32);
        let mut res_ref = synth_bf16(rows * dim, 103);
        let sub = synth_bf16(rows * dim, 104);
        let wp = synth_bf16(dim, 105);
        let wn = synth_bf16(dim, 106);
        let mut b_res = u16_to_bytes(&res_ref);
        let mut b_sub = u16_to_bytes(&sub);
        let mut b_wp = u16_to_bytes(&wp);
        let mut b_wn = u16_to_bytes(&wn);
        let mut b_out = vec![0u8; rows * dim * 2];
        let ref_out = ref_post_norm_add_rmsnorm_bf16(
            &mut res_ref,
            &sub,
            &wp,
            &wn,
            rows,
            dim,
            f64::from(post_eps),
            f64::from(next_eps),
            true,
        );
        rt.launch(
            "laminar_post_norm_add_rmsnorm_bf16",
            &mut [&mut b_res, &mut b_sub, &mut b_wp, &mut b_wn, &mut b_out],
            &[
                KeelScalar::F32(post_eps),
                KeelScalar::F32(next_eps),
                KeelScalar::U32(dim as u32),
                KeelScalar::U32(rows as u32),
                KeelScalar::U32(1),
            ],
            [rows as u32, 1, 1],
        )
        .unwrap();
        let (ma1, rl1) = bf16_err(&b_res, &res_ref);
        let (ma2, rl2) = bf16_err(&b_out, &ref_out);
        record(
            "laminar_post_norm_add_rmsnorm_bf16",
            ma1.max(ma2),
            rl1.max(rl2),
            0.08,
            2e-2,
        );
    }

    // 3. laminar_swiglu_bf16
    {
        let n = 521usize;
        let g = synth_bf16(n, 107);
        let u = synth_bf16(n, 108);
        let ref_y = ref_swiglu_bf16(&g, &u);
        let mut bg = u16_to_bytes(&g);
        let mut bu = u16_to_bytes(&u);
        let mut by = vec![0u8; n * 2];
        rt.launch(
            "laminar_swiglu_bf16",
            &mut [&mut bg, &mut bu, &mut by],
            &[KeelScalar::U32(n as u32)],
            [(n as u32).div_ceil(256), 1, 1],
        )
        .unwrap();
        let (ma, rl) = bf16_err(&by, &ref_y);
        record("laminar_swiglu_bf16", ma, rl, 0.05, 1.5e-2);
    }

    // 4. laminar_relu2_bf16
    {
        let n = 521usize;
        let x = synth_bf16(n, 109);
        let ref_y = ref_relu2_bf16(&x);
        let mut bx = u16_to_bytes(&x);
        let mut by = vec![0u8; n * 2];
        rt.launch(
            "laminar_relu2_bf16",
            &mut [&mut bx, &mut by],
            &[KeelScalar::U32(n as u32)],
            [(n as u32).div_ceil(256), 1, 1],
        )
        .unwrap();
        let (ma, rl) = bf16_err(&by, &ref_y);
        record("laminar_relu2_bf16", ma, rl, 0.05, 1.5e-2);
    }

    // 5. laminar_add_inplace_bf16
    {
        let n = 521usize;
        let mut a = synth_bf16(n, 110);
        let b = synth_bf16(n, 111);
        let mut ba = u16_to_bytes(&a);
        let mut bb = u16_to_bytes(&b);
        ref_add_inplace_bf16(&mut a, &b);
        rt.launch(
            "laminar_add_inplace_bf16",
            &mut [&mut ba, &mut bb],
            &[KeelScalar::U32(n as u32)],
            [(n as u32).div_ceil(256), 1, 1],
        )
        .unwrap();
        let (ma, rl) = bf16_err(&ba, &a);
        record("laminar_add_inplace_bf16", ma, rl, 0.02, 1e-2);
    }

    // 6. laminar_embed_nvfp4_bf16 (exercises predicated QuantRead!)
    {
        let (vocab, hidden, gs2, eps) = (8usize, 128usize, 0.25_f32, 1e-6_f32);
        let token_ids = vec![3u32, 0, 7, 2];
        let w_u8: Vec<u8> = (0..vocab * (hidden / 2))
            .map(|i| ((i * 37 + 11) & 0xFF) as u8)
            .collect();
        let sc_u8: Vec<u8> = (0..vocab * (hidden / 16))
            .map(|i| 0x38u8 + ((i % 7) as u8))
            .collect();
        let ref_y = ref_embed_nvfp4_bf16(
            &token_ids,
            &w_u8,
            &sc_u8,
            hidden,
            f64::from(gs2),
            f64::from(eps),
            true,
        );
        let mut b_tok = u32_to_bytes(&token_ids);
        let mut b_w = w_u8;
        let mut b_s = sc_u8;
        let mut b_out = vec![0u8; token_ids.len() * hidden * 2];
        rt.launch(
            "laminar_embed_nvfp4_bf16",
            &mut [&mut b_tok, &mut b_w, &mut b_s, &mut b_out],
            &[
                KeelScalar::F32(gs2),
                KeelScalar::F32(eps),
                KeelScalar::U32(hidden as u32),
                KeelScalar::U32(token_ids.len() as u32),
                KeelScalar::U32(1),
            ],
            [token_ids.len() as u32, 1, 1],
        )
        .unwrap();
        let (ma, rl) = bf16_err(&b_out, &ref_y);
        record("laminar_embed_nvfp4_bf16", ma, rl, 0.05, 1.5e-2);
    }

    // 7. laminar_argmax_f32
    {
        let (n_rows, vocab) = (4usize, 523usize);
        let logits = synth_f32(n_rows * vocab, 112);
        let ref_ids = ref_argmax_f32(&logits, n_rows, vocab);
        let mut b_log = f32_to_bytes(&logits);
        let mut b_out = vec![0u8; n_rows * 4];
        rt.launch(
            "laminar_argmax_f32",
            &mut [&mut b_log, &mut b_out],
            &[
                KeelScalar::U32(n_rows as u32),
                KeelScalar::U32(vocab as u32),
            ],
            [n_rows as u32, 1, 1],
        )
        .unwrap();
        let got = bytes_to_u32(&b_out);
        assert_eq!(got, ref_ids, "argmax mismatch");
        record("laminar_argmax_f32", 0.0, 0.0, 0.0, 0.0);
    }

    // 8. laminar_quant_act_nvfp4
    {
        let (m, k) = (3usize, 128usize);
        let x = synth_bf16(m * k, 113);
        let ref_q = ref_quant_act_nvfp4(&x, m, k);
        let mut b_x = u16_to_bytes(&x);
        let mut b_u8 = vec![0u8; m * (k / 2)];
        let mut b_sc = vec![0u8; m * (k / 16)];
        let mut b_outer = vec![0u8; m * 4];
        rt.launch(
            "laminar_quant_act_nvfp4",
            &mut [&mut b_x, &mut b_u8, &mut b_sc, &mut b_outer],
            &[KeelScalar::U32(m as u32), KeelScalar::U32(k as u32)],
            [m as u32, 1, 1],
        )
        .unwrap();
        let decode_mat = |u8_b: &[u8], sc_b: &[u8], outer_b: &[f32]| -> Vec<f64> {
            let mut vals = Vec::with_capacity(m * k);
            for (r, &outer_r) in outer_b.iter().enumerate().take(m) {
                for b in 0..(k / 16) {
                    vals.extend_from_slice(&dequant_nvfp4_block16(
                        &u8_b[r * (k / 2) + b * 8..r * (k / 2) + (b + 1) * 8],
                        sc_b[r * (k / 16) + b],
                        f64::from(outer_r),
                    ));
                }
            }
            vals
        };
        let act_f = decode_mat(&b_u8, &b_sc, &bytes_to_f32(&b_outer));
        let ref_f = decode_mat(&ref_q.x_u8, &ref_q.x_sc, &ref_q.x_outer);
        let (ma, rl) = max_abs_and_rel_l2(&act_f, &ref_f);
        record("laminar_quant_act_nvfp4", ma, rl, 0.15, 2e-2);
    }

    // 9. laminar_quant_act_fp8_e4m3
    {
        let (m, k) = (3usize, 130usize);
        let x = synth_bf16(m * k, 114);
        let ref_q = ref_quant_act_fp8_e4m3(&x, m, k);
        let mut b_x = u16_to_bytes(&x);
        let mut b_fp8 = vec![0u8; m * k];
        let mut b_sc = vec![0u8; m * 4];
        rt.launch(
            "laminar_quant_act_fp8_e4m3",
            &mut [&mut b_x, &mut b_fp8, &mut b_sc],
            &[KeelScalar::U32(m as u32), KeelScalar::U32(k as u32)],
            [m as u32, 1, 1],
        )
        .unwrap();
        let decode = |fp8_b: &[u8], sc_b: &[f32]| -> Vec<f64> {
            let mut v = Vec::with_capacity(m * k);
            for (r, &s) in sc_b.iter().enumerate().take(m) {
                for c in 0..k {
                    v.push(fp8_e4m3_to_f64(fp8_b[r * k + c]) * f64::from(s));
                }
            }
            v
        };
        let (ma, rl) = max_abs_and_rel_l2(
            &decode(&b_fp8, &bytes_to_f32(&b_sc)),
            &decode(&ref_q.x_fp8, &ref_q.x_scale),
        );
        record("laminar_quant_act_fp8_e4m3", ma, rl, 0.2, 5e-2);
    }

    // 10. laminar_gemm_bf16_small_n (Phase 2B!)
    {
        let (m, n, k) = (5usize, 7usize, 131usize);
        let x = synth_bf16(m * k, 115);
        let w = synth_bf16(n * k, 116);
        let ref_y = ref_gemm_bf16(&x, &w, m, n, k);
        let mut bx = u16_to_bytes(&x);
        let mut bw = u16_to_bytes(&w);
        let mut by = vec![0u8; m * n * 2];
        rt.launch(
            "laminar_gemm_bf16_small_n",
            &mut [&mut bx, &mut bw, &mut by],
            &[
                KeelScalar::U32(m as u32),
                KeelScalar::U32(n as u32),
                KeelScalar::U32(k as u32),
            ],
            [(n as u32).div_ceil(4), (m as u32).div_ceil(2), 1],
        )
        .unwrap();
        let (ma, rl) = bf16_err(&by, &ref_y);
        record("laminar_gemm_bf16_small_n", ma, rl, 0.2, 1.5e-2);
    }

    // 11. laminar_dflash_conv_apply
    {
        let (blk, hidden, grp, side) = (4usize, 128usize, 16usize, 1usize);
        let n_grp = hidden / grp;
        let x = synth_bf16(blk * hidden, 117);
        let base_k = synth_bf16(4 * hidden, 118);
        let delta = synth_bf16(blk * 4 * n_grp, 119);
        let ref_y = ref_dflash_conv_apply(&x, &base_k, &delta, blk, hidden, grp, side);
        let mut bx = u16_to_bytes(&x);
        let mut bk = u16_to_bytes(&base_k);
        let mut bd = u16_to_bytes(&delta);
        let mut by = vec![0u8; blk * hidden * 2];
        rt.launch(
            "laminar_dflash_conv_apply",
            &mut [&mut bx, &mut bk, &mut bd, &mut by],
            &[
                KeelScalar::U32(blk as u32),
                KeelScalar::U32(hidden as u32),
                KeelScalar::U32(grp as u32),
                KeelScalar::U32(side as u32),
            ],
            [(hidden as u32).div_ceil(256), blk as u32, 1],
        )
        .unwrap();
        let (ma, rl) = bf16_err(&by, &ref_y);
        record("laminar_dflash_conv_apply", ma, rl, 0.05, 1.5e-2);
    }

    // 12. laminar_dflash_pack_taps
    {
        let (n_toks, hidden) = (3usize, 130usize);
        let t0 = synth_bf16(n_toks * hidden, 120);
        let t1 = synth_bf16(n_toks * hidden, 121);
        let t2 = synth_bf16(n_toks * hidden, 122);
        let t3 = synth_bf16(n_toks * hidden, 123);
        let t4 = synth_bf16(n_toks * hidden, 124);
        let ref_p = ref_dflash_pack_taps(&[&t0, &t1, &t2, &t3, &t4], n_toks, hidden);
        let mut b0 = u16_to_bytes(&t0);
        let mut b1 = u16_to_bytes(&t1);
        let mut b2 = u16_to_bytes(&t2);
        let mut b3 = u16_to_bytes(&t3);
        let mut b4 = u16_to_bytes(&t4);
        let mut bp = vec![0u8; n_toks * 5 * hidden * 2];
        rt.launch(
            "laminar_dflash_pack_taps",
            &mut [&mut b0, &mut b1, &mut b2, &mut b3, &mut b4, &mut bp],
            &[
                KeelScalar::U32(n_toks as u32),
                KeelScalar::U32(hidden as u32),
            ],
            [(hidden as u32).div_ceil(256), n_toks as u32, 1],
        )
        .unwrap();
        let (ma, rl) = bf16_err(&bp, &ref_p);
        record("laminar_dflash_pack_taps", ma, rl, 0.0, 0.0);
    }

    // 13. laminar_dflash_selector_score
    {
        let (n_slots, top_k, rank, vocab, anchor_tok) = (3usize, 4usize, 64usize, 16usize, 2u32);
        let cand_ids: Vec<u32> = (0..n_slots * top_k)
            .map(|i| ((i * 5 + 1) % vocab) as u32)
            .collect();
        let unary_logits = synth_f32(n_slots * top_k, 125);
        let h_proj = synth_bf16(n_slots * rank, 126);
        let pred_cb = synth_bf16(vocab * rank, 127);
        let succ_cb = synth_bf16(vocab * rank, 128);
        let ref_s = ref_dflash_selector_score(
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
        let mut b_cid = u32_to_bytes(&cand_ids);
        let mut b_ul = f32_to_bytes(&unary_logits);
        let mut b_hp = u16_to_bytes(&h_proj);
        let mut b_pc = u16_to_bytes(&pred_cb);
        let mut b_sc = u16_to_bytes(&succ_cb);
        let mut b_out = vec![0u8; n_slots * top_k * top_k * 4];
        rt.launch(
            "laminar_dflash_selector_score",
            &mut [
                &mut b_cid, &mut b_ul, &mut b_hp, &mut b_pc, &mut b_sc, &mut b_out,
            ],
            &[
                KeelScalar::U32(anchor_tok),
                KeelScalar::U32(n_slots as u32),
                KeelScalar::U32(top_k as u32),
                KeelScalar::U32(rank as u32),
            ],
            [top_k as u32, n_slots as u32, 1],
        )
        .unwrap();
        let (ma, rl) = f32_err(&b_out, &ref_s);
        record("laminar_dflash_selector_score", ma, rl, 0.05, 1e-2);
    }

    // 14. laminar_dflash_topk_vocab
    {
        let (n_rows, vocab, k_top) = (2usize, 521usize, 6usize);
        let logits = synth_f32(n_rows * vocab, 129);
        let ref_tk = ref_dflash_topk_vocab(&logits, n_rows, vocab, k_top);
        let mut b_log = f32_to_bytes(&logits);
        let mut b_ids = vec![0u8; n_rows * k_top * 4];
        let mut b_vals = vec![0u8; n_rows * k_top * 4];
        rt.launch(
            "laminar_dflash_topk_vocab",
            &mut [&mut b_log, &mut b_ids, &mut b_vals],
            &[
                KeelScalar::U32(n_rows as u32),
                KeelScalar::U32(vocab as u32),
                KeelScalar::U32(k_top as u32),
            ],
            [n_rows as u32, 1, 1],
        )
        .unwrap();
        assert_eq!(bytes_to_u32(&b_ids), ref_tk.top_ids);
        let (ma, rl) = f32_err(&b_vals, &ref_tk.top_vals);
        record("laminar_dflash_topk_vocab", ma, rl, 1e-5, 1e-5);
    }

    // 15. laminar_dflash_qk_norm_rope_kv_append (Phase 2B!)
    {
        let (n_toks, n_q, n_kv, head_dim, kv_cap, pos0) =
            (2usize, 4usize, 2usize, 128usize, 16usize, 15usize);
        let (eps, rope_theta) = (1e-6_f32, 10_000.0_f32);
        let mut q = synth_bf16(n_toks * n_q * head_dim, 130);
        let mut k = synth_bf16(n_toks * n_kv * head_dim, 131);
        let v = synth_bf16(n_toks * n_kv * head_dim, 132);
        let qw = synth_bf16(head_dim, 133);
        let kw = synth_bf16(head_dim, 134);
        let mut kv_k = vec![0u16; kv_cap * n_kv * head_dim];
        let mut kv_v = vec![0u16; kv_cap * n_kv * head_dim];
        let mut bq = u16_to_bytes(&q);
        let mut bk = u16_to_bytes(&k);
        let mut bv = u16_to_bytes(&v);
        let mut bqw = u16_to_bytes(&qw);
        let mut bkw = u16_to_bytes(&kw);
        let mut bkvk = u16_to_bytes(&kv_k);
        let mut bkvv = u16_to_bytes(&kv_v);
        ref_dflash_qk_norm_rope_kv_append(
            &mut q,
            &mut k,
            &v,
            &qw,
            &kw,
            &mut kv_k,
            &mut kv_v,
            pos0,
            n_toks,
            n_q,
            n_kv,
            head_dim,
            f64::from(eps),
            f64::from(rope_theta),
            kv_cap,
            true,
            true,
        );
        rt.launch(
            "laminar_dflash_qk_norm_rope_kv_append",
            &mut [
                &mut bq, &mut bk, &mut bv, &mut bqw, &mut bkw, &mut bkvk, &mut bkvv,
            ],
            &[
                KeelScalar::U32(pos0 as u32),
                KeelScalar::U32(n_toks as u32),
                KeelScalar::U32(n_q as u32),
                KeelScalar::U32(n_kv as u32),
                KeelScalar::U32(head_dim as u32),
                KeelScalar::F32(eps),
                KeelScalar::F32(rope_theta),
                KeelScalar::U32(kv_cap as u32),
                KeelScalar::U32(1),
                KeelScalar::U32(1),
            ],
            [(n_q + n_kv) as u32, n_toks as u32, 1],
        )
        .unwrap();
        let (ma1, rl1) = bf16_err(&bq, &q);
        let (ma2, rl2) = bf16_err(&bkvk, &kv_k);
        record(
            "laminar_dflash_qk_norm_rope_kv_append",
            ma1.max(ma2),
            rl1.max(rl2),
            0.05,
            1.5e-2,
        );
    }

    // 16. laminar_moe_router_sigmoid_bias_topk
    {
        let (num_tokens, num_experts, topk, routed_scale) = (3usize, 16usize, 4usize, 2.5_f32);
        let logits = synth_f32(num_tokens * num_experts, 135);
        let biases = synth_f32(num_experts, 136);
        let ref_out = ref_moe_router_topk(&MoeRouterInput::SigmoidBias {
            logits: &logits,
            biases: &biases,
            num_tokens,
            num_experts,
            topk,
            bias_on_logits: false,
            routed_scale: f64::from(routed_scale),
        });
        let mut bl = f32_to_bytes(&logits);
        let mut bb = f32_to_bytes(&biases);
        let mut bi = vec![0u8; num_tokens * topk * 4];
        let mut bw = vec![0u8; num_tokens * topk * 4];
        rt.launch(
            "laminar_moe_router_sigmoid_bias_topk",
            &mut [&mut bl, &mut bb, &mut bi, &mut bw],
            &[
                KeelScalar::U32(num_tokens as u32),
                KeelScalar::U32(num_experts as u32),
                KeelScalar::U32(topk as u32),
                KeelScalar::U32(0),
                KeelScalar::F32(routed_scale),
            ],
            [num_tokens as u32, 1, 1],
        )
        .unwrap();
        assert_eq!(bytes_to_u32(&bi), ref_out.topk_ids);
        let (ma, rl) = f32_err(&bw, &ref_out.topk_weights);
        record("laminar_moe_router_sigmoid_bias_topk", ma, rl, 1e-3, 1e-3);
    }

    // 17. laminar_moe_router_softmax_topk
    {
        let (rows, num_experts, top_k) = (3usize, 16usize, 4usize);
        let logits = synth_bf16(rows * num_experts, 137);
        let ref_out = ref_moe_router_topk(&MoeRouterInput::Softmax {
            logits_bf16: &logits,
            rows,
            num_experts,
            top_k,
            norm_topk: true,
        });
        let mut bl = u16_to_bytes(&logits);
        let mut bi = vec![0u8; rows * top_k * 4];
        let mut bw = vec![0u8; rows * top_k * 4];
        rt.launch(
            "laminar_moe_router_softmax_topk",
            &mut [&mut bl, &mut bi, &mut bw],
            &[
                KeelScalar::U32(rows as u32),
                KeelScalar::U32(num_experts as u32),
                KeelScalar::U32(top_k as u32),
                KeelScalar::U32(1),
            ],
            [rows as u32, 1, 1],
        )
        .unwrap();
        assert_eq!(bytes_to_u32(&bi), ref_out.topk_ids);
        let (ma, rl) = f32_err(&bw, &ref_out.topk_weights);
        record("laminar_moe_router_softmax_topk", ma, rl, 1e-3, 1e-3);
    }

    // 18. laminar_gqa_attn_splitk_reduce
    {
        let (n_toks, n_q, head_dim, n_splits) = (2usize, 4usize, 128usize, 4usize);
        let part_o = synth_f32(n_toks * n_q * n_splits * head_dim, 138);
        let mut part_ml = vec![0.0_f32; n_toks * n_q * n_splits * 2];
        for i in 0..(n_toks * n_q * n_splits) {
            part_ml[i * 2] = -0.5 + 0.3 * ((i % 5) as f32);
            part_ml[i * 2 + 1] = 0.5 + 0.25 * ((i % 3) as f32);
        }
        let gate = synth_bf16(n_toks * n_q * head_dim, 139);
        let mut ref_y = vec![0u16; n_toks * n_q * head_dim];
        for t in 0..n_toks {
            for qh in 0..n_q {
                let mut m_tot = f64::NEG_INFINITY;
                for sp in 0..n_splits {
                    let s = (t * n_q + qh) * n_splits + sp;
                    if part_ml[s * 2 + 1] > 0.0 {
                        m_tot = m_tot.max(f64::from(part_ml[s * 2]));
                    }
                }
                let mut l_tot = 0.0_f64;
                for sp in 0..n_splits {
                    let s = (t * n_q + qh) * n_splits + sp;
                    let ls = f64::from(part_ml[s * 2 + 1]);
                    if ls > 0.0 {
                        l_tot += ls * (f64::from(part_ml[s * 2]) - m_tot).exp();
                    }
                }
                for d in 0..head_dim {
                    let mut o_tot = 0.0_f64;
                    for sp in 0..n_splits {
                        let s = (t * n_q + qh) * n_splits + sp;
                        let ls = f64::from(part_ml[s * 2 + 1]);
                        if ls > 0.0 {
                            let w = (f64::from(part_ml[s * 2]) - m_tot).exp();
                            o_tot += f64::from(part_o[s * head_dim + d]) * w;
                        }
                    }
                    let q_off = (t * n_q + qh) * head_dim + d;
                    let sig = 1.0 / (1.0 + (-bf16_to_f64(gate[q_off])).exp());
                    ref_y[q_off] = f64_to_bf16((o_tot / l_tot) * sig);
                }
            }
        }
        let mut bpo = f32_to_bytes(&part_o);
        let mut bpml = f32_to_bytes(&part_ml);
        let mut bg = u16_to_bytes(&gate);
        let mut by = vec![0u8; n_toks * n_q * head_dim * 2];
        rt.launch(
            "laminar_gqa_attn_splitk_reduce",
            &mut [&mut bpo, &mut bpml, &mut bg, &mut by],
            &[
                KeelScalar::U32(n_toks as u32),
                KeelScalar::U32(n_q as u32),
                KeelScalar::U32(head_dim as u32),
                KeelScalar::U32(n_splits as u32),
                KeelScalar::U32(1),
            ],
            [n_q as u32, n_toks as u32, 1],
        )
        .unwrap();
        let (ma, rl) = bf16_err(&by, &ref_y);
        record("laminar_gqa_attn_splitk_reduce", ma, rl, 0.05, 1.5e-2);
    }

    // 19. laminar_qk_norm_rope_kv_append_bf16
    {
        let (n_toks, n_q, n_kv, head_dim, kv_cap, pos0) =
            (2usize, 4usize, 2usize, 128usize, 16usize, 15usize);
        let (eps, rope_theta) = (1e-6_f32, 10_000.0_f32);
        let mut q = synth_bf16(n_toks * n_q * head_dim, 140);
        let mut k = synth_bf16(n_toks * n_kv * head_dim, 141);
        let v = synth_bf16(n_toks * n_kv * head_dim, 142);
        let mut kv_k = vec![0u16; kv_cap * n_kv * head_dim];
        let mut kv_v = vec![0u16; kv_cap * n_kv * head_dim];
        let mut bq = u16_to_bytes(&q);
        let mut bk = u16_to_bytes(&k);
        let mut bv = u16_to_bytes(&v);
        let mut bkvk = u16_to_bytes(&kv_k);
        let mut bkvv = u16_to_bytes(&kv_v);
        ref_qk_norm_rope_kv_append_bf16(
            &mut q,
            &mut k,
            &v,
            &mut kv_k,
            &mut kv_v,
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
        rt.launch(
            "laminar_qk_norm_rope_kv_append_bf16",
            &mut [&mut bq, &mut bk, &mut bv, &mut bkvk, &mut bkvv],
            &[
                KeelScalar::U32(pos0 as u32),
                KeelScalar::U32(n_toks as u32),
                KeelScalar::U32(n_q as u32),
                KeelScalar::U32(n_kv as u32),
                KeelScalar::U32(head_dim as u32),
                KeelScalar::F32(eps),
                KeelScalar::F32(rope_theta),
                KeelScalar::U32(1),
                KeelScalar::U32(kv_cap as u32),
                KeelScalar::U32(1),
            ],
            [(n_q + n_kv) as u32, n_toks as u32, 1],
        )
        .unwrap();
        let (ma1, rl1) = bf16_err(&bq, &q);
        let (ma2, rl2) = bf16_err(&bkvk, &kv_k);
        record(
            "laminar_qk_norm_rope_kv_append_bf16",
            ma1.max(ma2),
            rl1.max(rl2),
            0.05,
            1.5e-2,
        );
    }

    // 20. laminar_qk_norm_rope_kv_append_bf16_batched
    {
        let (batch, n_q, n_kv, head_dim, kv_cap) = (2usize, 4usize, 2usize, 128usize, 16usize);
        let slot_kv_stride = kv_cap * n_kv * head_dim;
        let pos_ids = vec![3u32, 15];
        let (eps, rope_theta) = (1e-6_f32, 10_000.0_f32);
        let mut q = synth_bf16(batch * n_q * head_dim, 143);
        let mut k = synth_bf16(batch * n_kv * head_dim, 144);
        let v = synth_bf16(batch * n_kv * head_dim, 145);
        let mut kv_k = vec![0u16; batch * slot_kv_stride];
        let mut kv_v = vec![0u16; batch * slot_kv_stride];
        let mut bq = u16_to_bytes(&q);
        let mut bk = u16_to_bytes(&k);
        let mut bv = u16_to_bytes(&v);
        let mut bkvk = u16_to_bytes(&kv_k);
        let mut bkvv = u16_to_bytes(&kv_v);
        let mut bp = u32_to_bytes(&pos_ids);
        ref_qk_norm_rope_kv_append_bf16_batched(
            &mut q,
            &mut k,
            &v,
            &mut kv_k,
            &mut kv_v,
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
        rt.launch(
            "laminar_qk_norm_rope_kv_append_bf16_batched",
            &mut [&mut bq, &mut bk, &mut bv, &mut bkvk, &mut bkvv, &mut bp],
            &[
                KeelScalar::U32(batch as u32),
                KeelScalar::U32(n_q as u32),
                KeelScalar::U32(n_kv as u32),
                KeelScalar::U32(head_dim as u32),
                KeelScalar::F32(eps),
                KeelScalar::F32(rope_theta),
                KeelScalar::U32(1),
                KeelScalar::U32(kv_cap as u32),
                KeelScalar::U32(1),
                KeelScalar::U32(slot_kv_stride as u32),
            ],
            [(n_q + n_kv) as u32, batch as u32, 1],
        )
        .unwrap();
        let (ma1, rl1) = bf16_err(&bq, &q);
        let (ma2, rl2) = bf16_err(&bkvk, &kv_k);
        record(
            "laminar_qk_norm_rope_kv_append_bf16_batched",
            ma1.max(ma2),
            rl1.max(rl2),
            0.05,
            1.5e-2,
        );
    }

    // 21. laminar_qk_norm_kv_append_nvfp4
    {
        let (n_toks, n_q, n_kv, head_dim, pos0, eps) =
            (2usize, 4usize, 2usize, 128usize, 4usize, 1e-6_f32);
        let tot_toks = pos0 + n_toks;
        let mut q = synth_bf16(n_toks * n_q * head_dim, 146);
        let mut k = synth_bf16(n_toks * n_kv * head_dim, 147);
        let v = synth_bf16(n_toks * n_kv * head_dim, 148);
        let mut k_u8 = vec![0u8; tot_toks * n_kv * (head_dim / 2)];
        let mut k_sc = vec![0u8; tot_toks * n_kv * (head_dim / 16)];
        let mut v_u8 = vec![0u8; tot_toks * n_kv * (head_dim / 2)];
        let mut v_sc = vec![0u8; tot_toks * n_kv * (head_dim / 16)];
        let mut bq = u16_to_bytes(&q);
        let mut bk = u16_to_bytes(&k);
        let mut bv = u16_to_bytes(&v);
        let mut bku = k_u8.clone();
        let mut bks = k_sc.clone();
        let mut bvu = v_u8.clone();
        let mut bvs = v_sc.clone();
        ref_qk_norm_kv_append_nvfp4(
            &mut q,
            &mut k,
            &v,
            &mut k_u8,
            &mut k_sc,
            &mut v_u8,
            &mut v_sc,
            pos0,
            n_toks,
            n_q,
            n_kv,
            head_dim,
            f64::from(eps),
        );
        rt.launch(
            "laminar_qk_norm_kv_append_nvfp4",
            &mut [
                &mut bq, &mut bk, &mut bv, &mut bku, &mut bks, &mut bvu, &mut bvs,
            ],
            &[
                KeelScalar::U32(pos0 as u32),
                KeelScalar::U32(n_toks as u32),
                KeelScalar::U32(n_q as u32),
                KeelScalar::U32(n_kv as u32),
                KeelScalar::U32(head_dim as u32),
                KeelScalar::F32(eps),
            ],
            [(n_q + n_kv) as u32, n_toks as u32, 1],
        )
        .unwrap();
        let (ma, rl) = bf16_err(&bq, &q);
        assert_eq!(bku, k_u8, "NVFP4 K bytes mismatch");
        assert_eq!(bvu, v_u8, "NVFP4 V bytes mismatch");
        record("laminar_qk_norm_kv_append_nvfp4", ma, rl, 0.05, 1.5e-2);
    }

    // 22. laminar_qk_norm_kv_append_nvfp4_batched
    {
        let (batch, n_q, n_kv, head_dim, eps) = (2usize, 4usize, 2usize, 128usize, 1e-6_f32);
        let pos_ids = vec![2u32, 5];
        let slot_offsets = vec![0u32, 8];
        let tot_toks = 16usize;
        let mut q = synth_bf16(batch * n_q * head_dim, 149);
        let mut k = synth_bf16(batch * n_kv * head_dim, 150);
        let v = synth_bf16(batch * n_kv * head_dim, 151);
        let mut k_u8 = vec![0u8; tot_toks * n_kv * (head_dim / 2)];
        let mut k_sc = vec![0u8; tot_toks * n_kv * (head_dim / 16)];
        let mut v_u8 = vec![0u8; tot_toks * n_kv * (head_dim / 2)];
        let mut v_sc = vec![0u8; tot_toks * n_kv * (head_dim / 16)];
        let mut bq = u16_to_bytes(&q);
        let mut bk = u16_to_bytes(&k);
        let mut bv = u16_to_bytes(&v);
        let mut bku = k_u8.clone();
        let mut bks = k_sc.clone();
        let mut bvu = v_u8.clone();
        let mut bvs = v_sc.clone();
        let mut bp = u32_to_bytes(&pos_ids);
        let mut bo = u32_to_bytes(&slot_offsets);
        ref_qk_norm_kv_append_nvfp4_batched(
            &mut q,
            &mut k,
            &v,
            &mut k_u8,
            &mut k_sc,
            &mut v_u8,
            &mut v_sc,
            &pos_ids,
            &slot_offsets,
            batch,
            n_q,
            n_kv,
            head_dim,
            f64::from(eps),
        );
        rt.launch(
            "laminar_qk_norm_kv_append_nvfp4_batched",
            &mut [
                &mut bq, &mut bk, &mut bv, &mut bku, &mut bks, &mut bvu, &mut bvs, &mut bp, &mut bo,
            ],
            &[
                KeelScalar::U32(batch as u32),
                KeelScalar::U32(n_q as u32),
                KeelScalar::U32(n_kv as u32),
                KeelScalar::U32(head_dim as u32),
                KeelScalar::F32(eps),
            ],
            [(n_q + n_kv) as u32, batch as u32, 1],
        )
        .unwrap();
        let (ma, rl) = bf16_err(&bq, &q);
        assert_eq!(bku, k_u8, "batched NVFP4 K bytes mismatch");
        assert_eq!(bvu, v_u8, "batched NVFP4 V bytes mismatch");
        record(
            "laminar_qk_norm_kv_append_nvfp4_batched",
            ma,
            rl,
            0.05,
            1.5e-2,
        );
    }

    // 23–27. Generic 2D/4D spatial ML kernels (stdlib/core/spatial.lam)
    {
        use laminar_core::dsl::{EvalPrecision, EvalScalar, eval_canonical_block_ir};

        let f32_bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let f32_err_bytes = |got_b: &[u8], exp_b: &[u8]| -> (f64, f64) {
            let mut max_abs = 0.0_f64;
            let mut sq_err = 0.0_f64;
            let mut sq_ref = 0.0_f64;
            for (g, e) in got_b
                .as_chunks::<4>()
                .0
                .iter()
                .zip(exp_b.as_chunks::<4>().0)
            {
                let gv = f64::from(f32::from_le_bytes(*g));
                let ev = f64::from(f32::from_le_bytes(*e));
                let d = (gv - ev).abs();
                max_abs = max_abs.max(d);
                sq_err += d * d;
                sq_ref += ev * ev;
            }
            (max_abs, (sq_err / sq_ref.max(1e-12)).sqrt())
        };

        // laminar_conv2d_nchw_f32
        {
            let (n, ci, co, hi, wi, k, s, p) = (
                1usize, 3usize, 4usize, 5usize, 6usize, 3usize, 1usize, 1usize,
            );
            let (ho, wo) = ((hi + 2 * p - k) / s + 1, (wi + 2 * p - k) / s + 1);
            let tot = n * co * ho * wo;
            let inp: Vec<f32> = (0..n * ci * hi * wi)
                .map(|i| ((i as f32) * 0.13).sin())
                .collect();
            let wt: Vec<f32> = (0..co * ci * k * k)
                .map(|i| ((i as f32) * 0.17).cos() * 0.5)
                .collect();
            let bi: Vec<f32> = (0..co).map(|i| (i as f32) * 0.1 - 0.15).collect();
            let mut bin = f32_bytes(&inp);
            let mut bw = f32_bytes(&wt);
            let mut bb = f32_bytes(&bi);
            let mut bout = vec![0u8; tot * 4];
            let mut bref = vec![0u8; tot * 4];
            let es = [
                EvalScalar::U32(tot as u32),
                EvalScalar::U32(ci as u32),
                EvalScalar::U32(hi as u32),
                EvalScalar::U32(wi as u32),
                EvalScalar::U32(co as u32),
                EvalScalar::U32(ho as u32),
                EvalScalar::U32(wo as u32),
                EvalScalar::U32(k as u32),
                EvalScalar::U32(k as u32),
                EvalScalar::U32(s as u32),
                EvalScalar::U32(s as u32),
                EvalScalar::U32(p as u32),
                EvalScalar::U32(p as u32),
                EvalScalar::U32(2),
            ];
            eval_canonical_block_ir(
                "laminar_conv2d_nchw_f32",
                &mut [&mut bin, &mut bw, &mut bb, &mut bref],
                &es,
                EvalPrecision::F64,
            )
            .unwrap();
            let ks: Vec<KeelScalar> = es.iter().map(|&x| KeelScalar::U32(x.as_u32())).collect();
            rt.launch(
                "laminar_conv2d_nchw_f32",
                &mut [&mut bin, &mut bw, &mut bb, &mut bout],
                &ks,
                [(tot as u32).div_ceil(256), 1, 1],
            )
            .unwrap();
            let (ma, rl) = f32_err_bytes(&bout, &bref);
            record("laminar_conv2d_nchw_f32", ma, rl, 1e-4, 1e-4);
        }

        // laminar_dwconv2d_nchw_f32
        {
            let (n, c, hi, wi, k, s, p) = (1usize, 4usize, 5usize, 6usize, 3usize, 1usize, 1usize);
            let (ho, wo) = (hi, wi);
            let tot = n * c * ho * wo;
            let inp: Vec<f32> = (0..tot).map(|i| ((i as f32) * 0.11).sin()).collect();
            let wt: Vec<f32> = (0..c * k * k)
                .map(|i| ((i as f32) * 0.19).cos() * 0.5)
                .collect();
            let bi: Vec<f32> = (0..c).map(|i| (i as f32) * 0.05).collect();
            let mut bin = f32_bytes(&inp);
            let mut bw = f32_bytes(&wt);
            let mut bb = f32_bytes(&bi);
            let mut bout = vec![0u8; tot * 4];
            let mut bref = vec![0u8; tot * 4];
            let es = [
                EvalScalar::U32(tot as u32),
                EvalScalar::U32(c as u32),
                EvalScalar::U32(hi as u32),
                EvalScalar::U32(wi as u32),
                EvalScalar::U32(ho as u32),
                EvalScalar::U32(wo as u32),
                EvalScalar::U32(k as u32),
                EvalScalar::U32(k as u32),
                EvalScalar::U32(s as u32),
                EvalScalar::U32(s as u32),
                EvalScalar::U32(p as u32),
                EvalScalar::U32(p as u32),
                EvalScalar::U32(1),
            ];
            eval_canonical_block_ir(
                "laminar_dwconv2d_nchw_f32",
                &mut [&mut bin, &mut bw, &mut bb, &mut bref],
                &es,
                EvalPrecision::F64,
            )
            .unwrap();
            let ks: Vec<KeelScalar> = es.iter().map(|&x| KeelScalar::U32(x.as_u32())).collect();
            rt.launch(
                "laminar_dwconv2d_nchw_f32",
                &mut [&mut bin, &mut bw, &mut bb, &mut bout],
                &ks,
                [(tot as u32).div_ceil(256), 1, 1],
            )
            .unwrap();
            let (ma, rl) = f32_err_bytes(&bout, &bref);
            record("laminar_dwconv2d_nchw_f32", ma, rl, 1e-4, 1e-4);
        }

        // laminar_maxpool2d_nchw_f32
        {
            let (n, c, hi, wi, k, s, p) = (1usize, 4usize, 6usize, 8usize, 2usize, 2usize, 0usize);
            let (ho, wo) = (hi / 2, wi / 2);
            let tot = n * c * ho * wo;
            let inp: Vec<f32> = (0..n * c * hi * wi)
                .map(|i| ((i as f32) * 0.23).sin() * 2.0)
                .collect();
            let mut bin = f32_bytes(&inp);
            let mut bout = vec![0u8; tot * 4];
            let mut bref = vec![0u8; tot * 4];
            let es = [
                EvalScalar::U32(tot as u32),
                EvalScalar::U32(hi as u32),
                EvalScalar::U32(wi as u32),
                EvalScalar::U32(ho as u32),
                EvalScalar::U32(wo as u32),
                EvalScalar::U32(k as u32),
                EvalScalar::U32(k as u32),
                EvalScalar::U32(s as u32),
                EvalScalar::U32(s as u32),
                EvalScalar::U32(p as u32),
                EvalScalar::U32(p as u32),
            ];
            eval_canonical_block_ir(
                "laminar_maxpool2d_nchw_f32",
                &mut [&mut bin, &mut bref],
                &es,
                EvalPrecision::F64,
            )
            .unwrap();
            let ks: Vec<KeelScalar> = es.iter().map(|&x| KeelScalar::U32(x.as_u32())).collect();
            rt.launch(
                "laminar_maxpool2d_nchw_f32",
                &mut [&mut bin, &mut bout],
                &ks,
                [(tot as u32).div_ceil(256), 1, 1],
            )
            .unwrap();
            let (ma, rl) = f32_err_bytes(&bout, &bref);
            record("laminar_maxpool2d_nchw_f32", ma, rl, 1e-5, 1e-5);
        }

        // laminar_bilinear_resize_add_nchw_f32
        {
            let (n, c, hi, wi, ho, wo) = (1usize, 3usize, 4usize, 5usize, 8usize, 10usize);
            let tot = n * c * ho * wo;
            let inp: Vec<f32> = (0..n * c * hi * wi)
                .map(|i| ((i as f32) * 0.15).sin())
                .collect();
            let skip: Vec<f32> = (0..tot).map(|i| ((i as f32) * 0.07).cos() * 0.5).collect();
            let mut bin = f32_bytes(&inp);
            let mut bsk = f32_bytes(&skip);
            let mut bout = vec![0u8; tot * 4];
            let mut bref = vec![0u8; tot * 4];
            let es = [
                EvalScalar::U32(tot as u32),
                EvalScalar::U32(hi as u32),
                EvalScalar::U32(wi as u32),
                EvalScalar::U32(ho as u32),
                EvalScalar::U32(wo as u32),
                EvalScalar::U32(1),
                EvalScalar::U32(0),
            ];
            eval_canonical_block_ir(
                "laminar_bilinear_resize_add_nchw_f32",
                &mut [&mut bin, &mut bsk, &mut bref],
                &es,
                EvalPrecision::F64,
            )
            .unwrap();
            let ks: Vec<KeelScalar> = es.iter().map(|&x| KeelScalar::U32(x.as_u32())).collect();
            rt.launch(
                "laminar_bilinear_resize_add_nchw_f32",
                &mut [&mut bin, &mut bsk, &mut bout],
                &ks,
                [(tot as u32).div_ceil(256), 1, 1],
            )
            .unwrap();
            let (ma, rl) = f32_err_bytes(&bout, &bref);
            record("laminar_bilinear_resize_add_nchw_f32", ma, rl, 1e-4, 1e-4);
        }

        // laminar_softmax2d_spatial_f32
        {
            let (rows, hw) = (4usize, 64usize);
            let tot = rows * hw;
            let inp: Vec<f32> = (0..tot).map(|i| ((i as f32) * 0.21).sin() * 3.0).collect();
            let mut bin = f32_bytes(&inp);
            let mut bout = vec![0u8; tot * 4];
            let mut bref = vec![0u8; tot * 4];
            let es = [EvalScalar::U32(rows as u32), EvalScalar::U32(hw as u32)];
            eval_canonical_block_ir(
                "laminar_softmax2d_spatial_f32",
                &mut [&mut bin, &mut bref],
                &es,
                EvalPrecision::F64,
            )
            .unwrap();
            let ks = [KeelScalar::U32(rows as u32), KeelScalar::U32(hw as u32)];
            rt.launch(
                "laminar_softmax2d_spatial_f32",
                &mut [&mut bin, &mut bout],
                &ks,
                [rows as u32, 1, 1],
            )
            .unwrap();
            let (ma, rl) = f32_err_bytes(&bout, &bref);
            record("laminar_softmax2d_spatial_f32", ma, rl, 1e-4, 1e-4);
        }
    }

    assert_eq!(parity_rows.len(), 22 + BLOCK_IR_SPATIAL_KERNEL_NAMES.len());

    let mut totals: Vec<f64> = stats.iter().map(|s| s.total_ms).collect();
    totals.sort_by(f64::total_cmp);
    let median_ms = totals[totals.len() / 2];
    let worst_abs = parity_rows
        .iter()
        .map(|&(_, a, _)| a)
        .fold(0.0_f64, f64::max);
    let worst_rel = parity_rows
        .iter()
        .map(|&(_, _, r)| r)
        .fold(0.0_f64, f64::max);
    eprintln!(
        "\n[keel-jit live] Verified all {} canonical BlockIr kernels on {}/{}: median compile={:.2} ms/kernel (min={:.2} ms, max={:.2} ms), worst max_abs={:.3e}, worst rel_l2={:.3e}",
        stats.len(),
        std::env::consts::ARCH,
        std::env::consts::OS,
        median_ms,
        totals[0],
        totals[totals.len() - 1],
        worst_abs,
        worst_rel
    );
}

#[expect(
    clippy::too_many_lines,
    clippy::similar_names,
    clippy::many_single_char_names,
    reason = "Live Keel JIT verification of Phase 2B warp-op, F16 codec, bz grid-Z, and strided-I/O GEMV kernels."
)]
#[test]
fn keel_jit_live_phase2b_warp_ops_f16_codec_bz_and_strided_gemv() {
    let ml5 = mistral5_suite_programs();
    let pick_ml5 = |name: &str| -> KernelProgram {
        let p = ml5
            .iter()
            .find(|k| k.name == name)
            .unwrap_or_else(|| panic!("missing mistral5 kernel `{name}`"))
            .clone();
        assert!(
            try_lower_to_block_ir(&p).is_some(),
            "expected `{name}` to lower via BlockIr Phase 2B"
        );
        p
    };

    let f16_splitk = KernelBuilder::attention_desc(
        "probe_gqa_splitk_f16",
        AttentionSpec {
            op: AttentionOp::GqaSplitk,
            kv_enc: QuantEncoding::F16,
            pos_enc: PosEncKind::None,
            mask: AttentionMaskKind::Causal,
            qk_norm: QkNormKind::None,
            output_gate: OutputGateKind::None,
            batch_mode: AttentionBatchMode::SingleSlot,
            head_dim: 64,
            num_q_heads: 4,
            num_kv_heads: 2,
            num_splits: 3,
            params: Vec::new(),
        },
    )
    .build();

    let progs = vec![
        pick_ml5("ml5_dsa_kv_append"),
        pick_ml5("ml5_dsa_kv_append_nvfp4"),
        pick_ml5("ml5_dsa_idx_k_norm_append_int4"),
        pick_ml5("ml5_gemv_bf16_f32"),
        pick_ml5("ml5_gemv_mxfp8_f32"),
        pick_ml5("ml5_gemv_int8_f32"),
        f16_splitk,
    ];

    let mut rt = KeelJitRuntime::new().expect("init KeelJitRuntime");
    let stats = rt
        .compile_bundle(&progs)
        .expect("compile Phase 2B Mistral5 + F16 Split-K bundle");

    // 1. ml5_dsa_kv_append (BF16)
    {
        let (num_tokens, start_pos, head_dim, qkv_stride, k_off, v_off) =
            (2usize, 3usize, 128usize, 384usize, 128usize, 256usize);
        let qkv = synth_bf16(num_tokens * qkv_stride, 201);
        let mut b_qkv = u16_to_bytes(&qkv);
        let mut b_kc = vec![0u8; (start_pos + num_tokens) * head_dim * 2];
        let mut b_vc = vec![0u8; (start_pos + num_tokens) * head_dim * 2];
        rt.launch(
            "ml5_dsa_kv_append",
            &mut [&mut b_qkv, &mut b_kc, &mut b_vc],
            &[
                KeelScalar::U32(num_tokens as u32),
                KeelScalar::U32(start_pos as u32),
                KeelScalar::U32(head_dim as u32),
                KeelScalar::U32(qkv_stride as u32),
                KeelScalar::U32(k_off as u32),
                KeelScalar::U32(v_off as u32),
            ],
            [1, num_tokens as u32, 1],
        )
        .unwrap();
        let kc = bytes_to_u16(&b_kc);
        let vc = bytes_to_u16(&b_vc);
        for t in 0..num_tokens {
            for d in 0..head_dim {
                assert_eq!(
                    kc[(start_pos + t) * head_dim + d],
                    qkv[t * qkv_stride + k_off + d]
                );
                assert_eq!(
                    vc[(start_pos + t) * head_dim + d],
                    qkv[t * qkv_stride + v_off + d]
                );
            }
        }
    }

    // 2. ml5_dsa_kv_append_nvfp4 (exercises WarpShuffleXor + F16 codec!)
    {
        let (num_tokens, start_pos, head_dim, qkv_stride, k_off, v_off) =
            (2usize, 1usize, 256usize, 512usize, 0usize, 256usize);
        let qkv = synth_bf16(num_tokens * qkv_stride, 202);
        let mut b_qkv = u16_to_bytes(&qkv);
        let mut b_kq = vec![0u8; (start_pos + num_tokens) * 128];
        let mut b_ks = vec![0u8; (start_pos + num_tokens) * 16 * 2];
        let mut b_vq = vec![0u8; (start_pos + num_tokens) * 128];
        let mut b_vs = vec![0u8; (start_pos + num_tokens) * 16 * 2];
        rt.launch(
            "ml5_dsa_kv_append_nvfp4",
            &mut [&mut b_qkv, &mut b_kq, &mut b_ks, &mut b_vq, &mut b_vs],
            &[
                KeelScalar::U32(num_tokens as u32),
                KeelScalar::U32(start_pos as u32),
                KeelScalar::U32(head_dim as u32),
                KeelScalar::U32(qkv_stride as u32),
                KeelScalar::U32(k_off as u32),
                KeelScalar::U32(v_off as u32),
            ],
            [num_tokens as u32, 2, 1],
        )
        .unwrap();
        let ks = bytes_to_u16(&b_ks);
        let e2m1: [f64; 16] = [
            0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
        ];
        let mut deq = Vec::new();
        let mut orig = Vec::new();
        for t in 0..num_tokens {
            let pos = start_pos + t;
            for d in 0..256 {
                let sc = f16_bits_to_f64(ks[pos * 16 + (d / 16)]);
                let byte = b_kq[pos * 128 + (d / 2)];
                let nib = ((byte >> ((d & 1) * 4)) & 0xF) as usize;
                deq.push(e2m1[nib] * sc);
                orig.push(bf16_to_f64(qkv[t * qkv_stride + k_off + d]));
            }
        }
        let (_, rl) = max_abs_and_rel_l2(&deq, &orig);
        assert!(rl < 0.25, "NVFP4 DSA KV roundtrip rel_l2 too high: {rl}");
    }

    // 3. ml5_dsa_idx_k_norm_append_int4 (exercises dual BlockReduce + WarpReduce(Max) + F16 + WarpShuffleXor!)
    {
        let (num_tokens, start_pos, idx_dim, kw_stride, eps) =
            (2usize, 2usize, 128usize, 144usize, 1e-6_f32);
        let kw = synth_bf16(num_tokens * kw_stride, 203);
        let nw = synth_bf16(idx_dim, 204);
        let nb = synth_bf16(idx_dim, 205);
        let mut b_kw = u16_to_bytes(&kw);
        let mut b_nw = u16_to_bytes(&nw);
        let mut b_nb = u16_to_bytes(&nb);
        let mut b_q = vec![0u8; (start_pos + num_tokens) * 64];
        let mut b_s = vec![0u8; (start_pos + num_tokens) * 4 * 2];
        rt.launch(
            "ml5_dsa_idx_k_norm_append_int4",
            &mut [&mut b_kw, &mut b_nw, &mut b_nb, &mut b_q, &mut b_s],
            &[
                KeelScalar::U32(num_tokens as u32),
                KeelScalar::U32(start_pos as u32),
                KeelScalar::U32(idx_dim as u32),
                KeelScalar::U32(kw_stride as u32),
                KeelScalar::F32(eps),
            ],
            [num_tokens as u32, 1, 1],
        )
        .unwrap();
        let scs = bytes_to_u16(&b_s);
        let mut deq = Vec::new();
        let mut exp_y = Vec::new();
        for r in 0..num_tokens {
            let xs: Vec<f64> = (0..128)
                .map(|d| bf16_to_f64(kw[r * kw_stride + d]))
                .collect();
            let mean = xs.iter().sum::<f64>() / 128.0;
            let var = xs.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>() / 128.0;
            let inv_std = 1.0 / (var + f64::from(eps)).sqrt();
            let pos = start_pos + r;
            for d in 0..128 {
                let y = (xs[d] - mean) * inv_std * bf16_to_f64(nw[d]) + bf16_to_f64(nb[d]);
                exp_y.push(y);
                let sc = f16_bits_to_f64(scs[pos * 4 + (d / 32)]);
                let byte = b_q[pos * 64 + (d / 2)];
                let q = i32::from((byte >> ((d & 1) * 4)) & 0xF) - 8;
                deq.push(f64::from(q) * sc);
            }
        }
        let (_, rl) = max_abs_and_rel_l2(&deq, &exp_y);
        assert!(rl < 0.15, "INT4 DSA idx_k roundtrip rel_l2 too high: {rl}");
    }

    // 4. ml5_gemv_bf16_f32 (exercises strided-I/O + WarpReduce(Sum)!)
    {
        let (m, n, k, xs, ys, xo, yo) = (3usize, 6usize, 64usize, 80usize, 12usize, 8usize, 2usize);
        let x = synth_bf16(m * xs, 206);
        let w = synth_bf16(n * k, 207);
        let mut ref_y = vec![0.0_f32; m * ys];
        for r in 0..m {
            for c in 0..n {
                let mut acc = 0.0_f64;
                for kk in 0..k {
                    acc += bf16_to_f64(x[r * xs + xo + kk]) * bf16_to_f64(w[c * k + kk]);
                }
                ref_y[r * ys + yo + c] = acc as f32;
            }
        }
        let mut bx = u16_to_bytes(&x);
        let mut bw = u16_to_bytes(&w);
        let mut by = vec![0u8; m * ys * 4];
        rt.launch(
            "ml5_gemv_bf16_f32",
            &mut [&mut bx, &mut bw, &mut by],
            &[
                KeelScalar::U32(m as u32),
                KeelScalar::U32(n as u32),
                KeelScalar::U32(k as u32),
                KeelScalar::U32(xs as u32),
                KeelScalar::U32(ys as u32),
                KeelScalar::U32(xo as u32),
                KeelScalar::U32(yo as u32),
            ],
            [(n as u32).div_ceil(4), (m as u32).div_ceil(8), 1],
        )
        .unwrap();
        let (ma, rl) = f32_err(&by, &ref_y);
        assert!(
            ma < 1e-3 && rl < 1e-4,
            "ml5_gemv_bf16_f32 err: ma={ma}, rl={rl}"
        );
    }

    // 5. ml5_gemv_mxfp8_f32 (exercises UE8M0 + E4M3 + WarpReduce(Sum)!)
    {
        let (m, n, k, xs, ys, xo, yo) = (2usize, 5usize, 64usize, 72usize, 8usize, 4usize, 1usize);
        let x = synth_bf16(m * xs, 208);
        let w_q: Vec<u8> = (0..n * k).map(|i| ((i * 29 + 7) & 0x77) as u8).collect();
        let w_s: Vec<u8> = (0..n * (k / 32)).map(|i| 125u8 + (i % 5) as u8).collect();
        let mut ref_y = vec![0.0_f32; m * ys];
        for r in 0..m {
            for c in 0..n {
                let mut acc = 0.0_f64;
                for kk in 0..k {
                    let sc = ue8m0_to_f64(w_s[c * (k / 32) + (kk / 32)]);
                    acc += bf16_to_f64(x[r * xs + xo + kk]) * fp8_e4m3_to_f64(w_q[c * k + kk]) * sc;
                }
                ref_y[r * ys + yo + c] = acc as f32;
            }
        }
        let mut bx = u16_to_bytes(&x);
        let mut bwq = w_q;
        let mut bws = w_s;
        let mut by = vec![0u8; m * ys * 4];
        rt.launch(
            "ml5_gemv_mxfp8_f32",
            &mut [&mut bx, &mut bwq, &mut bws, &mut by],
            &[
                KeelScalar::U32(m as u32),
                KeelScalar::U32(n as u32),
                KeelScalar::U32(k as u32),
                KeelScalar::U32(xs as u32),
                KeelScalar::U32(ys as u32),
                KeelScalar::U32(xo as u32),
                KeelScalar::U32(yo as u32),
            ],
            [(n as u32).div_ceil(4), (m as u32).div_ceil(8), 1],
        )
        .unwrap();
        let (ma, rl) = f32_err(&by, &ref_y);
        assert!(
            ma < 1e-2 && rl < 1e-4,
            "ml5_gemv_mxfp8_f32 err: ma={ma}, rl={rl}"
        );
    }

    // 6. ml5_gemv_int8_f32 (exercises signed I8 load + WarpReduce(Sum)!)
    {
        let (m, n, k, xs, ys, xo, yo) = (2usize, 5usize, 64usize, 72usize, 8usize, 4usize, 1usize);
        let x = synth_bf16(m * xs, 209);
        let w_q: Vec<i8> = (0..n * k)
            .map(|i| (((i * 19 + 5) % 200) as u8).cast_signed().wrapping_sub(100))
            .collect();
        let w_s: Vec<f32> = (0..n).map(|i| 0.01 * (i as f32 + 1.0)).collect();
        let mut ref_y = vec![0.0_f32; m * ys];
        for r in 0..m {
            for c in 0..n {
                let mut acc = 0.0_f64;
                for kk in 0..k {
                    acc += bf16_to_f64(x[r * xs + xo + kk]) * f64::from(w_q[c * k + kk]);
                }
                ref_y[r * ys + yo + c] = (acc * f64::from(w_s[c])) as f32;
            }
        }
        let mut bx = u16_to_bytes(&x);
        let mut bwq: Vec<u8> = w_q.iter().map(|&v| v.cast_unsigned()).collect();
        let mut bws = f32_to_bytes(&w_s);
        let mut by = vec![0u8; m * ys * 4];
        rt.launch(
            "ml5_gemv_int8_f32",
            &mut [&mut bx, &mut bwq, &mut bws, &mut by],
            &[
                KeelScalar::U32(m as u32),
                KeelScalar::U32(n as u32),
                KeelScalar::U32(k as u32),
                KeelScalar::U32(xs as u32),
                KeelScalar::U32(ys as u32),
                KeelScalar::U32(xo as u32),
                KeelScalar::U32(yo as u32),
            ],
            [(n as u32).div_ceil(4), (m as u32).div_ceil(8), 1],
        )
        .unwrap();
        let (ma, rl) = f32_err(&by, &ref_y);
        assert!(
            ma < 1e-3 && rl < 1e-4,
            "ml5_gemv_int8_f32 err: ma={ma}, rl={rl}"
        );
    }

    // 7. probe_gqa_splitk_f16 (exercises bz grid-Z loop + IEEE-754 F16ToF32 + WarpReduce(Sum)!)
    {
        let (n_toks, n_q, n_kv, head_dim, n_splits, pos0, kv_cap) =
            (2usize, 4usize, 2usize, 64usize, 3usize, 7usize, 16usize);
        let scale = 1.0_f32 / (head_dim as f32).sqrt();
        let q = synth_bf16(n_toks * n_q * head_dim, 210);
        let kv_k_f = synth_f32(kv_cap * n_kv * head_dim, 211);
        let kv_v_f = synth_f32(kv_cap * n_kv * head_dim, 212);
        let kv_k: Vec<u16> = kv_k_f
            .iter()
            .map(|&v| f64_to_f16_bits(f64::from(v)))
            .collect();
        let kv_v: Vec<u16> = kv_v_f
            .iter()
            .map(|&v| f64_to_f16_bits(f64::from(v)))
            .collect();
        let mut bq = u16_to_bytes(&q);
        let mut bkk = u16_to_bytes(&kv_k);
        let mut bkv = u16_to_bytes(&kv_v);
        let mut bpo = vec![0u8; n_toks * n_q * n_splits * head_dim * 4];
        let mut bpml = vec![0u8; n_toks * n_q * n_splits * 2 * 4];
        rt.launch(
            "probe_gqa_splitk_f16",
            &mut [&mut bq, &mut bkk, &mut bkv, &mut bpo, &mut bpml],
            &[
                KeelScalar::U32(pos0 as u32),
                KeelScalar::U32(n_toks as u32),
                KeelScalar::U32(n_q as u32),
                KeelScalar::U32(n_kv as u32),
                KeelScalar::U32(head_dim as u32),
                KeelScalar::F32(scale),
                KeelScalar::U32(0),
                KeelScalar::U32(kv_cap as u32),
                KeelScalar::U32(0),
                KeelScalar::U32(n_splits as u32),
            ],
            [n_kv as u32, n_toks as u32, n_splits as u32],
        )
        .unwrap();

        let got_po = bytes_to_f32(&bpo);
        let got_ml = bytes_to_f32(&bpml);
        let mut ref_po = vec![0.0_f32; n_toks * n_q * n_splits * head_dim];
        let mut ref_ml = vec![0.0_f32; n_toks * n_q * n_splits * 2];
        let gqa = n_q / n_kv;
        for row in 0..n_toks {
            let end_pos = pos0 + row + 1;
            let chunk = end_pos.div_ceil(n_splits);
            for qh in 0..n_q {
                let kvh = qh / gqa;
                for sp in 0..n_splits {
                    let s_start = sp * chunk;
                    let s_end = end_pos.min(s_start + chunk);
                    let mut m_run = -1e30_f64;
                    let mut l_run = 0.0_f64;
                    let mut o_run = vec![0.0_f64; head_dim];
                    for p_idx in s_start..s_end {
                        let mut dot = 0.0_f64;
                        for d in 0..head_dim {
                            let qv =
                                bf16_to_f64(q[(row * n_q + qh) * head_dim + d]) * f64::from(scale);
                            let kv = f16_bits_to_f64(kv_k[(p_idx * n_kv + kvh) * head_dim + d]);
                            dot += qv * kv;
                        }
                        let m_new = m_run.max(dot);
                        let alpha = if l_run > 0.0 {
                            (m_run - m_new).exp()
                        } else {
                            0.0
                        };
                        let pw = (dot - m_new).exp();
                        for (d, o) in o_run.iter_mut().enumerate() {
                            let vv = f16_bits_to_f64(kv_v[(p_idx * n_kv + kvh) * head_dim + d]);
                            *o = *o * alpha + vv * pw;
                        }
                        l_run = l_run * alpha + pw;
                        m_run = m_new;
                    }
                    let slot_out = (row * n_q + qh) * n_splits + sp;
                    for d in 0..head_dim {
                        ref_po[slot_out * head_dim + d] = o_run[d] as f32;
                    }
                    ref_ml[slot_out * 2] = if l_run > 0.0 { m_run as f32 } else { -1e30 };
                    ref_ml[slot_out * 2 + 1] = l_run as f32;
                }
            }
        }
        let (ma_o, rl_o) = max_abs_and_rel_l2(
            &got_po.iter().copied().map(f64::from).collect::<Vec<_>>(),
            &ref_po.iter().copied().map(f64::from).collect::<Vec<_>>(),
        );
        let (ma_ml, rl_ml) = max_abs_and_rel_l2(
            &got_ml.iter().copied().map(f64::from).collect::<Vec<_>>(),
            &ref_ml.iter().copied().map(f64::from).collect::<Vec<_>>(),
        );
        assert!(
            ma_o < 1e-3 && rl_o < 1e-4 && ma_ml < 1e-3 && rl_ml < 1e-4,
            "probe_gqa_splitk_f16 mismatch: o=({ma_o:.3e}, {rl_o:.3e}) ml=({ma_ml:.3e}, {rl_ml:.3e})"
        );
    }

    eprintln!(
        "[keel-jit live] Verified {} Phase 2B warp-op/F16/bz/strided-GEMV kernels on {}/{}",
        stats.len(),
        std::env::consts::ARCH,
        std::env::consts::OS
    );
}
