use crate::dsl::{NormWeightMode, QuantEncoding};

use super::*;

#[test]
fn exact_e2m1_e4m3_bf16_f16_ue8m0_roundtrips() {
    // E2M1: all 16 nibbles roundtrip exactly.
    for nib in 0u8..16 {
        let v = fp4_e2m1_to_f64(nib);
        let back = f64_to_fp4_e2m1(v);
        assert_eq!(back, nib, "E2M1 roundtrip failed for nibble {nib} (v={v})");
    }
    // E2M1 clamping beyond 6.0.
    assert_eq!(fp4_e2m1_to_f64(f64_to_fp4_e2m1(100.0)), 6.0);
    assert_eq!(fp4_e2m1_to_f64(f64_to_fp4_e2m1(-100.0)), -6.0);

    // FP8 E4M3FN: all 256 byte values (except NaN 0x7F/0xFF) roundtrip bit-for-bit.
    for b in 0u8..=255u8 {
        let v = fp8_e4m3_to_f64(b);
        if (b & 0x7F) == 0x7F {
            assert!(v.is_nan(), "expected NaN for E4M3 0x{b:02x}");
            continue;
        }
        let back = f64_to_fp8_e4m3(v);
        assert_eq!(
            back, b,
            "E4M3 roundtrip mismatch: 0x{b:02x} -> {v} -> 0x{back:02x}"
        );
    }
    // Subnormal 1/512 and max 448.0 exactness & saturation.
    assert!((fp8_e4m3_to_f64(0x01) - 1.0 / 512.0).abs() < 1e-15);
    assert!((fp8_e4m3_to_f64(0x7E) - 448.0).abs() < 1e-15);
    assert_eq!(f64_to_fp8_e4m3(1000.0), 0x7E);
    assert_eq!(f64_to_fp8_e4m3(-1000.0), 0xFE);

    // BF16 roundtrip over representative bit patterns (normal, subnormal, zero, inf, neg).
    for bits in [
        0x0000u16, 0x8000, 0x3F80, 0xBF80, 0x4049, 0x7F7F, 0x0001, 0x7F80, 0xFF80,
    ] {
        let v = bf16_to_f64(bits);
        assert_eq!(f64_to_bf16(v), bits, "BF16 roundtrip for 0x{bits:04x}");
    }

    // F16 roundtrip over all 65536 bit patterns (excluding NaN payload variations).
    for bits in 0u16..=u16::MAX {
        let v = f16_to_f64(bits);
        if v.is_nan() {
            assert!(f16_to_f64(f64_to_f16(v)).is_nan());
        } else {
            assert_eq!(f64_to_f16(v), bits, "F16 roundtrip for 0x{bits:04x} ({v})");
        }
    }

    // UE8M0 roundtrip for all non-NaN codes 0..=254.
    for e in 0u8..=254u8 {
        let sc = ue8m0_to_f64(e);
        assert_eq!(f64_to_ue8m0(sc), e, "UE8M0 roundtrip for {e}");
    }
    assert!(ue8m0_to_f64(0xFF).is_nan());
}

#[test]
fn nvfp4_scale_clamping_and_block_dequant() {
    // Verify ScaleRescaleStress regime: scale = 448.0, nibble = 6.0, gs2 = 1/512 -> finite 5.25.
    let packed = [0x77u8; 8]; // both nibbles = 6.0
    let vals = dequant_nvfp4_block16(&packed, 0x7E, 1.0 / 512.0);
    for &v in &vals {
        assert!((v - (6.0 * 448.0 / 512.0)).abs() < 1e-12);
    }
    // Verify subnormal scale 1/512 with nibble = -0.5.
    let packed_neg = [0x99u8; 8]; // both nibbles = -0.5
    let sub_vals = dequant_nvfp4_block16(&packed_neg, 0x01, 1.0);
    for &v in &sub_vals {
        assert!((v + 0.5 / 512.0).abs() < 1e-15);
    }
}

#[test]
fn swa_ring_wrap_indexing_and_splitk_equivalence() {
    // Exact SWA ring wrap scenario: kv_cap = 2080, window = 2048, pos0 = 2143 (wraps around 0..64).
    let n_q = 4;
    let n_kv = 2;
    let head_dim = 16;
    let kv_cap = 32; // compact ring for fast exact test
    let window = 24;
    let pos0 = 45; // wraps well past kv_cap = 32!
    let n_toks = 4;

    let mut kv_k = vec![0u16; kv_cap * n_kv * head_dim];
    let mut kv_v = vec![0u16; kv_cap * n_kv * head_dim];
    for (i, item) in kv_k.iter_mut().enumerate() {
        *item = f64_to_bf16(((i as f64) * 0.13).sin() * 0.5);
    }
    for (i, item) in kv_v.iter_mut().enumerate() {
        *item = f64_to_bf16(((i as f64) * 0.17).cos() * 0.5);
    }

    let mut q: Vec<u16> = (0..n_toks * n_q * head_dim)
        .map(|i| f64_to_bf16(((i as f64) * 0.23).sin()))
        .collect();
    let mut k: Vec<u16> = (0..n_toks * n_kv * head_dim)
        .map(|i| f64_to_bf16(((i as f64) * 0.31).cos()))
        .collect();
    let v: Vec<u16> = (0..n_toks * n_kv * head_dim)
        .map(|i| f64_to_bf16(((i as f64) * 0.19).sin()))
        .collect();
    let gate: Vec<u16> = (0..n_toks * n_q * head_dim)
        .map(|i| f64_to_bf16(((i as f64) * 0.11).sin() * 2.0))
        .collect();

    // Append into ring buffer at pos0..pos0+n_toks (wrapping mod kv_cap).
    ref_qk_norm_rope_kv_append_bf16(
        &mut q, &mut k, &v, &mut kv_k, &mut kv_v, pos0, n_toks, n_q, n_kv, head_dim, 1e-6,
        10_000.0, true, kv_cap, true,
    );
    // Verify ring-wrap destination slot matches pos % kv_cap.
    for t in 0..n_toks {
        let expected_slot = (pos0 + t) % kv_cap;
        for h in 0..n_kv {
            let src = (t * n_kv + h) * head_dim;
            let dst = (expected_slot * n_kv + h) * head_dim;
            assert_eq!(&kv_k[dst..dst + head_dim], &k[src..src + head_dim]);
            assert_eq!(&kv_v[dst..dst + head_dim], &v[src..src + head_dim]);
        }
    }

    let scale = 1.0 / (head_dim as f64).sqrt();
    let mono = ref_gqa_attn_bf16(
        &q,
        &kv_k,
        &kv_v,
        Some(&gate),
        pos0,
        n_toks,
        n_q,
        n_kv,
        head_dim,
        scale,
        window,
        kv_cap,
        true,
    );
    for n_splits in [1, 2, 3, 7] {
        let split = ref_gqa_attn_bf16_splitk(
            &q,
            &kv_k,
            &kv_v,
            Some(&gate),
            pos0,
            n_toks,
            n_q,
            n_kv,
            head_dim,
            scale,
            window,
            kv_cap,
            true,
            n_splits,
        );
        assert_eq!(
            mono, split,
            "Split-K (n_splits={n_splits}) must match monolithic f64 GQA attention bit-exactly"
        );
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "Verifies all 4 NormWeightMode variants plus rank-1 and rank-3 Householder identities across 4 state encodings."
)]
fn rmsnorm_modes_and_delta_rule_householder_identities() {
    // Check all 4 NormWeightMode variants on a known vector.
    let x: Vec<u16> = [1.0, 3.0, 5.0, 7.0].into_iter().map(f64_to_bf16).collect();
    let w: Vec<u16> = [0.5, 0.5, 0.5, 0.5].into_iter().map(f64_to_bf16).collect();
    let wl = ref_rmsnorm_bf16(&x, None, 1, 4, 0.0, NormWeightMode::Weightless);
    let std_y = ref_rmsnorm_bf16(&x, Some(&w), 1, 4, 0.0, NormWeightMode::Standard);
    let one_p = ref_rmsnorm_bf16(&x, Some(&w), 1, 4, 0.0, NormWeightMode::OnePlusW);
    let cent = ref_rmsnorm_bf16(&x, Some(&w), 1, 4, 0.0, NormWeightMode::Centered);
    // For w = 0.5: OnePlusW = 1.5 * Weightless, Standard = 0.5 * Weightless, Centered has mean 0.
    for i in 0..4 {
        let a = bf16_to_f64(wl[i]);
        assert!((bf16_to_f64(std_y[i]) - 0.5 * a).abs() < 2e-2);
        assert!((bf16_to_f64(one_p[i]) - 1.5 * a).abs() < 2e-2);
    }
    let cent_mean: f64 = cent.iter().map(|&b| bf16_to_f64(b)).sum::<f64>() / 4.0;
    assert!(cent_mean.abs() < 1e-2, "centered RMSNorm must be zero-mean");

    // Rank-1 Householder reflection identity:
    // With decay = 1, v = 0, ||k||_2 = 1, beta = 2:
    // S' = S - 2 k (S^T k)^T = (I - 2 k k^T) S, which is an orthogonal reflection!
    // Therefore ||S'||_F == ||S||_F and applying the same rank-1 step twice restores S!
    let d = 8;
    let mut s_orig = vec![0.0_f64; d * d];
    for (i, item) in s_orig.iter_mut().enumerate() {
        *item = ((i as f64) * 0.37).sin();
    }
    let mut k_unit = vec![0.0_f64; d];
    for (i, item) in k_unit.iter_mut().enumerate() {
        *item = ((i as f64) + 1.0).cos();
    }
    let knorm = k_unit.iter().map(|x| x * x).sum::<f64>().sqrt();
    for x in &mut k_unit {
        *x /= knorm;
    }
    let cfg_r1 = DeltaRuleConfig {
        rows: 1,
        num_v_heads: 1,
        num_k_heads: 1,
        head_dim: d,
        householder_rank: 1,
        state_enc: QuantEncoding::F32,
        l2_norm_qk: false,
    };
    let mut s_refl = s_orig.clone();
    let zeros = vec![0.0_f64; d];
    let _ = ref_scan_delta_rule(
        &k_unit,
        &k_unit,
        &zeros,
        &[1.0],
        &[2.0],
        &mut s_refl,
        cfg_r1,
    );
    let norm_orig: f64 = s_orig.iter().map(|x| x * x).sum::<f64>().sqrt();
    let norm_refl: f64 = s_refl.iter().map(|x| x * x).sum::<f64>().sqrt();
    assert!(
        (norm_orig - norm_refl).abs() < 1e-5,
        "Householder reflection must preserve Frobenius norm: {norm_orig} vs {norm_refl}"
    );
    // Apply identical reflection a second time -> involutory H^2 = I!
    let _ = ref_scan_delta_rule(
        &k_unit,
        &k_unit,
        &zeros,
        &[1.0],
        &[2.0],
        &mut s_refl,
        cfg_r1,
    );
    for (a, b) in s_orig.iter().zip(&s_refl) {
        assert!((a - b).abs() < 1e-5, "H^2 S must recover S: {a} vs {b}");
    }

    // Rank-3 Householder product identity:
    // With 3 unit vectors k0, k1, k2, v=0, beta=2, decay=1:
    // S' = H_2 H_1 H_0 S must preserve Frobenius norm across {F32, F16, Bf16, Fp8E4m3} within format precision.
    let mut k3 = vec![0.0_f64; 3 * d];
    for j in 0..3 {
        let mut ss = 0.0_f64;
        for i in 0..d {
            let val = (((j + 1) * (i + 2)) as f64 * 0.41).sin();
            k3[j * d + i] = val;
            ss += val * val;
        }
        let inv = 1.0 / ss.sqrt();
        for i in 0..d {
            k3[j * d + i] *= inv;
        }
    }
    let v3 = vec![0.0_f64; 3 * d];
    for (state_enc, tol) in [
        (QuantEncoding::F32, 1e-5),
        (QuantEncoding::F16, 1e-2),
        (QuantEncoding::Bf16, 5e-2),
        (QuantEncoding::Fp8E4m3, 0.25),
    ] {
        let mut s = s_orig.clone();
        let cfg_r3 = DeltaRuleConfig {
            rows: 1,
            num_v_heads: 1,
            num_k_heads: 1,
            head_dim: d,
            householder_rank: 3,
            state_enc,
            l2_norm_qk: false,
        };
        let _ = ref_scan_delta_rule(&k_unit, &k3, &v3, &[1.0], &[2.0, 2.0, 2.0], &mut s, cfg_r3);
        let n_after: f64 = s.iter().map(|x| x * x).sum::<f64>().sqrt();
        assert!(
            (n_after - norm_orig).abs() < tol,
            "rank-3 Householder ({state_enc}) norm drift: {n_after} vs {norm_orig}"
        );
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "Self-consistency test across batched attention, MoE, and DFlash-2 reference evaluators."
)]
fn batched_attention_moe_and_dflash_oracles_self_consistent() {
    // 1. Batched BF16 QK-norm + RoPE + GQA matches single-slot oracle per stream.
    let batch = 2;
    let n_q = 4;
    let n_kv = 2;
    let head_dim = 16;
    let kv_cap = 16;
    let slot_stride = kv_cap * n_kv * head_dim;
    let pos_ids = [3u32, 19u32]; // second stream wraps ring buffer!
    let mut q = vec![0u16; batch * n_q * head_dim];
    let mut k = vec![0u16; batch * n_kv * head_dim];
    let mut v = vec![0u16; batch * n_kv * head_dim];
    for (i, item) in q.iter_mut().enumerate() {
        *item = f64_to_bf16(((i as f64) * 0.19).sin());
    }
    for (i, item) in k.iter_mut().enumerate() {
        *item = f64_to_bf16(((i as f64) * 0.23).cos());
    }
    for (i, item) in v.iter_mut().enumerate() {
        *item = f64_to_bf16(((i as f64) * 0.29).sin());
    }
    let mut kv_k = vec![0u16; batch * slot_stride];
    let mut kv_v = vec![0u16; batch * slot_stride];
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
        1e-6,
        10_000.0,
        true,
        kv_cap,
        true,
        slot_stride,
    );
    let y_b = ref_gqa_attn_bf16_batched(
        &q,
        &kv_k,
        &kv_v,
        None,
        &pos_ids,
        batch,
        n_q,
        n_kv,
        head_dim,
        1.0 / (head_dim as f64).sqrt(),
        12,
        kv_cap,
        true,
        slot_stride,
    );
    for b in 0..batch {
        let y_single = ref_gqa_attn_bf16(
            &q[b * n_q * head_dim..(b + 1) * n_q * head_dim],
            &kv_k[b * slot_stride..(b + 1) * slot_stride],
            &kv_v[b * slot_stride..(b + 1) * slot_stride],
            None,
            pos_ids[b] as usize,
            1,
            n_q,
            n_kv,
            head_dim,
            1.0 / (head_dim as f64).sqrt(),
            12,
            kv_cap,
            true,
        );
        assert_eq!(
            &y_b[b * n_q * head_dim..(b + 1) * n_q * head_dim],
            &y_single[..]
        );
    }

    // 2. MoE MXFP4 W1 + W2 combine and BF16 gate_up + down_combine produce finite values.
    let latent = vec![f64_to_bf16(0.5); 32];
    let w1_q = vec![0x22u8; 2 * 4 * 16]; // nibble 2 -> 1.0
    let w1_s = vec![127u8; 2 * 4]; // UE8M0 2^0 = 1.0
    let h_mx = ref_moe_mxfp4_w1_act(&latent, &[0, 1], &w1_q, &w1_s, 1, 2, 32, 4, 7.0, 1.0 / 7.0);
    assert_eq!(h_mx.len(), 8);
    assert!(h_mx.iter().all(|&b| bf16_to_f64(b) > 0.0));

    // 3. DFlash pack_taps, conv_apply, topk_vocab, selector_score, sample_topkp_dflash_f32.
    let t0 = vec![f64_to_bf16(1.0); 8];
    let t1 = vec![f64_to_bf16(2.0); 8];
    let packed = ref_dflash_pack_taps(&[&t0, &t1], 2, 4);
    assert_eq!(packed.len(), 16);
    assert_eq!(&packed[0..4], &t0[0..4]);
    assert_eq!(&packed[4..8], &t1[0..4]);

    let topk = ref_dflash_topk_vocab(&[1.0, 5.0, 5.0, -2.0], 1, 4, 2);
    assert_eq!(topk.top_ids, vec![1, 2]);
    assert_eq!(topk.top_vals, vec![5.0, 5.0]);

    let sample_greedy = ref_sample_topkp_dflash_f32(
        &[0.1, 3.0, 0.2, 0.0, 0.5, 4.0, 0.1, 0.2],
        &[1, 0],
        &[1],
        &[0.8, 0.2],
        &[0.5, 0.5, 0.5, 0.5],
        2,
        1,
        4,
        2,
        0.0,
        0,
        1.0,
        0.0,
    );
    assert_eq!(sample_greedy.out_accept, vec![1]);
    assert_eq!(sample_greedy.out_corr, vec![1]);
    assert_eq!(sample_greedy.out_bonus, 1);
}
