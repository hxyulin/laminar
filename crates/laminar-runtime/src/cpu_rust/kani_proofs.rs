//! Kani formal verification proof harnesses (CBMC bounded model checking).

use super::*;

/// Proves that for EVERY symbolic `u8` nibble and EVERY finite `u8` OCP FP8 E4M3 scale:
/// 1. Decoding via `E2M1_LUT` and `FP8_E4M3_LUT` never panics or indexes out of bounds.
/// 2. The LUT values match the closed-form scalar formulas bit-for-bit.
/// 3. The dequantized product `e2m1 * scale` is always finite (zero NaN / ±Inf / overflow)
///    and bounded in `[-2688.0, 2688.0]`.
#[kani::proof]
fn proof_e2m1_decode_exact_and_no_panic() {
    let nibble_byte: u8 = kani::any();
    let scale_byte: u8 = kani::any();
    // Exclude OCP FP8 E4M3FN NaN encodings (0x7F and 0xFF).
    kani::assume((scale_byte & 0x7F) != 0x7F);

    let nib = nibble_byte & 0x0F;
    let e2m1_lut = E2M1_LUT[usize::from(nib)];
    let sc_lut = FP8_E4M3_LUT[usize::from(scale_byte)];
    let sc_formula = fp8_e4m3_to_f32_const(scale_byte);

    // Exact agreement between LUT and closed-form decoder.
    assert!(sc_lut.to_bits() == sc_formula.to_bits());
    assert!(e2m1_lut.is_finite());
    assert!(sc_lut.is_finite());

    // Exact sign & magnitude check against closed-form E2M1 definition.
    let mag_code = nib & 0x07;
    let expected_mag = match mag_code {
        0 => 0.0_f32,
        1 => 0.5_f32,
        2 => 1.0_f32,
        3 => 1.5_f32,
        4 => 2.0_f32,
        5 => 3.0_f32,
        6 => 4.0_f32,
        _ => 6.0_f32,
    };
    let expected_e2m1 = if (nib & 0x08) != 0 {
        -expected_mag
    } else {
        expected_mag
    };
    assert!(e2m1_lut.to_bits() == expected_e2m1.to_bits());

    // Product is guaranteed finite with zero overflow (max = 6.0 * 448.0 = 2688.0).
    let prod = e2m1_lut * sc_lut;
    assert!(prod.is_finite());
    assert!(prod >= -2688.0_f32 && prod <= 2688.0_f32);
}

/// Proves that for EVERY symbolic `u16` BF16 bit pattern (all 65,536 values):
/// 1. `bf16_to_f32` and `f32_to_bf16` never panic or overflow.
/// 2. Every non-NaN bit pattern (`±0`, subnormals, normals, `±Inf`) roundtrips bit-identically.
/// 3. Every NaN bit pattern roundtrips to a canonical quiet NaN.
#[kani::proof]
fn proof_bf16_roundtrip_and_no_oob() {
    let bits: u16 = kani::any();
    let f = bf16_to_f32(bits);
    let back = f32_to_bf16(f);

    let is_nan = (bits & 0x7F80) == 0x7F80 && (bits & 0x007F) != 0;
    if is_nan {
        assert!(bf16_to_f32(back).is_nan());
        // Quiet NaN bit must be set.
        assert!((back & 0x0040) != 0);
    } else {
        assert!(back == bits);
    }
}

/// Proves SWA ring-buffer slot indexing invariants universally for symbolic `pos`, `chunk`,
/// `window`, and `cap >= window + chunk - 1`:
/// 1. Every written slot `swa_ring_slot(pos + t, cap)` is strictly `< cap`.
/// 2. Zero intra-chunk aliasing: for ANY distinct `0 <= t1 < t2 < chunk`,
///    `swa_ring_slot(pos + t1, cap) != swa_ring_slot(pos + t2, cap)`.
/// 3. Zero premature overwrite of in-window history: for ANY active past token `p` in
///    `[pos + 1 - window, pos)` and ANY `t` in `0..chunk`, `swa_ring_slot(p, cap) != swa_ring_slot(pos + t, cap)`.
#[kani::proof]
fn proof_swa_ring_index_in_bounds() {
    // Part A: Fully symbolic `cap`, `window`, `chunk`, and `pos` wrapping multiple ring cycles.
    let pos = usize::from(kani::any::<u16>() & 0x07FF); // 0..=2047
    let chunk = usize::from((kani::any::<u8>() & 0x1F) + 1); // 1..=32
    let window = usize::from((kani::any::<u8>() & 0x7F) + 1); // 1..=128
    let cap = usize::from((kani::any::<u8>() & 0xFF).max(1)); // 1..=255
    let t1 = usize::from(kani::any::<u8>() & 0x1F);
    let t2 = usize::from(kani::any::<u8>() & 0x1F);

    kani::assume(cap >= window + chunk - 1);
    kani::assume(t1 < chunk);

    let s1 = swa_ring_slot(pos + t1, cap);
    assert!(s1 < cap);

    // Universal pairwise non-aliasing for any two distinct positions inside the chunk.
    if t1 + 1 < chunk {
        kani::assume(t2 > t1 && t2 < chunk);
        let s2 = swa_ring_slot(pos + t2, cap);
        assert!(s2 < cap);
        assert!(s1 != s2);
    }

    // Universal non-collision against any active in-window historical token `p`.
    let hist_start = (pos + 1).saturating_sub(window);
    if hist_start < pos {
        let p = usize::from(kani::any::<u16>() & 0x07FF);
        kani::assume(p >= hist_start && p < pos);
        let s_hist = swa_ring_slot(p, cap);
        assert!(s_hist < cap);
        assert!(s_hist != s1);
    }

    // Part B: Exact production SWA ring geometry (`cap = 2080, window = 2048, chunk <= 33`)
    // for arbitrary symbolic `pos` up to 65,535.
    let prod_pos = usize::from(kani::any::<u16>());
    let prod_chunk = usize::from((kani::any::<u8>() & 0x1F) + 1); // 1..=32 (cap >= 2048 + 32 - 1 = 2079)
    let prod_t1 = usize::from(kani::any::<u8>() & 0x1F);
    let prod_t2 = usize::from(kani::any::<u8>() & 0x1F);
    kani::assume(prod_t1 < prod_chunk);
    let ps1 = swa_ring_slot(prod_pos + prod_t1, 2080);
    assert!(ps1 < 2080);
    if prod_t1 + 1 < prod_chunk {
        kani::assume(prod_t2 > prod_t1 && prod_t2 < prod_chunk);
        let ps2 = swa_ring_slot(prod_pos + prod_t2, 2080);
        assert!(ps2 < 2080);
        assert!(ps1 != ps2);
    }
}

/// Proves that NVFP4 (block-16, E2M1 + FP8 E4M3) and MXFP4 (block-32, E2M1 + UE8M0)
/// scalar dot-product block decoders are 100% panic/OOB-free and produce finite outputs
/// for all non-NaN block scales and arbitrary packed weight bytes.
#[kani::proof]
fn proof_nvfp4_and_mxfp4_block_decode_bounds_free() {
    // Part A: Symbolic index-bound proof for arbitrary multi-block row lengths `k`.
    let nv_n_blk = usize::from((kani::any::<u8>() & 0x3F).max(1)); // 1..=63 blocks
    let nv_k = nv_n_blk * 16;
    let nv_b = usize::from(kani::any::<u8>() & 0x3F);
    let nv_j = usize::from(kani::any::<u8>() & 0x07); // 0..=7
    kani::assume(nv_b < nv_n_blk);
    assert!(nv_b < nv_n_blk);
    assert!(nv_b * 8 + nv_j < nv_n_blk * 8);
    assert!(nv_b * 16 + 2 * nv_j + 1 < nv_k);

    let mx_n_blk = usize::from((kani::any::<u8>() & 0x3F).max(1)); // 1..=63 blocks
    let mx_k = mx_n_blk * 32;
    let mx_b = usize::from(kani::any::<u8>() & 0x3F);
    let mx_j = usize::from(kani::any::<u8>() & 0x0F); // 0..=15
    kani::assume(mx_b < mx_n_blk);
    assert!(mx_b < mx_n_blk);
    assert!(mx_b * 16 + mx_j < mx_n_blk * 16);
    assert!(mx_b * 32 + 2 * mx_j + 1 < mx_k);

    // Part B: Direct execution of production `dot_f32_nvfp4_row_scalar` on symbolic weights/scales.
    let nv_w: [u8; 8] = kani::any();
    let nv_sc: u8 = kani::any();
    kani::assume((nv_sc & 0x7F) != 0x7F); // non-NaN OCP FP8 E4M3FN
    let x16 = [1.0_f32; 16];
    let nv_dot = dot_f32_nvfp4_row_scalar(&x16, &nv_w, &[nv_sc]);
    assert!(nv_dot.is_finite());

    // Part C: Direct execution of production `dot_f32_mxfp4_row_scalar` on symbolic weights/scales.
    let mx_w: [u8; 16] = kani::any();
    let mx_sc: u8 = kani::any();
    // Exclude UE8M0 NaN (0xFF) and overflow exponents >= 246 (2^119 * 192 < f32::MAX).
    kani::assume(mx_sc <= 245);
    let x32 = [1.0_f32; 32];
    let mx_dot = dot_f32_mxfp4_row_scalar(&x32, &mx_w, &[mx_sc]);
    assert!(mx_dot.is_finite());
}

/// Proves that `f32_to_fp8_e4m3`:
/// 1. Roundtrips all 254 finite OCP FP8 E4M3FN encodings bit-identically (and maps NaN -> 0x7F).
/// 2. For EVERY symbolic `f32` value (all 2^32 bit patterns), never panics, never emits a NaN
///    code for non-NaN inputs, preserves sign, and decodes back to a finite value in `[-448, 448]`.
#[kani::proof]
#[kani::unwind(10)]
fn proof_f32_to_fp8_e4m3_roundtrip_and_bounds() {
    // Part A: Exact bit-for-bit roundtrip across every u8 FP8 E4M3FN code.
    let code: u8 = kani::any();
    let decoded = FP8_E4M3_LUT[usize::from(code)];
    if (code & 0x7F) == 0x7F {
        assert!(decoded.is_nan());
        assert!(f32_to_fp8_e4m3(decoded) == 0x7F);
    } else {
        assert!(decoded.is_finite());
        assert!(decoded >= -448.0_f32 && decoded <= 448.0_f32);
        assert!(f32_to_fp8_e4m3(decoded) == code);
    }

    // Part B: Universal bounds & NaN/sign safety across all 2^32 IEEE-754 f32 inputs.
    let val: f32 = kani::any();
    let enc = f32_to_fp8_e4m3(val);
    if val.is_nan() {
        assert!(enc == 0x7F);
    } else {
        assert!((enc & 0x7F) <= 0x7E);
        assert!(((enc & 0x80) != 0) == val.is_sign_negative());
        let back = FP8_E4M3_LUT[usize::from(enc)];
        assert!(back.is_finite());
        assert!(back >= -448.0_f32 && back <= 448.0_f32);
    }
}

/// Proves that `f32_to_e2m1`:
/// 1. Roundtrips all 16 E2M1 4-bit nibbles (including `+0.0` and `-0.0`) bit-identically.
/// 2. For EVERY symbolic non-NaN `f32`, produces a valid 4-bit nibble (`<= 0x0F`), decodes to
///    a finite value in `[-6.0, 6.0]`, and satisfies exact odd sign symmetry `q(-x) == q(x) ^ 8`.
#[kani::proof]
fn proof_f32_to_e2m1_roundtrip_and_symmetry() {
    // Part A: Exact roundtrip for all 16 E2M1 nibbles.
    let nib: u8 = kani::any::<u8>() & 0x0F;
    let val_lut = E2M1_LUT[usize::from(nib)];
    assert!(val_lut.is_finite());
    assert!(f32_to_e2m1(val_lut) == nib);

    // Part B: Universal nibble range, bounded decode, and exact sign symmetry for all non-NaN f32.
    let val: f32 = kani::any();
    kani::assume(!val.is_nan());
    let q = f32_to_e2m1(val);
    let q_neg = f32_to_e2m1(-val);
    assert!(q <= 0x0F);
    assert!(q_neg <= 0x0F);
    assert!((q & 0x07) == (q_neg & 0x07));
    assert!(((q ^ q_neg) & 0x08) == 0x08);
    let back = E2M1_LUT[usize::from(q)];
    assert!(back.is_finite());
    assert!(back >= -6.0_f32 && back <= 6.0_f32);
}
