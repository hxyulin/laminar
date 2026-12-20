use laminar_core::dsl::reference_eval::{
    bf16_to_f64, f64_to_bf16, f64_to_fp8_e4m3, fp8_e4m3_to_f64, ue8m0_to_f64,
};

use super::*;

#[test]
fn fp8_e4m3_and_ue8m0_luts_match_reference_f64_bit_for_bit() {
    for b in 0u8..=255u8 {
        let ref_fp8 = fp8_e4m3_to_f64(b);
        let lut_fp8 = FP8_E4M3_LUT[usize::from(b)];
        if ref_fp8.is_nan() {
            assert!(lut_fp8.is_nan(), "expected NaN for FP8 0x{b:02x}");
        } else {
            assert_eq!(
                f64::from(lut_fp8),
                ref_fp8,
                "FP8 LUT mismatch for 0x{b:02x}"
            );
            assert_eq!(
                f32_to_fp8_e4m3(lut_fp8),
                b,
                "f32_to_fp8_e4m3 roundtrip mismatch for 0x{b:02x}"
            );
        }

        let ref_ue = ue8m0_to_f64(b);
        let lut_ue = UE8M0_LUT[usize::from(b)];
        if ref_ue.is_nan() {
            assert!(lut_ue.is_nan(), "expected NaN for UE8M0 0x{b:02x}");
        } else {
            assert_eq!(
                f64::from(lut_ue),
                ref_ue,
                "UE8M0 LUT mismatch for 0x{b:02x}"
            );
        }
    }
}

#[test]
fn f32_to_fp8_e4m3_matches_f64_oracle_on_midpoints_and_extremes() {
    for &x in &[
        0.0_f32,
        -0.0,
        1.0 / 1024.0,
        1.0 / 512.0,
        3.0 / 1024.0,
        0.25,
        0.3125,
        1.0,
        1.0625,
        1.5,
        4.0,
        24.0,
        448.0,
        1000.0,
        -448.0,
        -1000.0,
    ] {
        assert_eq!(
            f32_to_fp8_e4m3(x),
            f64_to_fp8_e4m3(f64::from(x)),
            "f32_to_fp8_e4m3 mismatch at {x}"
        );
    }
    assert_eq!(f32_to_fp8_e4m3(f32::NAN), 0x7F);
}

#[test]
fn bf16_codec_matches_reference_exhaustively() {
    for bits in 0u16..=u16::MAX {
        let f = bf16_to_f32(bits);
        let f_ref = bf16_to_f64(bits);
        if f_ref.is_nan() {
            assert!(f.is_nan());
            assert!(bf16_to_f32(f32_to_bf16(f)).is_nan());
        } else {
            assert_eq!(f64::from(f), f_ref);
            assert_eq!(f32_to_bf16(f), f64_to_bf16(f_ref));
        }
    }
}

#[test]
fn simd_dot_and_quant_primitives_match_scalar() {
    let a: Vec<f32> = (0..131).map(|i| ((i as f32) * 0.17).sin()).collect();
    let b: Vec<f32> = (0..131).map(|i| ((i as f32) * 0.23).cos()).collect();
    let expected: f32 = a.iter().zip(&b).map(|(x, y)| x * y).sum();
    assert!((dot_f32(&a, &b) - expected).abs() < 1e-4);

    // NVFP4 dot product under ScaleRescaleStress (scale=448.0, nibble=6.0)
    let x_f32: Vec<f32> = (0..64).map(|i| ((i as f32) * 0.11).sin()).collect();
    let w_u8 = vec![0x7Fu8; 32]; // +6.0, -6.0 alternating
    let sc_u8 = vec![0x7Eu8, 0x01u8, 0x50u8, 0x7Eu8]; // 448.0, 1/512, 32.0, 448.0
    let got = dot_f32_nvfp4_row(&x_f32, &w_u8, &sc_u8);
    let mut ref_sum = 0.0_f64;
    for blk in 0..4 {
        let sc = fp8_e4m3_to_f64(sc_u8[blk]);
        for j in 0..8 {
            let byte = w_u8[blk * 8 + j];
            ref_sum += f64::from(x_f32[blk * 16 + 2 * j])
                * f64::from(E2M1_LUT[usize::from(byte & 0x0F)])
                * sc;
            ref_sum += f64::from(x_f32[blk * 16 + 2 * j + 1])
                * f64::from(E2M1_LUT[usize::from(byte >> 4)])
                * sc;
        }
    }
    assert!((f64::from(got) - ref_sum).abs() < 1e-2);
}

#[test]
fn supported_kernels_list_has_unique_symbols() {
    use std::collections::BTreeSet;
    let supported = RustCpuRuntime::supported_kernels();
    let set: BTreeSet<&str> = supported.iter().copied().collect();
    assert!(!set.is_empty());
    assert_eq!(
        set.len(),
        supported.len(),
        "RustCpuRuntime::supported_kernels() contains duplicate symbols"
    );
}
