use laminar_core::dsl::reference_eval::f64_to_bf16;

use super::*;

#[test]
fn negative_self_test_catches_injected_oob_canary_write() {
    let logical_vals: Vec<u16> = [1.0, -2.0, 3.5, 0.25]
        .into_iter()
        .map(f64_to_bf16)
        .collect();
    let logical_bytes = bf16_slice_to_bytes(&logical_vals);
    let mut guarded = pack_with_qnan_canary(&logical_bytes, 256, GuardCanaryPattern::Bf16QNaN);
    assert!(verify_qnan_canary_intact(
        &guarded[logical_bytes.len()..],
        GuardCanaryPattern::Bf16QNaN
    ));

    // Inject a 1-byte OOB write into the guard canary tail!
    guarded[logical_bytes.len() + 7] ^= 0x01;
    let corrupted = !verify_qnan_canary_intact(
        &guarded[logical_bytes.len()..],
        GuardCanaryPattern::Bf16QNaN,
    );
    assert!(corrupted, "canary check must detect injected OOB write");

    let expected = bf16_vec_to_f64(&logical_vals);
    let contract = VerifyContract::default();
    let res = evaluate_output_contract(
        "injected_oob_kernel",
        "oob_write_negative_test",
        VerifyInputSuite::PartialTileAndRingWrap,
        "self-test",
        OutputElemFormat::Bf16,
        &expected,
        &logical_bytes,
        &logical_bytes,
        corrupted,
        &contract,
    );
    assert!(!res.passed, "verifier must FAIL on OOB canary corruption");
    assert!(res.guard_corrupted);
    assert!(
        res.failure_reason
            .as_deref()
            .unwrap_or("")
            .contains("guard canary corrupted")
    );
}

#[test]
fn negative_self_test_catches_injected_qnan_in_output() {
    let expected = vec![1.0_f64, -0.5, 2.0, 0.25];
    let mut gpu_vals: Vec<u16> = expected.iter().copied().map(f64_to_bf16).collect();
    // Inject 0x7FC0 BF16 qNaN (as produced by 0.0 * NaN from an OOB read!).
    gpu_vals[2] = BF16_QNAN_BITS;
    let bytes = bf16_slice_to_bytes(&gpu_vals);
    let contract = VerifyContract::default();
    let res = evaluate_output_contract(
        "injected_nan_kernel",
        "qnan_negative_test",
        VerifyInputSuite::ScaleRescaleStress,
        "self-test",
        OutputElemFormat::Bf16,
        &expected,
        &bytes,
        &bytes,
        false,
        &contract,
    );
    assert!(!res.passed, "verifier must FAIL on injected NaN");
    assert_eq!(res.nonfinite_count, 1);
    assert!(
        res.failure_reason
            .as_deref()
            .unwrap_or("")
            .contains("non-finite")
    );
}

#[test]
fn negative_self_test_catches_injected_accuracy_bug_and_nondeterminism() {
    let expected = vec![1.0_f64, 2.0, 3.0, 4.0];
    let mut gpu_run1: Vec<u16> = expected.iter().copied().map(f64_to_bf16).collect();
    // Inject an accuracy drift exceeding max_abs_err (0.05) and max_rel_l2_err (1.5e-2).
    gpu_run1[1] = f64_to_bf16(2.5);
    let bytes1 = bf16_slice_to_bytes(&gpu_run1);
    let contract = VerifyContract::default();
    let acc_res = evaluate_output_contract(
        "injected_drift_kernel",
        "accuracy_negative_test",
        VerifyInputSuite::NormalRandom,
        "self-test",
        OutputElemFormat::Bf16,
        &expected,
        &bytes1,
        &bytes1,
        false,
        &contract,
    );
    assert!(
        !acc_res.passed,
        "verifier must FAIL on injected accuracy bug"
    );
    assert!(acc_res.max_abs_err > 0.4);
    assert!(acc_res.rel_l2_err > 0.05);

    // Also prove nondeterminism detection catches run1 != run2 even when run1 is exact.
    let exact_vals: Vec<u16> = expected.iter().copied().map(f64_to_bf16).collect();
    let mut alt_vals = exact_vals.clone();
    alt_vals[3] = alt_vals[3].wrapping_add(1);
    let det_res = evaluate_output_contract(
        "injected_nondet_kernel",
        "determinism_negative_test",
        VerifyInputSuite::NormalRandom,
        "self-test",
        OutputElemFormat::Bf16,
        &expected,
        &bf16_slice_to_bytes(&exact_vals),
        &bf16_slice_to_bytes(&alt_vals),
        false,
        &contract,
    );
    assert!(!det_res.passed, "verifier must FAIL on run1 != run2");
    assert!(!det_res.deterministic);
}

#[test]
fn f32_qnan_canary_bytes_decode_as_quiet_nan() {
    let mut buf = [0u8; 16];
    fill_qnan_canary(&mut buf, GuardCanaryPattern::F32QNaN);
    assert!(verify_qnan_canary_intact(&buf, GuardCanaryPattern::F32QNaN));
    for &chunk in buf.as_chunks::<4>().0 {
        let v = f32::from_le_bytes(chunk);
        assert!(v.is_nan(), "F32 canary word must decode as NaN");
    }
    // BF16 canary must ALSO decode as NaN whether read as BF16 or F32!
    fill_qnan_canary(&mut buf, GuardCanaryPattern::Bf16QNaN);
    assert!(verify_qnan_canary_intact(
        &buf,
        GuardCanaryPattern::Bf16QNaN
    ));
    for &chunk in buf.as_chunks::<2>().0 {
        let b = u16::from_le_bytes(chunk);
        assert!(bf16_to_f64(b).is_nan());
    }
    for &chunk in buf.as_chunks::<4>().0 {
        let v = f32::from_le_bytes(chunk);
        assert!(v.is_nan(), "BF16 qNaN pair must also decode as F32 NaN");
    }
}

#[test]
fn verified_canonical_kernels_covers_all_non_w4a4_w4a8_kernels() {
    use std::collections::BTreeSet;
    let all_core = canonical_core_programs();
    let expected: BTreeSet<&str> = all_core
        .iter()
        .map(|p| p.name.as_str())
        .filter(|name| {
            !name.contains("_w4a4_")
                && !name.contains("_w4a8_")
                && !name.starts_with("laminar_ldlq_")
        })
        .collect();
    let verified_set: BTreeSet<&str> = VERIFIED_CANONICAL_KERNELS.iter().copied().collect();
    assert!(!expected.is_empty());
    assert_eq!(
        verified_set, expected,
        "VERIFIED_CANONICAL_KERNELS must cover 100% of non-W4A4/W4A8 canonical kernels"
    );
}

#[test]
fn cpu_rust_backend_verifies_all_canonical_contracts() {
    let cfg = VerifyConfig {
        target: VerifyTarget::CpuRust,
        suite: VerifySuiteFilter::All,
        stress: true,
        sanitize: false,
        guard_canary_bytes: 256,
        ..VerifyConfig::default()
    };
    let report = verify_canonical_contracts(&cfg).expect("cpu-rust verification should succeed");
    assert!(
        report.passed,
        "cpu-rust contract failures:\n{}",
        report.format_table()
    );
    assert!(
        report.total >= VERIFIED_CANONICAL_KERNELS.len(),
        "expected at least one contract per verified canonical kernel"
    );
    assert_eq!(report.passed_count, report.total);
    assert_eq!(report.failed_count, 0);
}

#[test]
fn kernel_filter_compiles_and_executes_only_matching_kernels() {
    // Substring filter: `rmsnorm`
    let cfg = VerifyConfig {
        target: VerifyTarget::CpuRust,
        suite: VerifySuiteFilter::All,
        kernel_filter: Some("rmsnorm".to_owned()),
        stress: false,
        guard_canary_bytes: 256,
        ..VerifyConfig::default()
    };
    let report = verify_canonical_contracts(&cfg).expect("rmsnorm filtered verify");
    assert!(report.passed);
    assert!(report.total >= 2);
    assert!(
        report.results.iter().all(|r| r.kernel.contains("rmsnorm")),
        "expected only rmsnorm kernels, got: {:?}",
        report.results.iter().map(|r| &r.kernel).collect::<Vec<_>>()
    );

    // Wildcard + comma-separated filter
    let cfg2 = VerifyConfig {
        target: VerifyTarget::CpuRust,
        suite: VerifySuiteFilter::All,
        kernel_filter: Some("*swiglu_bf16,laminar_softmax2d_spatial_f32".to_owned()),
        stress: false,
        guard_canary_bytes: 256,
        ..VerifyConfig::default()
    };
    let report2 = verify_canonical_contracts(&cfg2).expect("wildcard + comma filtered verify");
    assert!(report2.passed);
    let kernels: std::collections::BTreeSet<&str> =
        report2.results.iter().map(|r| r.kernel.as_str()).collect();
    assert!(kernels.contains("laminar_swiglu_bf16"));
    assert!(kernels.contains("laminar_softmax2d_spatial_f32"));
    assert!(!kernels.contains("laminar_rmsnorm_bf16"));

    // Split-K selection automatically includes helper `laminar_gqa_attn_splitk_reduce` in bundle
    let splitk_cfg = VerifyConfig {
        kernel_filter: Some("laminar_gqa_attn_bf16_splitk".to_owned()),
        ..VerifyConfig::default()
    };
    let selected = select_verified_programs(&splitk_cfg).expect("select splitk");
    let sel_names: Vec<&str> = selected.iter().map(|p| p.name.as_str()).collect();
    assert!(sel_names.contains(&"laminar_gqa_attn_bf16_splitk"));
    assert!(sel_names.contains(&"laminar_gqa_attn_splitk_reduce"));

    // Non-matching filter must return a clear error
    let empty_cfg = VerifyConfig {
        target: VerifyTarget::CpuRust,
        kernel_filter: Some("definitely_does_not_exist_xyz".to_owned()),
        ..VerifyConfig::default()
    };
    assert!(verify_canonical_contracts(&empty_cfg).is_err());
}

#[test]
fn rocm_backend_parse_and_bundle_partitioning_work_without_hip_hardware() {
    assert_eq!(VerifyBackend::parse("rocm").unwrap(), VerifyTarget::Rocm);
    assert_eq!(VerifyBackend::parse("hip").unwrap(), VerifyTarget::Rocm);
    assert_eq!(
        VerifyBackend::parse("rocm-gfx1201").unwrap(),
        VerifyTarget::Rocm
    );

    let cfg = VerifyConfig {
        target: VerifyTarget::Rocm,
        suite: VerifySuiteFilter::All,
        ..VerifyConfig::default()
    };
    let programs = select_verified_programs(&cfg).expect("select verified programs");
    let (supported, _skipped) = rocm::partition_rocm_programs(&programs, TargetArch::RocmGfx1201);
    assert!(
        supported.len() >= 30,
        "expected broad ROCm canonical support across norm/gemm/attn/moe/mamba/dflash, got {}",
        supported.len()
    );
    let hip_bundle =
        emit_rocm_bundle(&supported, TargetArch::RocmGfx1201).expect("emit ROCm HIP bundle");
    assert!(hip_bundle.contains("laminar_rmsnorm_bf16"));
    assert!(hip_bundle.contains("laminar_gemv_nvfp4_bf16"));
    assert!(hip_bundle.contains("laminar_gqa_attn_bf16"));
}
