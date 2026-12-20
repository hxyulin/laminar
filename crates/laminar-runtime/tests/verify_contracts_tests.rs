//! Live GPU contract verification integration tests across Apple Silicon Metal 4.0,
//! Apple Silicon MSL 3.1, and NVIDIA CUDA (`sm_120a`).

use std::collections::BTreeSet;
use std::path::PathBuf;

use laminar_runtime::{
    CudaRuntime, KernelCache, MetalRuntime, VERIFIED_CANONICAL_KERNELS, VerifyConfig,
    VerifySuiteFilter, VerifyTarget, verify_canonical_contracts,
};

fn assert_all_canonical_kernels_verified(report: &laminar_runtime::VerifyReport, tag: &str) {
    let expected: BTreeSet<&str> = VERIFIED_CANONICAL_KERNELS.iter().copied().collect();
    let observed: BTreeSet<&str> = report.results.iter().map(|r| r.kernel.as_str()).collect();
    for k in &expected {
        assert!(
            observed.contains(k),
            "canonical kernel `{k}` missing from {tag} VerifyReport"
        );
    }
}

#[test]
fn live_gpu_canonical_contracts_pass_with_stress_and_qnan_canaries() {
    let cache = KernelCache::default_dir().expect("default cache");

    if MetalRuntime::is_available(&cache) {
        let core_ops = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join("stdlib/core/mod.lam");

        // 1. Metal 4.0 (or highest supported on macOS) with full stress + qNaN guard canaries.
        let cfg_metal4 = VerifyConfig {
            target: VerifyTarget::Metal,
            suite: VerifySuiteFilter::All,
            stress: true,
            lam_files: vec![core_ops.clone()],
            ..VerifyConfig::default()
        };
        let rep4 = verify_canonical_contracts(&cfg_metal4).expect("Metal 4 verify run");
        assert!(
            rep4.passed,
            "Metal 4 contract verification failed:\n{}",
            rep4.format_table()
        );
        assert_all_canonical_kernels_verified(&rep4, "metal4");
        for r in &rep4.results {
            assert_eq!(r.nonfinite_count, 0, "NaN in {}", r.kernel);
            assert!(!r.guard_corrupted, "guard corrupted in {}", r.kernel);
            assert!(r.deterministic, "nondeterministic {}", r.kernel);
        }

        // 2. Explicit MSL 3.1 fallback path with full stress + qNaN guard canaries.
        let cfg_metal3 = VerifyConfig {
            target: VerifyTarget::Metal3,
            suite: VerifySuiteFilter::All,
            stress: true,
            lam_files: vec![core_ops],
            ..VerifyConfig::default()
        };
        let rep3 = verify_canonical_contracts(&cfg_metal3).expect("MSL 3.1 verify run");
        assert!(
            rep3.passed,
            "MSL 3.1 contract verification failed:\n{}",
            rep3.format_table()
        );
        assert_eq!(rep3.target, "metal-3.1");
        assert_all_canonical_kernels_verified(&rep3, "metal3");
        for r in &rep3.results {
            assert_eq!(r.nonfinite_count, 0, "NaN in {} (metal3)", r.kernel);
            assert!(
                !r.guard_corrupted,
                "guard corrupted in {} (metal3)",
                r.kernel
            );
            assert!(r.deterministic, "nondeterministic {} (metal3)", r.kernel);
        }
    }

    if CudaRuntime::is_available() {
        let cfg_cuda = VerifyConfig {
            target: VerifyTarget::Cuda,
            suite: VerifySuiteFilter::All,
            stress: true,
            ..VerifyConfig::default()
        };
        let rep_cu = verify_canonical_contracts(&cfg_cuda).expect("CUDA verify run");
        assert!(
            rep_cu.passed,
            "CUDA contract verification failed:\n{}",
            rep_cu.format_table()
        );
        assert_all_canonical_kernels_verified(&rep_cu, "cuda");
        for r in &rep_cu.results {
            assert_eq!(r.nonfinite_count, 0, "NaN in {} (cuda)", r.kernel);
            assert!(!r.guard_corrupted, "guard corrupted in {} (cuda)", r.kernel);
            assert!(r.deterministic, "nondeterministic {} (cuda)", r.kernel);
        }
    }

    // 3. Live host CPU (`VerifyTarget::Cpu` routed onto `RustCpuRuntime`).
    let cfg_cpu = VerifyConfig {
        target: VerifyTarget::Cpu,
        suite: VerifySuiteFilter::All,
        stress: true,
        ..VerifyConfig::default()
    };
    let rep_cpu = verify_canonical_contracts(&cfg_cpu).expect("CPU verify run");
    assert!(
        rep_cpu.passed,
        "CPU contract verification failed:\n{}",
        rep_cpu.format_table()
    );
    assert_all_canonical_kernels_verified(&rep_cpu, "cpu");
    assert!(
        rep_cpu.total >= VERIFIED_CANONICAL_KERNELS.len(),
        "expected at least one canonical contract per verified kernel on CPU"
    );
    assert_eq!(rep_cpu.passed_count, rep_cpu.total);
    assert_eq!(rep_cpu.failed_count, 0);
    for r in &rep_cpu.results {
        assert_eq!(r.nonfinite_count, 0, "NaN in {} (cpu)", r.kernel);
        assert!(!r.guard_corrupted, "guard corrupted in {} (cpu)", r.kernel);
        assert!(r.deterministic, "nondeterministic {} (cpu)", r.kernel);
    }
}
