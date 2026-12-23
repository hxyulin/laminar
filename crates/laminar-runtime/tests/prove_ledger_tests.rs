//! Live GPU/CPU proof & perf-ledger integration test (`laminar prove` harness).
//!
//! Runs `prove_canonical_kernels` on a fast subset of canonical kernels on macOS Metal (when
//! available) and Rust CPU, records a versioned JSON `PerfLedger`, reloads it from disk, and
//! validates self-comparison & regression-threshold detection against live timings.

#![cfg(feature = "verify")]

use laminar_runtime::{
    KernelCache, MetalRuntime, PERF_LEDGER_SCHEMA_VERSION, PerfLedger, ProveConfig, VerifyBackend,
    compare_ledgers, prove_canonical_kernels,
};

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "End-to-end live Metal + CPU proof, ledger persistence, reload, and self-comparison assertions."
)]
fn live_metal_and_cpu_prove_records_and_compares_perf_ledger() {
    let cache = KernelCache::default_dir().expect("default cache");
    let fast_subset =
        Some("laminar_rmsnorm_bf16,laminar_swiglu_bf16,laminar_add_inplace_bf16".to_owned());
    let dir = tempfile::tempdir().expect("tempdir");

    if MetalRuntime::is_available(&cache) {
        let cfg = ProveConfig {
            backend: VerifyBackend::Metal,
            kernel_filter: fast_subset.clone(),
            warmup: 2,
            iters: 5,
            stress: false,
            ..ProveConfig::default()
        };
        let rep = prove_canonical_kernels(&cfg, None).expect("live Metal prove run");
        assert!(
            rep.passed,
            "live Metal prove failed:\n{}",
            rep.format_table()
        );
        assert_eq!(rep.ledger.schema_version, PERF_LEDGER_SCHEMA_VERSION);
        assert_eq!(rep.ledger.backend, "metal");
        assert_eq!(rep.ledger.entries.len(), 3);

        for name in [
            "laminar_rmsnorm_bf16",
            "laminar_swiglu_bf16",
            "laminar_add_inplace_bf16",
        ] {
            let entry = rep
                .ledger
                .entries
                .get(name)
                .unwrap_or_else(|| panic!("missing `{name}` from Metal PerfLedger"));
            assert!(entry.canary_clean, "{name} canary must be clean");
            assert!(entry.deterministic, "{name} must be deterministic");
            assert_eq!(
                entry.audit_violations, 0,
                "{name} must have 0 audit violations"
            );
            assert!(
                entry.median_us > 0.0 && entry.median_us.is_finite(),
                "{name} must record positive finite median_us (got {})",
                entry.median_us
            );
            assert!(
                entry.min_us > 0.0 && entry.min_us <= entry.median_us + 1e-9,
                "{name} min_us ({}) must be <= median_us ({})",
                entry.min_us,
                entry.median_us
            );
            assert!(
                entry.effective_gb_s > 0.0,
                "{name} must record positive effective_gb_s"
            );
            assert!(
                entry.lds_or_smem_bytes.is_some(),
                "{name} should populate Metal static threadgroup memory bytes"
            );
        }

        // Persist ledger to disk, reload it, and verify comparison & table formatting.
        let ledger_path = dir.path().join("metal_ledger.json");
        rep.ledger.save(&ledger_path).expect("save Metal ledger");
        let reloaded = PerfLedger::load(&ledger_path).expect("reload Metal ledger");
        assert_eq!(reloaded.schema_version, rep.ledger.schema_version);
        assert_eq!(reloaded.target, rep.ledger.target);
        assert_eq!(reloaded.backend, rep.ledger.backend);
        assert_eq!(reloaded.recorded_at_unix, rep.ledger.recorded_at_unix);
        assert_eq!(reloaded.entries.len(), rep.ledger.entries.len());
        for (k, orig) in &rep.ledger.entries {
            let loaded = reloaded.entries.get(k).expect("reloaded kernel entry");
            assert_eq!(loaded.kernel, orig.kernel);
            assert_eq!(loaded.shape_desc, orig.shape_desc);
            assert_eq!(loaded.regs_or_vgprs, orig.regs_or_vgprs);
            assert_eq!(loaded.stack_bytes, orig.stack_bytes);
            assert_eq!(loaded.lds_or_smem_bytes, orig.lds_or_smem_bytes);
            assert_eq!(loaded.audit_violations, orig.audit_violations);
            assert_eq!(loaded.canary_clean, orig.canary_clean);
            assert_eq!(loaded.deterministic, orig.deterministic);
            assert!((loaded.median_us - orig.median_us).abs() < 1e-9);
            assert!((loaded.min_us - orig.min_us).abs() < 1e-9);
            assert!((loaded.effective_gb_s - orig.effective_gb_s).abs() < 1e-9);
        }

        let self_cmp = compare_ledgers(&reloaded, &rep.ledger, 5.0);
        assert!(self_cmp.passed);
        assert_eq!(self_cmp.passed_count, 3);
        assert_eq!(self_cmp.regression_count, 0);

        let table = rep.format_table();
        assert!(table.contains("laminar_rmsnorm_bf16"));
        assert!(table.contains("PASSED"));
    }

    // Also run the same fast proof subset on RustCpuRuntime so non-Metal hosts get live coverage.
    let cpu_cfg = ProveConfig {
        backend: VerifyBackend::Cpu,
        kernel_filter: fast_subset,
        warmup: 1,
        iters: 5,
        stress: false,
        ..ProveConfig::default()
    };
    let cpu_rep = prove_canonical_kernels(&cpu_cfg, None).expect("live CPU prove run");
    assert!(
        cpu_rep.passed,
        "live CPU prove failed:\n{}",
        cpu_rep.format_table()
    );
    assert_eq!(cpu_rep.ledger.backend, "cpu");
    assert_eq!(cpu_rep.ledger.entries.len(), 3);
    for entry in cpu_rep.ledger.entries.values() {
        assert!(entry.canary_clean);
        assert!(entry.deterministic);
        assert_eq!(entry.audit_violations, 0);
        assert!(entry.median_us >= 0.0 && entry.median_us.is_finite());
    }
}
