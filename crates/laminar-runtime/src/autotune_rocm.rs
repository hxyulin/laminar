//! Live empirical AMD ROCm / HIP kernel autotuner, `.hsaco` spill auditor, and persistent
//! tactic timing cache.
//!
//! Mirrors Laminar's CUDA autotuner ([`crate::autotune`]) for AMD GPUs (`gfx1201` RDNA 4 /
//! RX 9070 XT):
//! 1. Expands `TuneSpace` via `auto_schedule_with_context` and preserves the adapted baseline at
//!    index 0 to seed the numerical parity oracle.
//! 2. Emits HIP C++, compiles `.hsaco` (via `libhiprtc.so` -> `hipcc --genco`), and runs the
//!    native AMDGPU ELF `.note` + ISA spill auditor ([`crate::audit_rocm`]).
//! 3. Enforces the spill / VGPR / LDS audit gate before live GPU execution.
//! 4. Allocates synthesized role-coupled buffers (`parity::synthesize_buffer_for_role`) and
//!    verifies numerical parity against the baseline oracle across `TestInputSuite`.
//! 5. Runs 5-round L2-flushed `hipEventElapsedTime` median timing with 1.5% deadband tie-break
//!    and persists winning tactics in `<cache>/tactics/*.json`.

use std::{ffi::c_void, fs};

use anyhow::{Context as _, ensure};
use laminar_core::{
    TargetSpec,
    cost_model::estimate_kernel_cost_with_context,
    dsl::{KernelContract, KernelProgram},
};

use crate::{
    audit::AuditPolicy,
    audit_rocm::audit_hsaco_file,
    autotune::{
        AutotuneConfig, AutotuneReport, ParsedKernelParam, ParsedParamKind, TacticCandidateResult,
        TacticTuneReport, apply_deadband_tiebreak, autotune_report_from_tactic,
        contract_from_program, estimate_scratch_buf_bytes, format_params, infer_ptr_specs,
        parse_cuda_kernel_params, program_accumulates_into_output, resolve_scalar_f32,
        resolve_scalar_usize, schedule_override_from_program, select_and_order_candidates,
    },
    cache::KernelCache,
    cuda::PtxasStats,
    parity::{
        ParityReport, ParityTolerance, ScaleTransform, TestInputSuite, compare_buffers,
        synthesize_buffer_for_role,
    },
    rocm::{HipDevicePtr, HipFunction, RocmRuntime, compile_rocm_jit_pipeline},
};

/// Baseline-as-oracle GPU parity & edge-case verifier for ROCm HIP kernels.
struct RocmParityOracle {
    suites: Vec<TestInputSuite>,
    input_buffers: Vec<Vec<Option<Vec<u8>>>>,
    oracle_outputs: Option<Vec<Vec<Option<Vec<u8>>>>>,
    check_bytes: usize,
    poison_buf: Vec<u8>,
}

impl RocmParityOracle {
    fn new(
        verify_non_finite: bool,
        has_block_scales: bool,
        per_buf_bytes: usize,
        est_written_bytes: u64,
    ) -> Self {
        let mut suites = vec![TestInputSuite::NormalRandom, TestInputSuite::EdgeCases];
        if has_block_scales {
            suites.push(TestInputSuite::ScaleRescaleStress);
        }
        if verify_non_finite {
            suites.push(TestInputSuite::NonFinite);
        }
        let logical_out = usize::try_from(est_written_bytes).unwrap_or(65_536);
        let check_bytes = logical_out.clamp(4096, 4 * 1024 * 1024).min(per_buf_bytes);
        Self {
            suites,
            input_buffers: Vec::new(),
            oracle_outputs: None,
            check_bytes,
            poison_buf: vec![0xA5u8; check_bytes],
        }
    }

    /// Runs every configured test suite on `func`, captures the baseline oracle on the first
    /// call, and verifies all subsequent candidates against it. Restores clean `NormalRandom`
    /// inputs afterward so subnormals do not skew timing.
    ///
    /// # Safety
    /// `func` and `kernel_params` must match the exact HIP kernel ABI of `prog`.
    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "Coordinates ROCm launch geometry, device allocations, kernel ABI params, and multi-suite parity checks."
    )]
    unsafe fn verify_candidate(
        &mut self,
        rt: &RocmRuntime,
        func: HipFunction,
        grid: [u32; 3],
        block: [u32; 3],
        smem_bytes: u32,
        parsed: &[ParsedKernelParam],
        allocs: &[HipDevicePtr],
        kernel_params: &mut [*mut c_void],
        prog: &KernelProgram,
        cfg: &AutotuneConfig,
    ) -> anyhow::Result<ParityReport> {
        let (primary_tf, ptr_specs) = infer_ptr_specs(parsed, prog, cfg);
        let custom_bq = match &primary_tf.scaling {
            ScaleTransform::Custom(c) => Some(c.as_ref()),
            _ => None,
        };
        let init_bytes = self.check_bytes;

        if self.input_buffers.is_empty() {
            for (s_idx, &suite) in self.suites.iter().enumerate() {
                let mut per_ptr = Vec::with_capacity(ptr_specs.len());
                for (p_idx, (_, fmt, is_output, role)) in ptr_specs.iter().enumerate() {
                    if *is_output {
                        per_ptr.push(None);
                    } else {
                        let seed =
                            0x51F0_0000_u64 ^ ((s_idx as u64) << 16) ^ ((p_idx as u64) * 0x9E37);
                        per_ptr.push(Some(synthesize_buffer_for_role(
                            fmt, *role, custom_bq, init_bytes, suite, seed,
                        )));
                    }
                }
                self.input_buffers.push(per_ptr);
            }
        }

        let accumulates_out = program_accumulates_into_output(prog);
        let mut cand_outputs: Vec<Vec<Option<Vec<u8>>>> = Vec::with_capacity(self.suites.len());
        for (s_idx, _) in self.suites.iter().enumerate() {
            for (p_idx, (_, _, is_output, _)) in ptr_specs.iter().enumerate() {
                if *is_output {
                    if accumulates_out {
                        rt.memset_zero(allocs[p_idx], self.check_bytes)?;
                    } else {
                        rt.copy_htod(allocs[p_idx], &self.poison_buf)?;
                    }
                } else if let Some(host_in) = self
                    .input_buffers
                    .get(s_idx)
                    .and_then(|v| v.get(p_idx))
                    .and_then(Option::as_ref)
                {
                    rt.copy_htod(allocs[p_idx], host_in)?;
                }
            }
            // SAFETY: Caller guarantees `kernel_params` matches `func`.
            unsafe {
                rt.launch_raw(func, grid, block, smem_bytes, kernel_params)?;
            }
            rt.sync()?;

            let mut per_ptr_out = Vec::with_capacity(ptr_specs.len());
            for (p_idx, (_, _, is_output, _)) in ptr_specs.iter().enumerate() {
                if *is_output {
                    let mut host_out = vec![0u8; self.check_bytes];
                    rt.copy_dtoh(&mut host_out, allocs[p_idx])?;
                    per_ptr_out.push(Some(host_out));
                } else {
                    per_ptr_out.push(None);
                }
            }
            cand_outputs.push(per_ptr_out);
        }

        // Restore clean `NormalRandom` inputs before GPU timing.
        if let Some(normal_ins) = self.input_buffers.first() {
            for (p_idx, host_opt) in normal_ins.iter().enumerate() {
                if let Some(host_in) = host_opt {
                    let _ = rt.copy_htod(allocs[p_idx], host_in);
                }
            }
        }

        let mut checks = Vec::new();
        if let Some(ref oracle) = self.oracle_outputs {
            for (s_idx, &suite) in self.suites.iter().enumerate() {
                for (p_idx, (name, fmt, is_output, _)) in ptr_specs.iter().enumerate() {
                    if !*is_output {
                        continue;
                    }
                    if let (Some(ref_b), Some(cand_b)) = (
                        oracle
                            .get(s_idx)
                            .and_then(|v| v.get(p_idx))
                            .and_then(Option::as_ref),
                        cand_outputs
                            .get(s_idx)
                            .and_then(|v| v.get(p_idx))
                            .and_then(Option::as_ref),
                    ) {
                        let tol = cfg
                            .parity_tolerance
                            .unwrap_or_else(|| ParityTolerance::for_format(fmt));
                        checks.push(compare_buffers(
                            name.clone(),
                            suite,
                            fmt,
                            ref_b,
                            cand_b,
                            tol,
                        ));
                    }
                }
            }
        } else {
            for (s_idx, &suite) in self.suites.iter().enumerate() {
                for (p_idx, (name, fmt, is_output, _)) in ptr_specs.iter().enumerate() {
                    if !*is_output {
                        continue;
                    }
                    if let Some(ref_b) = cand_outputs
                        .get(s_idx)
                        .and_then(|v| v.get(p_idx))
                        .and_then(Option::as_ref)
                    {
                        let tol = cfg
                            .parity_tolerance
                            .unwrap_or_else(|| ParityTolerance::for_format(fmt));
                        checks.push(compare_buffers(name.clone(), suite, fmt, ref_b, ref_b, tol));
                    }
                }
            }
            self.oracle_outputs = Some(cand_outputs);
        }

        let all_ok = checks.iter().all(|c| c.passed);
        Ok(ParityReport {
            checks,
            passed: all_ok,
        })
    }
}

/// Races all applicable optimization tactics in `contract` on AMD ROCm / HIP through:
/// 1. Persistent tactic timing cache lookup (`<cache>/tactics/<key>.json`).
/// 2. Target constraint pruning & `TuneSpace` expansion (baseline-first for parity oracle).
/// 3. HIP C++ -> `.hsaco` compilation (`libhiprtc.so` -> `hipcc --genco`).
/// 4. Hard AMDGPU ELF `.note` + ISA spill audit gate (zero spills, VGPR/LDS limits).
/// 5. Role-coupled GPU parity verification + 5-round L2-flushed `hipEventElapsedTime` median
///    timing + 1.5% deadband tie-break + cache persistence.
#[expect(
    clippy::too_many_lines,
    reason = "End-to-end ROCm tactic expansion, HSACO build, spill audit gate, parity verification, GPU timing, and cache persistence."
)]
pub fn autotune_rocm_contract(
    mut rt: Option<&mut RocmRuntime>,
    cache: &KernelCache,
    contract: &KernelContract,
    target: &TargetSpec,
    cfg: &AutotuneConfig,
) -> anyhow::Result<TacticTuneReport> {
    ensure!(
        target.arch.is_rocm(),
        "autotune_rocm_contract requires a ROCm target, got {}",
        target.arch
    );

    let fp = contract.fingerprint();
    let cache_dir = cache.root().join("tactics");
    let cache_key = format!(
        "{}_{}_b{}_kv{}_p{}_k{}_sp{}_par{}_nf{}_{}",
        target.id,
        target.arch.as_str(),
        cfg.cost_context.batch,
        cfg.cost_context.kv_len,
        cfg.cost_context.prefill_seq_len,
        cfg.top_k,
        u8::from(cfg.reject_spills),
        u8::from(cfg.verify_parity),
        u8::from(cfg.verify_non_finite),
        &fp[..24.min(fp.len())]
    );
    let cache_path = cache_dir.join(format!("{cache_key}.json"));

    if rt.is_some()
        && cache_path.is_file()
        && let Ok(raw) = fs::read_to_string(&cache_path)
        && let Ok(mut cached) = serde_json::from_str::<TacticTuneReport>(&raw)
        && cached.empirical
    {
        cached.cache_hit = true;
        return Ok(cached);
    }

    let mut expanded = contract.expand_for_target(target, cfg.cost_context, 64)?;
    select_and_order_candidates(&mut expanded, cfg.top_k);
    ensure!(
        !expanded.is_empty(),
        "contract `{}` produced zero applicable tactics for target `{}`",
        contract.name,
        target.id
    );

    let mut allocs: Vec<HipDevicePtr> = Vec::new();
    let l2_flush_ptr = if let Some(rocm_rt) = rt.as_deref()
        && cfg.l2_flush_bytes > 0
    {
        rocm_rt.alloc(cfg.l2_flush_bytes).unwrap_or(0)
    } else {
        0
    };
    let empirical = rt.is_some();
    let base_est = estimate_kernel_cost_with_context(
        &contract.baseline.adapted_for(target.arch),
        target,
        cfg.cost_context,
    );
    let per_buf_bytes = estimate_scratch_buf_bytes(&contract.baseline, &base_est);
    let mut parity_oracle = (empirical && cfg.verify_parity).then(|| {
        RocmParityOracle::new(
            cfg.verify_non_finite,
            contract.baseline.body.primary_encoding().has_block_scales(),
            per_buf_bytes,
            base_est.bytes_written,
        )
    });

    let has_named_default = expanded
        .iter()
        .any(|c| c.tactic_id == "default" || c.tactic_id == "baseline");
    let mut entries: Vec<(TacticCandidateResult, KernelProgram)> =
        Vec::with_capacity(expanded.len());

    for cand in expanded {
        let is_default = if has_named_default {
            cand.tactic_id == "default" || cand.tactic_id == "baseline"
        } else {
            cand.is_tactic_default
        };
        let est = estimate_kernel_cost_with_context(&cand.program, target, cfg.cost_context);
        let emitted = match cand.program.emit(target.arch) {
            Ok(e) => e,
            Err(err) => {
                entries.push((
                    TacticCandidateResult {
                        rank: 0,
                        is_default,
                        tactic_id: cand.tactic_id,
                        rationale: cand.rationale,
                        entry_symbol: cand.program.name.clone(),
                        tune_params: cand.tune_params,
                        launch_grid: est.grid_dims,
                        launch_block: [cand.program.schedule.block_threads, 1, 1],
                        dynamic_smem_bytes: est.smem_bytes,
                        ptx_compiler: None,
                        ptxas: PtxasStats::default(),
                        audit: None,
                        predicted_us: cand.predicted_us,
                        measured_us: None,
                        prediction_error_pct: None,
                        achieved_bw_gbs: None,
                        achieved_tflops: None,
                        speedup_vs_default: None,
                        parity: None,
                        rejected_reason: Some(format!("emit failed: {err}")),
                    },
                    cand.program,
                ));
                continue;
            }
        };

        let artifacts =
            match compile_rocm_jit_pipeline(cache, &emitted.source, target.arch, &[], &[]) {
                Ok(a) => a,
                Err(err) => {
                    entries.push((
                        TacticCandidateResult {
                            rank: 0,
                            is_default,
                            tactic_id: cand.tactic_id,
                            rationale: cand.rationale,
                            entry_symbol: emitted.entry_symbol,
                            tune_params: cand.tune_params,
                            launch_grid: emitted.launch_grid,
                            launch_block: emitted.launch_block,
                            dynamic_smem_bytes: emitted.dynamic_smem_bytes,
                            ptx_compiler: None,
                            ptxas: PtxasStats::default(),
                            audit: None,
                            predicted_us: cand.predicted_us,
                            measured_us: None,
                            prediction_error_pct: None,
                            achieved_bw_gbs: None,
                            achieved_tflops: None,
                            speedup_vs_default: None,
                            parity: None,
                            rejected_reason: Some(format!("ROCm HSACO compile failed: {err}")),
                        },
                        cand.program,
                    ));
                    continue;
                }
            };

        let mut policy =
            AuditPolicy::from_requirements(&contract.requirements, cand.read_only_params);
        policy.check_pdl = false;
        policy.check_shared_races = false;
        if let Some(max_r) = cand.program.schedule.occupancy.max_registers {
            policy.max_registers = policy
                .max_registers
                .map_or(Some(max_r), |p| Some(p.min(max_r)));
        }
        if !cfg.reject_spills {
            policy.max_spill_bytes = u32::MAX;
            policy.max_stack_frame_bytes = u32::MAX;
            policy.forbid_local_mem_ops = false;
        }

        let audit_out = match audit_hsaco_file(&artifacts.hsaco_path, &policy, false) {
            Ok(a) => a,
            Err(err) => {
                entries.push((
                    TacticCandidateResult {
                        rank: 0,
                        is_default,
                        tactic_id: cand.tactic_id,
                        rationale: cand.rationale,
                        entry_symbol: emitted.entry_symbol,
                        tune_params: cand.tune_params,
                        launch_grid: emitted.launch_grid,
                        launch_block: emitted.launch_block,
                        dynamic_smem_bytes: emitted.dynamic_smem_bytes,
                        ptx_compiler: None,
                        ptxas: PtxasStats::default(),
                        audit: None,
                        predicted_us: cand.predicted_us,
                        measured_us: None,
                        prediction_error_pct: None,
                        achieved_bw_gbs: None,
                        achieved_tflops: None,
                        speedup_vs_default: None,
                        parity: None,
                        rejected_reason: Some(format!("ROCm HSACO audit failed: {err}")),
                    },
                    cand.program,
                ));
                continue;
            }
        };

        let ptxas_stats = audit_out.ptxas;
        let audit_rep = audit_out.report;
        if !audit_rep.passed {
            let reason = audit_rep
                .rejection_summary()
                .unwrap_or_else(|| "ROCm audit failed".to_owned());
            entries.push((
                TacticCandidateResult {
                    rank: 0,
                    is_default,
                    tactic_id: cand.tactic_id,
                    rationale: cand.rationale,
                    entry_symbol: emitted.entry_symbol,
                    tune_params: cand.tune_params,
                    launch_grid: emitted.launch_grid,
                    launch_block: emitted.launch_block,
                    dynamic_smem_bytes: emitted.dynamic_smem_bytes,
                    ptx_compiler: None,
                    ptxas: ptxas_stats,
                    audit: Some(audit_rep),
                    predicted_us: cand.predicted_us,
                    measured_us: None,
                    prediction_error_pct: None,
                    achieved_bw_gbs: None,
                    achieved_tflops: None,
                    speedup_vs_default: None,
                    parity: None,
                    rejected_reason: Some(reason),
                },
                cand.program,
            ));
            continue;
        }

        if let Some(rocm_rt) = rt.as_deref_mut() {
            let parsed_params = parse_cuda_kernel_params(&emitted.source, &emitted.entry_symbol)
                .with_context(|| format!("parsing ROCm HIP ABI for `{}`", emitted.entry_symbol))?;
            let ptr_count = parsed_params
                .iter()
                .filter(|p| p.kind == ParsedParamKind::Pointer)
                .count();
            while allocs.len() < ptr_count {
                match rocm_rt.alloc(per_buf_bytes) {
                    Ok(ptr) => {
                        rocm_rt.memset_zero(ptr, per_buf_bytes)?;
                        allocs.push(ptr);
                    }
                    Err(err) => {
                        if l2_flush_ptr != 0 {
                            // SAFETY: Freeing device buffers after allocation error.
                            unsafe {
                                let _ = rocm_rt.free(l2_flush_ptr);
                            }
                        }
                        for p in allocs {
                            // SAFETY: Freeing device buffers after allocation error.
                            unsafe {
                                let _ = rocm_rt.free(p);
                            }
                        }
                        return Err(err);
                    }
                }
            }

            let func = match rocm_rt.load_hsaco_symbol(&artifacts.hsaco_path, &emitted.entry_symbol)
            {
                Ok(f) => f,
                Err(err) => {
                    entries.push((
                        TacticCandidateResult {
                            rank: 0,
                            is_default,
                            tactic_id: cand.tactic_id,
                            rationale: cand.rationale,
                            entry_symbol: emitted.entry_symbol,
                            tune_params: cand.tune_params,
                            launch_grid: emitted.launch_grid,
                            launch_block: emitted.launch_block,
                            dynamic_smem_bytes: emitted.dynamic_smem_bytes,
                            ptx_compiler: None,
                            ptxas: ptxas_stats,
                            audit: Some(audit_rep),
                            predicted_us: cand.predicted_us,
                            measured_us: None,
                            prediction_error_pct: None,
                            achieved_bw_gbs: None,
                            achieved_tflops: None,
                            speedup_vs_default: None,
                            parity: None,
                            rejected_reason: Some(format!("hsaco load failed: {err}")),
                        },
                        cand.program,
                    ));
                    continue;
                }
            };

            let mut ptr_vals: Vec<HipDevicePtr> = Vec::with_capacity(ptr_count);
            let mut i32_vals: Vec<i32> = Vec::new();
            let mut u32_vals: Vec<u32> = Vec::new();
            let mut i64_vals: Vec<i64> = Vec::new();
            let mut f32_vals: Vec<f32> = Vec::new();
            let mut arg_kinds: Vec<(ParsedParamKind, usize)> =
                Vec::with_capacity(parsed_params.len());
            let mut next_ptr = 0usize;
            for p in &parsed_params {
                match p.kind {
                    ParsedParamKind::Pointer => {
                        let idx = ptr_vals.len();
                        ptr_vals.push(allocs[next_ptr]);
                        next_ptr += 1;
                        arg_kinds.push((ParsedParamKind::Pointer, idx));
                    }
                    ParsedParamKind::Int32 => {
                        let idx = i32_vals.len();
                        let v = resolve_scalar_usize(&cand.program, cfg.cost_context, &p.name);
                        i32_vals.push(i32::try_from(v).unwrap_or(i32::MAX));
                        arg_kinds.push((ParsedParamKind::Int32, idx));
                    }
                    ParsedParamKind::Uint32 => {
                        let idx = u32_vals.len();
                        let v = resolve_scalar_usize(&cand.program, cfg.cost_context, &p.name);
                        u32_vals.push(u32::try_from(v).unwrap_or(u32::MAX));
                        arg_kinds.push((ParsedParamKind::Uint32, idx));
                    }
                    ParsedParamKind::Int64 => {
                        let idx = i64_vals.len();
                        let v = resolve_scalar_usize(&cand.program, cfg.cost_context, &p.name);
                        i64_vals.push(i64::try_from(v).unwrap_or(i64::MAX));
                        arg_kinds.push((ParsedParamKind::Int64, idx));
                    }
                    ParsedParamKind::Float32 => {
                        let idx = f32_vals.len();
                        f32_vals.push(resolve_scalar_f32(&cand.program, &p.name));
                        arg_kinds.push((ParsedParamKind::Float32, idx));
                    }
                }
            }
            let mut kernel_params: Vec<*mut c_void> = arg_kinds
                .iter()
                .map(|&(ref kind, idx)| match kind {
                    ParsedParamKind::Pointer => (&raw mut ptr_vals[idx]).cast::<c_void>(),
                    ParsedParamKind::Int32 => (&raw mut i32_vals[idx]).cast::<c_void>(),
                    ParsedParamKind::Uint32 => (&raw mut u32_vals[idx]).cast::<c_void>(),
                    ParsedParamKind::Int64 => (&raw mut i64_vals[idx]).cast::<c_void>(),
                    ParsedParamKind::Float32 => (&raw mut f32_vals[idx]).cast::<c_void>(),
                })
                .collect();

            let launch_smem = if emitted.source.contains("extern __shared__") {
                emitted.dynamic_smem_bytes as u32
            } else {
                0
            };

            let parity_res = if let Some(oracle) = parity_oracle.as_mut() {
                // SAFETY: `kernel_params` matches parsed HIP signature and all pointers are live.
                match unsafe {
                    oracle.verify_candidate(
                        rocm_rt,
                        func,
                        emitted.launch_grid,
                        emitted.launch_block,
                        launch_smem,
                        &parsed_params,
                        &allocs,
                        &mut kernel_params,
                        &cand.program,
                        cfg,
                    )
                } {
                    Ok(rep) if rep.passed => Some(rep),
                    Ok(rep) => {
                        let reason = rep
                            .failure_summary()
                            .unwrap_or_else(|| "numerical parity failed".to_owned());
                        entries.push((
                            TacticCandidateResult {
                                rank: 0,
                                is_default,
                                tactic_id: cand.tactic_id,
                                rationale: cand.rationale,
                                entry_symbol: emitted.entry_symbol,
                                tune_params: cand.tune_params,
                                launch_grid: emitted.launch_grid,
                                launch_block: emitted.launch_block,
                                dynamic_smem_bytes: emitted.dynamic_smem_bytes,
                                ptx_compiler: None,
                                ptxas: ptxas_stats,
                                audit: Some(audit_rep),
                                predicted_us: cand.predicted_us,
                                measured_us: None,
                                prediction_error_pct: None,
                                achieved_bw_gbs: None,
                                achieved_tflops: None,
                                speedup_vs_default: None,
                                parity: Some(rep),
                                rejected_reason: Some(reason),
                            },
                            cand.program,
                        ));
                        continue;
                    }
                    Err(err) => {
                        entries.push((
                            TacticCandidateResult {
                                rank: 0,
                                is_default,
                                tactic_id: cand.tactic_id,
                                rationale: cand.rationale,
                                entry_symbol: emitted.entry_symbol,
                                tune_params: cand.tune_params,
                                launch_grid: emitted.launch_grid,
                                launch_block: emitted.launch_block,
                                dynamic_smem_bytes: emitted.dynamic_smem_bytes,
                                ptx_compiler: None,
                                ptxas: ptxas_stats,
                                audit: Some(audit_rep),
                                predicted_us: cand.predicted_us,
                                measured_us: None,
                                prediction_error_pct: None,
                                achieved_bw_gbs: None,
                                achieved_tflops: None,
                                speedup_vs_default: None,
                                parity: None,
                                rejected_reason: Some(format!("parity run failed: {err}")),
                            },
                            cand.program,
                        ));
                        continue;
                    }
                }
            } else {
                None
            };

            // SAFETY: `kernel_params` matches parsed HIP signature and all pointers are live.
            let timed = unsafe {
                rocm_rt.time_kernel_median_us(
                    func,
                    emitted.launch_grid,
                    emitted.launch_block,
                    launch_smem,
                    &mut kernel_params,
                    cfg.warmup,
                    cfg.iters,
                    cfg.timing_rounds,
                    l2_flush_ptr,
                    cfg.l2_flush_bytes,
                )
            };
            match timed {
                Ok(meas_us) => {
                    let bytes = (est.bytes_read.saturating_add(est.bytes_written)) as f64;
                    let bw_gbs = if meas_us > 0.0 {
                        bytes / (meas_us * 1e3)
                    } else {
                        0.0
                    };
                    let tflops = if meas_us > 0.0 {
                        (est.flops as f64) / (meas_us * 1e6)
                    } else {
                        0.0
                    };
                    let err_pct = if meas_us > 0.0 {
                        ((cand.predicted_us - meas_us) / meas_us) * 100.0
                    } else {
                        0.0
                    };
                    entries.push((
                        TacticCandidateResult {
                            rank: 0,
                            is_default,
                            tactic_id: cand.tactic_id,
                            rationale: cand.rationale,
                            entry_symbol: emitted.entry_symbol,
                            tune_params: cand.tune_params,
                            launch_grid: emitted.launch_grid,
                            launch_block: emitted.launch_block,
                            dynamic_smem_bytes: emitted.dynamic_smem_bytes,
                            ptx_compiler: None,
                            ptxas: ptxas_stats,
                            audit: Some(audit_rep),
                            predicted_us: cand.predicted_us,
                            measured_us: Some(meas_us),
                            prediction_error_pct: Some(err_pct),
                            achieved_bw_gbs: Some(bw_gbs),
                            achieved_tflops: Some(tflops),
                            speedup_vs_default: None,
                            parity: parity_res,
                            rejected_reason: None,
                        },
                        cand.program,
                    ));
                }
                Err(err) => {
                    entries.push((
                        TacticCandidateResult {
                            rank: 0,
                            is_default,
                            tactic_id: cand.tactic_id,
                            rationale: cand.rationale,
                            entry_symbol: emitted.entry_symbol,
                            tune_params: cand.tune_params,
                            launch_grid: emitted.launch_grid,
                            launch_block: emitted.launch_block,
                            dynamic_smem_bytes: emitted.dynamic_smem_bytes,
                            ptx_compiler: None,
                            ptxas: ptxas_stats,
                            audit: Some(audit_rep),
                            predicted_us: cand.predicted_us,
                            measured_us: None,
                            prediction_error_pct: None,
                            achieved_bw_gbs: None,
                            achieved_tflops: None,
                            speedup_vs_default: None,
                            parity: parity_res,
                            rejected_reason: Some(format!("ROCm GPU launch failed: {err}")),
                        },
                        cand.program,
                    ));
                }
            }
        } else {
            entries.push((
                TacticCandidateResult {
                    rank: 0,
                    is_default,
                    tactic_id: cand.tactic_id,
                    rationale: cand.rationale,
                    entry_symbol: emitted.entry_symbol,
                    tune_params: cand.tune_params,
                    launch_grid: emitted.launch_grid,
                    launch_block: emitted.launch_block,
                    dynamic_smem_bytes: emitted.dynamic_smem_bytes,
                    ptx_compiler: None,
                    ptxas: ptxas_stats,
                    audit: Some(audit_rep),
                    predicted_us: cand.predicted_us,
                    measured_us: None,
                    prediction_error_pct: None,
                    achieved_bw_gbs: None,
                    achieved_tflops: None,
                    speedup_vs_default: None,
                    parity: None,
                    rejected_reason: None,
                },
                cand.program,
            ));
        }
    }

    if let Some(rocm_rt) = rt {
        let _ = rocm_rt.sync();
        if l2_flush_ptr != 0 {
            // SAFETY: All launches have synchronized.
            unsafe {
                let _ = rocm_rt.free(l2_flush_ptr);
            }
        }
        for ptr in allocs {
            // SAFETY: All launches have synchronized.
            unsafe {
                let _ = rocm_rt.free(ptr);
            }
        }
    }

    entries.sort_by(|(a, _), (b, _)| {
        match (a.rejected_reason.is_some(), b.rejected_reason.is_some()) {
            (false, true) => std::cmp::Ordering::Less,
            (true, false) => std::cmp::Ordering::Greater,
            _ => match (a.measured_us, b.measured_us) {
                (Some(au), Some(bu)) => au.total_cmp(&bu),
                (Some(_), None) => std::cmp::Ordering::Less,
                (None, Some(_)) => std::cmp::Ordering::Greater,
                (None, None) => a.predicted_us.total_cmp(&b.predicted_us),
            },
        }
    });
    apply_deadband_tiebreak(
        &mut entries,
        cfg.tie_break_deadband_pct,
        |(r, _)| r.measured_us,
        |(r, _)| {
            (
                r.ptxas.registers,
                r.ptxas.smem_bytes,
                format!("{}:{}", r.tactic_id, format_params(&r.tune_params)),
            )
        },
    );

    let default_us = entries
        .iter()
        .find_map(|(r, _)| r.is_default.then_some(r.measured_us).flatten());

    let mut best_tactic_id = None;
    let mut best_override = None;
    let mut rank = 1usize;
    let mut candidates = Vec::with_capacity(entries.len());
    for (mut res, prog) in entries {
        if res.rejected_reason.is_none() {
            res.rank = rank;
            if rank == 1 {
                best_tactic_id = Some(res.tactic_id.clone());
                best_override = Some(schedule_override_from_program(&prog));
            }
            if let (Some(def_us), Some(us)) = (default_us, res.measured_us)
                && us > 0.0
            {
                res.speedup_vs_default = Some(def_us / us);
            }
            rank += 1;
        }
        candidates.push(res);
    }

    let report = TacticTuneReport {
        contract_name: contract.name.clone(),
        contract_fingerprint: fp,
        target_id: target.id.clone(),
        target_arch: target.arch.as_str().to_owned(),
        cache_hit: false,
        empirical,
        candidates,
        best_tactic_id,
        best_override,
    };

    if empirical
        && report.best_tactic_id.is_some()
        && let Ok(json) = serde_json::to_string_pretty(&report)
    {
        let _ = cache.put_bytes(&cache_path, json.as_bytes());
    }

    Ok(report)
}

/// Compile-only ROCm HIP -> `.hsaco` + AMDGPU spill/VGPR/LDS audit across top-K analytically
/// ranked candidates (no live GPU required).
pub fn audit_rocm_candidates(
    cache: &KernelCache,
    program: &KernelProgram,
    target: &TargetSpec,
    cfg: &AutotuneConfig,
) -> anyhow::Result<AutotuneReport> {
    ensure!(
        target.arch.is_rocm(),
        "audit_rocm_candidates requires a ROCm target, got {}",
        target.arch
    );
    let contract = contract_from_program(program, target, cfg);
    let report = autotune_rocm_contract(None, cache, &contract, target, cfg)?;
    Ok(autotune_report_from_tactic(program, report))
}

/// Empirically compiles (HIP -> `.hsaco`), audits (AMDGPU ELF `.note` + ISA spills), verifies
/// GPU parity against the baseline oracle, and benchmarks top-K candidates on a live AMD ROCm GPU
/// with 5-round L2-flushed `hipEventElapsedTime` median timing and persistent tactic caching.
pub fn autotune_rocm_kernel(
    rt: &mut RocmRuntime,
    program: &KernelProgram,
    target: &TargetSpec,
    cfg: &AutotuneConfig,
) -> anyhow::Result<AutotuneReport> {
    ensure!(
        target.arch.is_rocm(),
        "autotune_rocm_kernel requires a ROCm target, got {}",
        target.arch
    );
    let cache = rt.cache().clone();
    let contract = contract_from_program(program, target, cfg);
    let report = autotune_rocm_contract(Some(rt), &cache, &contract, target, cfg)?;
    Ok(autotune_report_from_tactic(program, report))
}

#[cfg(test)]
mod tests {
    use super::*;
    use laminar_core::dsl::{KernelBuilder, QuantEncoding, TargetArch};

    #[test]
    fn rocm_contract_expands_candidates_and_parses_emitted_hip_abi() {
        let target = TargetSpec::from_preset("rocm-rx9070xt").expect("rocm-rx9070xt preset");
        assert!(target.arch.is_rocm());
        let prog = KernelBuilder::rms_norm("test_rocm_rmsnorm", 2048, 1e-6)
            .build()
            .adapted_for(TargetArch::RocmGfx1201);
        let cfg = AutotuneConfig {
            top_k: 4,
            ..AutotuneConfig::default()
        };
        let contract = contract_from_program(&prog, &target, &cfg);
        let mut expanded = contract
            .expand_for_target(&target, cfg.cost_context, 64)
            .expect("expand ROCm contract");
        select_and_order_candidates(&mut expanded, cfg.top_k);
        assert_ne!(expanded.len(), 0);
        assert_eq!(expanded[0].tactic_id, "default");

        let emitted = expanded[0]
            .program
            .emit(TargetArch::RocmGfx1201)
            .expect("emit ROCm HIP source");
        let parsed = parse_cuda_kernel_params(&emitted.source, &emitted.entry_symbol)
            .expect("parse ROCm HIP ABI signature");
        assert!(parsed.iter().any(|p| p.kind == ParsedParamKind::Pointer));
    }

    #[test]
    fn audit_rocm_candidates_rejects_non_rocm_target() {
        let dir = tempfile::tempdir().expect("tempdir");
        let cache = KernelCache::new(dir.path()).expect("cache");
        let target = TargetSpec::from_preset("rtx5090").expect("rtx5090");
        let prog = KernelBuilder::quant_gemv("q_test", 256, 256, QuantEncoding::Nvfp4).build();
        let err = audit_rocm_candidates(&cache, &prog, &target, &AutotuneConfig::default())
            .expect_err("non-ROCm target must fail");
        assert!(err.to_string().contains("requires a ROCm target"));
    }
}
