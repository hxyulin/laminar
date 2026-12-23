//! Live empirical CUDA kernel autotuner, PTX+SASS auditor, and persistent tactic cache.
//!
//! Unifies `.lam` autotuning ([`autotune_cuda_kernel`], [`audit_cuda_candidates`]) and
//! declarative multi-tactic contracts ([`autotune_contract`]) onto one single pipeline:
//! 1. Analytically expands & ranks candidate schedules/tactics (always preserving the
//!    baseline default schedule first to seed the numerical parity oracle).
//! 2. Two-stage JIT compilation: NVRTC PTX (`libnvrtc.so`, falling back to `nvcc --ptx`)
//!    followed by `ptxas` CUBIN assembly with exact register, SMEM, stack, and spill stats.
//! 3. Hard **PTX + SASS static audit gate** (zero spills, `LDL`/`STL`, register/SMEM caps,
//!    and PDL dataflow safety).
//! 4. Automatic GPU numerical parity verification across `NormalRandom`, coupled `EdgeCases`,
//!    `ScaleRescaleStress`, and optional `NonFinite` suites against the baseline oracle.
//! 5. Deterministic 5-round L2-flushed median GPU timing with a 1.5% deadband tie-break
//!    and persistent tactic timing cache (`<cache>/tactics/*.json`).
//! 6. Direct export of the winning schedule as a [`RecipeEntry`] / [`RecipeSet`] JSON override.

use std::{collections::BTreeMap, ffi::c_void, fmt::Write as _, fs};

use anyhow::{Context as _, ensure};
use laminar_core::{
    RecipeEntry, RecipeMatch, RecipeOpKind, RecipeSet, ScheduleOverride, TargetSpec,
    cost_model::{
        CostContext, apply_tune_point, auto_schedule_with_context,
        estimate_kernel_cost_with_context,
    },
    dsl::{
        EpilogueRequirements, KernelBody, KernelContract, KernelProgram, MmaInst,
        ResolvedTacticCandidate, TuneValue,
    },
};
use serde::{Deserialize, Serialize};

use crate::{
    audit::{AuditPolicy, CombinedAuditReport, audit_compiled_kernel},
    cache::KernelCache,
    cuda::{
        CuDevicePtr, CuFunction, CudaRuntime, PtxCompilerKind, PtxasStats,
        compile_cuda_jit_pipeline,
    },
    parity::{
        NumberFormat, ParityReport, ParityTolerance, QuantRole, ScaleTransform, TensorFormat,
        TestInputSuite, compare_buffers, synthesize_buffer_for_role,
    },
};

/// Configuration for [`autotune_cuda_kernel`], [`audit_cuda_candidates`], and [`autotune_contract`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AutotuneConfig {
    /// Maximum number of top analytically ranked candidates to compile and benchmark.
    pub top_k: usize,
    /// Unmeasured warmup kernel launches per candidate.
    pub warmup: usize,
    /// Total timed kernel launches split across `timing_rounds` median samples.
    pub iters: usize,
    /// Independent timing rounds combined via median (default `5`) for jitter rejection.
    #[serde(default = "default_timing_rounds")]
    pub timing_rounds: usize,
    /// Dedicated VRAM scratch size in bytes memset between timing rounds to flush L2 cache
    /// (default `96 MiB` > RTX 4090/5090 L2; set `0` to disable).
    #[serde(default = "default_l2_flush_bytes")]
    pub l2_flush_bytes: usize,
    /// Relative latency deadband (`%`) within which close candidates tie-break deterministically
    /// by `(lowest registers, smallest smem, canonical params)` instead of random clock noise.
    #[serde(default = "default_deadband_pct")]
    pub tie_break_deadband_pct: f64,
    /// Reject any candidate whose `ptxas` report shows stack frame or spill bytes > 0.
    pub reject_spills: bool,
    /// Automatically verify every competing candidate's GPU outputs against the baseline oracle
    /// across `NormalRandom`, coupled `EdgeCases`, and `ScaleRescaleStress` suites before timing.
    #[serde(default = "default_true")]
    pub verify_parity: bool,
    /// Also run the explicit `NonFinite` (`±Inf` / `qNaN`) propagation parity suite.
    #[serde(default)]
    pub verify_non_finite: bool,
    /// Optional explicit tolerance override (`None` auto-selects per output [`NumberFormat`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parity_tolerance: Option<ParityTolerance>,
    /// Optional explicit per-parameter [`NumberFormat`] overrides (for custom/arbitrary bitwidths).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub param_formats: BTreeMap<String, NumberFormat>,
    /// Runtime shape context (`batch`, `kv_len`, `prefill_seq_len`).
    pub cost_context: CostContext,
}

const fn default_true() -> bool {
    true
}

const fn default_timing_rounds() -> usize {
    5
}

const fn default_l2_flush_bytes() -> usize {
    96 * 1024 * 1024
}

const fn default_deadband_pct() -> f64 {
    1.5
}

impl Default for AutotuneConfig {
    fn default() -> Self {
        Self {
            top_k: 8,
            warmup: 10,
            iters: 50,
            timing_rounds: default_timing_rounds(),
            l2_flush_bytes: default_l2_flush_bytes(),
            tie_break_deadband_pct: default_deadband_pct(),
            reject_spills: true,
            verify_parity: true,
            verify_non_finite: false,
            parity_tolerance: None,
            param_formats: BTreeMap::new(),
            cost_context: CostContext::default(),
        }
    }
}

/// Measured (or compile-audited) result for a single candidate schedule.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AutotuneCandidateResult {
    /// 1-based empirical rank (`0` if rejected / compile-failed).
    pub rank: usize,
    /// Whether this candidate is the kernel's adapted default schedule.
    pub is_default: bool,
    /// Schedule override parameter assignments applied to the base kernel.
    pub params: BTreeMap<String, TuneValue>,
    /// Launch grid `[x, y, z]`.
    pub launch_grid: [u32; 3],
    /// Launch block `[x, y, z]`.
    pub launch_block: [u32; 3],
    /// Dynamic shared memory bytes requested at launch.
    pub dynamic_smem_bytes: usize,
    /// Compiler backend that produced the PTX (`nvrtc`, `nvcc`, or `cache_hit`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ptx_compiler: Option<PtxCompilerKind>,
    /// Exact `ptxas` resource statistics from JIT PTX -> CUBIN compilation.
    pub ptxas: PtxasStats,
    /// Full PTX + SASS static audit verdict (`None` if compilation failed before PTX/CUBIN).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audit: Option<CombinedAuditReport>,
    /// Analytical cost model prediction in microseconds.
    pub predicted_us: f64,
    /// Empirical GPU latency in microseconds (`None` in compile-only mode or if rejected).
    pub measured_us: Option<f64>,
    /// Signed analytical prediction error `(predicted - measured) / measured * 100`.
    pub prediction_error_pct: Option<f64>,
    /// Achieved effective memory bandwidth `(bytes_read + bytes_written) / (measured_us * 1e3)`.
    pub achieved_bw_gbs: Option<f64>,
    /// Achieved effective compute throughput `flops / (measured_us * 1e6)`.
    pub achieved_tflops: Option<f64>,
    /// Empirical speedup vs the adapted default schedule (`default_us / measured_us`).
    pub speedup_vs_default: Option<f64>,
    /// Automatic numerical parity + edge-case verification report against the baseline oracle.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parity: Option<ParityReport>,
    /// Non-empty if compilation failed, spills were rejected, parity failed, or runtime launch errored.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rejected_reason: Option<String>,
}

/// Complete report returned by [`autotune_cuda_kernel`] or [`audit_cuda_candidates`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AutotuneReport {
    /// Logical kernel name.
    pub kernel_name: String,
    /// Emitted CUDA entry symbol.
    pub entry_symbol: String,
    /// Target preset ID (e.g. `"rtx4090"`).
    pub target_id: String,
    /// Target architecture string (e.g. `"cuda-sm89"`).
    pub target_arch: String,
    /// Operation category (`RecipeOpKind`).
    pub op_kind: RecipeOpKind,
    /// Primary weight encoding string.
    pub weight_enc: String,
    /// `true` if loaded directly from the persistent tactic timing cache without re-running GPU timing.
    #[serde(default)]
    pub cache_hit: bool,
    /// `true` when executed live on GPU; `false` for compile-only PTX+SASS audit.
    pub empirical: bool,
    /// Evaluated candidates sorted by ascending empirical `measured_us` (valid first).
    pub candidates: Vec<AutotuneCandidateResult>,
    /// Winning [`ScheduleOverride`] derived from the #1 valid candidate.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub best_override: Option<ScheduleOverride>,
}

impl AutotuneReport {
    /// Converts the winning candidate into a [`RecipeEntry`] suitable for `--recipe` overrides.
    #[must_use]
    pub fn to_recipe_entry(&self, priority: i32) -> Option<RecipeEntry> {
        let best = self
            .candidates
            .iter()
            .find(|c| c.rejected_reason.is_none())?;
        let sched = self.best_override.clone()?;
        let notes = match (best.measured_us, best.achieved_bw_gbs, best.achieved_tflops) {
            (Some(us), Some(bw), Some(tf)) => format!(
                "laminar autotune on {}: {:.2} us ({:.1} GB/s, {:.2} TF/s, {} regs, {}B smem, 0 spills, pred {:.2} us)",
                self.target_id,
                us,
                bw,
                tf,
                best.ptxas.registers,
                best.ptxas.smem_bytes,
                best.predicted_us
            ),
            _ => format!(
                "laminar compile-audit on {}: {} regs, {}B smem, 0 spills, pred {:.2} us",
                self.target_id, best.ptxas.registers, best.ptxas.smem_bytes, best.predicted_us
            ),
        };
        Some(RecipeEntry {
            id: format!("autotune-{}-{}", self.target_id, self.kernel_name),
            priority,
            match_rule: RecipeMatch {
                target_id: Some(self.target_id.clone()),
                arch: None,
                kernel_name: Some(self.kernel_name.clone()),
                op: Some(self.op_kind),
                weight_enc: None,
                shape: None,
            },
            schedule: sched,
            notes,
        })
    }

    /// Wraps [`Self::to_recipe_entry`] inside a ready-to-serialize [`RecipeSet`].
    #[must_use]
    pub fn to_recipe_set(&self, priority: i32) -> RecipeSet {
        RecipeSet {
            schema_version: 1,
            recipes: self.to_recipe_entry(priority).into_iter().collect(),
        }
    }

    /// Formats a concise CLI table summarizing measured latencies, PTXAS resources, and model error.
    #[must_use]
    pub fn format_summary(&self) -> String {
        let mut out = String::new();
        let mode = if self.cache_hit {
            "tactic cache hit"
        } else if self.empirical {
            "empirical JIT+audit"
        } else {
            "compile+audit"
        };
        let _ = writeln!(
            out,
            "Autotune ({mode}): {} (entry={}) @ {} [{}]",
            self.kernel_name, self.entry_symbol, self.target_id, self.target_arch
        );
        let _ = writeln!(
            out,
            "  {:>4}  {:>9}  {:>9}  {:>7}  {:>8}  {:>7}  {:>4}  {:>6}  {:>6}  params",
            "rank", "meas_us", "pred_us", "err%", "bw_GB/s", "TFLOP/s", "regs", "smemB", "spillB"
        );
        let _ = writeln!(out, "  {}", "-".repeat(104));
        for c in &self.candidates {
            let rank_s = if c.rank > 0 {
                format!("{:>4}", c.rank)
            } else {
                " REJ".to_owned()
            };
            let meas_s = c
                .measured_us
                .map_or_else(|| "      -  ".to_owned(), |v| format!("{v:>9.2}"));
            let err_s = c
                .prediction_error_pct
                .map_or_else(|| "     - ".to_owned(), |v| format!("{v:>+6.1}%"));
            let bw_s = c
                .achieved_bw_gbs
                .map_or_else(|| "      - ".to_owned(), |v| format!("{v:>8.1}"));
            let tf_s = c
                .achieved_tflops
                .map_or_else(|| "     - ".to_owned(), |v| format!("{v:>7.2}"));
            let spill_b =
                c.ptxas.stack_frame_bytes + c.ptxas.spill_stores_bytes + c.ptxas.spill_loads_bytes;
            let mut desc = format_params(&c.params);
            if c.is_default {
                desc.push_str(" [default]");
            }
            if let Some(reason) = &c.rejected_reason {
                let _ = write!(desc, "  REJECTED: {reason}");
            }
            let _ = writeln!(
                out,
                "  {rank_s}  {meas_s}  {:>9.2}  {err_s}  {bw_s}  {tf_s}  {:>4}  {:>6}  {:>6}  {desc}",
                c.predicted_us, c.ptxas.registers, c.ptxas.smem_bytes, spill_b
            );
        }
        out
    }
}

pub(crate) fn format_params(params: &BTreeMap<String, TuneValue>) -> String {
    if params.is_empty() {
        return "(default)".to_owned();
    }
    params
        .iter()
        .map(|(k, v)| format!("{k}={v}"))
        .collect::<Vec<_>>()
        .join(", ")
}

/// Deterministically re-sorts consecutive measured-latency clusters that fall within
/// `deadband_pct` of each cluster's fastest latency using a strict tie-break key
/// (`(registers, smem_bytes, canonical_label)`). Preserves transitivity and eliminates
/// run-to-run rank flips caused by sub-noise GPU clock wobble.
pub(crate) fn apply_deadband_tiebreak<T, K: Ord>(
    items: &mut [T],
    deadband_pct: f64,
    get_us: impl Fn(&T) -> Option<f64>,
    tie_key: impl Fn(&T) -> K,
) {
    if deadband_pct <= 0.0 || items.len() < 2 {
        return;
    }
    let scale = 1.0 + (deadband_pct / 100.0);
    let mut i = 0usize;
    while i < items.len() {
        let Some(base_us) = get_us(&items[i]) else {
            break;
        };
        let threshold = base_us * scale;
        let mut j = i + 1;
        while j < items.len() {
            if let Some(u) = get_us(&items[j])
                && u <= threshold
            {
                j += 1;
            } else {
                break;
            }
        }
        if j - i > 1 {
            items[i..j].sort_by_key(&tie_key);
        }
        i = j;
    }
}

/// Converts a tuned [`KernelProgram`] back into a [`ScheduleOverride`] for recipe export.
#[must_use]
pub fn schedule_override_from_program(prog: &KernelProgram) -> ScheduleOverride {
    let s = &prog.schedule;
    ScheduleOverride {
        block_threads: Some(s.block_threads),
        rows_per_warp: Some(s.rows_per_warp),
        tile_m: Some(s.tile_m),
        tile_n: Some(s.tile_n),
        tile_k: Some(s.tile_k),
        split_k: Some(s.split_k),
        vec_bytes: Some(s.vec_bytes),
        unroll: Some(s.unroll),
        load_policy: Some(s.load_policy),
        stages: Some(s.stages),
        preload: Some(s.preload_stages),
        mma: (s.mma != MmaInst::None).then_some(s.mma),
        pdl_enabled: Some(s.pdl.enabled),
        pdl_wait_after_preload: Some(s.pdl.wait_after_preload),
        pdl_trigger: Some(s.pdl.trigger),
        min_blocks_per_sm: Some(s.occupancy.min_blocks_per_sm),
        max_registers: s.occupancy.max_registers,
        max_spills: Some(s.occupancy.max_spills),
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum ParsedParamKind {
    Pointer,
    Int32,
    Uint32,
    Int64,
    Float32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ParsedKernelParam {
    pub(crate) name: String,
    pub(crate) kind: ParsedParamKind,
    pub(crate) raw_decl: String,
    pub(crate) is_const: bool,
}

/// Parses the parameter list of `void <entry_symbol>(...)` from emitted CUDA/HIP C++ source.
pub(crate) fn parse_cuda_kernel_params(
    source: &str,
    entry_symbol: &str,
) -> anyhow::Result<Vec<ParsedKernelParam>> {
    let needle = format!("void {entry_symbol}(");
    let start = source.find(&needle).ok_or_else(|| {
        anyhow::anyhow!("could not locate `void {entry_symbol}(` in emitted CUDA source")
    })?;
    let after = &source[start + needle.len()..];
    let end = after
        .find(')')
        .ok_or_else(|| anyhow::anyhow!("unterminated parameter list for `{entry_symbol}`"))?;
    let body = &after[..end];
    let mut params = Vec::new();
    for raw in body.split(',') {
        let item = raw.trim();
        if item.is_empty() {
            continue;
        }
        let name = item
            .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
            .rfind(|tok| !tok.is_empty())
            .unwrap_or("arg")
            .to_owned();
        let kind = if item.contains('*') {
            ParsedParamKind::Pointer
        } else if item.contains("float") {
            ParsedParamKind::Float32
        } else if item.contains("uint64_t") || item.contains("int64_t") || item.contains("size_t") {
            ParsedParamKind::Int64
        } else if item.contains("uint32_t") || item.contains("unsigned") {
            ParsedParamKind::Uint32
        } else {
            ParsedParamKind::Int32
        };
        let is_const = item.starts_with("const ") || item.contains(" const ");
        params.push(ParsedKernelParam {
            name,
            kind,
            raw_decl: item.to_owned(),
            is_const,
        });
    }
    Ok(params)
}

/// Returns `true` when `prog`'s mathematical ABI accumulates into pre-existing `out` values
/// (`out += f(inputs)`), so parity verification must zero-initialize `out` rather than poisoning
/// it with `0xA5`. Standard overwrite kernels (including `QuantGemv` with `split_k > 1`) return
/// `false` and are strictly verified on `0xA5`-poisoned output buffers.
pub(crate) fn program_accumulates_into_output(prog: &KernelProgram) -> bool {
    let req = EpilogueRequirements::analyze(&prog.epilogue);
    if req.split_k_atomic_add || req.weighted_scatter_add {
        return true;
    }
    matches!(
        prog.body,
        KernelBody::TiledGemm {
            accumulate: true,
            ..
        } | KernelBody::TiledGemmDesc(laminar_core::dsl::TiledGemmSpec {
            accumulate: true,
            ..
        }) | KernelBody::Scan(_)
    )
}

/// Baseline-as-oracle GPU parity & edge-case verifier used by [`autotune_contract`].
struct GpuParityOracle {
    suites: Vec<TestInputSuite>,
    /// Cached deterministic host input buffers per `(suite_idx, ptr_idx)`.
    input_buffers: Vec<Vec<Option<Vec<u8>>>>,
    /// Captured baseline oracle outputs per `(suite_idx, ptr_idx)`.
    oracle_outputs: Option<Vec<Vec<Option<Vec<u8>>>>>,
    /// Logical byte span checked per output buffer (capped to keep DtoH fast).
    check_bytes: usize,
    /// Host poison buffer (`0xA5`) uploaded to output buffers before each launch.
    poison_buf: Vec<u8>,
}

impl GpuParityOracle {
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

    #[expect(
        clippy::too_many_lines,
        reason = "Infers writable buffer roles and quantization metadata across all KernelBody variants."
    )]
    fn infer_ptr_specs(
        parsed: &[ParsedKernelParam],
        prog: &KernelProgram,
        cfg: &AutotuneConfig,
    ) -> (TensorFormat, Vec<(String, NumberFormat, bool, QuantRole)>) {
        let primary_enc = prog.body.primary_encoding();
        let primary_tf = TensorFormat::from_quant_encoding(primary_enc);
        let ptr_params: Vec<&ParsedKernelParam> = parsed
            .iter()
            .filter(|p| p.kind == ParsedParamKind::Pointer)
            .collect();
        let any_named_out = ptr_params.iter().any(|p| {
            !p.is_const
                && matches!(
                    p.name.to_ascii_lowercase().as_str(),
                    "out" | "y" | "c" | "dst" | "logits" | "result" | "output"
                )
        });
        let index_bound = match &prog.body {
            KernelBody::QuantGemv {
                grouped_experts: Some(e),
                ..
            }
            | KernelBody::SwiGluFused {
                grouped_experts: Some(e),
                ..
            } => (*e).max(1) as u64,
            KernelBody::MoeCombine { top_k, .. } => (*top_k).max(1) as u64,
            KernelBody::Contract(c) => match c.geometry {
                laminar_core::dsl::ContractGeometry::GroupedMoeGateUp { top_k, .. }
                | laminar_core::dsl::ContractGeometry::GroupedMoeDownCombine { top_k, .. }
                | laminar_core::dsl::ContractGeometry::GroupedMoeAbsVqW1 { top_k, .. }
                | laminar_core::dsl::ContractGeometry::GroupedMoeAbsVqW2Combine { top_k, .. } => {
                    top_k.max(1) as u64
                }
                _ => 8u64,
            },
            _ => 8u64,
        };
        let declared_outputs: std::collections::BTreeSet<String> = match &prog.body {
            KernelBody::ScalarKernel(sk) => sk
                .params
                .iter()
                .filter_map(|p| match p {
                    laminar_core::dsl::TileParam::Buffer {
                        name, read_only, ..
                    } if !*read_only => Some(name.clone()),
                    _ => None,
                })
                .collect(),
            KernelBody::BlockKernel(bk) => bk
                .abi
                .buffers()
                .filter(|arg| !arg.read_only)
                .map(|arg| arg.name.clone())
                .collect(),
            KernelBody::Contract(c) => c
                .full_cuda_params()
                .into_iter()
                .filter_map(|p| match p {
                    laminar_core::dsl::TileParam::Buffer {
                        name, read_only, ..
                    } if !read_only => Some(name),
                    _ => None,
                })
                .collect(),
            KernelBody::TiledGemmDesc(tg) => tg
                .full_cuda_params()
                .into_iter()
                .filter_map(|p| match p {
                    laminar_core::dsl::TileParam::Buffer {
                        name, read_only, ..
                    } if !read_only => Some(name),
                    _ => None,
                })
                .collect(),
            KernelBody::Scan(sc) => sc
                .params
                .iter()
                .filter_map(|p| match p {
                    laminar_core::dsl::TileParam::Buffer {
                        name, read_only, ..
                    } if !*read_only => Some(name.clone()),
                    _ => None,
                })
                .collect(),
            KernelBody::AttentionDesc(a) => a
                .full_cuda_params()
                .into_iter()
                .filter_map(|p| match p {
                    laminar_core::dsl::TileParam::Buffer {
                        name, read_only, ..
                    } if !read_only => Some(name),
                    _ => None,
                })
                .collect(),
            KernelBody::DflashDesc(d) => d
                .full_cuda_params()
                .into_iter()
                .filter_map(|p| match p {
                    laminar_core::dsl::TileParam::Buffer {
                        name, read_only, ..
                    } if !read_only => Some(name),
                    _ => None,
                })
                .collect(),
            KernelBody::UtilityDesc(u) => u
                .full_cuda_params()
                .into_iter()
                .filter_map(|p| match p {
                    laminar_core::dsl::TileParam::Buffer {
                        name, read_only, ..
                    } if !read_only => Some(name),
                    _ => None,
                })
                .collect(),
            KernelBody::MoeDesc(m) => m
                .full_cuda_params()
                .into_iter()
                .filter_map(|p| match p {
                    laminar_core::dsl::TileParam::Buffer {
                        name, read_only, ..
                    } if !read_only => Some(name),
                    _ => None,
                })
                .collect(),
            _ => std::collections::BTreeSet::new(),
        };
        let specs = ptr_params
            .into_iter()
            .map(|p| {
                let fmt = cfg.param_formats.get(&p.name).cloned().unwrap_or_else(|| {
                    NumberFormat::from_cuda_type_and_name(&p.raw_decl, &p.name, primary_enc)
                });
                let is_output = if !declared_outputs.is_empty() {
                    declared_outputs.contains(&p.name)
                } else if any_named_out {
                    !p.is_const
                        && matches!(
                            p.name.to_ascii_lowercase().as_str(),
                            "out" | "y" | "c" | "dst" | "logits" | "result" | "output" | "mid"
                        )
                } else {
                    !p.is_const
                };
                let role = QuantRole::infer(&p.name, is_output, &primary_tf, index_bound);
                (p.name.clone(), fmt, is_output, role)
            })
            .collect();
        (primary_tf, specs)
    }

    /// Runs every configured test suite (`NormalRandom`, coupled `EdgeCases`, optional
    /// `ScaleRescaleStress` & `NonFinite`) on `func`, captures the baseline oracle on the first
    /// call, and verifies all subsequent candidates against it. Restores clean `NormalRandom`
    /// inputs afterward for benchmarking.
    ///
    /// # Safety
    /// `func` and `kernel_params` must match the exact CUDA ABI of `prog`.
    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "Coordinates GPU launch geometry, device allocations, kernel ABI params, and multi-suite parity checks."
    )]
    unsafe fn verify_candidate(
        &mut self,
        rt: &CudaRuntime,
        func: CuFunction,
        grid: [u32; 3],
        block: [u32; 3],
        smem_bytes: u32,
        parsed: &[ParsedKernelParam],
        allocs: &[CuDevicePtr],
        kernel_params: &mut [*mut c_void],
        prog: &KernelProgram,
        cfg: &AutotuneConfig,
    ) -> anyhow::Result<ParityReport> {
        let (primary_tf, ptr_specs) = Self::infer_ptr_specs(parsed, prog, cfg);
        let custom_bq = match &primary_tf.scaling {
            ScaleTransform::Custom(c) => Some(c.as_ref()),
            _ => None,
        };
        let init_bytes = self.check_bytes;

        // Synthesize deterministic role-coupled host input buffers once per suite.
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

        // SAFETY: Configure max dynamic shared memory if needed.
        unsafe {
            rt.set_max_dynamic_smem(func, smem_bytes)?;
        }

        let accumulates_out = program_accumulates_into_output(prog);
        let mut cand_outputs: Vec<Vec<Option<Vec<u8>>>> = Vec::with_capacity(self.suites.len());
        for (s_idx, _) in self.suites.iter().enumerate() {
            // Upload suite inputs and poison (or zero for accumulating ABIs) output buffers.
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
            // Launch once and synchronize.
            // SAFETY: Caller guarantees `kernel_params` matches `func`.
            unsafe {
                rt.launch_raw(func, grid, block, smem_bytes, rt.stream(), kernel_params)?;
            }
            rt.sync()?;

            // Download output buffers.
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

        // Restore clean `NormalRandom` inputs before GPU timing so subnormals don't skew latency.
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
            // Baseline candidate establishes the reference oracle (self-check verifies non-empty finite metrics).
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

pub(crate) fn infer_ptr_specs(
    parsed: &[ParsedKernelParam],
    prog: &KernelProgram,
    cfg: &AutotuneConfig,
) -> (TensorFormat, Vec<(String, NumberFormat, bool, QuantRole)>) {
    GpuParityOracle::infer_ptr_specs(parsed, prog, cfg)
}

#[expect(
    clippy::too_many_lines,
    reason = "Resolves scalar ABI arguments across all structured KernelBody and Custom dim_params variants."
)]
pub(crate) fn resolve_scalar_usize(
    program: &KernelProgram,
    ctx: CostContext,
    param_name: &str,
) -> usize {
    let lower = param_name.to_ascii_lowercase();
    if lower == "pdl_active" {
        return 0;
    }
    if lower == "batch" || lower == "b" {
        return ctx.batch.max(1);
    }
    if lower == "kv_len" || lower == "seq_kv" || lower == "kv_seq_len" {
        return ctx.kv_len.max(1);
    }
    if lower == "seq_len" || lower == "seq_q" || lower == "rows" || lower == "num_rows" {
        return match &program.body {
            KernelBody::TiledGemm { m, .. } => (*m).max(1),
            KernelBody::TiledGemmDesc(tg) => tg.m.max(1),
            KernelBody::Scan(sc) => sc.nominal_rows.max(1),
            KernelBody::AttentionPrefill { .. } => ctx.prefill_seq_len.max(1),
            KernelBody::Custom(custom) => custom
                .dim_params
                .iter()
                .find_map(|d| {
                    ["R", "M", "B"]
                        .iter()
                        .any(|k| d.name.eq_ignore_ascii_case(k))
                        .then_some(d.default)
                        .flatten()
                        .map(|v| v as usize)
                })
                .unwrap_or_else(|| ctx.batch.max(1)),
            _ => ctx.batch.max(1),
        };
    }
    match &program.body {
        KernelBody::QuantGemv {
            m,
            k,
            grouped_experts,
            ..
        } => match lower.as_str() {
            "m" | "out_features" | "n" | "vocab" => *m,
            "k" | "in_features" | "hidden" => *k,
            "top_k" | "experts" | "num_experts" => grouped_experts.unwrap_or(1),
            "split_k" => program.schedule.split_k.max(1) as usize,
            _ => 1,
        },
        KernelBody::TiledGemm { m, n, k, .. } => match lower.as_str() {
            "m" => *m,
            "n" => *n,
            "k" => *k,
            "split_k" => program.schedule.split_k.max(1) as usize,
            _ => 1,
        },
        KernelBody::TiledGemmDesc(tg) => match lower.as_str() {
            "m" => tg.m,
            "n" => tg.n,
            "k" => tg.k,
            "split_k" => program.schedule.split_k.max(1) as usize,
            _ => 1,
        },
        KernelBody::Scan(sc) => match lower.as_str() {
            "channels" => sc.nominal_channels,
            "rows" => sc.nominal_rows.max(1),
            "batch" => ctx.batch.max(1),
            "w" | "window" => 4,
            _ => 1,
        },
        KernelBody::AttentionDesc(a) => match lower.as_str() {
            "head_dim" => a.head_dim,
            "n_q" | "n_heads" => a.num_q_heads,
            "n_kv" => a.num_kv_heads,
            "n_splits" => a.num_splits.max(1),
            "batch" | "n_toks" | "num_tokens" => ctx.batch.max(1),
            _ => 1,
        },
        KernelBody::DflashDesc(d) => match lower.as_str() {
            "top_k" | "k_top" | "k_cand" => d.max_top_k.min(8),
            "n_rows" | "n_toks" | "block_len" | "blk_size" => ctx.batch.max(1),
            _ => 1,
        },
        KernelBody::UtilityDesc(_) => match lower.as_str() {
            "n_rows" | "n_toks" | "m" => ctx.batch.max(1),
            _ => 1,
        },
        KernelBody::MoeDesc(m) => match lower.as_str() {
            "num_experts" => m.num_experts,
            "top_k" | "topk" => m.top_k,
            "hidden_dim" | "inter_dim" => m.intermediate_dim,
            "latent_dim" => m.hidden_dim,
            "num_tokens" | "rows" => ctx.batch.max(1),
            _ => 1,
        },
        KernelBody::SwiGluFused {
            hidden,
            intermediate,
            grouped_experts,
            ..
        } => match lower.as_str() {
            "hidden" | "k" => *hidden,
            "inter" | "intermediate" | "n" | "m" => *intermediate,
            "top_k" | "experts" => grouped_experts.unwrap_or(1),
            _ => 1,
        },
        KernelBody::RmsNorm { hidden, .. } => match lower.as_str() {
            "hidden" | "k" | "cols" => *hidden,
            _ => ctx.batch.max(1),
        },
        KernelBody::AttentionDecode {
            head_dim,
            num_q_heads,
            num_kv_heads,
            split_kv,
            ..
        } => match lower.as_str() {
            "head_dim" | "d" => *head_dim,
            "num_q_heads" | "q_heads" | "heads" => *num_q_heads,
            "num_kv_heads" | "kv_heads" => *num_kv_heads,
            "split_kv" | "splits" => *split_kv,
            _ => ctx.kv_len.max(1),
        },
        KernelBody::MoeCombine { hidden, top_k, .. } => match lower.as_str() {
            "hidden" | "m" => *hidden,
            "top_k" => *top_k,
            "inter" | "k" => (program.schedule.tile_k as usize * 8).max(512),
            _ => 1,
        },
        KernelBody::Custom(custom) => {
            let find_dim = |keys: &[&str]| -> Option<usize> {
                custom.dim_params.iter().find_map(|d| {
                    keys.iter()
                        .any(|k| d.name.eq_ignore_ascii_case(k))
                        .then_some(d.default)
                        .flatten()
                        .map(|v| v as usize)
                })
            };
            match lower.as_str() {
                "m" => find_dim(&["M", "R", "B"]).unwrap_or(512),
                "n" => find_dim(&["N"]).unwrap_or(2048),
                "k" | "hidden" => find_dim(&["K", "H"]).unwrap_or(2048),
                "vocab" => find_dim(&["V"]).unwrap_or(248_320),
                "inter" | "intermediate" => find_dim(&["I"]).unwrap_or(1152),
                "top_k" => find_dim(&["E", "K"]).unwrap_or(8),
                "nb" => 4,
                _ => 1,
            }
        }
        KernelBody::BlockKernel(bk) => {
            let w = bk.launch.block_dim[0].max(256) as usize;
            match lower.as_str() {
                "hidden" | "k" | "cols" | "width" | "dim" | "d" | "n" | "k_dim" | "k_words" => w,
                "rows" | "m" | "num_rows" | "num_tokens" => ctx.batch.max(1),
                "n_elems" | "num_elems" | "count" | "total" => (ctx.batch.max(4) * w).max(4096),
                _ => 1,
            }
        }
        KernelBody::ScalarKernel(sk) => {
            let w = sk.static_width().unwrap_or(3072);
            match lower.as_str() {
                "hidden" | "k" | "cols" | "width" | "dim" | "d" | "n" | "group_size"
                | "weight_len" => w,
                "rows" | "m" | "num_rows" | "num_tokens" | "total_groups" => ctx.batch.max(1),
                "streams" | "num_streams" | "hc_count" | "groups" | "num_groups" | "heads"
                | "num_heads" => 4,
                "flags" => 15,
                "n_elems" | "num_elems" | "count" | "total" | "total_elems" => {
                    (ctx.batch.max(4) * w).max(4096)
                }
                "inter" | "intermediate" => 1152,
                _ => 1,
            }
        }
        KernelBody::Contract(c) => match c.geometry {
            laminar_core::dsl::ContractGeometry::DenseGemv { m, k } => match lower.as_str() {
                "m" | "n" | "out_features" | "vocab" => m,
                "k" | "hidden" | "in_features" => k,
                "split_k" => program.schedule.split_k.max(1) as usize,
                _ => 1,
            },
            laminar_core::dsl::ContractGeometry::GroupedMoeGateUp {
                hidden,
                intermediate,
                top_k,
            }
            | laminar_core::dsl::ContractGeometry::GroupedMoeDownCombine {
                hidden,
                intermediate,
                top_k,
            } => match lower.as_str() {
                "hidden" | "k" => hidden,
                "inter" | "intermediate" | "n" => intermediate,
                "top_k" | "experts" => top_k,
                _ => 1,
            },
            laminar_core::dsl::ContractGeometry::GroupedMoeAbsVqW1 {
                hidden,
                intermediate,
                top_k,
                ..
            }
            | laminar_core::dsl::ContractGeometry::GroupedMoeAbsVqW2Combine {
                hidden,
                intermediate,
                top_k,
                ..
            } => match lower.as_str() {
                "num_tokens" | "rows" | "m" => ctx.batch.max(1),
                "topk" | "top_k" | "experts" => top_k,
                "latent_dim" => hidden,
                "hidden_dim" | "inter" | "intermediate" => intermediate,
                "group_shift" => 6,
                _ => 1,
            },
            laminar_core::dsl::ContractGeometry::TiledGemm { m, n, k } => match lower.as_str() {
                "m" => m,
                "n" => n,
                "k" => k,
                _ => 1,
            },
            laminar_core::dsl::ContractGeometry::Conv2d {
                in_ch,
                out_ch,
                in_h,
                in_w,
                kernel_h,
                kernel_w,
                stride,
                pad,
                ..
            } => {
                let oh = (in_h + 2 * pad).saturating_sub(kernel_h) / stride.max(1) + 1;
                let ow = (in_w + 2 * pad).saturating_sub(kernel_w) / stride.max(1) + 1;
                match lower.as_str() {
                    "in_h" => in_h,
                    "in_w" => in_w,
                    "in_ch" => in_ch,
                    "out_ch" => out_ch,
                    "out_h" => oh,
                    "out_w" => ow,
                    _ => 1,
                }
            }
        },
        _ => match lower.as_str() {
            "k" | "hidden" | "m" | "n" => 2048,
            "top_k" => 8,
            _ => 1,
        },
    }
}

pub(crate) fn resolve_scalar_f32(program: &KernelProgram, param_name: &str) -> f32 {
    let lower = param_name.to_ascii_lowercase();
    if lower.contains("eps") {
        if let KernelBody::RmsNorm { eps, .. } = program.body {
            return eps;
        }
        return 1e-6;
    }
    if lower.contains("scale") {
        return 0.088_388_35;
    }
    if lower.contains("cap") {
        return 30.0;
    }
    1.0
}

fn candidate_list(
    program: &KernelProgram,
    target: &TargetSpec,
    cfg: &AutotuneConfig,
) -> Vec<(bool, BTreeMap<String, TuneValue>, KernelProgram)> {
    let adapted_default = program.adapted_for(target.arch);
    // Custom inline kernels without an explicit `tune { ... }` block often hardcode `blockDim.x`
    // in their inline body; never synthesize arbitrary thread-count mutations for them.
    if matches!(program.body, KernelBody::Custom(_)) && program.tune_space.is_none() {
        return vec![(true, BTreeMap::new(), adapted_default)];
    }
    let report = auto_schedule_with_context(program, target, cfg.top_k.max(1), cfg.cost_context);
    let mut out: Vec<(bool, BTreeMap<String, TuneValue>, KernelProgram)> = Vec::new();

    for cand in &report.candidates {
        let p = apply_tune_point(&adapted_default, &cand.params, target).adapted_for(target.arch);
        let is_def = cand.params.is_empty() || p.schedule == adapted_default.schedule;
        out.push((is_def, cand.params.clone(), p));
    }

    if !out.iter().any(|(is_def, _, _)| *is_def) {
        out.push((true, BTreeMap::new(), adapted_default));
    }
    out
}

/// Converts a single [`KernelProgram`] into a [`KernelContract`] backed by
/// [`auto_schedule_with_context`] candidates + the adapted default baseline so both
/// [`autotune_cuda_kernel`] and [`audit_cuda_candidates`] execute through the unified
/// [`autotune_contract`] JIT + PTX/SASS audit + parity + L2-flushed timing + cache pipeline.
#[must_use]
pub fn contract_from_program(
    program: &KernelProgram,
    target: &TargetSpec,
    cfg: &AutotuneConfig,
) -> KernelContract {
    let mut contract = KernelContract::from_program(&program.name, program.clone())
        .require_min_blocks_per_sm(0)
        .require_pdl_safe(true);
    contract = if cfg.reject_spills {
        contract.require_zero_spills()
    } else {
        contract.require_max_spills(u32::MAX, u32::MAX)
    };

    let cands = candidate_list(program, target, cfg);
    let mut non_default_idx = 0usize;
    for (is_default, params, mut prog) in cands {
        // Candidates are already expanded to concrete schedule points by `candidate_list`.
        prog.tune_space = None;
        let (tactic_id, rationale) = if is_default {
            (
                "default".to_owned(),
                "adapted default schedule baseline".to_owned(),
            )
        } else {
            non_default_idx += 1;
            (
                format!("cand_{non_default_idx}"),
                format!("auto-scheduled variant ({})", format_params(&params)),
            )
        };
        contract = contract.program_tactic(tactic_id, rationale, prog, params);
    }
    contract
}

/// Projects a unified [`TacticTuneReport`] back into an [`AutotuneReport`] for single-kernel
/// CLI reporting and [`RecipeSet`] export.
pub(crate) fn autotune_report_from_tactic(
    program: &KernelProgram,
    report: TacticTuneReport,
) -> AutotuneReport {
    let entry_symbol = report
        .candidates
        .first()
        .map_or_else(|| program.name.clone(), |c| c.entry_symbol.clone());
    let candidates = report
        .candidates
        .into_iter()
        .map(|c| AutotuneCandidateResult {
            rank: c.rank,
            is_default: c.is_default,
            params: c.tune_params,
            launch_grid: c.launch_grid,
            launch_block: c.launch_block,
            dynamic_smem_bytes: c.dynamic_smem_bytes,
            ptx_compiler: c.ptx_compiler,
            ptxas: c.ptxas,
            audit: c.audit,
            predicted_us: c.predicted_us,
            measured_us: c.measured_us,
            prediction_error_pct: c.prediction_error_pct,
            achieved_bw_gbs: c.achieved_bw_gbs,
            achieved_tflops: c.achieved_tflops,
            speedup_vs_default: c.speedup_vs_default,
            parity: c.parity,
            rejected_reason: c.rejected_reason,
        })
        .collect();

    AutotuneReport {
        kernel_name: program.name.clone(),
        entry_symbol,
        target_id: report.target_id,
        target_arch: report.target_arch,
        op_kind: RecipeOpKind::from_body(&program.body),
        weight_enc: program.body.primary_encoding().short_name().to_owned(),
        cache_hit: report.cache_hit,
        empirical: report.empirical,
        candidates,
        best_override: report.best_override,
    }
}

/// Compile-only JIT PTX -> CUBIN + PTX/SASS static audit across top-K analytically ranked
/// candidates (no live GPU required), unified onto [`autotune_contract`].
pub fn audit_cuda_candidates(
    cache: &KernelCache,
    program: &KernelProgram,
    target: &TargetSpec,
    cfg: &AutotuneConfig,
) -> anyhow::Result<AutotuneReport> {
    ensure!(
        target.arch.is_cuda(),
        "audit_cuda_candidates requires a CUDA target, got {}",
        target.arch
    );
    let contract = contract_from_program(program, target, cfg);
    let report = autotune_contract(None, cache, &contract, target, cfg)?;
    Ok(autotune_report_from_tactic(program, report))
}

/// Empirically compiles (NVRTC PTX JIT -> `ptxas` CUBIN), audits (PTX+SASS spills & PDL),
/// verifies GPU parity, and benchmarks top-K candidates on a live CUDA GPU via the unified
/// [`autotune_contract`] pipeline with persistent tactic timing cache support.
pub fn autotune_cuda_kernel(
    rt: &mut CudaRuntime,
    cache: &KernelCache,
    program: &KernelProgram,
    target: &TargetSpec,
    cfg: &AutotuneConfig,
) -> anyhow::Result<AutotuneReport> {
    ensure!(
        target.arch.is_cuda(),
        "autotune_cuda_kernel requires a CUDA target, got {}",
        target.arch
    );
    let contract = contract_from_program(program, target, cfg);
    let report = autotune_contract(Some(rt), cache, &contract, target, cfg)?;
    Ok(autotune_report_from_tactic(program, report))
}

/// Measured & PTX/SASS-audited result for one tactic candidate inside [`TacticTuneReport`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TacticCandidateResult {
    /// 1-based rank (`0` if rejected by PTX/SASS audit, compilation, or runtime error).
    pub rank: usize,
    /// Whether this candidate is the baseline / default schedule.
    #[serde(default)]
    pub is_default: bool,
    /// Originating [`laminar_core::dsl::KernelTactic::id`].
    pub tactic_id: String,
    /// Originating optimization rationale.
    pub rationale: String,
    /// Emitted CUDA entry symbol.
    pub entry_symbol: String,
    /// Concrete tune parameter assignment.
    pub tune_params: BTreeMap<String, TuneValue>,
    /// Launch grid `[x, y, z]`.
    #[serde(default)]
    pub launch_grid: [u32; 3],
    /// Launch block `[x, y, z]`.
    #[serde(default)]
    pub launch_block: [u32; 3],
    /// Dynamic shared memory bytes requested at launch.
    #[serde(default)]
    pub dynamic_smem_bytes: usize,
    /// Compiler backend that produced the PTX (`nvrtc`, `nvcc`, or `cache_hit`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ptx_compiler: Option<PtxCompilerKind>,
    /// Exact `ptxas` register / SMEM / spill metrics.
    pub ptxas: PtxasStats,
    /// Full PTX + SASS static audit verdict (`None` if compilation failed before PTX/CUBIN).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audit: Option<CombinedAuditReport>,
    /// Analytical latency prediction in microseconds.
    pub predicted_us: f64,
    /// Empirical GPU latency in microseconds (`None` in compile-only mode or if rejected).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub measured_us: Option<f64>,
    /// Signed analytical prediction error `(predicted - measured) / measured * 100`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prediction_error_pct: Option<f64>,
    /// Achieved effective memory bandwidth in GB/s.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub achieved_bw_gbs: Option<f64>,
    /// Achieved effective compute throughput in TFLOP/s.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub achieved_tflops: Option<f64>,
    /// Empirical speedup vs the baseline/default schedule (`default_us / measured_us`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speedup_vs_default: Option<f64>,
    /// Automatic numerical parity + edge-case verification report against the baseline oracle.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parity: Option<ParityReport>,
    /// Rejection reason when compilation, PTX/SASS audit, parity, or GPU launch failed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rejected_reason: Option<String>,
}

/// Full TensorRT-style multi-tactic selection report produced by [`autotune_contract`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TacticTuneReport {
    /// Logical [`KernelContract::name`].
    pub contract_name: String,
    /// Stable contract SHA-256 fingerprint used for timing-cache keying.
    pub contract_fingerprint: String,
    /// Target preset ID (e.g. `"rtx4090"`, `"rtx5090"`).
    pub target_id: String,
    /// Target architecture string (e.g. `"cuda-sm89"`).
    pub target_arch: String,
    /// `true` if loaded directly from the persistent tactic timing cache without re-running GPU timing.
    pub cache_hit: bool,
    /// `true` if latencies were empirically timed on a live CUDA GPU.
    pub empirical: bool,
    /// All evaluated tactic candidates sorted best-first (rejected candidates last).
    pub candidates: Vec<TacticCandidateResult>,
    /// Winning tactic identifier (`None` if every candidate failed audit/compilation).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub best_tactic_id: Option<String>,
    /// Winning [`ScheduleOverride`] ready for recipe export.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub best_override: Option<ScheduleOverride>,
}

impl TacticTuneReport {
    /// Converts the winning tactic candidate into a [`RecipeEntry`] suitable for `--recipe`
    /// overrides and persistent [`RecipeSet`] caching.
    #[must_use]
    pub fn to_recipe_entry(&self, op_kind: RecipeOpKind, priority: i32) -> Option<RecipeEntry> {
        let best = self
            .candidates
            .iter()
            .find(|c| c.rejected_reason.is_none())?;
        let sched = self.best_override.clone()?;
        let notes = match (best.measured_us, best.achieved_bw_gbs) {
            (Some(us), Some(bw)) => format!(
                "laminar tactic-race [{}] on {}: {:.2} us ({:.1} GB/s, {} regs, {}B smem, 0 spills, pred {:.2} us)",
                best.tactic_id,
                self.target_id,
                us,
                bw,
                best.ptxas.registers,
                best.ptxas.smem_bytes,
                best.predicted_us
            ),
            _ => format!(
                "laminar tactic-audit [{}] on {}: {} regs, {}B smem, 0 spills, pred {:.2} us",
                best.tactic_id,
                self.target_id,
                best.ptxas.registers,
                best.ptxas.smem_bytes,
                best.predicted_us
            ),
        };
        Some(RecipeEntry {
            id: format!("tactic-{}-{}", self.target_id, self.contract_name),
            priority,
            match_rule: RecipeMatch {
                target_id: Some(self.target_id.clone()),
                arch: None,
                kernel_name: Some(self.contract_name.clone()),
                op: Some(op_kind),
                weight_enc: None,
                shape: None,
            },
            schedule: sched,
            notes,
        })
    }

    /// Wraps [`Self::to_recipe_entry`] inside a ready-to-serialize [`RecipeSet`].
    #[must_use]
    pub fn to_recipe_set(&self, op_kind: RecipeOpKind, priority: i32) -> RecipeSet {
        RecipeSet {
            schema_version: 1,
            recipes: self
                .to_recipe_entry(op_kind, priority)
                .into_iter()
                .collect(),
        }
    }

    /// Formats a concise CLI summary comparing competing tactics, PTX/SASS audit status, and speed.
    #[must_use]
    pub fn format_summary(&self) -> String {
        let mut out = String::new();
        let mode = if self.cache_hit {
            "tactic cache hit"
        } else if self.empirical {
            "empirical JIT+audit"
        } else {
            "compile+audit"
        };
        let _ = writeln!(
            out,
            "Tactic Autotune ({mode}): {} @ {} [{}] (fp={})",
            self.contract_name,
            self.target_id,
            self.target_arch,
            &self.contract_fingerprint[..12.min(self.contract_fingerprint.len())]
        );
        let _ = writeln!(
            out,
            "  {:>4}  {:<22}  {:>9}  {:>9}  {:>8}  {:>4}  {:>6}  {:>5}  audit/params",
            "rank", "tactic", "meas_us", "pred_us", "bw_GB/s", "regs", "smemB", "audit"
        );
        let _ = writeln!(out, "  {}", "-".repeat(108));
        for c in &self.candidates {
            let rank_s = if c.rank > 0 {
                format!("{:>4}", c.rank)
            } else {
                " REJ".to_owned()
            };
            let meas_s = c
                .measured_us
                .map_or_else(|| "      -  ".to_owned(), |v| format!("{v:>9.2}"));
            let bw_s = c
                .achieved_bw_gbs
                .map_or_else(|| "      - ".to_owned(), |v| format!("{v:>8.1}"));
            let audit_s = match &c.audit {
                Some(a) if a.passed => " PASS",
                Some(_) => " FAIL",
                None if c.rejected_reason.is_none() && c.rank > 0 => " PASS",
                None => "  ERR",
            };
            let mut note = format_params(&c.tune_params);
            if let Some(reason) = &c.rejected_reason {
                let _ = write!(note, " | {reason}");
            }
            let _ = writeln!(
                out,
                "  {rank_s}  {:<22}  {meas_s}  {:>9.2}  {bw_s}  {:>4}  {:>6}  {audit_s}  {note}",
                c.tactic_id, c.predicted_us, c.ptxas.registers, c.ptxas.smem_bytes
            );
        }
        out
    }
}

pub(crate) fn select_and_order_candidates(
    expanded: &mut Vec<ResolvedTacticCandidate>,
    top_k: usize,
) {
    // Always preserve the baseline/default candidate across top-K truncation and place it at
    // index 0 so `GpuParityOracle` captures the baseline schedule as reference oracle.
    let default_idx = expanded
        .iter()
        .position(|c| c.tactic_id == "default" || c.tactic_id == "baseline")
        .or_else(|| expanded.iter().position(|c| c.is_tactic_default));
    let mut selected = Vec::with_capacity(expanded.len());
    if let Some(idx) = default_idx {
        selected.push(expanded.remove(idx));
    }
    if top_k == 0 || selected.len() + expanded.len() <= top_k {
        selected.append(expanded);
        *expanded = selected;
        return;
    }

    // Ensure every distinct optimization tactic gets at least its top analytically ranked
    // representative in the race before filling remaining slots by predicted latency.
    let mut seen_tactics = std::collections::BTreeSet::new();
    if let Some(first) = selected.first() {
        seen_tactics.insert(first.tactic_id.clone());
    }
    let mut deferred = Vec::with_capacity(expanded.len());
    for cand in expanded.drain(..) {
        if selected.len() < top_k && seen_tactics.insert(cand.tactic_id.clone()) {
            selected.push(cand);
        } else {
            deferred.push(cand);
        }
    }
    for cand in deferred {
        if selected.len() >= top_k {
            break;
        }
        selected.push(cand);
    }
    *expanded = selected;
}

pub(crate) fn estimate_scratch_buf_bytes(
    baseline: &KernelProgram,
    base_est: &laminar_core::cost_model::CostEstimate,
) -> usize {
    let total_bytes = base_est.bytes_read.saturating_add(base_est.bytes_written);
    let custom_min_bytes = match &baseline.body {
        KernelBody::Custom(c)
            if c.dim_params
                .iter()
                .any(|d| d.name.eq_ignore_ascii_case("V") && d.default >= Some(100_000)) =>
        {
            560 * 1024 * 1024
        }
        KernelBody::Custom(_) => 64 * 1024 * 1024,
        _ => 4 * 1024 * 1024,
    };
    (total_bytes as usize)
        .max(custom_min_bytes)
        .clamp(4 * 1024 * 1024, 600 * 1024 * 1024)
}

/// Races all applicable optimization tactics in `contract` through:
/// 1. Persistent tactic timing cache lookup (`<cache>/tactics/<key>.json`).
/// 2. Target constraint pruning & `TuneSpace` expansion (baseline-first for parity oracle).
/// 3. Two-stage JIT PTX (`libnvrtc.so` -> `nvcc --ptx`) + CUBIN (`ptxas`) compilation.
/// 4. Hard **PTX + SASS static audit gate** (zero spills, `LDL`/`STL`, register/SMEM caps, PDL safety).
/// 5. GPU parity verification + 5-round L2-flushed median timing + 1.5% deadband tie-break + cache persistence.
#[expect(
    clippy::too_many_lines,
    reason = "End-to-end tactic expansion, JIT PTX/CUBIN build, PTX+SASS audit gate, parity verification, GPU timing, and cache persistence."
)]
pub fn autotune_contract(
    mut rt: Option<&mut CudaRuntime>,
    cache: &KernelCache,
    contract: &KernelContract,
    target: &TargetSpec,
    cfg: &AutotuneConfig,
) -> anyhow::Result<TacticTuneReport> {
    ensure!(
        target.arch.is_cuda(),
        "autotune_contract currently requires a CUDA target, got {}",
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

    // Prepare reusable VRAM scratch buffers when timing live on GPU (sized for up to 248K LM heads).
    let mut allocs: Vec<CuDevicePtr> = Vec::new();
    let l2_flush_ptr = if let Some(cuda_rt) = rt.as_deref()
        && cfg.l2_flush_bytes > 0
    {
        cuda_rt.alloc(cfg.l2_flush_bytes).unwrap_or(0)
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
        GpuParityOracle::new(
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

        let artifacts = match compile_cuda_jit_pipeline(
            cache,
            &emitted.source,
            target.arch,
            cand.program.schedule.occupancy.max_registers,
            &[],
        ) {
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
                        rejected_reason: Some(format!("JIT compile failed: {err}")),
                    },
                    cand.program,
                ));
                continue;
            }
        };

        // Run full PTX + SASS static auditor against contract requirements.
        let mut policy =
            AuditPolicy::from_requirements(&contract.requirements, cand.read_only_params);
        policy.register_program(&cand.program);
        if !cfg.reject_spills {
            policy.max_spill_bytes = u32::MAX;
            policy.max_stack_frame_bytes = u32::MAX;
            policy.forbid_local_mem_ops = false;
        }
        let audit_rep = audit_compiled_kernel(
            Some(&artifacts.ptx_source),
            Some(&artifacts.cubin_path),
            Some(&emitted.source),
            Some(artifacts.ptxas),
            &policy,
        );
        if !audit_rep.passed {
            let reason = audit_rep
                .rejection_summary()
                .unwrap_or_else(|| "audit failed".to_owned());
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
                    ptx_compiler: Some(artifacts.ptx_compiler),
                    ptxas: artifacts.ptxas,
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

        // If a live CUDA runtime is attached, verify parity and time the audited cubin on GPU.
        if let Some(cuda_rt) = rt.as_deref_mut() {
            let parsed_params = parse_cuda_kernel_params(&emitted.source, &emitted.entry_symbol)
                .with_context(|| format!("parsing CUDA ABI for `{}`", emitted.entry_symbol))?;
            let ptr_count = parsed_params
                .iter()
                .filter(|p| p.kind == ParsedParamKind::Pointer)
                .count();
            while allocs.len() < ptr_count {
                match cuda_rt.alloc(per_buf_bytes) {
                    Ok(ptr) => {
                        cuda_rt.memset_zero(ptr, per_buf_bytes)?;
                        allocs.push(ptr);
                    }
                    Err(err) => {
                        if l2_flush_ptr != 0 {
                            // SAFETY: Freeing device buffers after allocation error.
                            unsafe {
                                let _ = cuda_rt.free(l2_flush_ptr);
                            }
                        }
                        for p in allocs {
                            // SAFETY: Freeing device buffers after allocation error.
                            unsafe {
                                let _ = cuda_rt.free(p);
                            }
                        }
                        return Err(err);
                    }
                }
            }
            let func = match cuda_rt.load_cubin_symbol(&artifacts.cubin_path, &emitted.entry_symbol)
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
                            ptx_compiler: Some(artifacts.ptx_compiler),
                            ptxas: artifacts.ptxas,
                            audit: Some(audit_rep),
                            predicted_us: cand.predicted_us,
                            measured_us: None,
                            prediction_error_pct: None,
                            achieved_bw_gbs: None,
                            achieved_tflops: None,
                            speedup_vs_default: None,
                            parity: None,
                            rejected_reason: Some(format!("cubin load failed: {err}")),
                        },
                        cand.program,
                    ));
                    continue;
                }
            };

            let mut ptr_vals: Vec<CuDevicePtr> = Vec::with_capacity(ptr_count);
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
            if matches!(
                cand.program.schedule.reduce_scope,
                laminar_core::dsl::ReduceScope::Cluster { size } if size > 8
            ) {
                // SAFETY: `func` is a live `CUfunction` loaded for this candidate.
                let _ = unsafe { cuda_rt.set_non_portable_cluster_allowed(func) };
            }

            // Automatic numerical parity + edge-case verification against the baseline tactic oracle.
            let parity_res = if let Some(oracle) = parity_oracle.as_mut() {
                // SAFETY: `kernel_params` matches the parsed CUDA signature and all pointers are live.
                match unsafe {
                    oracle.verify_candidate(
                        cuda_rt,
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
                                ptx_compiler: Some(artifacts.ptx_compiler),
                                ptxas: artifacts.ptxas,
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
                                ptx_compiler: Some(artifacts.ptx_compiler),
                                ptxas: artifacts.ptxas,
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

            // SAFETY: `kernel_params` matches the parsed CUDA signature and all pointers are live.
            let timed = unsafe {
                cuda_rt.time_kernel_median_us(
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
                            ptx_compiler: Some(artifacts.ptx_compiler),
                            ptxas: artifacts.ptxas,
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
                            ptx_compiler: Some(artifacts.ptx_compiler),
                            ptxas: artifacts.ptxas,
                            audit: Some(audit_rep),
                            predicted_us: cand.predicted_us,
                            measured_us: None,
                            prediction_error_pct: None,
                            achieved_bw_gbs: None,
                            achieved_tflops: None,
                            speedup_vs_default: None,
                            parity: parity_res,
                            rejected_reason: Some(format!("GPU launch failed: {err}")),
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
                    ptx_compiler: Some(artifacts.ptx_compiler),
                    ptxas: artifacts.ptxas,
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

    if let Some(cuda_rt) = rt {
        let _ = cuda_rt.sync();
        if l2_flush_ptr != 0 {
            // SAFETY: All launches have synchronized.
            unsafe {
                let _ = cuda_rt.free(l2_flush_ptr);
            }
        }
        for ptr in allocs {
            // SAFETY: All launches have synchronized.
            unsafe {
                let _ = cuda_rt.free(ptr);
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

#[cfg(test)]
mod tests {
    use super::*;
    use laminar_core::dsl::{KernelBuilder, QuantEncoding, TargetArch};

    #[test]
    fn parse_ptxas_stats_extracts_registers_smem_and_spills() {
        let clean = r"
ptxas info    : 0 bytes gmem
ptxas info    : Compiling entry function 'qwen4_gemm_int8' for 'sm_89'
ptxas info    : Function properties for qwen4_gemm_int8
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 62 registers, 18432 bytes smem, 392 bytes cmem[0]
";
        let st = crate::cuda::parse_ptxas_stats(clean);
        assert_eq!(st.registers, 62);
        assert_eq!(st.smem_bytes, 18_432);
        assert_eq!(st.stack_frame_bytes, 0);
        assert!(!st.has_spills());

        let spilled = "    112 bytes stack frame, 96 bytes spill stores, 104 bytes spill loads\nptxas info : Used 128 registers, 2048 bytes smem";
        let st2 = crate::cuda::parse_ptxas_stats(spilled);
        assert_eq!(st2.registers, 128);
        assert_eq!(st2.stack_frame_bytes, 112);
        assert_eq!(st2.spill_stores_bytes, 96);
        assert_eq!(st2.spill_loads_bytes, 104);
        assert!(st2.has_spills());
    }

    #[test]
    fn parse_cuda_kernel_params_handles_emitted_gemv_and_gemm_signatures() {
        let gemv = KernelBuilder::quant_gemv("test_gemv", 2048, 2048, QuantEncoding::Nvfp4)
            .no_pdl()
            .build()
            .adapted_for(TargetArch::CudaSm89);
        let emitted = gemv.emit(TargetArch::CudaSm89).expect("emit gemv");
        let params = parse_cuda_kernel_params(&emitted.source, &emitted.entry_symbol)
            .expect("parse gemv params");
        assert!(params.iter().any(|p| p.kind == ParsedParamKind::Pointer));
        assert!(
            params
                .iter()
                .any(|p| p.name == "M" && p.kind == ParsedParamKind::Int32)
        );
        assert!(
            params
                .iter()
                .any(|p| p.name == "K" && p.kind == ParsedParamKind::Int32)
        );
    }

    #[test]
    fn autotune_report_exports_valid_recipe_set_json() {
        let prog = KernelBuilder::quant_gemv("q4_nvfp4", 4096, 2048, QuantEncoding::Nvfp4)
            .rows_per_warp(4)
            .occupancy(4, 64, 0)
            .no_pdl()
            .build();
        let report = AutotuneReport {
            kernel_name: prog.name.clone(),
            entry_symbol: prog.name.clone(),
            target_id: "rtx4090".to_owned(),
            target_arch: "cuda-sm89".to_owned(),
            op_kind: RecipeOpKind::QuantGemv,
            weight_enc: "nvfp4".to_owned(),
            cache_hit: false,
            empirical: true,
            candidates: vec![AutotuneCandidateResult {
                rank: 1,
                is_default: false,
                params: BTreeMap::from([("min_blocks".to_owned(), TuneValue::Int(4))]),
                launch_grid: [256, 1, 1],
                launch_block: [128, 1, 1],
                dynamic_smem_bytes: 4096,
                ptx_compiler: Some(PtxCompilerKind::Nvrtc),
                ptxas: PtxasStats {
                    registers: 58,
                    smem_bytes: 4096,
                    ..PtxasStats::default()
                },
                audit: None,
                predicted_us: 6.2,
                measured_us: Some(6.05),
                prediction_error_pct: Some(2.5),
                achieved_bw_gbs: Some(782.0),
                achieved_tflops: Some(2.77),
                speedup_vs_default: Some(1.14),
                parity: None,
                rejected_reason: None,
            }],
            best_override: Some(schedule_override_from_program(&prog)),
        };
        let recipe_set = report.to_recipe_set(1000);
        assert_eq!(recipe_set.recipes.len(), 1);
        let json = serde_json::to_string_pretty(&recipe_set).expect("serialize RecipeSet");
        let parsed: RecipeSet = serde_json::from_str(&json).expect("deserialize RecipeSet");
        assert_eq!(parsed.recipes[0].id, "autotune-rtx4090-q4_nvfp4");
        assert_eq!(parsed.recipes[0].schedule.min_blocks_per_sm, Some(4));
        assert!(report.format_summary().contains("782.0"));
    }

    #[test]
    fn contract_from_program_preserves_default_baseline_first_and_projects_report() {
        let target = TargetSpec::from_preset("rtx4090").expect("rtx4090");
        let prog = KernelBuilder::quant_gemv("q4_down_nvfp4", 512, 2048, QuantEncoding::Nvfp4)
            .threads(128)
            .rows_per_warp(4)
            .split_k(1)
            .no_pdl()
            .build();
        let cfg = AutotuneConfig {
            top_k: 4,
            reject_spills: true,
            ..AutotuneConfig::default()
        };
        let contract = contract_from_program(&prog, &target, &cfg);
        assert!(
            contract.tactics.iter().any(|t| t.id == "default"),
            "contract must include adapted default baseline tactic"
        );
        assert_eq!(contract.requirements.max_spill_bytes, 0);
        assert!(contract.requirements.forbid_local_mem_ops);

        let mut expanded = contract
            .expand_for_target(&target, cfg.cost_context, 64)
            .expect("expand contract");
        select_and_order_candidates(&mut expanded, cfg.top_k);
        assert!(expanded.len() <= cfg.top_k);
        assert_eq!(
            expanded[0].tactic_id, "default",
            "baseline tactic must always be placed at index 0 to seed GpuParityOracle"
        );

        // Verify split_k > 1 QuantGemv without SplitKAtomicAdd is treated as overwrite (poisoned),
        // whereas explicit SplitKAtomicAdd / WeightedScatterAdd are recognized as accumulating.
        let sk2_overwrite = KernelBuilder::quant_gemv("sk2_ow", 512, 2048, QuantEncoding::Nvfp4)
            .split_k(2)
            .build();
        assert!(!program_accumulates_into_output(&sk2_overwrite));

        let sk2_atomic = KernelBuilder::quant_gemv("sk2_at", 512, 2048, QuantEncoding::Nvfp4)
            .split_k(2)
            .epilogue(laminar_core::dsl::EpilogueOp::SplitKAtomicAdd)
            .build();
        assert!(program_accumulates_into_output(&sk2_atomic));

        // Verify TacticTuneReport -> AutotuneReport projection preserves cache_hit, audit, speedup.
        let tactic_rep = TacticTuneReport {
            contract_name: prog.name.clone(),
            contract_fingerprint: contract.fingerprint(),
            target_id: target.id.clone(),
            target_arch: target.arch.as_str().to_owned(),
            cache_hit: true,
            empirical: true,
            candidates: vec![TacticCandidateResult {
                rank: 1,
                is_default: true,
                tactic_id: "default".to_owned(),
                rationale: "baseline".to_owned(),
                entry_symbol: prog.name.clone(),
                tune_params: BTreeMap::new(),
                launch_grid: [32, 1, 1],
                launch_block: [128, 1, 1],
                dynamic_smem_bytes: 4096,
                ptx_compiler: Some(PtxCompilerKind::Nvrtc),
                ptxas: PtxasStats {
                    registers: 48,
                    smem_bytes: 4096,
                    ..PtxasStats::default()
                },
                audit: None,
                predicted_us: 4.5,
                measured_us: Some(4.4),
                prediction_error_pct: Some(2.27),
                achieved_bw_gbs: Some(710.0),
                achieved_tflops: Some(1.9),
                speedup_vs_default: Some(1.0),
                parity: None,
                rejected_reason: None,
            }],
            best_tactic_id: Some("default".to_owned()),
            best_override: Some(schedule_override_from_program(&prog)),
        };
        let projected = autotune_report_from_tactic(&prog, tactic_rep);
        assert!(projected.cache_hit);
        assert!(projected.empirical);
        assert_eq!(projected.candidates.len(), 1);
        assert_eq!(
            projected.candidates[0].ptx_compiler,
            Some(PtxCompilerKind::Nvrtc)
        );
        assert_eq!(projected.candidates[0].speedup_vs_default, Some(1.0));
        assert!(projected.format_summary().contains("tactic cache hit"));
    }
}
