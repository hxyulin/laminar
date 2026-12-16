//! Declarative kernel contracts ([`KernelContract`]), hard compiler/hardware requirements
//! ([`KernelRequirements`]), and multi-strategy optimization tactics ([`KernelTactic`]).
//!
//! Enables a TensorRT-style tactic selection workflow authored directly in Rust:
//! 1. Declare the semantic kernel and hard invariants (zero spills, register cap, SMEM cap,
//!    minimum SM occupancy, PDL safety, read-only pointer roles).
//! 2. Attach multiple distinct optimization ideas / implementations ([`KernelTactic`]), each
//!    with its own schedule, [`TuneSpace`], target constraints, or inline PTX/CUDA kernel.
//! 3. Expand all legal tactics for a [`TargetSpec`], JIT-compile to PTX/CUBIN, gate every
//!    candidate through the PTX + SASS auditor, empirically benchmark survivors, and persist
//!    the winning tactic in the timing/recipe cache.

use std::collections::{BTreeMap, BTreeSet};

use anyhow::ensure;
use serde::{Deserialize, Serialize};

use crate::{
    cost_model::{CostContext, apply_tune_point, estimate_kernel_cost_with_context},
    dsl::{KernelBuilder, KernelProgram, TuneConstraint, TuneExpr, TuneValue, sha256_hex},
    lang::format_lam_file,
    target::TargetSpec,
};

/// Hard correctness, resource, and microarchitectural requirements enforced on every
/// candidate tactic before it is allowed to compete in empirical autotuning.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct KernelRequirements {
    /// Maximum allowed `ptxas` register spill bytes (`spill_stores + spill_loads`). Default: `0`.
    pub max_spill_bytes: u32,
    /// Maximum allowed `ptxas` / ELF local stack frame bytes. Default: `0`.
    pub max_stack_frame_bytes: u32,
    /// Reject any kernel whose disassembled SASS contains `LDL` or `STL` instructions. Default: `true`.
    pub forbid_local_mem_ops: bool,
    /// Optional upper bound on per-thread 32-bit registers (`None` = unconstrained).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_registers: Option<u32>,
    /// Minimum resident blocks per SM (propagated to `__launch_bounds__` when supported).
    pub min_blocks_per_sm: u32,
    /// Optional upper bound on total static + dynamic shared memory bytes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_smem_bytes: Option<usize>,
    /// Require the PTX + SASS PDL auditor to pass (no pre-`ACQBULK` mutable reads, no `.CONSTANT`
    /// non-coherent reads of mutable activations) whenever the target supports PDL or the kernel
    /// contains a `griddepcontrol.wait` / `ACQBULK`.
    pub require_pdl_safe: bool,
    /// Explicit additional parameter names guaranteed read-only across the forward pass
    /// (unioned automatically with [`crate::dsl::ArgRole::ReadOnlyWeight`] arguments).
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub extra_read_only_params: BTreeSet<String>,
    /// Optional contract-wide target constraints (`where target.native_fp4_mma == true`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub target_constraints: Vec<TuneConstraint>,
}

impl Default for KernelRequirements {
    fn default() -> Self {
        Self {
            max_spill_bytes: 0,
            max_stack_frame_bytes: 0,
            forbid_local_mem_ops: true,
            max_registers: None,
            min_blocks_per_sm: 1,
            max_smem_bytes: None,
            require_pdl_safe: true,
            extra_read_only_params: BTreeSet::new(),
            target_constraints: Vec::new(),
        }
    }
}

/// One candidate optimization strategy / implementation for a [`KernelContract`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct KernelTactic {
    /// Short stable tactic identifier (e.g. `"warp_rows4_preload1"`, `"splitk_dp4a"`).
    pub id: String,
    /// Human-readable description of the optimization idea.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub rationale: String,
    /// Concrete kernel program (structured body or `Custom` inline PTX/CUDA, optionally with a `TuneSpace`).
    pub program: KernelProgram,
    /// Tactic-specific applicability guards (e.g., `target.pdl_overlap == true` or `target.native_fp4_mma == true`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub constraints: Vec<TuneConstraint>,
    /// Optional fixed tune-parameter assignment metadata (populated for pre-expanded tactics).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub default_params: BTreeMap<String, TuneValue>,
}

/// A single concrete, target-adapted candidate produced by expanding a [`KernelContract`]
/// over all applicable [`KernelTactic`]s and their [`crate::dsl::TuneSpace`] grids.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ResolvedTacticCandidate {
    /// Originating [`KernelTactic::id`].
    pub tactic_id: String,
    /// Originating tactic rationale.
    pub rationale: String,
    /// Whether this point is the base (un-swept) schedule of its tactic.
    pub is_tactic_default: bool,
    /// Concrete tune parameter assignment applied to this candidate.
    pub tune_params: BTreeMap<String, TuneValue>,
    /// Target-adapted [`KernelProgram`] ready for codegen & JIT compilation.
    pub program: KernelProgram,
    /// Read-only parameter names inferred from `program.args()` unioned with contract requirements.
    pub read_only_params: BTreeSet<String>,
    /// Analytical latency prediction in microseconds for initial top-K pruning.
    pub predicted_us: f64,
}

/// Declarative kernel contract pairing hard [`KernelRequirements`] with a set of competing
/// optimization [`KernelTactic`]s for automatic JIT compilation, auditing, and timing selection.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct KernelContract {
    /// Logical contract / operation name (used as cache & recipe key).
    pub name: String,
    /// Optional documentation describing the mathematical operation.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub description: String,
    /// Baseline kernel definition from which schedule-variant tactics can be derived.
    pub baseline: KernelProgram,
    /// Hard compiler, spill, register, occupancy, and PDL safety requirements.
    pub requirements: KernelRequirements,
    /// Candidate optimization strategies to race during autotuning.
    pub tactics: Vec<KernelTactic>,
}

impl KernelContract {
    /// Creates a new [`KernelContract`] from a baseline [`KernelBuilder`].
    #[must_use]
    pub fn new(name: impl Into<String>, baseline: KernelBuilder) -> Self {
        Self::from_program(name, baseline.build())
    }

    /// Creates a new [`KernelContract`] from an existing [`KernelProgram`].
    #[must_use]
    pub fn from_program(name: impl Into<String>, baseline: KernelProgram) -> Self {
        Self {
            name: name.into(),
            description: baseline.description.clone(),
            baseline,
            requirements: KernelRequirements::default(),
            tactics: Vec::new(),
        }
    }

    /// Sets human-readable contract documentation.
    #[must_use]
    pub fn description(mut self, desc: impl Into<String>) -> Self {
        self.description = desc.into();
        self
    }

    /// Enforces zero register spills, zero stack frame bytes, and zero SASS `LDL`/`STL` ops.
    #[must_use]
    pub const fn require_zero_spills(mut self) -> Self {
        self.requirements.max_spill_bytes = 0;
        self.requirements.max_stack_frame_bytes = 0;
        self.requirements.forbid_local_mem_ops = true;
        self
    }

    /// Sets custom spill & stack-frame byte ceilings.
    #[must_use]
    pub const fn require_max_spills(
        mut self,
        max_spill_bytes: u32,
        max_stack_frame_bytes: u32,
    ) -> Self {
        self.requirements.max_spill_bytes = max_spill_bytes;
        self.requirements.max_stack_frame_bytes = max_stack_frame_bytes;
        self.requirements.forbid_local_mem_ops = max_spill_bytes == 0 && max_stack_frame_bytes == 0;
        self
    }

    /// Sets an upper bound on allocated per-thread registers.
    #[must_use]
    pub const fn require_max_registers(mut self, max_registers: u32) -> Self {
        self.requirements.max_registers = Some(max_registers);
        self
    }

    /// Sets a minimum resident CTA count per SM.
    #[must_use]
    pub const fn require_min_blocks_per_sm(mut self, min_blocks: u32) -> Self {
        self.requirements.min_blocks_per_sm = min_blocks;
        self
    }

    /// Sets an upper bound on total shared memory bytes per CTA.
    #[must_use]
    pub const fn require_max_smem_bytes(mut self, max_smem_bytes: usize) -> Self {
        self.requirements.max_smem_bytes = Some(max_smem_bytes);
        self
    }

    /// Enables or disables mandatory PTX + SASS PDL dataflow safety auditing.
    #[must_use]
    pub const fn require_pdl_safe(mut self, required: bool) -> Self {
        self.requirements.require_pdl_safe = required;
        self
    }

    /// Declares an additional parameter name as read-only for PDL auditing.
    #[must_use]
    pub fn read_only_param(mut self, name: impl Into<String>) -> Self {
        self.requirements.extra_read_only_params.insert(name.into());
        self
    }

    /// Adds a contract-wide hardware constraint (`where ...`).
    #[must_use]
    pub fn require_target_where(mut self, expr: TuneExpr) -> Self {
        self.requirements
            .target_constraints
            .push(TuneConstraint::new(expr));
        self
    }

    /// Adds an optimization tactic derived by transforming the baseline [`KernelBuilder`].
    #[must_use]
    pub fn tactic<F>(
        mut self,
        id: impl Into<String>,
        rationale: impl Into<String>,
        transform: F,
    ) -> Self
    where
        F: FnOnce(KernelBuilder) -> KernelBuilder,
    {
        let id_str = id.into();
        let mut prog = transform(KernelBuilder::from_program(self.baseline.clone())).build();
        if prog.name == self.baseline.name {
            prog.name = format!("{}__{id_str}", self.name);
        }
        self.tactics.push(KernelTactic {
            id: id_str,
            rationale: rationale.into(),
            program: prog,
            constraints: Vec::new(),
            default_params: BTreeMap::new(),
        });
        self
    }

    /// Adds a target-guarded optimization tactic derived from the baseline [`KernelBuilder`].
    #[must_use]
    pub fn tactic_when<F>(
        mut self,
        id: impl Into<String>,
        rationale: impl Into<String>,
        guard: TuneExpr,
        transform: F,
    ) -> Self
    where
        F: FnOnce(KernelBuilder) -> KernelBuilder,
    {
        let id_str = id.into();
        let mut prog = transform(KernelBuilder::from_program(self.baseline.clone())).build();
        if prog.name == self.baseline.name {
            prog.name = format!("{}__{id_str}", self.name);
        }
        self.tactics.push(KernelTactic {
            id: id_str,
            rationale: rationale.into(),
            program: prog,
            constraints: vec![TuneConstraint::new(guard)],
            default_params: BTreeMap::new(),
        });
        self
    }

    /// Adds an independent custom tactic implementation (e.g. a hand-crafted inline PTX/CUDA kernel).
    #[must_use]
    pub fn custom_tactic(
        mut self,
        id: impl Into<String>,
        rationale: impl Into<String>,
        builder: KernelBuilder,
        constraints: Vec<TuneConstraint>,
    ) -> Self {
        self.tactics.push(KernelTactic {
            id: id.into(),
            rationale: rationale.into(),
            program: builder.build(),
            constraints,
            default_params: BTreeMap::new(),
        });
        self
    }

    /// Adds a concrete pre-configured [`KernelProgram`] tactic with optional tune-parameter metadata.
    #[must_use]
    pub fn program_tactic(
        mut self,
        id: impl Into<String>,
        rationale: impl Into<String>,
        program: KernelProgram,
        default_params: BTreeMap<String, TuneValue>,
    ) -> Self {
        self.tactics.push(KernelTactic {
            id: id.into(),
            rationale: rationale.into(),
            program,
            constraints: Vec::new(),
            default_params,
        });
        self
    }

    /// Computes a stable SHA-256 fingerprint of this contract + requirements + tactics for
    /// persistent tactic timing caches.
    #[must_use]
    pub fn fingerprint(&self) -> String {
        let payload = serde_json::to_string(self).unwrap_or_else(|_| self.name.clone());
        sha256_hex(payload.as_bytes())
    }

    /// Collects all read-only parameter names for `program` by unioning `ArgRole::ReadOnlyWeight`
    /// arguments with `self.requirements.extra_read_only_params`.
    #[must_use]
    pub fn read_only_params_for(&self, program: &KernelProgram) -> BTreeSet<String> {
        let mut ro = self.requirements.extra_read_only_params.clone();
        ro.extend(program.read_only_param_names());
        ro
    }

    /// Exports the baseline and all tactics as a canonical `.lam` module source string.
    #[must_use]
    pub fn to_lam(&self) -> String {
        let mut progs = Vec::with_capacity(self.tactics.len().max(1));
        if self.tactics.is_empty() {
            progs.push(self.baseline.clone());
        } else {
            for t in &self.tactics {
                progs.push(t.program.clone());
            }
        }
        format_lam_file(&progs)
    }

    /// Expands all applicable tactics (or the baseline if no tactics were explicitly added)
    /// for `target`, pruning illegal schedules and sorting by ascending analytical latency.
    pub fn expand_for_target(
        &self,
        target: &TargetSpec,
        ctx: CostContext,
        max_points_per_tactic: usize,
    ) -> anyhow::Result<Vec<ResolvedTacticCandidate>> {
        // Check contract-wide hardware constraints first.
        for c in &self.requirements.target_constraints {
            let empty = BTreeMap::new();
            let passes = c.expr.eval(&empty, Some(target))?.as_bool().unwrap_or(true);
            ensure!(
                passes,
                "contract `{}` requirement `{}` is not satisfied by target `{}`",
                self.name,
                c.expr,
                target.id
            );
        }

        let effective_tactics: Vec<KernelTactic> = if self.tactics.is_empty() {
            vec![KernelTactic {
                id: "baseline".to_owned(),
                rationale: "baseline kernel schedule".to_owned(),
                program: self.baseline.clone(),
                constraints: Vec::new(),
                default_params: BTreeMap::new(),
            }]
        } else {
            self.tactics.clone()
        };

        let mut resolved = Vec::new();
        for tactic in &effective_tactics {
            // Skip tactics whose hardware guard doesn't hold on this target.
            let mut applicable = true;
            for c in &tactic.constraints {
                let empty = BTreeMap::new();
                if !c.expr.eval(&empty, Some(target))?.as_bool().unwrap_or(true) {
                    applicable = false;
                    break;
                }
            }
            if !applicable {
                continue;
            }

            let mut base_prog = tactic.program.clone();
            apply_requirements_to_program(&mut base_prog, &self.requirements, target);
            base_prog = base_prog.adapted_for(target.arch);

            // Always include the tactic's adapted default point if valid.
            let base_est = estimate_kernel_cost_with_context(&base_prog, target, ctx);
            if validate_against_requirements(
                &base_prog,
                &self.requirements,
                target,
                base_est.smem_bytes,
            ) {
                resolved.push(ResolvedTacticCandidate {
                    tactic_id: tactic.id.clone(),
                    rationale: tactic.rationale.clone(),
                    is_tactic_default: tactic.default_params.is_empty(),
                    tune_params: tactic.default_params.clone(),
                    read_only_params: self.read_only_params_for(&base_prog),
                    program: base_prog.clone(),
                    predicted_us: base_est.predicted_us,
                });
            }

            // Expand any declarative TuneSpace attached to this tactic.
            if let Some(space) = &base_prog.tune_space {
                let points = space.enumerate_valid(Some(target), max_points_per_tactic.max(1));
                for pt in points {
                    let mut cand = apply_tune_point(&base_prog, &pt, target);
                    apply_requirements_to_program(&mut cand, &self.requirements, target);
                    cand = cand.adapted_for(target.arch);
                    let est = estimate_kernel_cost_with_context(&cand, target, ctx);
                    if !validate_against_requirements(
                        &cand,
                        &self.requirements,
                        target,
                        est.smem_bytes,
                    ) {
                        continue;
                    }
                    // Deduplicate against the tactic's default schedule.
                    if cand.schedule == base_prog.schedule {
                        continue;
                    }
                    resolved.push(ResolvedTacticCandidate {
                        tactic_id: tactic.id.clone(),
                        rationale: tactic.rationale.clone(),
                        is_tactic_default: false,
                        tune_params: pt,
                        read_only_params: self.read_only_params_for(&cand),
                        program: cand,
                        predicted_us: est.predicted_us,
                    });
                }
            }
        }

        resolved.sort_by(|a, b| a.predicted_us.total_cmp(&b.predicted_us));
        Ok(resolved)
    }
}

fn apply_requirements_to_program(
    prog: &mut KernelProgram,
    req: &KernelRequirements,
    target: &TargetSpec,
) {
    if req.min_blocks_per_sm > prog.schedule.occupancy.min_blocks_per_sm {
        prog.schedule.occupancy.min_blocks_per_sm = req.min_blocks_per_sm;
    }
    if let Some(cap) = req.max_registers {
        prog.schedule.occupancy.max_registers = Some(
            prog.schedule
                .occupancy
                .max_registers
                .map_or(cap, |cur| cur.min(cap)),
        );
    }
    prog.schedule.occupancy.max_spills =
        prog.schedule.occupancy.max_spills.min(req.max_spill_bytes);
    if !target.pdl_overlap {
        prog.schedule.pdl.enabled = false;
    }
}

fn validate_against_requirements(
    prog: &KernelProgram,
    req: &KernelRequirements,
    target: &TargetSpec,
    est_smem_bytes: usize,
) -> bool {
    if prog.validate(target.arch).is_err() {
        return false;
    }
    if let Some(max_smem) = req.max_smem_bytes
        && est_smem_bytes > max_smem
    {
        return false;
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dsl::{LoadPolicy, PdlTrigger, QuantEncoding, TuneBinOp};

    #[test]
    fn kernel_contract_expands_and_prunes_tactics_across_targets() {
        let contract = KernelContract::new(
            "qwen4_down_int8",
            KernelBuilder::quant_gemv("qwen4_down_int8", 2048, 512, QuantEncoding::Int8),
        )
        .require_zero_spills()
        .require_max_registers(64)
        .require_min_blocks_per_sm(4)
        .require_pdl_safe(true)
        .tactic("warp_rows4", "4 rows/warp with L2 evict-first", |b| {
            b.threads(128)
                .rows_per_warp(4)
                .pipeline(2, 1)
                .load_policy(LoadPolicy::EvictFirstL2)
                .tune_int("preload", [0, 1, 2])
        })
        .tactic_when(
            "pdl_overlap",
            "Blackwell PDL overlap tactic",
            TuneExpr::binary(
                TuneBinOp::Eq,
                TuneExpr::target_prop("pdl_overlap"),
                TuneExpr::lit(TuneValue::Bool(true)),
            ),
            |b| {
                b.threads(128)
                    .rows_per_warp(4)
                    .pipeline(2, 1)
                    .pdl(PdlTrigger::BeforeEpilogue)
            },
        );

        let rtx4090 = TargetSpec::from_preset("rtx4090").expect("rtx4090");
        let cands_4090 = contract
            .expand_for_target(&rtx4090, CostContext::default(), 32)
            .expect("expand 4090");
        assert_ne!(cands_4090.len(), 0);
        assert!(
            cands_4090.iter().all(|c| c.tactic_id != "pdl_overlap"),
            "sm_89 must skip pdl_overlap tactic"
        );
        assert!(
            cands_4090
                .iter()
                .all(|c| c.program.schedule.occupancy.max_registers == Some(64))
        );
        // Weight & scale parameters should automatically be inferred as read-only for PDL audit.
        assert!(cands_4090[0].read_only_params.contains("weight"));

        let rtx5090 = TargetSpec::from_preset("rtx5090").expect("rtx5090");
        let cands_5090 = contract
            .expand_for_target(&rtx5090, CostContext::default(), 32)
            .expect("expand 5090");
        assert!(
            cands_5090.iter().any(|c| c.tactic_id == "pdl_overlap"),
            "sm_120a must include pdl_overlap tactic"
        );

        // Round-trip through canonical .lam text.
        let lam = contract.to_lam();
        let parsed = crate::lang::parse_lam(&lam).expect("contract .lam parses cleanly");
        assert_eq!(parsed.len(), 2);
    }
}
