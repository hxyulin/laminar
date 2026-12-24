//! Declarative kernel contracts ([`KernelContract`]), hard compiler/hardware requirements
//! ([`KernelRequirements`]), and multi-strategy optimization tactics ([`KernelTactic`]).
//!
//! Enables a TensorRT-style tactic selection workflow authored directly in Rust:
//! 1. Declare the semantic kernel and hard invariants (zero spills, register cap, SMEM cap,
//!    minimum SM occupancy, PDL safety, read-only pointer roles).
//! 2. Attach multiple distinct optimization ideas / implementations ([`KernelTactic`]), each
//!    with its own schedule, [`crate::dsl::TuneSpace`], target constraints, or inline PTX/CUDA kernel.
//! 3. Expand all legal tactics for a [`TargetSpec`], JIT-compile to PTX/CUBIN, gate every
//!    candidate through the PTX + SASS auditor, empirically benchmark survivors, and persist
//!    the winning tactic in the timing/recipe cache.

use std::collections::{BTreeMap, BTreeSet};

#[cfg(feature = "graph")]
use anyhow::ensure;
use serde::{Deserialize, Serialize};

#[cfg(feature = "graph")]
use crate::cost_model::{CostContext, apply_tune_point, estimate_kernel_cost_with_context};
use crate::{
    dsl::{
        ContractGeometry, KernelBody, KernelBuilder, KernelProgram, LoadPolicy, PdlTrigger,
        TargetArch, TuneConstraint, TuneExpr, TuneValue, sha256_hex,
    },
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

    /// Populates rich hardware-aware optimization tactics for [`KernelBody::ScalarKernel`] and
    /// [`KernelBody::Contract`] (as well as structured decode/GEMM kernels) tailored to `target`.
    ///
    /// Preserves any already-registered tactics and appends the auto-generated tactics so
    /// callers can either rely purely on automatic hardware tactic discovery or mix hand-crafted
    /// tactics with auto-generated sweeps.
    #[must_use]
    pub fn with_auto_tactics(mut self, target: &TargetSpec) -> Self {
        let generated = Self::auto_tactics_for(&self.baseline, target);
        let existing: BTreeSet<String> = self.tactics.iter().map(|t| t.id.clone()).collect();
        for t in generated {
            if !existing.contains(&t.id) {
                self.tactics.push(t);
            }
        }
        self
    }

    /// Synthesizes hardware-aware competing [`KernelTactic`]s for `baseline` on `target`.
    #[must_use]
    #[expect(
        clippy::too_many_lines,
        reason = "Builds rich hardware-aware ScalarKernel and Contract tactic families for CUDA and Metal."
    )]
    pub fn auto_tactics_for(baseline: &KernelProgram, target: &TargetSpec) -> Vec<KernelTactic> {
        let mut clean = baseline.adapted_for(target.arch);
        clean.tune_space = None;
        let mut out = vec![KernelTactic {
            id: "baseline".to_owned(),
            rationale: "adapted baseline schedule".to_owned(),
            program: clean.clone(),
            constraints: Vec::new(),
            default_params: BTreeMap::new(),
        }];

        match &baseline.body {
            KernelBody::ScalarKernel(_) | KernelBody::BlockKernel(_) => {
                if target.arch == TargetArch::Metal {
                    let vec16 = KernelBuilder::from_program(clean.clone())
                        .vec_bytes(16)
                        .tune_int("threads", [64, 128, 256])
                        .build();
                    out.push(KernelTactic {
                        id: "tile_metal_vec16".to_owned(),
                        rationale: "Metal 128-bit vectorized tile sweep (64/128/256 threads)"
                            .to_owned(),
                        program: vec16,
                        constraints: Vec::new(),
                        default_params: BTreeMap::new(),
                    });
                    let vec8 = KernelBuilder::from_program(clean.clone())
                        .vec_bytes(8)
                        .tune_int("threads", [64, 128, 256])
                        .build();
                    out.push(KernelTactic {
                        id: "tile_metal_vec8".to_owned(),
                        rationale: "Metal 64-bit low-register tile sweep (64/128/256 threads)"
                            .to_owned(),
                        program: vec8,
                        constraints: Vec::new(),
                        default_params: BTreeMap::new(),
                    });
                } else {
                    let vec16 = KernelBuilder::from_program(clean.clone())
                        .vec_bytes(16)
                        .tune_int("threads", [128, 256, 512])
                        .tune_int("min_blocks", [1, 2, 4])
                        .build();
                    out.push(KernelTactic {
                        id: "tile_vec16_sweep".to_owned(),
                        rationale: "CUDA 16-byte vectorized tile sweep (128/256/512 threads, min_blocks 1/2/4)".to_owned(),
                        program: vec16,
                        constraints: Vec::new(),
                        default_params: BTreeMap::new(),
                    });
                    let vec8 = KernelBuilder::from_program(clean.clone())
                        .vec_bytes(8)
                        .tune_int("threads", [128, 256])
                        .tune_int("min_blocks", [2, 4])
                        .build();
                    out.push(KernelTactic {
                        id: "tile_vec8_low_reg".to_owned(),
                        rationale: "CUDA 8-byte low-register tile sweep for higher SM occupancy"
                            .to_owned(),
                        program: vec8,
                        constraints: Vec::new(),
                        default_params: BTreeMap::new(),
                    });
                    if target.pdl_overlap {
                        let mut pdl_prog = KernelBuilder::from_program(clean.clone())
                            .vec_bytes(16)
                            .pdl(PdlTrigger::BeforeEpilogue)
                            .tune_int("threads", [128, 256])
                            .tune_int("min_blocks", [2, 4])
                            .tune_ident(
                                "pdl_trigger",
                                ["before_epilogue", "after_store", "early_stage_0"],
                            )
                            .build();
                        pdl_prog.schedule.pdl.wait_after_preload = false;
                        out.push(KernelTactic {
                            id: "tile_pdl_overlap".to_owned(),
                            rationale: "Hopper/Blackwell PDL overlap sweep (entry pdl_wait + trigger placement + launch_bounds)".to_owned(),
                            program: pdl_prog,
                            constraints: Vec::new(),
                            default_params: BTreeMap::new(),
                        });
                    }
                }
            }
            KernelBody::Contract(spec) => {
                let sweep_rpw = matches!(
                    spec.geometry,
                    ContractGeometry::DenseGemv { .. }
                        | ContractGeometry::GroupedMoeDownCombine { .. }
                );
                if target.arch == TargetArch::Metal {
                    let mut b = KernelBuilder::from_program(clean.clone())
                        .tune_int("threads", [64, 128, 256]);
                    if sweep_rpw {
                        b = b.tune_int("rows_per_warp", [1, 2, 4]);
                    }
                    out.push(KernelTactic {
                        id: "contract_metal_simd".to_owned(),
                        rationale:
                            "Apple Silicon simdgroup Contract sweep (threads x rows_per_warp)"
                                .to_owned(),
                        program: b.build(),
                        constraints: Vec::new(),
                        default_params: BTreeMap::new(),
                    });
                } else {
                    let mut evict = KernelBuilder::from_program(clean.clone())
                        .load_policy(LoadPolicy::EvictFirstL2)
                        .pipeline(2, 1)
                        .tune_int("threads", [64, 128, 256])
                        .tune_int("min_blocks", [2, 4, 6])
                        .tune_int("preload", [0, 1, 2]);
                    if sweep_rpw {
                        evict = evict.tune_int("rows_per_warp", [1, 2, 4]);
                    }
                    out.push(KernelTactic {
                        id: "contract_evict_l2".to_owned(),
                        rationale: "CUDA L2 evict-first streaming weight sweep (threads x rpw x preload x min_blocks)".to_owned(),
                        program: evict.build(),
                        constraints: Vec::new(),
                        default_params: BTreeMap::new(),
                    });

                    let mut cs = KernelBuilder::from_program(clean.clone())
                        .load_policy(LoadPolicy::StreamingCs)
                        .pipeline(2, 1)
                        .tune_int("threads", [128, 256])
                        .tune_int("min_blocks", [2, 4])
                        .tune_int("preload", [0, 1]);
                    if sweep_rpw {
                        cs = cs.tune_int("rows_per_warp", [1, 2, 4]);
                    }
                    out.push(KernelTactic {
                        id: "contract_streaming_cs".to_owned(),
                        rationale: "CUDA ld.global.cs streaming sweep for L1-bypassed weights"
                            .to_owned(),
                        program: cs.build(),
                        constraints: Vec::new(),
                        default_params: BTreeMap::new(),
                    });

                    let mut ca = KernelBuilder::from_program(clean.clone())
                        .load_policy(LoadPolicy::CachedCa)
                        .pipeline(2, 1)
                        .tune_int("threads", [128, 256])
                        .tune_int("min_blocks", [2, 4])
                        .tune_int("preload", [0, 1]);
                    if sweep_rpw {
                        ca = ca.tune_int("rows_per_warp", [1, 2]);
                    }
                    out.push(KernelTactic {
                        id: "contract_cached_ca".to_owned(),
                        rationale: "CUDA L1+L2 cached weight sweep for L2-resident small matrices"
                            .to_owned(),
                        program: ca.build(),
                        constraints: Vec::new(),
                        default_params: BTreeMap::new(),
                    });

                    if target.pdl_overlap {
                        let mut pdl = KernelBuilder::from_program(clean.clone())
                            .load_policy(LoadPolicy::EvictFirstL2)
                            .pipeline(2, 1)
                            .pdl(PdlTrigger::EarlyStage(0))
                            .tune_int("threads", [128, 256])
                            .tune_int("min_blocks", [2, 4, 6])
                            .tune_int("preload", [1, 2])
                            .tune_ident(
                                "pdl_trigger",
                                ["early_stage_0", "before_epilogue", "after_store"],
                            );
                        if sweep_rpw {
                            pdl = pdl.tune_int("rows_per_warp", [1, 2, 4]);
                        }
                        out.push(KernelTactic {
                            id: "contract_pdl_preload".to_owned(),
                            rationale:
                                "Hopper/Blackwell PDL preload-before-wait + trigger placement sweep"
                                    .to_owned(),
                            program: pdl.build(),
                            constraints: Vec::new(),
                            default_params: BTreeMap::new(),
                        });
                    }
                }
            }
            KernelBody::TiledGemmDesc(_) => {
                if target.arch == TargetArch::Metal {
                    let sg64 = KernelBuilder::from_program(clean.clone())
                        .tiles(64, 64, 32)
                        .tune_int("threads", [128, 256])
                        .build();
                    out.push(KernelTactic {
                        id: "gemm_metal_sg64".to_owned(),
                        rationale:
                            "Apple Silicon 64x64x32 simdgroup_matrix sweep (128/256 threads)"
                                .to_owned(),
                        program: sg64,
                        constraints: Vec::new(),
                        default_params: BTreeMap::new(),
                    });
                    let sg32 = KernelBuilder::from_program(clean.clone())
                        .tiles(32, 32, 16)
                        .tune_int("threads", [64, 128])
                        .build();
                    out.push(KernelTactic {
                        id: "gemm_metal_sg32".to_owned(),
                        rationale: "Apple Silicon 32x32x16 small-tile simdgroup_matrix sweep"
                            .to_owned(),
                        program: sg32,
                        constraints: Vec::new(),
                        default_params: BTreeMap::new(),
                    });
                } else {
                    let tc64 = KernelBuilder::from_program(clean.clone())
                        .tiles(64, 64, 32)
                        .pipeline(2, 0)
                        .tune_int("threads", [128, 256])
                        .tune_int("min_blocks", [1, 2])
                        .build();
                    out.push(KernelTactic {
                        id: "gemm_tc_64x64".to_owned(),
                        rationale: "CUDA 64x64x32 2-stage Tensor Core MMA sweep".to_owned(),
                        program: tc64,
                        constraints: Vec::new(),
                        default_params: BTreeMap::new(),
                    });
                    let tc64x128 = KernelBuilder::from_program(clean.clone())
                        .tiles(64, 128, 32)
                        .pipeline(2, 0)
                        .tune_int("threads", [256])
                        .tune_int("min_blocks", [1, 2])
                        .build();
                    out.push(KernelTactic {
                        id: "gemm_tc_64x128".to_owned(),
                        rationale: "CUDA 64x128x32 2-stage Tensor Core MMA sweep".to_owned(),
                        program: tc64x128,
                        constraints: Vec::new(),
                        default_params: BTreeMap::new(),
                    });
                    let tc128 = KernelBuilder::from_program(clean.clone())
                        .tiles(128, 128, 32)
                        .pipeline(2, 0)
                        .tune_int("threads", [256])
                        .tune_int("min_blocks", [1])
                        .build();
                    out.push(KernelTactic {
                        id: "gemm_tc_128x128".to_owned(),
                        rationale: "CUDA 128x128x32 2-stage Tensor Core MMA sweep".to_owned(),
                        program: tc128,
                        constraints: Vec::new(),
                        default_params: BTreeMap::new(),
                    });
                }
            }
            KernelBody::Scan(_) => {
                if target.arch == TargetArch::Metal {
                    let sweep = KernelBuilder::from_program(clean.clone())
                        .tune_int("threads", [64, 128, 256])
                        .build();
                    out.push(KernelTactic {
                        id: "scan_metal_threads".to_owned(),
                        rationale: "Apple Silicon scan threadgroup width sweep (64/128/256)"
                            .to_owned(),
                        program: sweep,
                        constraints: Vec::new(),
                        default_params: BTreeMap::new(),
                    });
                } else {
                    let occ = KernelBuilder::from_program(clean.clone())
                        .tune_int("threads", [128, 256, 512])
                        .tune_int("min_blocks", [0, 2, 4])
                        .build();
                    out.push(KernelTactic {
                        id: "scan_cuda_occ".to_owned(),
                        rationale: "CUDA scan thread-block x occupancy sweep (128/256/512 threads)"
                            .to_owned(),
                        program: occ,
                        constraints: Vec::new(),
                        default_params: BTreeMap::new(),
                    });
                    if target.pdl_overlap {
                        let pdl = KernelBuilder::from_program(clean.clone())
                            .pdl(PdlTrigger::EarlyStage(0))
                            .tune_int("threads", [128, 256])
                            .tune_int("min_blocks", [0, 2, 4])
                            .build();
                        out.push(KernelTactic {
                            id: "scan_cuda_pdl".to_owned(),
                            rationale: "Blackwell/Hopper PDL weight-preload scan sweep".to_owned(),
                            program: pdl,
                            constraints: Vec::new(),
                            default_params: BTreeMap::new(),
                        });
                    }
                }
            }
            _ => {}
        }
        out
    }

    /// Expands all applicable tactics (or the baseline if no tactics were explicitly added)
    /// for `target`, pruning illegal schedules and sorting by ascending analytical latency.
    #[cfg(feature = "graph")]
    #[expect(
        clippy::too_many_lines,
        reason = "Validates constraints, expands auto/manual tactics and TuneSpaces, deduplicates schedules, and ranks candidates."
    )]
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
            if matches!(
                self.baseline.body,
                KernelBody::ScalarKernel(_)
                    | KernelBody::BlockKernel(_)
                    | KernelBody::Contract(_)
                    | KernelBody::TiledGemmDesc(_)
                    | KernelBody::Scan(_)
            ) {
                let mut auto = Self::auto_tactics_for(&self.baseline, target);
                if self.baseline.tune_space.is_some() {
                    auto.insert(
                        1,
                        KernelTactic {
                            id: "declared_tune".to_owned(),
                            rationale: "user-declared tune space from .lam".to_owned(),
                            program: self.baseline.clone(),
                            constraints: Vec::new(),
                            default_params: BTreeMap::new(),
                        },
                    );
                }
                auto
            } else {
                vec![KernelTactic {
                    id: "baseline".to_owned(),
                    rationale: "baseline kernel schedule".to_owned(),
                    program: self.baseline.clone(),
                    constraints: Vec::new(),
                    default_params: BTreeMap::new(),
                }]
            }
        } else {
            self.tactics.clone()
        };

        let mut resolved: Vec<ResolvedTacticCandidate> = Vec::new();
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
            let is_dup_base = resolved.iter().any(|r| {
                r.program.schedule == base_prog.schedule && r.program.body == base_prog.body
            });
            if !is_dup_base
                && validate_against_requirements(
                    &base_prog,
                    &self.requirements,
                    target,
                    base_est.smem_bytes,
                )
            {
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
                    let est = estimate_kernel_cost_with_context(&cand, target, ctx);
                    if !validate_against_requirements(
                        &cand,
                        &self.requirements,
                        target,
                        est.smem_bytes,
                    ) {
                        continue;
                    }
                    // Deduplicate identical schedule+body pairs across tactics.
                    if resolved
                        .iter()
                        .any(|r| r.program.schedule == cand.schedule && r.program.body == cand.body)
                    {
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

#[cfg(feature = "graph")]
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

#[cfg(feature = "graph")]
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

#[cfg(all(test, feature = "graph"))]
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
        assert!(
            cands_4090[0].read_only_params.contains("w")
                || cands_4090[0].read_only_params.contains("weight")
        );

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

    #[test]
    fn auto_tactics_expand_and_prune_tile_program_and_contract_across_cuda_and_metal() {
        let tile_src = include_str!("../../../../stdlib/tile_descriptors.lam");
        let tile_progs = crate::lang::parse_lam(tile_src).expect("parse tile_descriptors.lam");
        let tile_rms = tile_progs
            .into_iter()
            .find(|p| p.name == "tile_qwen4_rms_norm_1p")
            .expect("tile_qwen4_rms_norm_1p");

        let contract_src = include_str!("../../../../stdlib/contract_descriptors.lam");
        let contract_progs =
            crate::lang::parse_lam(contract_src).expect("parse contract_descriptors.lam");
        let nvfp4_gemv = contract_progs
            .into_iter()
            .find(|p| p.name == "contract_qwen4_nvfp4_gemv_k2048")
            .expect("contract_qwen4_nvfp4_gemv_k2048");

        let rtx5090 = TargetSpec::from_preset("rtx5090").expect("rtx5090");
        let rtx4090 = TargetSpec::from_preset("rtx4090").expect("rtx4090");
        let m5_max = TargetSpec::from_preset("metal-m5-max").expect("metal-m5-max");

        let tile_contract = KernelContract::from_program(tile_rms.name.clone(), tile_rms)
            .require_zero_spills()
            .require_pdl_safe(true);
        let tile_5090 = tile_contract
            .expand_for_target(&rtx5090, CostContext::default(), 32)
            .expect("expand tile on 5090");
        let tile_4090 = tile_contract
            .expand_for_target(&rtx4090, CostContext::default(), 32)
            .expect("expand tile on 4090");
        let tile_m5 = tile_contract
            .expand_for_target(&m5_max, CostContext::default(), 32)
            .expect("expand tile on m5");

        assert!(
            tile_5090.len() >= 8,
            "expected rich tile candidates on 5090, got {}",
            tile_5090.len()
        );
        assert!(tile_5090.iter().any(|c| c.tactic_id == "tile_pdl_overlap"));
        assert!(tile_4090.iter().all(|c| !c.program.schedule.pdl.enabled));
        assert!(tile_m5.len() >= 4);
        assert!(tile_m5.iter().any(|c| c.tactic_id == "tile_metal_vec16"));

        let gemv_contract = KernelContract::from_program(nvfp4_gemv.name.clone(), nvfp4_gemv)
            .require_zero_spills()
            .require_pdl_safe(true);
        let gemv_5090 = gemv_contract
            .expand_for_target(&rtx5090, CostContext::default(), 32)
            .expect("expand contract on 5090");
        let gemv_4090 = gemv_contract
            .expand_for_target(&rtx4090, CostContext::default(), 32)
            .expect("expand contract on 4090");
        let gemv_m5 = gemv_contract
            .expand_for_target(&m5_max, CostContext::default(), 32)
            .expect("expand contract on m5");

        assert!(
            gemv_5090.len() >= 10,
            "expected rich contract candidates on 5090, got {}",
            gemv_5090.len()
        );
        assert!(
            gemv_5090
                .iter()
                .any(|c| c.tactic_id == "contract_pdl_preload")
        );
        assert!(
            gemv_4090
                .iter()
                .all(|c| c.tactic_id != "contract_pdl_preload" && !c.program.schedule.pdl.enabled)
        );
        assert!(gemv_m5.len() >= 4);
        assert!(gemv_m5.iter().any(|c| c.tactic_id == "contract_metal_simd"));
    }
}
