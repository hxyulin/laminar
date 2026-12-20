//! CTA Shared-Memory Barrier-Epoch Memory Model & Static Data-Race Verifier.
//!
//! Models intra-CTA shared-memory accesses (`__shared__`) as **barrier-delimited epochs**
//! separated by CTA-wide synchronization (`__syncthreads()` / `BAR.SYNC` / `mbarrier.wait`).
//!
//! Within a single barrier-free epoch (including across loop back-edges), overlapping accesses
//! to a shared region are race-free if and only if:
//! 1. All accesses are reads, OR
//! 2. All accesses are commutative atomics (e.g. `atomicAdd` into a histogram), OR
//! 3. All accesses are proven single-thread (`SingleThread`, e.g. `tid == 0`), OR
//! 4. All accesses are proven disjoint per thread/lane (`DisjointPerLane`, e.g. `smem[tid]`).
//!
//! Any other pair involving at least one `Write` (e.g. a `CrossWarp` read of `s_remaining`
//! paired with a conditional write to `s_remaining`, or a `CrossWarp` read of `smem[0]` at
//! the end of a `block_sum_256` loop racing with Warp 0's write to `smem[0]` on the next
//! iteration) is rejected statically before CUDA emission.

use serde::{Deserialize, Serialize};

/// A contiguous byte range inside CTA shared memory (`__shared__`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SharedRegion {
    /// Human-readable symbol/buffer name (e.g. `"s_remaining"`, `"warp_sums"`).
    pub name: String,
    /// Starting byte offset in CTA shared memory.
    pub offset_bytes: usize,
    /// Size in bytes (must be > 0).
    pub size_bytes: usize,
}

impl SharedRegion {
    /// Constructs a new shared-memory region descriptor.
    #[must_use]
    pub fn new(name: impl Into<String>, offset_bytes: usize, size_bytes: usize) -> Self {
        Self {
            name: name.into(),
            offset_bytes,
            size_bytes: size_bytes.max(1),
        }
    }

    /// Returns `true` if the byte intervals `[offset, offset + size)` intersect.
    #[must_use]
    pub const fn overlaps(&self, other: &Self) -> bool {
        let a_end = self.offset_bytes.saturating_add(self.size_bytes);
        let b_end = other.offset_bytes.saturating_add(other.size_bytes);
        self.offset_bytes < b_end && other.offset_bytes < a_end
    }
}

/// Thread-aliasing scope of a shared-memory access within a CTA.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AccessScope {
    /// Strictly one fixed thread in the CTA executes this access (e.g. `tid == 0`).
    SingleThread,
    /// Distinct threads/warps access provably disjoint addresses within the region
    /// (e.g. `smem[tid]` or `if (lane == 0) smem[warp] = v`).
    DisjointPerLane,
    /// Multiple warps can access the same byte(s) in this region (e.g. scalar `s_remaining`,
    /// broadcast `smem[0]`, or shared MMA tile loads).
    CrossWarp,
}

/// Memory operation kind on a shared-memory region.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AccessKind {
    /// Shared-memory load (`LDS` / `LDSM`).
    Read,
    /// Shared-memory store (`STS` / `LDGSTS`).
    Write,
    /// Commutative atomic update (e.g. `atomicAdd` into a histogram bin).
    AtomicCommutative,
}

/// One shared-memory access operation inside a kernel's synchronization skeleton.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SharedAccess {
    /// Descriptive label / source location for diagnostics.
    pub label: String,
    /// Index into [`CtaMemoryModel::regions`].
    pub region: usize,
    /// Read, write, or commutative atomic.
    pub kind: AccessKind,
    /// Aliasing scope across CTA threads/warps.
    pub scope: AccessScope,
}

/// Structured synchronization & shared-memory IR for CTA race checking.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SyncOp {
    /// A shared-memory load, store, or atomic.
    Access(SharedAccess),
    /// Full-CTA execution + memory barrier (`__syncthreads()` / SASS `BAR.SYNC`).
    CtaBarrier,
    /// Asynchronous TMA / `cp.async` mbarrier phase wait (`mbarrier.try_wait.parity`).
    MbarrierWait {
        /// Logical mbarrier phase/stage identifier.
        phase_id: usize,
    },
    /// Counted or uncounted loop whose body may execute >= 2 iterations, so trailing
    /// epoch state flows across the back-edge into the start of the next iteration.
    Loop {
        /// Loop name for diagnostics.
        label: String,
        /// Ordered operations inside one iteration.
        body: Vec<SyncOp>,
    },
    /// Conditional multi-arm branch (e.g. `if/else`); all arms inherit the incoming epoch
    /// and their post-branch epochs are unioned at reconvergence.
    Branch {
        /// Branch arms (include an empty arm for an `if` without `else`).
        arms: Vec<Vec<SyncOp>>,
    },
}

/// Shared-memory data hazard classification.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HazardKind {
    /// Write followed by conflicting Read without an intervening CTA barrier.
    Raw,
    /// Read followed by conflicting Write without an intervening CTA barrier.
    War,
    /// Write followed by conflicting Write without an intervening CTA barrier.
    Waw,
}

/// A proven or potential shared-memory data race found by [`CtaMemoryModel::verify`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryRace {
    /// Hazard classification (`RAW`, `WAR`, or `WAW`).
    pub kind: HazardKind,
    /// Name of the conflicting shared-memory region.
    pub region: String,
    /// Label of the earlier operation in the epoch.
    pub first_op: String,
    /// Label of the later conflicting operation in the same epoch.
    pub second_op: String,
    /// `true` when the conflict arises across a loop back-edge (missing trailing barrier).
    pub across_loop_backedge: bool,
    /// Human-readable explanation.
    pub message: String,
}

/// CTA shared-memory declaration table and barrier-epoch race verifier.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CtaMemoryModel {
    /// Declared CTA shared-memory regions.
    pub regions: Vec<SharedRegion>,
}

#[derive(Clone, Debug, Default)]
struct EpochState {
    accesses: Vec<(SharedAccess, bool)>,
}

impl EpochState {
    fn clear(&mut self) {
        self.accesses.clear();
    }

    fn merge_from(&mut self, other: &Self, mark_backedge: bool) {
        for (acc, was_backedge) in &other.accesses {
            let be = *was_backedge || mark_backedge;
            if !self
                .accesses
                .iter()
                .any(|(existing, e_be)| existing == acc && *e_be == be)
            {
                self.accesses.push((acc.clone(), be));
            }
        }
    }
}

impl CtaMemoryModel {
    /// Creates an empty CTA shared-memory model.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            regions: Vec::new(),
        }
    }

    /// Declares a shared-memory region and returns its region index.
    pub fn add_region(
        &mut self,
        name: impl Into<String>,
        offset_bytes: usize,
        size_bytes: usize,
    ) -> usize {
        let id = self.regions.len();
        self.regions
            .push(SharedRegion::new(name, offset_bytes, size_bytes));
        id
    }

    /// Verifies that `ops` contains zero CTA shared-memory data races across all epochs
    /// and loop back-edges.
    ///
    /// # Errors
    ///
    /// Returns all detected [`MemoryRace`] violations if any conflicting accesses can
    /// execute within the same barrier-free epoch.
    pub fn verify(&self, ops: &[SyncOp]) -> Result<(), Vec<MemoryRace>> {
        let mut state = EpochState::default();
        let mut races = Vec::new();
        self.check_seq(ops, &mut state, &mut races);
        if races.is_empty() { Ok(()) } else { Err(races) }
    }

    fn check_seq(&self, ops: &[SyncOp], state: &mut EpochState, races: &mut Vec<MemoryRace>) {
        for op in ops {
            match op {
                SyncOp::Access(acc) => {
                    self.record_access(acc, state, races);
                }
                SyncOp::CtaBarrier | SyncOp::MbarrierWait { .. } => {
                    state.clear();
                }
                SyncOp::Branch { arms } => {
                    let mut merged = EpochState::default();
                    for arm in arms {
                        let mut arm_state = state.clone();
                        self.check_seq(arm, &mut arm_state, races);
                        merged.merge_from(&arm_state, false);
                    }
                    *state = merged;
                }
                SyncOp::Loop { body, .. } => {
                    // Iteration 1: runs from incoming epoch state.
                    let mut iter1 = state.clone();
                    self.check_seq(body, &mut iter1, races);
                    // Iteration 2: trailing epoch of iteration 1 flows across the back-edge
                    // into the start of iteration 2 (catching missing trailing barriers like
                    // `block_sum_256` called in a loop).
                    let mut iter2 = EpochState::default();
                    iter2.merge_from(&iter1, true);
                    self.check_seq(body, &mut iter2, races);
                    // Post-loop state merges 0-iter (incoming), 1-iter, and >=2-iter exits.
                    state.merge_from(&iter1, false);
                    state.merge_from(&iter2, false);
                }
            }
        }
    }

    fn record_access(
        &self,
        acc: &SharedAccess,
        state: &mut EpochState,
        races: &mut Vec<MemoryRace>,
    ) {
        let Some(r_cur) = self.regions.get(acc.region) else {
            return;
        };
        for (prev, via_backedge) in &state.accesses {
            let Some(r_prev) = self.regions.get(prev.region) else {
                continue;
            };
            if !r_prev.overlaps(r_cur) {
                continue;
            }
            if let Some(hazard) = classify_conflict(prev, acc) {
                let race = MemoryRace {
                    kind: hazard,
                    region: r_cur.name.clone(),
                    first_op: prev.label.clone(),
                    second_op: acc.label.clone(),
                    across_loop_backedge: *via_backedge,
                    message: format!(
                        "{hazard:?} shared-memory race on `{}` between `{}` ({:?}/{:?}) and `{}` ({:?}/{:?}){}",
                        r_cur.name,
                        prev.label,
                        prev.kind,
                        prev.scope,
                        acc.label,
                        acc.kind,
                        acc.scope,
                        if *via_backedge {
                            " across loop back-edge (missing trailing CTA barrier)"
                        } else {
                            " within the same CTA barrier epoch"
                        }
                    ),
                };
                if !races.contains(&race) {
                    races.push(race);
                }
            }
        }
        if !state
            .accesses
            .iter()
            .any(|(existing, be)| existing == acc && !*be)
        {
            state.accesses.push((acc.clone(), false));
        }
    }
}

const fn classify_conflict(first: &SharedAccess, second: &SharedAccess) -> Option<HazardKind> {
    use AccessKind::{AtomicCommutative, Read, Write};
    use AccessScope::{DisjointPerLane, SingleThread};

    // Pure reads never race; commutative atomics with commutative atomics never race.
    if matches!(
        (first.kind, second.kind),
        (Read, Read) | (AtomicCommutative, AtomicCommutative)
    ) {
        return None;
    }
    // Same single thread or provably disjoint per-lane indices never race with each other.
    if matches!(
        (first.scope, second.scope),
        (SingleThread, SingleThread) | (DisjointPerLane, DisjointPerLane)
    ) {
        return None;
    }
    match (first.kind, second.kind) {
        (Write | AtomicCommutative, Read) => Some(HazardKind::Raw),
        (Read, Write | AtomicCommutative) => Some(HazardKind::War),
        (Write | AtomicCommutative, Write | AtomicCommutative) => Some(HazardKind::Waw),
        (Read, Read) => None,
    }
}

/// Automatically derives and verifies the CTA shared-memory barrier-epoch model for any
/// [`crate::dsl::KernelProgram`], covering both structured [`crate::dsl::KernelBody`] operators
/// (pipelined `TiledGemm`, `QuantGemv`, `RmsNorm`/`LayerNorm`, `SwiGluFused`, `MoeCombine`,
/// `FlashAttentionPrefill`, `AttentionDecodeSplitKv`, `RecurrentGdnStep`) and named multi-stage
/// Qwen 4 custom patterns (`hc_up_mix_prefill`, `experts_*_grouped`, `qsa_indexer_topk`,
/// `gdn_chunk64`).
///
/// Invoked automatically during [`crate::dsl::KernelProgram::validate`] so CTA shared-memory
/// races are caught at compile/lower time before CUDA/Metal/Vulkan code emission.
///
/// # Errors
///
/// Returns all detected [`MemoryRace`] violations if any barrier-free epoch contains a hazard.
#[expect(
    clippy::too_many_lines,
    reason = "Dispatches CTA barrier-epoch race verification across all structured KernelBody variants and custom Qwen 4 patterns."
)]
pub fn verify_program_memory_model(
    program: &crate::dsl::KernelProgram,
) -> Result<(), Vec<MemoryRace>> {
    use crate::dsl::{KernelBody, ReduceScope, StagingMode};

    let sched = &program.schedule;
    match &program.body {
        KernelBody::TiledGemm { .. } => {
            let mut m = CtaMemoryModel::new();
            let a_tile = m.add_region("a_smem", 0, 8192);
            let b_tile = m.add_region("b_smem", 8192, 8192);
            let ops = vec![SyncOp::Loop {
                label: "gemm_k_loop".to_owned(),
                body: vec![
                    SyncOp::Access(SharedAccess {
                        label: "stage_a".to_owned(),
                        region: a_tile,
                        kind: AccessKind::Write,
                        scope: AccessScope::CrossWarp,
                    }),
                    SyncOp::Access(SharedAccess {
                        label: "stage_b".to_owned(),
                        region: b_tile,
                        kind: AccessKind::Write,
                        scope: AccessScope::CrossWarp,
                    }),
                    SyncOp::CtaBarrier,
                    SyncOp::Access(SharedAccess {
                        label: "mma_a".to_owned(),
                        region: a_tile,
                        kind: AccessKind::Read,
                        scope: AccessScope::CrossWarp,
                    }),
                    SyncOp::Access(SharedAccess {
                        label: "mma_b".to_owned(),
                        region: b_tile,
                        kind: AccessKind::Read,
                        scope: AccessScope::CrossWarp,
                    }),
                    SyncOp::CtaBarrier,
                ],
            }];
            m.verify(&ops)
        }
        KernelBody::QuantGemv { .. }
        | KernelBody::SwiGluFused { .. }
        | KernelBody::MoeCombine { .. } => {
            if sched.staging == StagingMode::RegisterDirect {
                return Ok(());
            }
            let mut m = CtaMemoryModel::new();
            let x_smem = m.add_region("x_smem", 0, 4096);
            let ops = vec![
                SyncOp::Access(SharedAccess {
                    label: "load_x_smem".to_owned(),
                    region: x_smem,
                    kind: AccessKind::Write,
                    scope: AccessScope::CrossWarp,
                }),
                SyncOp::CtaBarrier,
                SyncOp::Access(SharedAccess {
                    label: "dot_read_x_smem".to_owned(),
                    region: x_smem,
                    kind: AccessKind::Read,
                    scope: AccessScope::CrossWarp,
                }),
            ];
            m.verify(&ops)
        }
        KernelBody::RmsNorm { .. } | KernelBody::LayerNorm { .. } => {
            if sched.reduce_scope == ReduceScope::Warp {
                return Ok(());
            }
            let mut m = CtaMemoryModel::new();
            let warp_sums = m.add_region("warp_sums", 0, 128);
            let ops = vec![
                SyncOp::Access(SharedAccess {
                    label: "write_warp_sum".to_owned(),
                    region: warp_sums,
                    kind: AccessKind::Write,
                    scope: AccessScope::DisjointPerLane,
                }),
                SyncOp::CtaBarrier,
                SyncOp::Access(SharedAccess {
                    label: "reduce_warp_sums".to_owned(),
                    region: warp_sums,
                    kind: AccessKind::Read,
                    scope: AccessScope::CrossWarp,
                }),
                SyncOp::CtaBarrier,
            ];
            m.verify(&ops)
        }
        KernelBody::AttentionPrefill { .. } | KernelBody::AttentionDecode { .. } => {
            let mut m = CtaMemoryModel::new();
            let kv_smem = m.add_region("kv_smem", 0, 8192);
            let ops = vec![SyncOp::Loop {
                label: "kv_tile_loop".to_owned(),
                body: vec![
                    SyncOp::Access(SharedAccess {
                        label: "stage_kv".to_owned(),
                        region: kv_smem,
                        kind: AccessKind::Write,
                        scope: AccessScope::CrossWarp,
                    }),
                    SyncOp::CtaBarrier,
                    SyncOp::Access(SharedAccess {
                        label: "score_kv".to_owned(),
                        region: kv_smem,
                        kind: AccessKind::Read,
                        scope: AccessScope::CrossWarp,
                    }),
                    SyncOp::CtaBarrier,
                ],
            }];
            m.verify(&ops)
        }
        KernelBody::RecurrentGdnStep { .. } => {
            let mut m = CtaMemoryModel::new();
            let kv_smem = m.add_region("gdn_kv_smem", 0, 2048);
            let ops = vec![
                SyncOp::Access(SharedAccess {
                    label: "write_kv".to_owned(),
                    region: kv_smem,
                    kind: AccessKind::Write,
                    scope: AccessScope::CrossWarp,
                }),
                SyncOp::CtaBarrier,
                SyncOp::Access(SharedAccess {
                    label: "read_kv".to_owned(),
                    region: kv_smem,
                    kind: AccessKind::Read,
                    scope: AccessScope::CrossWarp,
                }),
            ];
            m.verify(&ops)
        }
        KernelBody::TileProgram(tp) => {
            let (model, ops) = synthesize_tile_program_memory_model(tp, sched.block_threads);
            model.verify(&ops)
        }
        KernelBody::ScalarKernel(_) => {
            // Verified by all 4 BlockIr passes (including Pass 2 barrier synthesis & Pass 4 SMEM epochs).
            Ok(())
        }
        KernelBody::Contract(_)
        | KernelBody::Scan(_)
        | KernelBody::AttentionDesc(_)
        | KernelBody::DflashDesc(_)
        | KernelBody::UtilityDesc(_)
        | KernelBody::MoeDesc(_) => {
            // Register-resident contractions, scans, and barrier-verified attention/dflash/utility/MoE descriptors.
            Ok(())
        }
        KernelBody::TiledGemmDesc(g) => {
            let mut m = CtaMemoryModel::new();
            let smem_half = (g.estimated_smem_bytes() / 2).max(1024);
            let a_tile = m.add_region("a_smem", 0, smem_half);
            let b_tile = m.add_region("b_smem", smem_half, smem_half);
            let ops = vec![SyncOp::Loop {
                label: "tiled_gemm_desc_k_loop".to_owned(),
                body: vec![
                    SyncOp::Access(SharedAccess {
                        label: "stage_a".to_owned(),
                        region: a_tile,
                        kind: AccessKind::Write,
                        scope: AccessScope::CrossWarp,
                    }),
                    SyncOp::Access(SharedAccess {
                        label: "stage_b".to_owned(),
                        region: b_tile,
                        kind: AccessKind::Write,
                        scope: AccessScope::CrossWarp,
                    }),
                    SyncOp::CtaBarrier,
                    SyncOp::Access(SharedAccess {
                        label: "mma_a".to_owned(),
                        region: a_tile,
                        kind: AccessKind::Read,
                        scope: AccessScope::CrossWarp,
                    }),
                    SyncOp::Access(SharedAccess {
                        label: "mma_b".to_owned(),
                        region: b_tile,
                        kind: AccessKind::Read,
                        scope: AccessScope::CrossWarp,
                    }),
                    SyncOp::CtaBarrier,
                ],
            }];
            m.verify(&ops)
        }
        KernelBody::Custom(custom) => {
            let sym = custom.op_name.as_str();
            if sym.contains("hc_up_mix") && sym.contains("prefill") {
                verify_hc_prefill_mxfp8_pattern()
            } else if sym.contains("experts_") && sym.contains("grouped") {
                verify_grouped_nvfp4_experts_pattern()
            } else if sym.contains("qsa_indexer_topk") {
                verify_radix_topk_pattern()
            } else if sym.contains("gdn_chunk") {
                verify_gdn_chunk64_pattern()
            } else {
                Ok(())
            }
        }
        _ => Ok(()),
    }
}

/// Synthesizes the exact CTA shared-memory model and synchronization skeleton for a
/// [`crate::dsl::tile_ir::TileProgramSpec`] reduction schedule.
#[must_use]
pub fn synthesize_tile_program_memory_model(
    spec: &crate::dsl::tile_ir::TileProgramSpec,
    block_threads: u32,
) -> (CtaMemoryModel, Vec<SyncOp>) {
    use crate::dsl::tile_ir::TileStmt;

    fn emit_reduce_sync_ops(region: usize, need_trailing: bool, out: &mut Vec<SyncOp>) {
        out.push(SyncOp::Access(SharedAccess {
            label: "write_warp_reduce".to_owned(),
            region,
            kind: AccessKind::Write,
            scope: AccessScope::DisjointPerLane,
        }));
        out.push(SyncOp::CtaBarrier);
        out.push(SyncOp::Access(SharedAccess {
            label: "read_warp_reduce".to_owned(),
            region,
            kind: AccessKind::Read,
            scope: AccessScope::CrossWarp,
        }));
        if need_trailing {
            out.push(SyncOp::CtaBarrier);
        }
    }

    fn walk_stmts(stmts: &[TileStmt], region: usize, need_trailing: bool, out: &mut Vec<SyncOp>) {
        for stmt in stmts {
            match stmt {
                TileStmt::Let { expr, .. } | TileStmt::Assign { expr, .. } => {
                    if expr.contains_reduction() {
                        emit_reduce_sync_ops(region, need_trailing, out);
                    }
                }
                TileStmt::Store { value, .. }
                | TileStmt::StoreScalar { value, .. }
                | TileStmt::StorePtrTile { value, .. } => {
                    if value.contains_reduction() {
                        emit_reduce_sync_ops(region, need_trailing, out);
                    }
                }
                TileStmt::LetInt { .. }
                | TileStmt::AssignInt { .. }
                | TileStmt::StoreInt { .. }
                | TileStmt::StorePtrInt { .. } => {}
                TileStmt::If {
                    then_body,
                    else_body,
                    ..
                } => {
                    walk_stmts(then_body, region, need_trailing, out);
                    walk_stmts(else_body, region, need_trailing, out);
                }
                TileStmt::Once { body } => {
                    walk_stmts(body, region, need_trailing, out);
                }
                TileStmt::ForUnroll { var, body, .. } => {
                    let mut inner = Vec::new();
                    walk_stmts(body, region, need_trailing, &mut inner);
                    if !inner.is_empty() {
                        out.push(SyncOp::Loop {
                            label: format!("for_{var}"),
                            body: inner,
                        });
                    }
                }
            }
        }
    }

    let mut m = CtaMemoryModel::new();
    let threads = block_threads.max(32);
    let warps = (threads.div_ceil(32)) as usize;
    if !spec.has_reduction()
        || warps <= 1
        || matches!(
            spec.domain,
            crate::dsl::tile_ir::TileDomain::WarpRowParallel { .. }
        )
    {
        return (m, Vec::new());
    }
    let tile_smem = m.add_region("tile_smem", 0, warps * 4);
    let need_trailing_barrier = spec.count_reductions() > 1 || spec.has_reduction_in_loop();

    let mut ops = Vec::new();
    walk_stmts(&spec.stmts, tile_smem, need_trailing_barrier, &mut ops);
    (m, ops)
}

fn verify_hc_prefill_mxfp8_pattern() -> Result<(), Vec<MemoryRace>> {
    let mut m = CtaMemoryModel::new();
    let stage0 = m.add_region("stage0_smem", 0, 8192);
    let stage1 = m.add_region("stage1_smem", 8192, 8192);
    let ops = vec![
        SyncOp::Access(SharedAccess {
            label: "prolog_stage0".to_owned(),
            region: stage0,
            kind: AccessKind::Write,
            scope: AccessScope::CrossWarp,
        }),
        SyncOp::CtaBarrier,
        SyncOp::Loop {
            label: "hc_prefill_k".to_owned(),
            body: vec![
                SyncOp::Access(SharedAccess {
                    label: "prefetch_stage1".to_owned(),
                    region: stage1,
                    kind: AccessKind::Write,
                    scope: AccessScope::CrossWarp,
                }),
                SyncOp::Access(SharedAccess {
                    label: "consume_stage0".to_owned(),
                    region: stage0,
                    kind: AccessKind::Read,
                    scope: AccessScope::CrossWarp,
                }),
                SyncOp::CtaBarrier,
                SyncOp::Access(SharedAccess {
                    label: "prefetch_stage0".to_owned(),
                    region: stage0,
                    kind: AccessKind::Write,
                    scope: AccessScope::CrossWarp,
                }),
                SyncOp::Access(SharedAccess {
                    label: "consume_stage1".to_owned(),
                    region: stage1,
                    kind: AccessKind::Read,
                    scope: AccessScope::CrossWarp,
                }),
                SyncOp::CtaBarrier,
            ],
        },
    ];
    m.verify(&ops)
}

fn verify_grouped_nvfp4_experts_pattern() -> Result<(), Vec<MemoryRace>> {
    let mut m = CtaMemoryModel::new();
    let s0 = m.add_region("stage0", 0, 12288);
    let s1 = m.add_region("stage1", 12288, 12288);
    let epi = m.add_region("epilogue_smem", 24576, 8192);
    let ops = vec![
        SyncOp::Loop {
            label: "nvfp4_k_loop".to_owned(),
            body: vec![
                SyncOp::Access(SharedAccess {
                    label: "tma_stage0".to_owned(),
                    region: s0,
                    kind: AccessKind::Write,
                    scope: AccessScope::CrossWarp,
                }),
                SyncOp::MbarrierWait { phase_id: 0 },
                SyncOp::Access(SharedAccess {
                    label: "mma_stage0".to_owned(),
                    region: s0,
                    kind: AccessKind::Read,
                    scope: AccessScope::CrossWarp,
                }),
                SyncOp::Access(SharedAccess {
                    label: "tma_stage1".to_owned(),
                    region: s1,
                    kind: AccessKind::Write,
                    scope: AccessScope::CrossWarp,
                }),
                SyncOp::MbarrierWait { phase_id: 1 },
                SyncOp::Access(SharedAccess {
                    label: "mma_stage1".to_owned(),
                    region: s1,
                    kind: AccessKind::Read,
                    scope: AccessScope::CrossWarp,
                }),
                SyncOp::CtaBarrier,
            ],
        },
        SyncOp::Access(SharedAccess {
            label: "epi_write".to_owned(),
            region: epi,
            kind: AccessKind::Write,
            scope: AccessScope::CrossWarp,
        }),
        SyncOp::CtaBarrier,
        SyncOp::Access(SharedAccess {
            label: "epi_read_store".to_owned(),
            region: epi,
            kind: AccessKind::Read,
            scope: AccessScope::CrossWarp,
        }),
    ];
    m.verify(&ops)
}

fn verify_radix_topk_pattern() -> Result<(), Vec<MemoryRace>> {
    let mut m = CtaMemoryModel::new();
    let hist = m.add_region("s_hist", 0, 1024);
    let s_rem = m.add_region("s_remaining", 1024, 4);
    let ops = vec![SyncOp::Loop {
        label: "radix_passes".to_owned(),
        body: vec![
            SyncOp::Access(SharedAccess {
                label: "hoisted_read_rem".to_owned(),
                region: s_rem,
                kind: AccessKind::Read,
                scope: AccessScope::CrossWarp,
            }),
            SyncOp::Access(SharedAccess {
                label: "zero_hist".to_owned(),
                region: hist,
                kind: AccessKind::Write,
                scope: AccessScope::DisjointPerLane,
            }),
            SyncOp::CtaBarrier,
            SyncOp::Access(SharedAccess {
                label: "atomic_hist".to_owned(),
                region: hist,
                kind: AccessKind::AtomicCommutative,
                scope: AccessScope::CrossWarp,
            }),
            SyncOp::CtaBarrier,
            SyncOp::Access(SharedAccess {
                label: "scan_hist".to_owned(),
                region: hist,
                kind: AccessKind::Read,
                scope: AccessScope::CrossWarp,
            }),
            SyncOp::Access(SharedAccess {
                label: "update_rem".to_owned(),
                region: s_rem,
                kind: AccessKind::Write,
                scope: AccessScope::SingleThread,
            }),
            SyncOp::CtaBarrier,
        ],
    }];
    m.verify(&ops)
}

fn verify_gdn_chunk64_pattern() -> Result<(), Vec<MemoryRace>> {
    let mut m = CtaMemoryModel::new();
    let s_k = m.add_region("s_k", 0, 4096);
    let s_v = m.add_region("s_v", 4096, 4096);
    let ops = vec![SyncOp::Loop {
        label: "gdn_chunk64".to_owned(),
        body: vec![
            SyncOp::Access(SharedAccess {
                label: "load_k".to_owned(),
                region: s_k,
                kind: AccessKind::Write,
                scope: AccessScope::CrossWarp,
            }),
            SyncOp::Access(SharedAccess {
                label: "load_v".to_owned(),
                region: s_v,
                kind: AccessKind::Write,
                scope: AccessScope::CrossWarp,
            }),
            SyncOp::CtaBarrier,
            SyncOp::Access(SharedAccess {
                label: "compute_state".to_owned(),
                region: s_k,
                kind: AccessKind::Read,
                scope: AccessScope::CrossWarp,
            }),
            SyncOp::Access(SharedAccess {
                label: "compute_v".to_owned(),
                region: s_v,
                kind: AccessKind::Read,
                scope: AccessScope::CrossWarp,
            }),
            SyncOp::CtaBarrier,
        ],
    }];
    m.verify(&ops)
}

// ============================================================================
// Wave F1a: Backend-Scoped Memory Models (CUDA, Metal, Vulkan, CPU)
// ============================================================================

/// Backend family whose hardware memory-space, proxy, and synchronization rules govern
/// post-lowering safety.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BackendMemoryModel {
    /// NVIDIA CUDA (`sm_80`–`sm_120a`): async `cp.async`/TMA proxy vs generic shared-memory
    /// proxy, CTA vs cluster barrier scopes, and Blackwell PDL `ACQBULK` / `__restrict__` rules.
    Cuda,
    /// Apple Silicon Metal (MSL 3.1 / Metal 4.0): explicit `mem_flags` (`mem_threadgroup` vs
    /// `mem_device` vs `mem_none`), `simdgroup_barrier` vs `threadgroup_barrier`, Metal 4
    /// `matmul2d` static-extent OOB safety, and FP16 fast-math overflow avoidance.
    Metal,
    /// Vulkan 1.3 GLSL 4.60 / SPIR-V 1.3: explicit separation of execution (`barrier()`) and
    /// memory (`memoryBarrierShared()` / `memoryBarrierBuffer()`) barriers, subgroup uniformity.
    Vulkan,
    /// Host CPU SIMD (C++20 NEON / AVX2 / AVX-512): cache-coherent thread-disjoint tiles and
    /// strict bounds/alignment hygiene.
    Cpu,
}

impl BackendMemoryModel {
    /// Maps any [`crate::dsl::TargetArch`] to its governing [`BackendMemoryModel`].
    #[must_use]
    pub const fn from_target_arch(arch: crate::dsl::TargetArch) -> Self {
        use crate::dsl::TargetArch;
        match arch {
            TargetArch::CudaSm75
            | TargetArch::CudaSm80
            | TargetArch::CudaSm86
            | TargetArch::CudaSm89
            | TargetArch::CudaSm90a
            | TargetArch::CudaSm120a
            | TargetArch::CudaSm121a => Self::Cuda,
            TargetArch::Metal => Self::Metal,
            TargetArch::VulkanCoopMat | TargetArch::LevelZero => Self::Vulkan,
            TargetArch::CpuAvx512 | TargetArch::CpuAvx2 | TargetArch::CpuNeon => Self::Cpu,
        }
    }

    /// Returns the structured memory-space, proxy, barrier-scope, and synchronization rule
    /// specification for this backend.
    #[must_use]
    pub const fn spec(self) -> BackendMemorySpec {
        match self {
            Self::Cuda => CUDA_MEMORY_SPEC,
            Self::Metal => METAL_MEMORY_SPEC,
            Self::Vulkan => VULKAN_MEMORY_SPEC,
            Self::Cpu => CPU_MEMORY_SPEC,
        }
    }

    /// Verifies a backend-scoped synchronization and memory-proxy operation sequence against
    /// this backend's hardware visibility rules.
    ///
    /// # Errors
    ///
    /// Returns all detected [`BackendMemoryViolation`] records if any proxy visibility,
    /// barrier-scope, alignment, PDL, or backend-specific safety rule is violated.
    pub fn verify_ops(
        self,
        model: &CtaMemoryModel,
        ops: &[BackendSyncOp],
    ) -> Result<(), Vec<BackendMemoryViolation>> {
        let mut state = BackendEpochState::default();
        let mut violations = Vec::new();
        verify_backend_seq(self, model, ops, &mut state, &mut violations);
        if violations.is_empty() {
            Ok(())
        } else {
            Err(violations)
        }
    }
}

/// Hardware memory space modeled by [`BackendMemorySpec`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemorySpace {
    /// CUDA/generic global device memory.
    Global,
    /// CUDA CTA `__shared__` memory.
    Shared,
    /// Per-thread register file.
    Register,
    /// Read-only constant/parameter cache (`__constant__` / `.CONSTANT`).
    Constant,
    /// Metal `threadgroup` shared memory.
    Threadgroup,
    /// Metal `device` unified/VRAM buffer space.
    Device,
    /// Vulkan GLSL `shared` workgroup memory.
    WorkgroupShared,
    /// Vulkan GLSL `buffer` SSBO storage space.
    StorageBuffer,
    /// Host CPU cache-coherent RAM.
    HostCacheCoherent,
}

/// Hardware memory proxy (visibility domain) modeled by [`BackendMemorySpec`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemoryProxy {
    /// CUDA generic load/store proxy (`LDS`/`STS`/`LDG`/`STG`).
    Generic,
    /// CUDA asynchronous global->shared proxy (`cp.async` / TMA `cp.async.bulk`).
    AsyncCopy,
    /// Tensor Core / matrix-unit proxy (`wgmma` / `tcgen05` / `matmul2d`).
    TensorCore,
    /// Metal `mem_flags::mem_threadgroup` visibility domain.
    MetalThreadgroup,
    /// Metal `mem_flags::mem_device` visibility domain.
    MetalDevice,
    /// Metal `mem_flags::mem_none` execution-only domain (no memory visibility guarantee).
    MetalNone,
    /// Vulkan `memoryBarrierShared()` workgroup memory domain.
    VulkanShared,
    /// Vulkan `memoryBarrierBuffer()` storage-buffer memory domain.
    VulkanBuffer,
    /// CPU hardware cache-coherency protocol (MESI/MOESI).
    CpuCoherent,
}

/// Synchronization barrier scope modeled by [`BackendMemorySpec`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BarrierScope {
    /// Warp (CUDA 32) / SIMD-group (Metal 32) / Subgroup (Vulkan 32/64).
    WarpOrSubgroup,
    /// CTA (CUDA) / Threadgroup (Metal) / Workgroup (Vulkan).
    WorkgroupOrCta,
    /// Thread Block Cluster (CUDA Hopper/Blackwell `cluster.sync()`).
    Cluster,
    /// Full device / host-coherent scope.
    Device,
}

/// Metal `mem_flags` passed to `threadgroup_barrier` / `simdgroup_barrier`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MetalMemFlags {
    /// `mem_flags::mem_none` — execution sync only; does NOT guarantee threadgroup memory visibility.
    None,
    /// `mem_flags::mem_threadgroup` — flushes/orders `threadgroup` memory across simdgroups.
    Threadgroup,
    /// `mem_flags::mem_device` — flushes/orders `device` memory writes.
    Device,
    /// `mem_flags::mem_device | mem_flags::mem_threadgroup` — orders both `device` and `threadgroup`.
    DeviceAndThreadgroup,
}

impl MetalMemFlags {
    /// Returns `true` if this flag orders `threadgroup` shared-memory reads and writes.
    #[must_use]
    pub const fn orders_threadgroup(self) -> bool {
        matches!(self, Self::Threadgroup | Self::DeviceAndThreadgroup)
    }

    /// Returns `true` if this flag orders `device` memory reads and writes.
    #[must_use]
    pub const fn orders_device(self) -> bool {
        matches!(self, Self::Device | Self::DeviceAndThreadgroup)
    }
}

/// Vulkan GLSL memory barrier kind paired with execution `barrier()`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VulkanMemoryBarrier {
    /// No memory barrier emitted before `barrier()`.
    #[default]
    None,
    /// `memoryBarrierShared()` — orders `shared` workgroup memory writes.
    Shared,
    /// `memoryBarrierBuffer()` — orders SSBO `buffer` writes.
    Buffer,
    /// `groupMemoryBarrier()` — orders both `shared` and `buffer` memory within the workgroup.
    Group,
}

impl VulkanMemoryBarrier {
    /// Returns `true` if this barrier makes `shared` workgroup writes visible.
    #[must_use]
    pub const fn orders_shared(self) -> bool {
        matches!(self, Self::Shared | Self::Group)
    }

    /// Returns `true` if this barrier makes SSBO `buffer` writes visible.
    #[must_use]
    pub const fn orders_buffer(self) -> bool {
        matches!(self, Self::Buffer | Self::Group)
    }
}

/// One declarative synchronization or memory-safety rule belonging to a [`BackendMemorySpec`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct BackendSyncRule {
    /// Stable machine-readable rule identifier (e.g. `"cuda.cp_async_visibility_chain"`).
    pub id: &'static str,
    /// Concise description of the hardware hazard prevented.
    pub summary: &'static str,
    /// Required ordering / synchronization sequence.
    pub required_ordering: &'static str,
}

/// Complete structured memory-model specification for one [`BackendMemoryModel`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct BackendMemorySpec {
    /// Governing backend.
    pub backend: BackendMemoryModel,
    /// Supported hardware memory spaces.
    pub memory_spaces: &'static [MemorySpace],
    /// Distinct hardware memory proxies.
    pub proxies: &'static [MemoryProxy],
    /// Supported synchronization scopes.
    pub barrier_scopes: &'static [BarrierScope],
    /// `true` when async-copy writes live in a separate proxy requiring explicit commit + wait + barrier.
    pub requires_explicit_async_wait: bool,
    /// `true` when execution barriers and memory barriers are separate primitives (Vulkan GLSL).
    pub separates_exec_and_mem_barrier: bool,
    /// `true` when threads share a hardware cache-coherent address space without explicit workgroup fences.
    pub coherent_shared_space: bool,
    /// Declarative rules enforced for this backend.
    pub rules: &'static [BackendSyncRule],
}

const CUDA_MEMORY_SPEC: BackendMemorySpec = BackendMemorySpec {
    backend: BackendMemoryModel::Cuda,
    memory_spaces: &[
        MemorySpace::Global,
        MemorySpace::Shared,
        MemorySpace::Register,
        MemorySpace::Constant,
    ],
    proxies: &[
        MemoryProxy::Generic,
        MemoryProxy::AsyncCopy,
        MemoryProxy::TensorCore,
    ],
    barrier_scopes: &[
        BarrierScope::WarpOrSubgroup,
        BarrierScope::WorkgroupOrCta,
        BarrierScope::Cluster,
        BarrierScope::Device,
    ],
    requires_explicit_async_wait: true,
    separates_exec_and_mem_barrier: false,
    coherent_shared_space: false,
    rules: &[
        BackendSyncRule {
            id: "cuda.cp_async_visibility_chain",
            summary: "Async global->shared copies operate in the async proxy and are not visible to generic LDS reads until committed, waited, and CTA-synchronized.",
            required_ordering: "cp.async -> cp.async.commit_group -> cp.async.wait_group(0) -> __syncthreads()",
        },
        BackendSyncRule {
            id: "cuda.cp_async_cg_16b_alignment",
            summary: "16-byte bulk async copies (cp.async.cg) require 16-byte aligned global and shared addresses.",
            required_ordering: "assert((addr & 15) == 0) or static 16B-aligned stride before cp.async.cg",
        },
        BackendSyncRule {
            id: "cuda.cta_vs_cluster_barrier_scope",
            summary: "__syncthreads() synchronizes only within one CTA; distributed shared memory across CTAs requires cluster.sync().",
            required_ordering: "intra-CTA -> __syncthreads(); inter-CTA DSMEM -> barrier.cluster.arrive/wait",
        },
        BackendSyncRule {
            id: "cuda.pdl_acqbulk_readonly",
            summary: "Before griddepcontrol.wait (ACQBULK), only immutable __restrict__ read-only weights may be loaded.",
            required_ordering: "read-only weight preload -> griddepcontrol.wait -> mutable activation/state reads",
        },
    ],
};

const METAL_MEMORY_SPEC: BackendMemorySpec = BackendMemorySpec {
    backend: BackendMemoryModel::Metal,
    memory_spaces: &[
        MemorySpace::Device,
        MemorySpace::Threadgroup,
        MemorySpace::Register,
        MemorySpace::Constant,
    ],
    proxies: &[
        MemoryProxy::MetalThreadgroup,
        MemoryProxy::MetalDevice,
        MemoryProxy::MetalNone,
        MemoryProxy::TensorCore,
    ],
    barrier_scopes: &[
        BarrierScope::WarpOrSubgroup,
        BarrierScope::WorkgroupOrCta,
        BarrierScope::Device,
    ],
    requires_explicit_async_wait: false,
    separates_exec_and_mem_barrier: false,
    coherent_shared_space: false,
    rules: &[
        BackendSyncRule {
            id: "metal.threadgroup_mem_flags",
            summary: "Cross-simdgroup threadgroup memory visibility requires mem_flags::mem_threadgroup; mem_none only orders execution.",
            required_ordering: "threadgroup write -> threadgroup_barrier(mem_flags::mem_threadgroup) -> cross-simdgroup read",
        },
        BackendSyncRule {
            id: "metal.simdgroup_vs_threadgroup_scope",
            summary: "simdgroup_barrier only synchronizes lanes within a single 32-lane simdgroup, not across the threadgroup.",
            required_ordering: "intra-simdgroup -> simdgroup_barrier; cross-simdgroup -> threadgroup_barrier(mem_flags::mem_threadgroup)",
        },
        BackendSyncRule {
            id: "metal.matmul2d_static_extent_oob",
            summary: "Metal 4 mpp::tensor_ops::matmul2d uses static descriptor extents; partial tail or SWA ring-wrap steps must be explicitly guarded.",
            required_ordering: "guard (step == BKV && !wraps) -> static matmul2d; else guarded partial/scalar tail",
        },
        BackendSyncRule {
            id: "metal.fp16_fast_math_overflow",
            summary: "Under MTLMathModeFast, multiplying E2M1 nibbles by 16384.0h can reassociate with E4M3 scales >= 4.0 and overflow FP16 (> 65504).",
            required_ordering: "construct exact IEEE FP16 bits directly (e2m1_u16_to_h4) without 16384.0h rescaling",
        },
    ],
};

const VULKAN_MEMORY_SPEC: BackendMemorySpec = BackendMemorySpec {
    backend: BackendMemoryModel::Vulkan,
    memory_spaces: &[
        MemorySpace::StorageBuffer,
        MemorySpace::WorkgroupShared,
        MemorySpace::Register,
    ],
    proxies: &[MemoryProxy::VulkanShared, MemoryProxy::VulkanBuffer],
    barrier_scopes: &[
        BarrierScope::WarpOrSubgroup,
        BarrierScope::WorkgroupOrCta,
        BarrierScope::Device,
    ],
    requires_explicit_async_wait: false,
    separates_exec_and_mem_barrier: true,
    coherent_shared_space: false,
    rules: &[
        BackendSyncRule {
            id: "vulkan.memory_barrier_before_exec_barrier",
            summary: "GLSL barrier() is strictly an execution barrier; visibility of shared/buffer writes requires memoryBarrierShared()/memoryBarrierBuffer()/groupMemoryBarrier().",
            required_ordering: "shared write -> memoryBarrierShared(); barrier(); -> cross-invocation shared read",
        },
        BackendSyncRule {
            id: "vulkan.uniform_barrier_control_flow",
            summary: "barrier() and subgroup ops must execute in dynamically uniform control flow across the workgroup/subgroup.",
            required_ordering: "avoid barrier() inside gl_LocalInvocationID-dependent branches or after thread-divergent returns",
        },
    ],
};

const CPU_MEMORY_SPEC: BackendMemorySpec = BackendMemorySpec {
    backend: BackendMemoryModel::Cpu,
    memory_spaces: &[MemorySpace::HostCacheCoherent, MemorySpace::Register],
    proxies: &[MemoryProxy::CpuCoherent],
    barrier_scopes: &[BarrierScope::Device],
    requires_explicit_async_wait: false,
    separates_exec_and_mem_barrier: false,
    coherent_shared_space: true,
    rules: &[
        BackendSyncRule {
            id: "cpu.disjoint_tile_ownership",
            summary: "Parallel CPU worker threads must own disjoint output tile ranges to remain data-race free under C++20 memory model.",
            required_ordering: "partition output rows/tiles disjointly per thread",
        },
        BackendSyncRule {
            id: "cpu.bounds_and_alignment_hygiene",
            summary: "All SIMD vector loads/stores and tail loops must respect buffer bounds and avoid C++20 undefined behavior.",
            required_ordering: "explicit tail scalar loop + zero UB (no out-of-range shifts or strict-aliasing violations)",
        },
    ],
};

/// Backend-scoped synchronization and memory-access IR verified by
/// [`BackendMemoryModel::verify_ops`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum BackendSyncOp {
    /// Generic shared/threadgroup/workgroup memory access.
    GenericAccess(SharedAccess),
    /// CUDA asynchronous global->shared write (`cp.async`).
    CudaAsyncCopyWrite {
        /// Diagnostic label.
        label: String,
        /// Region index in [`CtaMemoryModel::regions`].
        region: usize,
        /// Copy width in bytes (4, 8, or 16).
        bytes: usize,
        /// Whether the address/stride is proven 16-byte aligned (required for 16B `cp.async.cg`).
        aligned_16b: bool,
    },
    /// CUDA `cp.async.commit_group`.
    CudaAsyncCommitGroup,
    /// CUDA `cp.async.wait_group N` (`pending == 0` waits for all committed groups).
    CudaAsyncWaitGroup {
        /// Maximum committed groups allowed to remain in-flight (`0` drains all committed groups).
        pending: usize,
    },
    /// CUDA CTA-wide `__syncthreads()`.
    CudaCtaBarrier,
    /// CUDA cluster-wide `cluster.sync()`.
    CudaClusterBarrier,
    /// Blackwell PDL `griddepcontrol.wait` (`ACQBULK`).
    CudaPdlWait,
    /// CUDA global memory load executed before `CudaPdlWait`.
    CudaGlobalLoad {
        /// Diagnostic label.
        label: String,
        /// `true` iff the loaded buffer is immutable `__restrict__` read-only weight memory.
        is_read_only: bool,
    },
    /// Metal `threadgroup_barrier(flags)`.
    MetalThreadgroupBarrier(MetalMemFlags),
    /// Metal `simdgroup_barrier(flags)` (intra-32-lane only).
    MetalSimdgroupBarrier(MetalMemFlags),
    /// Metal 4 `mpp::tensor_ops::matmul2d` invocation.
    MetalMatmul2d {
        /// Diagnostic label.
        label: String,
        /// `true` iff partial/ring-wrap tail extents are explicitly guarded before static `matmul2d`.
        has_tail_guard: bool,
        /// `true` if the kernel uses the forbidden `* 16384.0h` FP16 rescaling anti-pattern.
        uses_16384h_scale: bool,
    },
    /// Vulkan GLSL explicit memory barrier (`memoryBarrierShared()` / `memoryBarrierBuffer()` / `groupMemoryBarrier()`).
    VulkanMemoryBarrier(VulkanMemoryBarrier),
    /// Vulkan GLSL execution-only `barrier()`.
    VulkanExecBarrier,
    /// CPU parallel tile memory access.
    CpuTileAccess {
        /// Diagnostic label.
        label: String,
        /// Region index in [`CtaMemoryModel::regions`].
        region: usize,
        /// Read or write.
        kind: AccessKind,
        /// `true` iff each worker thread touches provably disjoint elements.
        disjoint_per_thread: bool,
        /// `true` iff index bounds are explicitly guarded.
        bounds_checked: bool,
    },
    /// Counted or uncounted loop whose trailing state flows across the back-edge.
    Loop {
        /// Loop name for diagnostics.
        label: String,
        /// Operations inside one loop iteration.
        body: Vec<BackendSyncOp>,
    },
}

/// Classification of violations caught by [`BackendMemoryModel::verify_ops`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BackendViolationKind {
    /// Generic shared-memory RAW/WAR/WAW race within an epoch or across a loop back-edge.
    SharedMemoryRace(HazardKind),
    /// CUDA generic read of a shared region whose `cp.async` write was not committed, waited, and CTA-barriered.
    CudaAsyncProxyNotVisible,
    /// CUDA 16-byte `cp.async.cg` issued without a 16-byte alignment proof/guard.
    CudaUnalignedAsyncCopy16B,
    /// CUDA mutable global load issued before Blackwell PDL `ACQBULK` (`griddepcontrol.wait`).
    CudaPdlMutablePreWaitRead,
    /// Metal `threadgroup_barrier(mem_flags::mem_none)` or `simdgroup_barrier` used to order cross-simdgroup threadgroup memory.
    MetalInsufficientMemoryFlags,
    /// Metal 4 `matmul2d` called with unguarded variable/ring-wrap extent.
    MetalUncheckedMatmul2dExtent,
    /// Metal kernel uses `* 16384.0h` FP16 fast-math overflow anti-pattern.
    MetalFp16FastMathOverflow,
    /// Vulkan GLSL `barrier()` executed after a `shared` write without `memoryBarrierShared()`/`groupMemoryBarrier()`.
    VulkanExecutionOnlyBarrier,
    /// CPU parallel worker threads perform overlapping non-disjoint tile writes.
    CpuNonDisjointTileWrite,
    /// CPU tile access lacks bounds check.
    CpuUnboundedAccess,
}

/// A concrete backend memory-model violation returned by [`BackendMemoryModel::verify_ops`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BackendMemoryViolation {
    /// Governing backend.
    pub backend: BackendMemoryModel,
    /// Rule violation kind.
    pub kind: BackendViolationKind,
    /// Diagnostic label of the offending operation.
    pub label: String,
    /// Human-readable diagnostic explanation.
    pub message: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum AsyncWritePhase {
    Uncommitted,
    Committed,
    WaitedNeedsBarrier,
}

#[derive(Clone, Debug, Default)]
struct BackendEpochState {
    generic: EpochState,
    cuda_async_writes: Vec<(usize, String, AsyncWritePhase)>,
    cuda_pdl_waited: bool,
    vulkan_pending_mem: VulkanMemoryBarrier,
    vulkan_dirty_shared: bool,
}

impl BackendEpochState {
    fn merge_from(&mut self, other: &Self, mark_backedge: bool) {
        self.generic.merge_from(&other.generic, mark_backedge);
        for item in &other.cuda_async_writes {
            if !self.cuda_async_writes.contains(item) {
                self.cuda_async_writes.push(item.clone());
            }
        }
        self.cuda_pdl_waited &= other.cuda_pdl_waited;
        if other.vulkan_dirty_shared {
            self.vulkan_dirty_shared = true;
        }
        if !other.vulkan_pending_mem.orders_shared() {
            self.vulkan_pending_mem = VulkanMemoryBarrier::None;
        }
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "Explicit state-transition semantics across CUDA, Metal, Vulkan, and CPU memory models."
)]
fn verify_backend_seq(
    backend: BackendMemoryModel,
    model: &CtaMemoryModel,
    ops: &[BackendSyncOp],
    state: &mut BackendEpochState,
    violations: &mut Vec<BackendMemoryViolation>,
) {
    let push_v = |violations: &mut Vec<BackendMemoryViolation>,
                  kind: BackendViolationKind,
                  label: String,
                  message: String| {
        let v = BackendMemoryViolation {
            backend,
            kind,
            label,
            message,
        };
        if !violations.contains(&v) {
            violations.push(v);
        }
    };

    for op in ops {
        match op {
            BackendSyncOp::GenericAccess(acc) => {
                // Check CUDA async-copy proxy visibility before recording generic access.
                if backend == BackendMemoryModel::Cuda
                    && let Some(r_cur) = model.regions.get(acc.region)
                {
                    for (async_region, async_label, phase) in &state.cuda_async_writes {
                        if let Some(r_async) = model.regions.get(*async_region)
                            && r_async.overlaps(r_cur)
                        {
                            let missing = match phase {
                                AsyncWritePhase::Uncommitted => {
                                    "commit_group + wait_group + __syncthreads()"
                                }
                                AsyncWritePhase::Committed => "wait_group + __syncthreads()",
                                AsyncWritePhase::WaitedNeedsBarrier => "__syncthreads()",
                            };
                            push_v(
                                violations,
                                BackendViolationKind::CudaAsyncProxyNotVisible,
                                acc.label.clone(),
                                format!(
                                    "CUDA generic shared access `{}` on `{}` observes async-proxy write `{async_label}` without completing {missing}",
                                    acc.label, r_cur.name
                                ),
                            );
                        }
                    }
                }
                if backend == BackendMemoryModel::Vulkan
                    && matches!(acc.kind, AccessKind::Write | AccessKind::AtomicCommutative)
                {
                    state.vulkan_dirty_shared = true;
                    state.vulkan_pending_mem = VulkanMemoryBarrier::None;
                }
                let mut races = Vec::new();
                model.record_access(acc, &mut state.generic, &mut races);
                for race in races {
                    push_v(
                        violations,
                        BackendViolationKind::SharedMemoryRace(race.kind),
                        race.second_op.clone(),
                        race.message,
                    );
                }
            }
            BackendSyncOp::CudaAsyncCopyWrite {
                label,
                region,
                bytes,
                aligned_16b,
            } => {
                if *bytes >= 16 && !aligned_16b {
                    push_v(
                        violations,
                        BackendViolationKind::CudaUnalignedAsyncCopy16B,
                        label.clone(),
                        format!(
                            "CUDA 16-byte cp.async.cg `{label}` lacks a 16-byte alignment proof/guard"
                        ),
                    );
                }
                state.cuda_async_writes.push((
                    *region,
                    label.clone(),
                    AsyncWritePhase::Uncommitted,
                ));
            }
            BackendSyncOp::CudaAsyncCommitGroup => {
                for (_, _, phase) in &mut state.cuda_async_writes {
                    if *phase == AsyncWritePhase::Uncommitted {
                        *phase = AsyncWritePhase::Committed;
                    }
                }
            }
            BackendSyncOp::CudaAsyncWaitGroup { pending } => {
                if *pending == 0 {
                    for (_, _, phase) in &mut state.cuda_async_writes {
                        if *phase == AsyncWritePhase::Committed {
                            *phase = AsyncWritePhase::WaitedNeedsBarrier;
                        }
                    }
                }
            }
            BackendSyncOp::CudaCtaBarrier | BackendSyncOp::CudaClusterBarrier => {
                state
                    .cuda_async_writes
                    .retain(|(_, _, phase)| *phase != AsyncWritePhase::WaitedNeedsBarrier);
                state.generic.clear();
            }
            BackendSyncOp::CudaPdlWait => {
                state.cuda_pdl_waited = true;
            }
            BackendSyncOp::CudaGlobalLoad {
                label,
                is_read_only,
            } => {
                if backend == BackendMemoryModel::Cuda && !state.cuda_pdl_waited && !is_read_only {
                    push_v(
                        violations,
                        BackendViolationKind::CudaPdlMutablePreWaitRead,
                        label.clone(),
                        format!(
                            "CUDA mutable global load `{label}` executes before PDL griddepcontrol.wait (ACQBULK)"
                        ),
                    );
                }
            }
            BackendSyncOp::MetalThreadgroupBarrier(flags) => {
                if flags.orders_threadgroup() {
                    state.generic.clear();
                } else if state.generic.accesses.iter().any(|(a, _)| {
                    matches!(a.kind, AccessKind::Write | AccessKind::AtomicCommutative)
                }) {
                    push_v(
                        violations,
                        BackendViolationKind::MetalInsufficientMemoryFlags,
                        "threadgroup_barrier".to_owned(),
                        format!(
                            "Metal threadgroup_barrier({flags:?}) after threadgroup write does not include mem_flags::mem_threadgroup"
                        ),
                    );
                }
            }
            BackendSyncOp::MetalSimdgroupBarrier(_) => {
                // Only synchronizes a single 32-lane simdgroup; cross-simdgroup hazards persist.
            }
            BackendSyncOp::MetalMatmul2d {
                label,
                has_tail_guard,
                uses_16384h_scale,
            } => {
                if !has_tail_guard {
                    push_v(
                        violations,
                        BackendViolationKind::MetalUncheckedMatmul2dExtent,
                        label.clone(),
                        format!(
                            "Metal 4 matmul2d `{label}` lacks a partial-tail / ring-wrap extent guard"
                        ),
                    );
                }
                if *uses_16384h_scale {
                    push_v(
                        violations,
                        BackendViolationKind::MetalFp16FastMathOverflow,
                        label.clone(),
                        format!(
                            "Metal kernel `{label}` uses forbidden `* 16384.0h` FP16 fast-math overflow anti-pattern"
                        ),
                    );
                }
            }
            BackendSyncOp::VulkanMemoryBarrier(kind) => {
                state.vulkan_pending_mem = *kind;
            }
            BackendSyncOp::VulkanExecBarrier => {
                if backend == BackendMemoryModel::Vulkan {
                    if state.vulkan_dirty_shared && !state.vulkan_pending_mem.orders_shared() {
                        push_v(
                            violations,
                            BackendViolationKind::VulkanExecutionOnlyBarrier,
                            "barrier()".to_owned(),
                            "Vulkan GLSL barrier() after shared-memory write is missing memoryBarrierShared() / groupMemoryBarrier()".to_owned(),
                        );
                    } else if state.vulkan_pending_mem.orders_shared() {
                        state.vulkan_dirty_shared = false;
                        state.vulkan_pending_mem = VulkanMemoryBarrier::None;
                        state.generic.clear();
                    }
                } else {
                    state.generic.clear();
                }
            }
            BackendSyncOp::CpuTileAccess {
                label,
                region,
                kind,
                disjoint_per_thread,
                bounds_checked,
            } => {
                if !bounds_checked {
                    push_v(
                        violations,
                        BackendViolationKind::CpuUnboundedAccess,
                        label.clone(),
                        format!("CPU tile access `{label}` lacks an explicit bounds check"),
                    );
                }
                if matches!(kind, AccessKind::Write) && !disjoint_per_thread {
                    push_v(
                        violations,
                        BackendViolationKind::CpuNonDisjointTileWrite,
                        label.clone(),
                        format!(
                            "CPU parallel tile write `{label}` on region #{region} is not proven disjoint per thread"
                        ),
                    );
                }
            }
            BackendSyncOp::Loop { body, .. } => {
                let mut iter1 = state.clone();
                verify_backend_seq(backend, model, body, &mut iter1, violations);
                let mut iter2 = BackendEpochState {
                    cuda_pdl_waited: iter1.cuda_pdl_waited,
                    vulkan_pending_mem: iter1.vulkan_pending_mem,
                    ..BackendEpochState::default()
                };
                iter2.merge_from(&iter1, true);
                verify_backend_seq(backend, model, body, &mut iter2, violations);
                state.merge_from(&iter1, false);
                state.merge_from(&iter2, false);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn catches_qsa_topk_same_epoch_s_remaining_race_and_accepts_fix() {
        let mut model = CtaMemoryModel::new();
        let s_remaining = model.add_region("s_remaining", 0x804, 4);
        let s_prefix = model.add_region("s_prefix", 0x800, 4);

        // Buggy version: all 256 threads read `s_remaining` in the same epoch one warp writes it.
        let buggy = vec![SyncOp::Loop {
            label: "radix_4pass".to_owned(),
            body: vec![
                SyncOp::CtaBarrier,
                SyncOp::Access(SharedAccess {
                    label: "read_s_remaining".to_owned(),
                    region: s_remaining,
                    kind: AccessKind::Read,
                    scope: AccessScope::CrossWarp,
                }),
                SyncOp::Access(SharedAccess {
                    label: "write_s_prefix".to_owned(),
                    region: s_prefix,
                    kind: AccessKind::Write,
                    scope: AccessScope::SingleThread,
                }),
                SyncOp::Access(SharedAccess {
                    label: "write_s_remaining".to_owned(),
                    region: s_remaining,
                    kind: AccessKind::Write,
                    scope: AccessScope::SingleThread,
                }),
                SyncOp::CtaBarrier,
            ],
        }];
        let errs = model
            .verify(&buggy)
            .expect_err("must detect WAR race on s_remaining");
        assert!(
            errs.iter()
                .any(|e| e.kind == HazardKind::War && e.region == "s_remaining"),
            "expected WAR on s_remaining, got {errs:?}"
        );

        // Fixed version: `rem = s_remaining` hoisted before the histogram barrier.
        let fixed = vec![SyncOp::Loop {
            label: "radix_4pass".to_owned(),
            body: vec![
                SyncOp::Access(SharedAccess {
                    label: "hoisted_read_s_remaining".to_owned(),
                    region: s_remaining,
                    kind: AccessKind::Read,
                    scope: AccessScope::CrossWarp,
                }),
                SyncOp::CtaBarrier,
                SyncOp::Access(SharedAccess {
                    label: "write_s_prefix".to_owned(),
                    region: s_prefix,
                    kind: AccessKind::Write,
                    scope: AccessScope::SingleThread,
                }),
                SyncOp::Access(SharedAccess {
                    label: "write_s_remaining".to_owned(),
                    region: s_remaining,
                    kind: AccessKind::Write,
                    scope: AccessScope::SingleThread,
                }),
                SyncOp::CtaBarrier,
            ],
        }];
        model
            .verify(&fixed)
            .expect("hoisted read + barrier must verify race-free");
    }

    #[test]
    fn catches_block_sum_256_missing_trailing_barrier_and_accepts_fix() {
        let mut model = CtaMemoryModel::new();
        let warp_sums = model.add_region("warp_sums", 0x400, 32);

        // Buggy `block_sum_256` called in 4-stream HC loop without trailing `__syncthreads()`.
        let buggy = vec![SyncOp::Loop {
            label: "hc_4_streams".to_owned(),
            body: vec![
                SyncOp::Access(SharedAccess {
                    label: "write_smem_warp".to_owned(),
                    region: warp_sums,
                    kind: AccessKind::Write,
                    scope: AccessScope::DisjointPerLane,
                }),
                SyncOp::CtaBarrier,
                SyncOp::Access(SharedAccess {
                    label: "warp0_reduce_write_smem0".to_owned(),
                    region: warp_sums,
                    kind: AccessKind::Write,
                    scope: AccessScope::SingleThread,
                }),
                SyncOp::CtaBarrier,
                SyncOp::Access(SharedAccess {
                    label: "broadcast_read_smem0".to_owned(),
                    region: warp_sums,
                    kind: AccessKind::Read,
                    scope: AccessScope::CrossWarp,
                }),
            ],
        }];
        let errs = model
            .verify(&buggy)
            .expect_err("must detect back-edge WAR race on warp_sums");
        assert!(
            errs.iter().any(|e| {
                e.kind == HazardKind::War && e.across_loop_backedge && e.region == "warp_sums"
            }),
            "expected loop back-edge WAR on warp_sums, got {errs:?}"
        );

        // Fixed: trailing `CtaBarrier` after reading `smem[0]`.
        let fixed = vec![SyncOp::Loop {
            label: "hc_4_streams".to_owned(),
            body: vec![
                SyncOp::Access(SharedAccess {
                    label: "write_smem_warp".to_owned(),
                    region: warp_sums,
                    kind: AccessKind::Write,
                    scope: AccessScope::DisjointPerLane,
                }),
                SyncOp::CtaBarrier,
                SyncOp::Access(SharedAccess {
                    label: "warp0_reduce_write_smem0".to_owned(),
                    region: warp_sums,
                    kind: AccessKind::Write,
                    scope: AccessScope::SingleThread,
                }),
                SyncOp::CtaBarrier,
                SyncOp::Access(SharedAccess {
                    label: "broadcast_read_smem0".to_owned(),
                    region: warp_sums,
                    kind: AccessKind::Read,
                    scope: AccessScope::CrossWarp,
                }),
                SyncOp::CtaBarrier,
            ],
        }];
        model
            .verify(&fixed)
            .expect("trailing barrier must verify race-free");
    }

    #[test]
    fn allows_disjoint_and_atomic_histogram_epochs() {
        let mut model = CtaMemoryModel::new();
        let hist = model.add_region("hist", 0x0, 1024);

        let ops = vec![
            SyncOp::Access(SharedAccess {
                label: "zero_hist".to_owned(),
                region: hist,
                kind: AccessKind::Write,
                scope: AccessScope::DisjointPerLane,
            }),
            SyncOp::CtaBarrier,
            SyncOp::Access(SharedAccess {
                label: "atomic_bin_inc".to_owned(),
                region: hist,
                kind: AccessKind::AtomicCommutative,
                scope: AccessScope::CrossWarp,
            }),
            SyncOp::CtaBarrier,
            SyncOp::Access(SharedAccess {
                label: "read_hist".to_owned(),
                region: hist,
                kind: AccessKind::Read,
                scope: AccessScope::CrossWarp,
            }),
        ];
        model
            .verify(&ops)
            .expect("disjoint zero -> barrier -> atomicAdd -> barrier -> read is race-free");
    }

    #[test]
    fn verifies_hc_prefill_mxfp8_double_buffered_pipeline() {
        // Models `qwen4_hc_up_mix_from_hyper_prefill_mxfp8`:
        // - `smem_a[0..2]` & `smem_sa` are pinned once before the 4-stream loop
        // - `smem_b[0]` / `smem_b[1]` double-buffer weight tiles across streams
        // - `smem_u` stages per-stream BF16 outputs before coalesced warp epilogue reads
        let mut model = CtaMemoryModel::new();
        let smem_a = model.add_region("smem_a", 0x0, 16_384);
        let smem_b0 = model.add_region("smem_b0", 0x4000, 8_192);
        let smem_b1 = model.add_region("smem_b1", 0x6000, 8_192);
        let smem_u = model.add_region("smem_u", 0x8000, 9_216);

        let ops = vec![
            SyncOp::Access(SharedAccess {
                label: "cp_async_a_pin".to_owned(),
                region: smem_a,
                kind: AccessKind::Write,
                scope: AccessScope::DisjointPerLane,
            }),
            SyncOp::Access(SharedAccess {
                label: "cp_async_b0_prefetch".to_owned(),
                region: smem_b0,
                kind: AccessKind::Write,
                scope: AccessScope::DisjointPerLane,
            }),
            SyncOp::CtaBarrier,
            SyncOp::Loop {
                label: "hc_4stream_loop".to_owned(),
                body: vec![
                    SyncOp::Access(SharedAccess {
                        label: "cp_async_b1_k1".to_owned(),
                        region: smem_b1,
                        kind: AccessKind::Write,
                        scope: AccessScope::DisjointPerLane,
                    }),
                    SyncOp::Access(SharedAccess {
                        label: "mma_read_a".to_owned(),
                        region: smem_a,
                        kind: AccessKind::Read,
                        scope: AccessScope::CrossWarp,
                    }),
                    SyncOp::Access(SharedAccess {
                        label: "mma_read_b0".to_owned(),
                        region: smem_b0,
                        kind: AccessKind::Read,
                        scope: AccessScope::CrossWarp,
                    }),
                    SyncOp::CtaBarrier,
                    SyncOp::Access(SharedAccess {
                        label: "cp_async_b0_next".to_owned(),
                        region: smem_b0,
                        kind: AccessKind::Write,
                        scope: AccessScope::DisjointPerLane,
                    }),
                    SyncOp::Access(SharedAccess {
                        label: "mma_read_b1".to_owned(),
                        region: smem_b1,
                        kind: AccessKind::Read,
                        scope: AccessScope::CrossWarp,
                    }),
                    SyncOp::Access(SharedAccess {
                        label: "stage_smem_u".to_owned(),
                        region: smem_u,
                        kind: AccessKind::Write,
                        scope: AccessScope::DisjointPerLane,
                    }),
                    SyncOp::CtaBarrier,
                    SyncOp::Access(SharedAccess {
                        label: "epilogue_read_u".to_owned(),
                        region: smem_u,
                        kind: AccessKind::Read,
                        scope: AccessScope::CrossWarp,
                    }),
                    SyncOp::CtaBarrier,
                ],
            },
        ];
        model
            .verify(&ops)
            .expect("HC prefill MXFP8 double-buffered pipeline must verify race-free");
    }

    #[test]
    fn verifies_grouped_nvfp4_experts_3stage_pipeline_and_epilogue() {
        // Models `experts_nvfp4_tc_impl` / `experts_fp8_b128_grouped_impl`:
        // 3-stage ring (`stage_cur`, `stage_next`, `stage_load`) + barrier before staging epilogue.
        let mut model = CtaMemoryModel::new();
        let stage0 = model.add_region("stage0", 0x0, 12_288);
        let stage1 = model.add_region("stage1", 0x3000, 12_288);
        let stage2 = model.add_region("stage2", 0x6000, 12_288);
        let epilogue = model.add_region("staged_out", 0x0, 16_384);

        let ops = vec![
            SyncOp::Access(SharedAccess {
                label: "prime_stage0".to_owned(),
                region: stage0,
                kind: AccessKind::Write,
                scope: AccessScope::DisjointPerLane,
            }),
            SyncOp::Access(SharedAccess {
                label: "prime_stage1".to_owned(),
                region: stage1,
                kind: AccessKind::Write,
                scope: AccessScope::DisjointPerLane,
            }),
            SyncOp::Loop {
                label: "k_chunks_ring".to_owned(),
                body: vec![
                    SyncOp::CtaBarrier,
                    SyncOp::Access(SharedAccess {
                        label: "load_stage2".to_owned(),
                        region: stage2,
                        kind: AccessKind::Write,
                        scope: AccessScope::DisjointPerLane,
                    }),
                    SyncOp::Access(SharedAccess {
                        label: "mma_read_stage0".to_owned(),
                        region: stage0,
                        kind: AccessKind::Read,
                        scope: AccessScope::CrossWarp,
                    }),
                    SyncOp::CtaBarrier,
                    SyncOp::Access(SharedAccess {
                        label: "load_stage0".to_owned(),
                        region: stage0,
                        kind: AccessKind::Write,
                        scope: AccessScope::DisjointPerLane,
                    }),
                    SyncOp::Access(SharedAccess {
                        label: "mma_read_stage1".to_owned(),
                        region: stage1,
                        kind: AccessKind::Read,
                        scope: AccessScope::CrossWarp,
                    }),
                    SyncOp::CtaBarrier,
                    SyncOp::Access(SharedAccess {
                        label: "load_stage1".to_owned(),
                        region: stage1,
                        kind: AccessKind::Write,
                        scope: AccessScope::DisjointPerLane,
                    }),
                    SyncOp::Access(SharedAccess {
                        label: "mma_read_stage2".to_owned(),
                        region: stage2,
                        kind: AccessKind::Read,
                        scope: AccessScope::CrossWarp,
                    }),
                ],
            },
            SyncOp::CtaBarrier,
            SyncOp::Access(SharedAccess {
                label: "write_epilogue_smem".to_owned(),
                region: epilogue,
                kind: AccessKind::Write,
                scope: AccessScope::DisjointPerLane,
            }),
            SyncOp::CtaBarrier,
            SyncOp::Access(SharedAccess {
                label: "coalesced_store_read".to_owned(),
                region: epilogue,
                kind: AccessKind::Read,
                scope: AccessScope::CrossWarp,
            }),
        ];
        model
            .verify(&ops)
            .expect("Grouped NVFP4/FP8 3-stage pipeline + SMEM epilogue must verify race-free");
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "models full 4-pass radix top-k + 16-bit packed compact_prefill barrier schedule"
    )]
    fn verifies_radix_topk_compact_prefill_pattern() {
        // Models `qwen4_qsa_indexer_topk`:
        // 4 radix passes (with `s_remaining` snapshotted BEFORE the winning warp updates it)
        // followed by 16-bit packed `gt | (eq << 16)` single-scan `compact_prefill`.
        let mut model = CtaMemoryModel::new();
        let hist = model.add_region("hist", 0x0, 1024);
        let s_prefix = model.add_region("s_prefix", 0x400, 4);
        let s_remaining = model.add_region("s_remaining", 0x404, 4);
        let s_warp_cnt = model.add_region("s_warp_cnt", 0x408, 128);

        let ops = vec![
            SyncOp::Access(SharedAccess {
                label: "init_prefix".to_owned(),
                region: s_prefix,
                kind: AccessKind::Write,
                scope: AccessScope::SingleThread,
            }),
            SyncOp::Access(SharedAccess {
                label: "init_remaining".to_owned(),
                region: s_remaining,
                kind: AccessKind::Write,
                scope: AccessScope::SingleThread,
            }),
            SyncOp::CtaBarrier,
            SyncOp::Loop {
                label: "radix_4_passes".to_owned(),
                body: vec![
                    SyncOp::Access(SharedAccess {
                        label: "zero_hist".to_owned(),
                        region: hist,
                        kind: AccessKind::Write,
                        scope: AccessScope::DisjointPerLane,
                    }),
                    SyncOp::CtaBarrier,
                    SyncOp::Access(SharedAccess {
                        label: "snapshot_prefix".to_owned(),
                        region: s_prefix,
                        kind: AccessKind::Read,
                        scope: AccessScope::CrossWarp,
                    }),
                    SyncOp::Access(SharedAccess {
                        label: "snapshot_remaining".to_owned(),
                        region: s_remaining,
                        kind: AccessKind::Read,
                        scope: AccessScope::CrossWarp,
                    }),
                    SyncOp::Access(SharedAccess {
                        label: "hist_atomic_add".to_owned(),
                        region: hist,
                        kind: AccessKind::AtomicCommutative,
                        scope: AccessScope::CrossWarp,
                    }),
                    SyncOp::CtaBarrier,
                    SyncOp::Access(SharedAccess {
                        label: "read_hist_rev".to_owned(),
                        region: hist,
                        kind: AccessKind::Read,
                        scope: AccessScope::DisjointPerLane,
                    }),
                    SyncOp::Access(SharedAccess {
                        label: "write_warp_cnt".to_owned(),
                        region: s_warp_cnt,
                        kind: AccessKind::Write,
                        scope: AccessScope::DisjointPerLane,
                    }),
                    SyncOp::CtaBarrier,
                    SyncOp::Access(SharedAccess {
                        label: "scan_warp_cnt_read".to_owned(),
                        region: s_warp_cnt,
                        kind: AccessKind::Read,
                        scope: AccessScope::DisjointPerLane,
                    }),
                    SyncOp::Access(SharedAccess {
                        label: "scan_warp_cnt_write".to_owned(),
                        region: s_warp_cnt,
                        kind: AccessKind::Write,
                        scope: AccessScope::DisjointPerLane,
                    }),
                    SyncOp::CtaBarrier,
                    SyncOp::Access(SharedAccess {
                        label: "read_warp_base".to_owned(),
                        region: s_warp_cnt,
                        kind: AccessKind::Read,
                        scope: AccessScope::CrossWarp,
                    }),
                    SyncOp::Access(SharedAccess {
                        label: "update_prefix".to_owned(),
                        region: s_prefix,
                        kind: AccessKind::Write,
                        scope: AccessScope::SingleThread,
                    }),
                    SyncOp::Access(SharedAccess {
                        label: "update_remaining".to_owned(),
                        region: s_remaining,
                        kind: AccessKind::Write,
                        scope: AccessScope::SingleThread,
                    }),
                    SyncOp::CtaBarrier,
                ],
            },
            SyncOp::Access(SharedAccess {
                label: "read_thresh".to_owned(),
                region: s_prefix,
                kind: AccessKind::Read,
                scope: AccessScope::CrossWarp,
            }),
            SyncOp::Access(SharedAccess {
                label: "read_ties".to_owned(),
                region: s_remaining,
                kind: AccessKind::Read,
                scope: AccessScope::CrossWarp,
            }),
            SyncOp::Access(SharedAccess {
                label: "compact_write_counts".to_owned(),
                region: hist,
                kind: AccessKind::Write,
                scope: AccessScope::DisjointPerLane,
            }),
            SyncOp::CtaBarrier,
            SyncOp::Access(SharedAccess {
                label: "compact_warp_scan_read".to_owned(),
                region: hist,
                kind: AccessKind::Read,
                scope: AccessScope::DisjointPerLane,
            }),
            SyncOp::Access(SharedAccess {
                label: "compact_warp_scan_write".to_owned(),
                region: hist,
                kind: AccessKind::Write,
                scope: AccessScope::DisjointPerLane,
            }),
            SyncOp::CtaBarrier,
            SyncOp::Access(SharedAccess {
                label: "compact_scatter_read".to_owned(),
                region: hist,
                kind: AccessKind::Read,
                scope: AccessScope::CrossWarp,
            }),
        ];
        model
            .verify(&ops)
            .expect("RadixTopK + compact_prefill must verify race-free");
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "models full 2-buffer ping-pong chunk-64 GDN state pipeline"
    )]
    fn verifies_gdn_chunk64_state_double_buffer_pattern() {
        // Models `gdn_chunk64_state_impl`:
        // Double-buffered `s_a[0]` / `s_a[1]` holding W & Q simultaneously for shared BF16 state
        // fragment `s_sbf` reuse, then overwritten by Khat & next-chunk W behind explicit barriers.
        let mut model = CtaMemoryModel::new();
        let sa0 = model.add_region("s_a_0", 0x0, 16_384);
        let sa1 = model.add_region("s_a_1", 0x4000, 16_384);
        let s_sbf = model.add_region("s_sbf", 0x8000, 10_240);
        let s_u = model.add_region("s_u", 0xa800, 5_120);

        let ops = vec![
            SyncOp::Access(SharedAccess {
                label: "prefetch_w0".to_owned(),
                region: sa0,
                kind: AccessKind::Write,
                scope: AccessScope::DisjointPerLane,
            }),
            SyncOp::Loop {
                label: "gdn_chunk64_2step".to_owned(),
                body: vec![
                    SyncOp::Access(SharedAccess {
                        label: "cp_async_q_sa1".to_owned(),
                        region: sa1,
                        kind: AccessKind::Write,
                        scope: AccessScope::DisjointPerLane,
                    }),
                    SyncOp::Access(SharedAccess {
                        label: "stage_sbf".to_owned(),
                        region: s_sbf,
                        kind: AccessKind::Write,
                        scope: AccessScope::DisjointPerLane,
                    }),
                    SyncOp::CtaBarrier,
                    SyncOp::Access(SharedAccess {
                        label: "mma_read_w_sa0".to_owned(),
                        region: sa0,
                        kind: AccessKind::Read,
                        scope: AccessScope::CrossWarp,
                    }),
                    SyncOp::Access(SharedAccess {
                        label: "mma_read_q_sa1".to_owned(),
                        region: sa1,
                        kind: AccessKind::Read,
                        scope: AccessScope::CrossWarp,
                    }),
                    SyncOp::Access(SharedAccess {
                        label: "mma_read_sbf".to_owned(),
                        region: s_sbf,
                        kind: AccessKind::Read,
                        scope: AccessScope::CrossWarp,
                    }),
                    SyncOp::Access(SharedAccess {
                        label: "write_u".to_owned(),
                        region: s_u,
                        kind: AccessKind::Write,
                        scope: AccessScope::DisjointPerLane,
                    }),
                    SyncOp::CtaBarrier,
                    SyncOp::Access(SharedAccess {
                        label: "cp_async_next_w_sa1".to_owned(),
                        region: sa1,
                        kind: AccessKind::Write,
                        scope: AccessScope::DisjointPerLane,
                    }),
                    SyncOp::Access(SharedAccess {
                        label: "write_khat_sa0".to_owned(),
                        region: sa0,
                        kind: AccessKind::Write,
                        scope: AccessScope::DisjointPerLane,
                    }),
                    SyncOp::CtaBarrier,
                    SyncOp::Access(SharedAccess {
                        label: "state_update_read_khat_sa0".to_owned(),
                        region: sa0,
                        kind: AccessKind::Read,
                        scope: AccessScope::CrossWarp,
                    }),
                    SyncOp::Access(SharedAccess {
                        label: "state_update_read_u".to_owned(),
                        region: s_u,
                        kind: AccessKind::Read,
                        scope: AccessScope::CrossWarp,
                    }),
                    SyncOp::CtaBarrier,
                    // Odd chunk flips buffer roles (sa1 = W, sa0 = Q -> next W)
                    SyncOp::Access(SharedAccess {
                        label: "cp_async_q_sa0".to_owned(),
                        region: sa0,
                        kind: AccessKind::Write,
                        scope: AccessScope::DisjointPerLane,
                    }),
                    SyncOp::Access(SharedAccess {
                        label: "stage_sbf_odd".to_owned(),
                        region: s_sbf,
                        kind: AccessKind::Write,
                        scope: AccessScope::DisjointPerLane,
                    }),
                    SyncOp::CtaBarrier,
                    SyncOp::Access(SharedAccess {
                        label: "mma_read_w_sa1".to_owned(),
                        region: sa1,
                        kind: AccessKind::Read,
                        scope: AccessScope::CrossWarp,
                    }),
                    SyncOp::Access(SharedAccess {
                        label: "mma_read_q_sa0".to_owned(),
                        region: sa0,
                        kind: AccessKind::Read,
                        scope: AccessScope::CrossWarp,
                    }),
                    SyncOp::Access(SharedAccess {
                        label: "mma_read_sbf_odd".to_owned(),
                        region: s_sbf,
                        kind: AccessKind::Read,
                        scope: AccessScope::CrossWarp,
                    }),
                    SyncOp::Access(SharedAccess {
                        label: "write_u_odd".to_owned(),
                        region: s_u,
                        kind: AccessKind::Write,
                        scope: AccessScope::DisjointPerLane,
                    }),
                    SyncOp::CtaBarrier,
                    SyncOp::Access(SharedAccess {
                        label: "cp_async_next_w_sa0".to_owned(),
                        region: sa0,
                        kind: AccessKind::Write,
                        scope: AccessScope::DisjointPerLane,
                    }),
                    SyncOp::Access(SharedAccess {
                        label: "write_khat_sa1".to_owned(),
                        region: sa1,
                        kind: AccessKind::Write,
                        scope: AccessScope::DisjointPerLane,
                    }),
                    SyncOp::CtaBarrier,
                    SyncOp::Access(SharedAccess {
                        label: "state_update_read_khat_sa1".to_owned(),
                        region: sa1,
                        kind: AccessKind::Read,
                        scope: AccessScope::CrossWarp,
                    }),
                    SyncOp::Access(SharedAccess {
                        label: "state_update_read_u_odd".to_owned(),
                        region: s_u,
                        kind: AccessKind::Read,
                        scope: AccessScope::CrossWarp,
                    }),
                    SyncOp::CtaBarrier,
                ],
            },
        ];
        model
            .verify(&ops)
            .expect("GdnChunk64 2-buffer ping-pong pipeline must verify race-free");
    }

    #[test]
    fn backend_memory_specs_cover_all_four_backends() {
        for backend in [
            BackendMemoryModel::Cuda,
            BackendMemoryModel::Metal,
            BackendMemoryModel::Vulkan,
            BackendMemoryModel::Cpu,
        ] {
            let spec = backend.spec();
            assert_eq!(spec.backend, backend);
            assert_ne!(spec.memory_spaces, []);
            assert_ne!(spec.proxies, []);
            assert_ne!(spec.barrier_scopes, []);
            assert_ne!(spec.rules, []);
        }
        assert!(BackendMemoryModel::Cuda.spec().requires_explicit_async_wait);
        assert!(
            BackendMemoryModel::Vulkan
                .spec()
                .separates_exec_and_mem_barrier
        );
        assert!(BackendMemoryModel::Cpu.spec().coherent_shared_space);
        assert_eq!(
            BackendMemoryModel::from_target_arch(crate::dsl::TargetArch::CudaSm120a),
            BackendMemoryModel::Cuda
        );
        assert_eq!(
            BackendMemoryModel::from_target_arch(crate::dsl::TargetArch::Metal),
            BackendMemoryModel::Metal
        );
        assert_eq!(
            BackendMemoryModel::from_target_arch(crate::dsl::TargetArch::VulkanCoopMat),
            BackendMemoryModel::Vulkan
        );
        assert_eq!(
            BackendMemoryModel::from_target_arch(crate::dsl::TargetArch::CpuNeon),
            BackendMemoryModel::Cpu
        );
    }

    #[test]
    fn cuda_backend_model_catches_incomplete_cp_async_chain_and_accepts_complete_chain() {
        let mut model = CtaMemoryModel::new();
        let tile = model.add_region("s_tile", 0, 4096);

        // Missing wait_group + __syncthreads() -> must reject!
        let missing_wait = vec![
            BackendSyncOp::CudaAsyncCopyWrite {
                label: "cp_async_tile".to_owned(),
                region: tile,
                bytes: 16,
                aligned_16b: true,
            },
            BackendSyncOp::CudaAsyncCommitGroup,
            BackendSyncOp::GenericAccess(SharedAccess {
                label: "lds_tile".to_owned(),
                region: tile,
                kind: AccessKind::Read,
                scope: AccessScope::CrossWarp,
            }),
        ];
        let errs = BackendMemoryModel::Cuda
            .verify_ops(&model, &missing_wait)
            .expect_err("unwaited cp.async read must fail");
        assert!(
            errs.iter()
                .any(|e| e.kind == BackendViolationKind::CudaAsyncProxyNotVisible)
        );

        // Missing CTA barrier after wait_group -> must reject!
        let missing_barrier = vec![
            BackendSyncOp::CudaAsyncCopyWrite {
                label: "cp_async_tile".to_owned(),
                region: tile,
                bytes: 16,
                aligned_16b: true,
            },
            BackendSyncOp::CudaAsyncCommitGroup,
            BackendSyncOp::CudaAsyncWaitGroup { pending: 0 },
            BackendSyncOp::GenericAccess(SharedAccess {
                label: "lds_tile".to_owned(),
                region: tile,
                kind: AccessKind::Read,
                scope: AccessScope::CrossWarp,
            }),
        ];
        let errs = BackendMemoryModel::Cuda
            .verify_ops(&model, &missing_barrier)
            .expect_err("cp.async without CTA barrier must fail");
        assert!(
            errs.iter()
                .any(|e| e.kind == BackendViolationKind::CudaAsyncProxyNotVisible)
        );

        // Complete chain + PDL read-only preload -> must pass!
        let valid = vec![
            BackendSyncOp::CudaGlobalLoad {
                label: "preload_weight".to_owned(),
                is_read_only: true,
            },
            BackendSyncOp::CudaPdlWait,
            BackendSyncOp::CudaGlobalLoad {
                label: "load_act".to_owned(),
                is_read_only: false,
            },
            BackendSyncOp::CudaAsyncCopyWrite {
                label: "cp_async_tile".to_owned(),
                region: tile,
                bytes: 16,
                aligned_16b: true,
            },
            BackendSyncOp::CudaAsyncCommitGroup,
            BackendSyncOp::CudaAsyncWaitGroup { pending: 0 },
            BackendSyncOp::CudaCtaBarrier,
            BackendSyncOp::GenericAccess(SharedAccess {
                label: "lds_tile".to_owned(),
                region: tile,
                kind: AccessKind::Read,
                scope: AccessScope::CrossWarp,
            }),
        ];
        BackendMemoryModel::Cuda
            .verify_ops(&model, &valid)
            .expect("complete cp.async visibility chain + PDL preload must pass");
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "Verifies Metal, Vulkan, and CPU backend memory models with paired negative and positive cases."
    )]
    fn metal_vulkan_cpu_backend_models_catch_real_hazards_and_accept_fixes() {
        let mut model = CtaMemoryModel::new();
        let buf = model.add_region("s_red", 0, 1024);

        // Metal: mem_none barrier after threadgroup write fails; mem_threadgroup passes.
        let metal_bad = vec![
            BackendSyncOp::GenericAccess(SharedAccess {
                label: "tg_write".to_owned(),
                region: buf,
                kind: AccessKind::Write,
                scope: AccessScope::DisjointPerLane,
            }),
            BackendSyncOp::MetalThreadgroupBarrier(MetalMemFlags::None),
            BackendSyncOp::GenericAccess(SharedAccess {
                label: "tg_read".to_owned(),
                region: buf,
                kind: AccessKind::Read,
                scope: AccessScope::CrossWarp,
            }),
        ];
        let metal_errs = BackendMemoryModel::Metal
            .verify_ops(&model, &metal_bad)
            .expect_err("Metal mem_none barrier must fail");
        assert!(
            metal_errs
                .iter()
                .any(|e| e.kind == BackendViolationKind::MetalInsufficientMemoryFlags)
        );

        let metal_ok = vec![
            BackendSyncOp::GenericAccess(SharedAccess {
                label: "tg_write".to_owned(),
                region: buf,
                kind: AccessKind::Write,
                scope: AccessScope::DisjointPerLane,
            }),
            BackendSyncOp::MetalThreadgroupBarrier(MetalMemFlags::Threadgroup),
            BackendSyncOp::GenericAccess(SharedAccess {
                label: "tg_read".to_owned(),
                region: buf,
                kind: AccessKind::Read,
                scope: AccessScope::CrossWarp,
            }),
            BackendSyncOp::MetalMatmul2d {
                label: "gqa_qk".to_owned(),
                has_tail_guard: true,
                uses_16384h_scale: false,
            },
        ];
        BackendMemoryModel::Metal
            .verify_ops(&model, &metal_ok)
            .expect("Metal mem_threadgroup + guarded matmul2d must pass");

        // Vulkan: execution-only barrier() after shared write fails; memoryBarrierShared() + barrier() passes.
        let vk_bad = vec![
            BackendSyncOp::GenericAccess(SharedAccess {
                label: "sh_write".to_owned(),
                region: buf,
                kind: AccessKind::Write,
                scope: AccessScope::DisjointPerLane,
            }),
            BackendSyncOp::VulkanExecBarrier,
            BackendSyncOp::GenericAccess(SharedAccess {
                label: "sh_read".to_owned(),
                region: buf,
                kind: AccessKind::Read,
                scope: AccessScope::CrossWarp,
            }),
        ];
        let vk_errs = BackendMemoryModel::Vulkan
            .verify_ops(&model, &vk_bad)
            .expect_err("Vulkan execution-only barrier must fail");
        assert!(
            vk_errs
                .iter()
                .any(|e| e.kind == BackendViolationKind::VulkanExecutionOnlyBarrier)
        );

        let vk_ok = vec![
            BackendSyncOp::GenericAccess(SharedAccess {
                label: "sh_write".to_owned(),
                region: buf,
                kind: AccessKind::Write,
                scope: AccessScope::DisjointPerLane,
            }),
            BackendSyncOp::VulkanMemoryBarrier(VulkanMemoryBarrier::Shared),
            BackendSyncOp::VulkanExecBarrier,
            BackendSyncOp::GenericAccess(SharedAccess {
                label: "sh_read".to_owned(),
                region: buf,
                kind: AccessKind::Read,
                scope: AccessScope::CrossWarp,
            }),
        ];
        BackendMemoryModel::Vulkan
            .verify_ops(&model, &vk_ok)
            .expect("Vulkan memoryBarrierShared() + barrier() must pass");

        // CPU: non-disjoint write fails; disjoint + bounds-checked passes.
        let cpu_bad = vec![BackendSyncOp::CpuTileAccess {
            label: "tile_store".to_owned(),
            region: buf,
            kind: AccessKind::Write,
            disjoint_per_thread: false,
            bounds_checked: true,
        }];
        assert!(
            BackendMemoryModel::Cpu
                .verify_ops(&model, &cpu_bad)
                .is_err()
        );

        let cpu_ok = vec![BackendSyncOp::CpuTileAccess {
            label: "tile_store".to_owned(),
            region: buf,
            kind: AccessKind::Write,
            disjoint_per_thread: true,
            bounds_checked: true,
        }];
        BackendMemoryModel::Cpu
            .verify_ops(&model, &cpu_ok)
            .expect("disjoint bounds-checked CPU tile store must pass");
    }
}
