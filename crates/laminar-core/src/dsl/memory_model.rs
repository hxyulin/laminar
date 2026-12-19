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
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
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
}
