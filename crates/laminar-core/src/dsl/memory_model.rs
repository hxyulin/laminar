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
}
