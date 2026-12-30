//! Four Deterministic Verification & Synthesis Passes over [`crate::dsl::block_ir::BlockKernel`].
//!
//! [`run_block_passes`] executes all four passes in strict order:
//! 1. **Pass 1 — Uniformity & Barrier Legality** ([`verify_uniformity`])
//! 2. **Pass 2 — Memory-Model & Barrier Synthesis** ([`synthesize_memory_barriers`])
//! 3. **Pass 3 — Alignment, Bounds & Precision-Safety** ([`verify_alignment_bounds_and_codecs`])
//! 4. **Pass 4 — Shared-Memory Lifetime & Epoch Race Verification** ([`verify_shared_memory_epochs`])

mod pass1;
mod pass2;
mod pass3;
mod pass4;
#[cfg(any(test, kani))]
mod tests;

use std::{collections::BTreeMap, fmt};

use serde::{Deserialize, Serialize};

use crate::dsl::{
    block_ir::{BlockKernel, Uniformity},
    memory_model::{BackendMemoryModel, BackendMemoryViolation},
};

pub use pass1::{GuardedOp, UniformityIssue, verify_uniformity};
pub use pass2::{BarrierIssue, MemoryRead, synthesize_memory_barriers};
pub use pass3::verify_alignment_bounds_and_codecs;
pub use pass4::{required_reduce_slots, verify_shared_memory_epochs};

/// Summary report returned when all four `BlockIr` passes succeed.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BlockPassReport {
    /// Final lattice uniformity inferred for every local variable and ABI scalar parameter.
    pub uniformity_vars: BTreeMap<String, Uniformity>,
    /// Number of [`SyncOp`](crate::dsl::block_ir::SyncOp) barriers synthesized/upgraded by Pass 2.
    pub barriers_synthesized: usize,
    /// Number of [`BlockStmt::BlockReduce`](crate::dsl::block_ir::BlockStmt::BlockReduce) ops
    /// upgraded with `trailing_barrier = true` by Pass 2.
    pub trailing_barriers_inserted: usize,
    /// Number of vectorized / async-copy alignment proofs verified by Pass 3.
    pub checked_vec_accesses: usize,
    /// Number of [`BlockQuantAccess`](crate::dsl::block_ir::BlockQuantAccess) bounds proofs verified by Pass 3.
    pub checked_quant_accesses: usize,
    /// Number of [`MmaTileOp`](crate::dsl::block_ir::MmaTileOp) tail guards verified by Pass 3.
    pub checked_mma_ops: usize,
    /// Total CTA shared-memory footprint in bytes checked by Pass 4.
    pub shared_bytes_total: usize,
    /// Backends verified race-free by Pass 4 (`[Cuda, Metal, Vulkan, Cpu]`).
    pub verified_backends: Vec<BackendMemoryModel>,
}

/// Deterministic error returned by one of the four `BlockIr` verification passes.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum BlockPassError {
    /// Pass 0/1: Kernel still contains unspecialized `ComptimeIf`/`ComptimeFor` nodes or an
    /// invalid comptime expression.
    UnspecializedComptime {
        /// Explanation.
        detail: String,
    },
    /// Pass 4: `SharedAlloc::init_values` length exceeds the allocation's element count.
    InvalidSharedInit {
        /// Shared allocation name.
        name: String,
        /// Explanation.
        detail: String,
    },
    /// Pass 1: `UniformIf` or `UniformFor` depended on a non-`CtaUniform` expression.
    NonUniformControlFlow {
        /// Construct name (`UniformIf`, `UniformFor`).
        construct: String,
        /// Observed uniformity and explanation.
        detail: String,
    },
    /// Pass 1: `UniformEarlyReturn` depended on a non-`CtaUniform` predicate.
    DivergentEarlyReturn {
        /// Explanation.
        detail: String,
    },
    /// Pass 2: Generic shared-memory read or kernel exit observed an unwaited `AsyncCopy`.
    UnwaitedAsyncCopy {
        /// Offending operation label.
        label: String,
        /// Explanation.
        detail: String,
    },
    /// Pass 2: Mutable global buffer read executed before `Pdl(PdlOp::Wait)` while PDL is active.
    PdlPreWaitMutableRead {
        /// Offending global buffer parameter name.
        buf: String,
        /// Explanation.
        detail: String,
    },
    /// Pass 2: `UniformEarlyReturn` executes before `Pdl(PdlOp::Wait)` on a non-read-only PDL
    /// kernel (`#5088` CFG-completeness class).
    PdlEarlyReturnBeforeWait {
        /// Offending kernel name.
        kernel: String,
        /// Explanation.
        detail: String,
    },
    /// Pass 3: Invalid source, destination or byte width for an asynchronous copy.
    InvalidAsyncCopy {
        /// Diagnostic label.
        label: String,
        /// Explanation.
        detail: String,
    },
    /// Pass 3: Wide vector load/store or 16B `cp.async` lacked any alignment proof.
    UnalignedVectorAccess {
        /// Access label.
        label: String,
        /// Required alignment in bytes.
        required_bytes: usize,
        /// Explanation.
        detail: String,
    },
    /// Pass 3: `AlignProof::StaticMultiple` could not be symbolically proved on the index expression.
    AlignmentProofFailed {
        /// Access label.
        label: String,
        /// Required alignment in bytes.
        required_bytes: usize,
        /// Explanation.
        detail: String,
    },
    /// Pass 3: `AlignProof::RuntimeGuarded` had no matching active dominating guard.
    MissingRuntimeAlignmentGuard {
        /// Access label.
        label: String,
        /// Required alignment in bytes.
        required_bytes: usize,
        /// Missing guard identifier.
        guard_expr: String,
    },
    /// Pass 3: `BlockQuantAccess` had trivial `n_blocks` or lacked a bounds guard / predication.
    UnguardedQuantAccess {
        /// Access label.
        label: String,
        /// Explanation.
        detail: String,
    },
    /// Pass 3: `MmaTileOp` on `DeviceTensor` inside a dynamic loop lacked a non-empty `UniformGuarded` tail fallback.
    UncheckedMmaTail {
        /// MMA operation label.
        label: String,
        /// Explanation.
        detail: String,
    },
    /// Pass 3: Invalid [`SwizzleMode`](crate::dsl::block_ir::SwizzleMode) parameters (`bits > 4` or `shift < 1`).
    InvalidSwizzle {
        /// Operation label.
        label: String,
        /// Explanation.
        detail: String,
    },
    /// Pass 3: Invalid [`BlockType::TileFragment`](crate::dsl::block_ir::BlockType::TileFragment) declaration, use, or dimension mismatch.
    InvalidTileFragment {
        /// Operation label or fragment name.
        label: String,
        /// Explanation.
        detail: String,
    },
    /// Pass 3: Forbidden `F16 * 16384.0` fast-math overflow pattern detected.
    Fp16FastMathOverflow {
        /// Explanation.
        detail: String,
    },
    /// Pass 4: Shared-memory allocation referenced by a statement was not declared in `shared_allocs`.
    UndeclaredSharedAlloc {
        /// Missing shared-memory symbol name.
        name: String,
    },
    /// Pass 4: `BlockReduce` scratch allocation has fewer elements than required by `backend`.
    ReduceScratchTooSmall {
        /// Scratch allocation name.
        scratch: String,
        /// Allocated element count.
        allocated_slots: usize,
        /// Minimum slots required by `backend`.
        required_slots: usize,
        /// Reduction width in lanes.
        width: u32,
        /// Backend whose scratch requirement was violated.
        backend: BackendMemoryModel,
    },
    /// Pass 4: CTA shared-memory footprint exceeded hardware capacity for a target backend.
    SmemCapacityExceeded {
        /// Total bytes allocated.
        used_bytes: usize,
        /// Hardware limit in bytes.
        limit_bytes: usize,
        /// Backend whose capacity was exceeded.
        backend: BackendMemoryModel,
    },
    /// Pass 4: [`BackendMemoryModel::verify_ops`] detected one or more synchronization/race violations.
    MemoryModelViolation {
        /// Backend where violations occurred.
        backend: BackendMemoryModel,
        /// Violations returned by `BackendMemoryModel::verify_ops`.
        violations: Vec<BackendMemoryViolation>,
    },
}

impl fmt::Display for BlockPassError {
    #[expect(
        clippy::too_many_lines,
        reason = "Formats all Pass 0-4 BlockPassError variants with actionable diagnostics."
    )]
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnspecializedComptime { detail } => {
                write!(f, "[BlockIr Pass 0] unspecialized comptime node: {detail}")
            }
            Self::InvalidSharedInit { name, detail } => {
                write!(
                    f,
                    "[BlockIr Pass 4] invalid shared-memory init_values for `{name}`: {detail}"
                )
            }
            Self::NonUniformControlFlow { construct, detail } => {
                write!(
                    f,
                    "[BlockIr Pass 1] non-uniform {construct} control flow: {detail}"
                )
            }
            Self::DivergentEarlyReturn { detail } => {
                write!(f, "[BlockIr Pass 1] divergent early return: {detail}")
            }
            Self::UnwaitedAsyncCopy { label, detail } => {
                write!(
                    f,
                    "[BlockIr Pass 2] unwaited async copy at `{label}`: {detail}"
                )
            }
            Self::PdlPreWaitMutableRead { buf, detail } => {
                write!(
                    f,
                    "[BlockIr Pass 2] PDL pre-wait mutable read of `{buf}`: {detail}"
                )
            }
            Self::PdlEarlyReturnBeforeWait { kernel, detail } => {
                write!(
                    f,
                    "[BlockIr Pass 2] PDL early return before Pdl(Wait) in `{kernel}`: {detail}"
                )
            }
            Self::InvalidAsyncCopy { label, detail } => {
                write!(
                    f,
                    "[BlockIr Pass 3] invalid asynchronous copy `{label}`: {detail}"
                )
            }
            Self::UnalignedVectorAccess {
                label,
                required_bytes,
                detail,
            } => write!(
                f,
                "[BlockIr Pass 3] unaligned {required_bytes}B vector/async access `{label}`: {detail}"
            ),
            Self::AlignmentProofFailed {
                label,
                required_bytes,
                detail,
            } => write!(
                f,
                "[BlockIr Pass 3] static {required_bytes}B alignment proof failed for `{label}`: {detail}"
            ),
            Self::MissingRuntimeAlignmentGuard {
                label,
                required_bytes,
                guard_expr,
            } => write!(
                f,
                "[BlockIr Pass 3] runtime {required_bytes}B alignment guard `{guard_expr}` missing for `{label}`"
            ),
            Self::UnguardedQuantAccess { label, detail } => {
                write!(
                    f,
                    "[BlockIr Pass 3] unguarded block-quant access `{label}`: {detail}"
                )
            }
            Self::UncheckedMmaTail { label, detail } => {
                write!(
                    f,
                    "[BlockIr Pass 3] unchecked MMA tile tail `{label}`: {detail}"
                )
            }
            Self::InvalidSwizzle { label, detail } => {
                write!(
                    f,
                    "[BlockIr Pass 3] invalid swizzle mode on `{label}`: {detail}"
                )
            }
            Self::InvalidTileFragment { label, detail } => {
                write!(
                    f,
                    "[BlockIr Pass 3] invalid tile fragment `{label}`: {detail}"
                )
            }
            Self::Fp16FastMathOverflow { detail } => {
                write!(
                    f,
                    "[BlockIr Pass 3] forbidden F16 * 16384.0 fast-math overflow: {detail}"
                )
            }
            Self::UndeclaredSharedAlloc { name } => {
                write!(
                    f,
                    "[BlockIr Pass 4] shared-memory allocation `{name}` is not declared in kernel.shared_allocs"
                )
            }
            Self::ReduceScratchTooSmall {
                scratch,
                allocated_slots,
                required_slots,
                width,
                backend,
            } => write!(
                f,
                "[BlockIr Pass 4] BlockReduce scratch `{scratch}` has {allocated_slots} slot(s), \
                 but {backend:?} requires at least {required_slots} slot(s) for width={width}"
            ),
            Self::SmemCapacityExceeded {
                used_bytes,
                limit_bytes,
                backend,
            } => write!(
                f,
                "[BlockIr Pass 4] shared-memory footprint {used_bytes} B exceeds {backend:?} limit {limit_bytes} B"
            ),
            Self::MemoryModelViolation {
                backend,
                violations,
            } => {
                let first = violations
                    .first()
                    .map_or("unknown violation", |v| v.message.as_str());
                write!(
                    f,
                    "[BlockIr Pass 4] {backend:?} memory-model verification failed ({} violation(s)): {first}",
                    violations.len()
                )
            }
        }
    }
}

impl std::error::Error for BlockPassError {}

/// Specializes and optimizes `kernel` for the four passes.
pub(crate) fn prepare_block_kernel(kernel: &mut BlockKernel) -> Result<(), BlockPassError> {
    if crate::dsl::block_comptime::has_unspecialized_comptime(kernel) {
        let specialized =
            crate::dsl::block_comptime::specialize_block_kernel(kernel, &BTreeMap::new()).map_err(
                |detail| BlockPassError::UnspecializedComptime {
                    detail: detail.to_string(),
                },
            )?;
        *kernel = specialized;
    }
    let _ = crate::dsl::block_opt::optimize_block_kernel(kernel);
    Ok(())
}

/// Executes all four deterministic verification and synthesis passes on `kernel`.
///
/// # Errors
/// Returns the first [`BlockPassError`] detected across Passes 1–4.
pub fn run_block_passes(kernel: &mut BlockKernel) -> Result<BlockPassReport, BlockPassError> {
    prepare_block_kernel(kernel)?;
    let uniformity_vars = verify_uniformity(kernel)?;
    let (barriers_synthesized, trailing_barriers_inserted) = synthesize_memory_barriers(kernel)?;
    let (checked_vec_accesses, checked_quant_accesses, checked_mma_ops) =
        verify_alignment_bounds_and_codecs(kernel)?;
    let (shared_bytes_total, verified_backends) = verify_shared_memory_epochs(kernel)?;

    Ok(BlockPassReport {
        uniformity_vars,
        barriers_synthesized,
        trailing_barriers_inserted,
        checked_vec_accesses,
        checked_quant_accesses,
        checked_mma_ops,
        shared_bytes_total,
        verified_backends,
    })
}
