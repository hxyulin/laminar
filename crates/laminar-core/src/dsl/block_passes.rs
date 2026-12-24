//! Four Deterministic Verification & Synthesis Passes over [`crate::dsl::block_ir::BlockKernel`].
//!
//! [`run_block_passes`] executes all four passes in strict order:
//! 1. **Pass 1 — Uniformity & Barrier Legality** (`verify_uniformity`):
//!    Lattice analysis (`CtaUniform < WarpUniform < LaneVarying`) over all expressions and
//!    assignments; rejects any `UniformIf`, `UniformFor`, or `UniformEarlyReturn` whose
//!    condition/bounds depend on `ThreadIdx`/`LaneId` or a variable tainted inside `LanePredicated`.
//! 2. **Pass 2 — Memory-Model & Barrier Synthesis** (`synthesize_memory_barriers`):
//!    Linear + 2-pass loop fixed-point tracking `dirty_shared`, `dirty_global`,
//!    `async_uncommitted`, `async_in_flight`, and `pdl_waited`. Automatically synthesizes:
//!    - Vulkan `memoryBarrierShared()` / `groupMemoryBarrier()` / `memoryBarrierBuffer()`
//!    - Metal `mem_flags::mem_threadgroup` / `mem_device | mem_threadgroup`
//!    - CUDA `cp.async` drain (`cuda_drain_async_groups = Some(0)`) ahead of `Sync`
//!    - `BlockReduce::trailing_barrier = true` whenever scratch is reused in loops or multiple reductions
//!
//!    Rejects unwaited `cp.async` consumption and pre-`PdlWait` reads of mutable buffers.
//! 3. **Pass 3 — Alignment, Bounds & Precision-Safety** (`verify_alignment_bounds_and_codecs`):
//!    - Symbolically proves `AlignProof::StaticMultiple` on index expressions and validates
//!      `AlignProof::RuntimeGuarded` against active dominating guards (catching odd-`n_blk`
//!      misaligned `uint4`/`ushort` loads).
//!    - Verifies every [`BlockQuantAccess`] has a non-trivial `n_blocks` bound and either
//!      `predicated == true` or a dominating `< n_blocks` guard (catching MXFP4 OOB reads).
//!    - Verifies every [`MmaTileOp`] reading `DeviceTensor` inside a dynamic/ring loop carries
//!      `MmaTailGuard::UniformGuarded` with non-empty `tail_fallback` (catching Metal 4
//!      `matmul2d` partial-tile OOB).
//!    - Rejects any `F16 * 16384.0` fast-math overflow pattern.
//! 4. **Pass 4 — Shared-Memory Lifetime & Epoch Race Verification** (`verify_shared_memory_epochs`):
//!    Builds [`CtaMemoryModel`] + `Vec<BackendSyncOp>` directly from `kernel.shared_allocs`
//!    and `kernel.body`, checks shared-memory capacity limits, and runs
//!    [`BackendMemoryModel::verify_ops`] across all 4 backends (`Cuda`, `Metal`, `Vulkan`, `Cpu`).

use std::{
    collections::{BTreeMap, BTreeSet},
    fmt,
};

use serde::{Deserialize, Serialize};

use crate::dsl::{
    abi::KernelAbiParam,
    block_ir::{
        AlignProof, AsyncCopyOp, BlockBinaryOp, BlockExpr, BlockKernel, BlockQuantAccess,
        BlockStmt, CopyTileOp, ForStep, FragStoreOp, LaneStmt, MemSpace, MmaAccumOp, MmaSourceKind,
        MmaTailGuard, MmaTileOp, PdlOp, ScalarType, SwizzleMode, SyncKind, SyncOp, SyncScope,
        Uniformity, VecLoadStore,
    },
    memory_model::{
        AccessKind, AccessScope, BackendMemoryModel, BackendMemoryViolation, BackendSyncOp,
        CtaMemoryModel, MetalMemFlags, SharedAccess, VulkanMemoryBarrier,
    },
    schedule::{CUDA_MAX_SMEM_BYTES, METAL_MAX_SMEM_BYTES, VULKAN_MAX_SMEM_BYTES},
};

/// Summary report returned when all four `BlockIr` passes succeed.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BlockPassReport {
    /// Final lattice uniformity inferred for every local variable and ABI scalar parameter.
    pub uniformity_vars: BTreeMap<String, Uniformity>,
    /// Number of [`SyncOp`] barriers synthesized/upgraded by Pass 2.
    pub barriers_synthesized: usize,
    /// Number of [`BlockStmt::BlockReduce`] ops upgraded with `trailing_barrier = true` by Pass 2.
    pub trailing_barriers_inserted: usize,
    /// Number of vectorized / async-copy alignment proofs verified by Pass 3.
    pub checked_vec_accesses: usize,
    /// Number of [`BlockQuantAccess`] bounds proofs verified by Pass 3.
    pub checked_quant_accesses: usize,
    /// Number of [`MmaTileOp`] tail guards verified by Pass 3.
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
    /// Pass 3: Invalid [`SwizzleMode`] parameters (`bits > 4` or `shift < 1`).
    InvalidSwizzle {
        /// Operation label.
        label: String,
        /// Explanation.
        detail: String,
    },
    /// Pass 3: Invalid [`BlockType::TileFragment`] declaration, use, or dimension mismatch.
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
        reason = "Formats all Pass 1-4 BlockPassError variants with actionable diagnostics."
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

/// Executes all four deterministic verification and synthesis passes on `kernel`.
///
/// # Errors
/// Returns the first [`BlockPassError`] detected across Passes 1–4.
pub fn run_block_passes(kernel: &mut BlockKernel) -> Result<BlockPassReport, BlockPassError> {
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

// ============================================================================
// Pass 1 — Uniformity & Barrier Legality
// ============================================================================

/// Runs Pass 1 (`CtaUniform < WarpUniform < LaneVarying` lattice analysis) over `kernel`.
///
/// # Errors
/// Rejects any `UniformIf`, `UniformFor`, or `UniformEarlyReturn` whose condition or bounds
/// are not [`Uniformity::CtaUniform`].
pub fn verify_uniformity(
    kernel: &BlockKernel,
) -> Result<BTreeMap<String, Uniformity>, BlockPassError> {
    if crate::dsl::block_comptime::has_unspecialized_comptime(kernel) {
        return Err(BlockPassError::UnspecializedComptime {
            detail: format!(
                "kernel `{}` contains unspecialized ComptimeIf/ComptimeFor nodes; run Pass 0 (`specialize_block_kernel`) before Pass 1",
                kernel.name
            ),
        });
    }
    let mut env = BTreeMap::new();
    for param in &kernel.abi.params {
        if let KernelAbiParam::Scalar(s) = param {
            env.insert(s.name.clone(), Uniformity::CtaUniform);
        }
    }
    check_block_stmts_uniformity(&kernel.body, Uniformity::CtaUniform, &mut env)?;
    Ok(env)
}

fn expr_uniformity(expr: &BlockExpr, env: &BTreeMap<String, Uniformity>) -> Uniformity {
    match expr {
        BlockExpr::IntLit(..)
        | BlockExpr::UIntLit(..)
        | BlockExpr::FloatLit(..)
        | BlockExpr::BoolLit(_) => Uniformity::CtaUniform,
        BlockExpr::Var(name) => env.get(name).copied().unwrap_or(Uniformity::CtaUniform),
        BlockExpr::Builtin(b) => b.uniformity(),
        BlockExpr::Cast { expr, .. }
        | BlockExpr::CodecConvert { expr, .. }
        | BlockExpr::Unary { expr, .. } => expr_uniformity(expr, env),
        BlockExpr::Binary { lhs, rhs, .. } => {
            expr_uniformity(lhs, env).join(expr_uniformity(rhs, env))
        }
        BlockExpr::Fma { a, b, c } | BlockExpr::Dot4I8 { a, b, acc: c } => expr_uniformity(a, env)
            .join(expr_uniformity(b, env))
            .join(expr_uniformity(c, env)),
        BlockExpr::Select {
            cond,
            then_val,
            else_val,
        } => expr_uniformity(cond, env)
            .join(expr_uniformity(then_val, env))
            .join(expr_uniformity(else_val, env)),
        BlockExpr::Load { space, index, .. } => match space {
            MemSpace::Register => Uniformity::LaneVarying,
            MemSpace::Global | MemSpace::Shared | MemSpace::Constant => expr_uniformity(index, env),
        },
        BlockExpr::VecLoad(v) => expr_uniformity(&v.index, env),
        BlockExpr::VecExtract { vec, .. } => expr_uniformity(vec, env),
        BlockExpr::QuantRead(q) => {
            let mut u = expr_uniformity(&q.data_base, env)
                .join(expr_uniformity(&q.scale_base, env))
                .join(expr_uniformity(&q.block_index, env))
                .join(expr_uniformity(&q.elem_in_block, env));
            if let Some(outer) = &q.outer_scale {
                u = u.join(expr_uniformity(outer, env));
            }
            u
        }
        BlockExpr::WarpShuffleXor { value, mask } => {
            expr_uniformity(value, env).join(expr_uniformity(mask, env))
        }
        BlockExpr::WarpReduce { value, .. } => match expr_uniformity(value, env) {
            Uniformity::CtaUniform => Uniformity::CtaUniform,
            Uniformity::WarpUniform | Uniformity::LaneVarying => Uniformity::WarpUniform,
        },
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "Handles uniformity propagation and validation across all BlockStmt variants."
)]
fn check_block_stmts_uniformity(
    stmts: &[BlockStmt],
    ctrl: Uniformity,
    env: &mut BTreeMap<String, Uniformity>,
) -> Result<(), BlockPassError> {
    for stmt in stmts {
        match stmt {
            BlockStmt::Let { name, expr, .. } => {
                let u = expr_uniformity(expr, env).join(ctrl);
                env.insert(name.clone(), u);
            }
            BlockStmt::LocalArray { name, .. } => {
                env.insert(name.clone(), Uniformity::LaneVarying);
            }
            BlockStmt::Assign { name, expr } => {
                let prev = env.get(name).copied().unwrap_or(Uniformity::CtaUniform);
                let u = prev.join(expr_uniformity(expr, env)).join(ctrl);
                env.insert(name.clone(), u);
            }
            BlockStmt::AtomicRmw { dst, .. } => {
                if let Some(var) = dst {
                    env.insert(var.clone(), Uniformity::LaneVarying);
                }
            }
            BlockStmt::Store { .. }
            | BlockStmt::VecStore(_)
            | BlockStmt::Sync(_)
            | BlockStmt::AsyncCopy(_)
            | BlockStmt::Pdl(_)
            | BlockStmt::Comment(_) => {}
            BlockStmt::BlockReduce { dst, .. } => {
                // CTA-wide reduction broadcasts an identical scalar to every thread.
                env.insert(dst.clone(), Uniformity::CtaUniform);
            }
            BlockStmt::UniformEarlyReturn { cond } => {
                let u = expr_uniformity(cond, env).join(ctrl);
                if u != Uniformity::CtaUniform {
                    return Err(BlockPassError::DivergentEarlyReturn {
                        detail: format!(
                            "UniformEarlyReturn predicate has uniformity {u:?} (expected CtaUniform); \
                             a thread-divergent early return deadlocks subsequent CTA barriers"
                        ),
                    });
                }
            }
            BlockStmt::UniformIf {
                cond,
                then_body,
                else_body,
            } => {
                let u = expr_uniformity(cond, env).join(ctrl);
                if u != Uniformity::CtaUniform {
                    return Err(BlockPassError::NonUniformControlFlow {
                        construct: "UniformIf".to_owned(),
                        detail: format!(
                            "UniformIf condition has uniformity {u:?} (expected CtaUniform); \
                             use LanePredicated or LaneIf for lane-varying conditions"
                        ),
                    });
                }
                let mut then_env = env.clone();
                check_block_stmts_uniformity(then_body, ctrl, &mut then_env)?;
                let mut else_env = env.clone();
                check_block_stmts_uniformity(else_body, ctrl, &mut else_env)?;
                merge_uniformity_envs(env, &then_env);
                merge_uniformity_envs(env, &else_env);
            }
            BlockStmt::UniformFor {
                var,
                start,
                end,
                step,
                body,
                ..
            } => {
                let su = expr_uniformity(start, env).join(ctrl);
                let eu = expr_uniformity(end, env).join(ctrl);
                let step_u = match step {
                    ForStep::Add(s) => expr_uniformity(s, env).join(ctrl),
                    ForStep::Shr(_) => ctrl,
                };
                if su != Uniformity::CtaUniform
                    || eu != Uniformity::CtaUniform
                    || step_u != Uniformity::CtaUniform
                {
                    return Err(BlockPassError::NonUniformControlFlow {
                        construct: "UniformFor".to_owned(),
                        detail: format!(
                            "UniformFor `{var}` bounds/step uniformity ({su:?}, {eu:?}, {step_u:?}) \
                             must all be CtaUniform; use LaneFor for lane-varying loops"
                        ),
                    });
                }
                env.insert(var.clone(), Uniformity::CtaUniform);
                // Two-pass fixed-point so loop-carried taint propagates back to loop start.
                for _ in 0..2 {
                    check_block_stmts_uniformity(body, ctrl, env)?;
                }
            }
            BlockStmt::LanePredicated { cond, body } => {
                let lane_ctrl = ctrl.join(expr_uniformity(cond, env));
                check_lane_stmts_uniformity(body, lane_ctrl, env);
            }
            BlockStmt::LaneIf {
                cond,
                then_body,
                else_body,
            } => {
                let lane_ctrl = ctrl.join(expr_uniformity(cond, env));
                check_lane_stmts_uniformity(then_body, lane_ctrl, env);
                check_lane_stmts_uniformity(else_body, lane_ctrl, env);
            }
            BlockStmt::LaneFor {
                var,
                start,
                end,
                step,
                body,
                ..
            } => {
                let step_u = match step {
                    ForStep::Add(s) => expr_uniformity(s, env),
                    ForStep::Shr(_) => Uniformity::CtaUniform,
                };
                let iv_u = ctrl
                    .join(expr_uniformity(start, env))
                    .join(expr_uniformity(end, env))
                    .join(step_u);
                env.insert(var.clone(), iv_u);
                for _ in 0..2 {
                    check_lane_stmts_uniformity(body, iv_u, env);
                }
            }
            BlockStmt::MmaTile(mma) => {
                if let Some(comp) = &mma.compute {
                    for (field, expr) in [
                        ("lda", &comp.lda),
                        ("ldb", &comp.ldb),
                        ("a_offset", &comp.a_offset),
                        ("b_offset", &comp.b_offset),
                        ("m_valid", &comp.m_valid),
                        ("n_valid", &comp.n_valid),
                    ] {
                        let u = expr_uniformity(expr, env).join(ctrl);
                        if u != Uniformity::CtaUniform {
                            return Err(BlockPassError::NonUniformControlFlow {
                                construct: format!("MmaTile::compute::{field}"),
                                detail: format!(
                                    "MMA compute `{}` field `{field}` has uniformity {u:?} (expected CtaUniform)",
                                    mma.label
                                ),
                            });
                        }
                    }
                    if let Some(d) = &comp.direct_dst {
                        for (field, expr) in [("ldc", &d.ldc), ("c_offset", &d.c_offset)] {
                            let u = expr_uniformity(expr, env).join(ctrl);
                            if u != Uniformity::CtaUniform {
                                return Err(BlockPassError::NonUniformControlFlow {
                                    construct: format!("MmaTile::compute::direct_dst::{field}"),
                                    detail: format!(
                                        "MMA direct_dst `{}` field `{field}` has uniformity {u:?} (expected CtaUniform)",
                                        mma.label
                                    ),
                                });
                            }
                        }
                    }
                }
                check_block_stmts_uniformity(&mma.fast_body, ctrl, env)?;
                if let MmaTailGuard::UniformGuarded {
                    guard_cond,
                    tail_fallback,
                } = &mma.tail_guard
                {
                    let u = expr_uniformity(guard_cond, env).join(ctrl);
                    if u != Uniformity::CtaUniform {
                        return Err(BlockPassError::NonUniformControlFlow {
                            construct: "MmaTile::UniformGuarded".to_owned(),
                            detail: format!(
                                "MMA tail guard `{}` has uniformity {u:?} (expected CtaUniform)",
                                mma.label
                            ),
                        });
                    }
                    check_block_stmts_uniformity(tail_fallback, ctrl, env)?;
                }
            }
            BlockStmt::CopyTile(ct) => {
                for (field, expr) in [
                    ("src_offset", Some(&ct.src_offset)),
                    ("src_stride", Some(&ct.src_stride)),
                    ("dst_offset", Some(&ct.dst_offset)),
                    ("dst_stride", Some(&ct.dst_stride)),
                    ("row_limit", ct.row_limit.as_ref()),
                    ("col_limit", ct.col_limit.as_ref()),
                ] {
                    if let Some(expr) = expr {
                        let u = expr_uniformity(expr, env).join(ctrl);
                        if u != Uniformity::CtaUniform {
                            return Err(BlockPassError::NonUniformControlFlow {
                                construct: format!("CopyTile::{field}"),
                                detail: format!(
                                    "CopyTile `{}` field `{field}` has uniformity {u:?} (expected CtaUniform)",
                                    ct.label
                                ),
                            });
                        }
                    }
                }
            }
            BlockStmt::FragZero { name, .. } => {
                if ctrl != Uniformity::CtaUniform {
                    return Err(BlockPassError::NonUniformControlFlow {
                        construct: "FragZero".to_owned(),
                        detail: format!(
                            "FragZero `{name}` executed under non-CtaUniform control ({ctrl:?})"
                        ),
                    });
                }
                env.insert(name.clone(), Uniformity::LaneVarying);
            }
            BlockStmt::MmaAccum(ma) => {
                for (field, expr) in [
                    ("a_offset", &ma.a_offset),
                    ("a_stride", &ma.a_stride),
                    ("b_offset", &ma.b_offset),
                    ("b_stride", &ma.b_stride),
                ] {
                    let u = expr_uniformity(expr, env).join(ctrl);
                    if u != Uniformity::CtaUniform {
                        return Err(BlockPassError::NonUniformControlFlow {
                            construct: format!("MmaAccum::{field}"),
                            detail: format!(
                                "MmaAccum `{}` field `{field}` has uniformity {u:?} (expected CtaUniform)",
                                ma.label
                            ),
                        });
                    }
                }
            }
            BlockStmt::FragStore(fs) => {
                for (field, expr) in [
                    ("dst_offset", Some(&fs.dst_offset)),
                    ("dst_stride", Some(&fs.dst_stride)),
                    ("row_limit", fs.row_limit.as_ref()),
                    ("col_limit", fs.col_limit.as_ref()),
                ] {
                    if let Some(expr) = expr {
                        let u = expr_uniformity(expr, env).join(ctrl);
                        if u != Uniformity::CtaUniform {
                            return Err(BlockPassError::NonUniformControlFlow {
                                construct: format!("FragStore::{field}"),
                                detail: format!(
                                    "FragStore `{}` field `{field}` has uniformity {u:?} (expected CtaUniform)",
                                    fs.label
                                ),
                            });
                        }
                    }
                }
                if let Some(MmaTailGuard::UniformGuarded {
                    guard_cond,
                    tail_fallback,
                }) = &fs.guard
                {
                    let u = expr_uniformity(guard_cond, env).join(ctrl);
                    if u != Uniformity::CtaUniform {
                        return Err(BlockPassError::NonUniformControlFlow {
                            construct: "FragStore::UniformGuarded".to_owned(),
                            detail: format!(
                                "FragStore tail guard `{}` has uniformity {u:?} (expected CtaUniform)",
                                fs.label
                            ),
                        });
                    }
                    check_block_stmts_uniformity(tail_fallback, ctrl, env)?;
                }
            }
            BlockStmt::ComptimeIf { .. } | BlockStmt::ComptimeFor { .. } => {
                return Err(BlockPassError::UnspecializedComptime {
                    detail: "ComptimeIf/ComptimeFor must be specialized by Pass 0 before Pass 1"
                        .to_owned(),
                });
            }
        }
    }
    Ok(())
}

fn check_lane_stmts_uniformity(
    stmts: &[LaneStmt],
    ctrl: Uniformity,
    env: &mut BTreeMap<String, Uniformity>,
) {
    for stmt in stmts {
        match stmt {
            LaneStmt::Let { name, expr, .. } => {
                let u = expr_uniformity(expr, env).join(ctrl);
                env.insert(name.clone(), u);
            }
            LaneStmt::LocalArray { name, .. } => {
                env.insert(name.clone(), Uniformity::LaneVarying);
            }
            LaneStmt::Assign { name, expr } => {
                let prev = env.get(name).copied().unwrap_or(Uniformity::CtaUniform);
                let u = prev.join(expr_uniformity(expr, env)).join(ctrl);
                env.insert(name.clone(), u);
            }
            LaneStmt::AtomicRmw { dst, .. } => {
                if let Some(var) = dst {
                    env.insert(var.clone(), Uniformity::LaneVarying);
                }
            }
            LaneStmt::Store { .. }
            | LaneStmt::VecStore(_)
            | LaneStmt::Comment(_)
            | LaneStmt::ComptimeIf { .. }
            | LaneStmt::ComptimeFor { .. } => {}
            LaneStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                let sub_ctrl = ctrl.join(expr_uniformity(cond, env));
                check_lane_stmts_uniformity(then_body, sub_ctrl, env);
                check_lane_stmts_uniformity(else_body, sub_ctrl, env);
            }
            LaneStmt::For {
                var,
                start,
                end,
                step,
                body,
                ..
            } => {
                let step_u = match step {
                    ForStep::Add(s) => expr_uniformity(s, env),
                    ForStep::Shr(_) => Uniformity::CtaUniform,
                };
                let sub_ctrl = ctrl
                    .join(expr_uniformity(start, env))
                    .join(expr_uniformity(end, env))
                    .join(step_u);
                env.insert(var.clone(), sub_ctrl);
                for _ in 0..2 {
                    check_lane_stmts_uniformity(body, sub_ctrl, env);
                }
            }
        }
    }
}

fn merge_uniformity_envs(
    dst: &mut BTreeMap<String, Uniformity>,
    src: &BTreeMap<String, Uniformity>,
) {
    for (k, &v) in src {
        dst.entry(k.clone())
            .and_modify(|e| *e = e.join(v))
            .or_insert(v);
    }
}

// ============================================================================
// Pass 2 — Memory-Model & Barrier Synthesis
// ============================================================================

#[derive(Clone, Debug, Default)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "Tracks orthogonal memory-visibility and async-proxy state flags in Pass 2."
)]
struct MemFlowState {
    dirty_shared: bool,
    dirty_global: bool,
    async_uncommitted: bool,
    async_in_flight: bool,
    async_committed_groups: usize,
    async_waited_needs_sync: bool,
    pdl_waited: bool,
    reduce_scratch_seen: BTreeSet<String>,
}

impl MemFlowState {
    fn join_from(&mut self, other: &Self) {
        self.dirty_shared |= other.dirty_shared;
        self.dirty_global |= other.dirty_global;
        self.async_uncommitted |= other.async_uncommitted;
        self.async_in_flight |= other.async_in_flight;
        self.async_committed_groups = self
            .async_committed_groups
            .max(other.async_committed_groups);
        self.async_waited_needs_sync |= other.async_waited_needs_sync;
        self.pdl_waited &= other.pdl_waited;
        for s in &other.reduce_scratch_seen {
            self.reduce_scratch_seen.insert(s.clone());
        }
    }
}

/// Runs Pass 2 (memory-model tracking and barrier synthesis) on `kernel`, mutating `SyncOp`
/// and `BlockReduce` flags in place.
///
/// # Errors
/// Rejects unwaited `AsyncCopy` consumption and mutable global loads ahead of `Pdl(Wait)`.
pub fn synthesize_memory_barriers(
    kernel: &mut BlockKernel,
) -> Result<(usize, usize), BlockPassError> {
    // Count how many times each scratch buffer is referenced by BlockReduce across the kernel.
    let mut reduce_counts: BTreeMap<String, usize> = BTreeMap::new();
    count_block_reduces(&kernel.body, &mut reduce_counts);

    let mut state = MemFlowState {
        pdl_waited: !kernel.pdl.enabled,
        ..MemFlowState::default()
    };
    let mut barriers_synthesized = 0usize;
    let mut trailing_barriers_inserted = 0usize;
    let has_shared = !kernel.shared_allocs.is_empty();
    let pdl_enabled = kernel.pdl.enabled;
    let pdl_ro = kernel.pdl_readonly_buffers.clone();

    synth_block_stmts(
        &mut kernel.body,
        &mut state,
        false,
        has_shared,
        pdl_enabled,
        &pdl_ro,
        &reduce_counts,
        &mut barriers_synthesized,
        &mut trailing_barriers_inserted,
    )?;

    if state.async_uncommitted || state.async_in_flight {
        return Err(BlockPassError::UnwaitedAsyncCopy {
            label: kernel.name.clone(),
            detail: "kernel exits with uncommitted or in-flight cp.async copies".to_owned(),
        });
    }

    Ok((barriers_synthesized, trailing_barriers_inserted))
}

fn count_block_reduces(stmts: &[BlockStmt], counts: &mut BTreeMap<String, usize>) {
    for stmt in stmts {
        match stmt {
            BlockStmt::BlockReduce { scratch, .. } => {
                *counts.entry(scratch.clone()).or_insert(0) += 1;
            }
            BlockStmt::UniformIf {
                then_body,
                else_body,
                ..
            } => {
                count_block_reduces(then_body, counts);
                count_block_reduces(else_body, counts);
            }
            BlockStmt::UniformFor { body, .. } => {
                count_block_reduces(body, counts);
            }
            BlockStmt::MmaTile(mma) => {
                count_block_reduces(&mma.fast_body, counts);
                if let MmaTailGuard::UniformGuarded { tail_fallback, .. } = &mma.tail_guard {
                    count_block_reduces(tail_fallback, counts);
                }
            }
            BlockStmt::FragStore(fs) => {
                if let Some(MmaTailGuard::UniformGuarded { tail_fallback, .. }) = &fs.guard {
                    count_block_reduces(tail_fallback, counts);
                }
            }
            _ => {}
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Tracks shared/global dirty bits, async copy proxy phases, PDL wait ordering, and BlockReduce scratch reuse."
)]
fn synth_block_stmts(
    stmts: &mut [BlockStmt],
    state: &mut MemFlowState,
    in_loop: bool,
    has_shared: bool,
    pdl_enabled: bool,
    pdl_ro: &BTreeSet<String>,
    reduce_counts: &BTreeMap<String, usize>,
    barriers_synthesized: &mut usize,
    trailing_barriers_inserted: &mut usize,
) -> Result<(), BlockPassError> {
    for stmt in stmts {
        match stmt {
            BlockStmt::Let { expr, .. } | BlockStmt::Assign { expr, .. } => {
                check_expr_mem_reads(expr, state, pdl_enabled, pdl_ro)?;
            }
            BlockStmt::LocalArray { .. }
            | BlockStmt::Comment(_)
            | BlockStmt::Pdl(PdlOp::Trigger)
            | BlockStmt::FragZero { .. } => {}
            BlockStmt::AtomicRmw {
                space,
                buf,
                index,
                value,
                ..
            } => {
                check_expr_mem_reads(index, state, pdl_enabled, pdl_ro)?;
                check_expr_mem_reads(value, state, pdl_enabled, pdl_ro)?;
                if *space == MemSpace::Global
                    && pdl_enabled
                    && !state.pdl_waited
                    && !pdl_ro.contains(buf)
                {
                    return Err(BlockPassError::PdlPreWaitMutableRead {
                        buf: buf.clone(),
                        detail: format!(
                            "global AtomicRmw on mutable buffer `{buf}` occurs before Pdl(Wait)"
                        ),
                    });
                }
                if *space == MemSpace::Shared
                    && (state.async_uncommitted
                        || state.async_in_flight
                        || state.async_waited_needs_sync)
                {
                    return Err(BlockPassError::UnwaitedAsyncCopy {
                        label: buf.clone(),
                        detail: format!(
                            "shared AtomicRmw on `{buf}` observes cp.async write without wait_group(0) + CTA Sync"
                        ),
                    });
                }
                match space {
                    MemSpace::Shared => state.dirty_shared = true,
                    MemSpace::Global => state.dirty_global = true,
                    MemSpace::Register | MemSpace::Constant => {}
                }
            }
            BlockStmt::Store {
                space,
                index,
                value,
                ..
            } => {
                check_expr_mem_reads(index, state, pdl_enabled, pdl_ro)?;
                check_expr_mem_reads(value, state, pdl_enabled, pdl_ro)?;
                match space {
                    MemSpace::Shared => state.dirty_shared = true,
                    MemSpace::Global => state.dirty_global = true,
                    MemSpace::Register | MemSpace::Constant => {}
                }
            }
            BlockStmt::VecStore(vs) => {
                check_expr_mem_reads(&vs.index, state, pdl_enabled, pdl_ro)?;
                if let Some(val) = &vs.value {
                    check_expr_mem_reads(val, state, pdl_enabled, pdl_ro)?;
                }
                match vs.space {
                    MemSpace::Shared => state.dirty_shared = true,
                    MemSpace::Global => state.dirty_global = true,
                    MemSpace::Register | MemSpace::Constant => {}
                }
            }
            BlockStmt::UniformEarlyReturn { cond } => {
                check_expr_mem_reads(cond, state, pdl_enabled, pdl_ro)?;
            }
            BlockStmt::Pdl(PdlOp::Wait) => {
                state.pdl_waited = true;
            }
            BlockStmt::AsyncCopy(op) => match op {
                AsyncCopyOp::Copy {
                    src_global,
                    dst_index,
                    src_index,
                    ..
                } => {
                    check_expr_mem_reads(dst_index, state, pdl_enabled, pdl_ro)?;
                    check_expr_mem_reads(src_index, state, pdl_enabled, pdl_ro)?;
                    if pdl_enabled && !state.pdl_waited && !pdl_ro.contains(src_global) {
                        return Err(BlockPassError::PdlPreWaitMutableRead {
                            buf: src_global.clone(),
                            detail: format!(
                                "cp.async reads mutable buffer `{src_global}` before Pdl(Wait)"
                            ),
                        });
                    }
                    state.dirty_shared = true;
                    state.async_uncommitted = true;
                }
                AsyncCopyOp::CommitGroup => {
                    if state.async_uncommitted {
                        state.async_uncommitted = false;
                        state.async_in_flight = true;
                        state.async_committed_groups += 1;
                    }
                }
                AsyncCopyOp::WaitGroup { pending } => {
                    if *pending == 0 {
                        state.async_committed_groups = 0;
                        state.async_in_flight = false;
                        state.async_waited_needs_sync = true;
                    } else if state.async_committed_groups > (*pending as usize) {
                        state.async_committed_groups = *pending as usize;
                        state.async_in_flight = false;
                        state.async_waited_needs_sync = true;
                    }
                }
            },
            BlockStmt::Sync(op) => {
                synthesize_one_sync(op, state, has_shared);
                *barriers_synthesized += 1;
            }
            BlockStmt::BlockReduce {
                value,
                scratch,
                trailing_barrier,
                ..
            } => {
                check_expr_mem_reads(value, state, pdl_enabled, pdl_ro)?;
                let total_uses = reduce_counts.get(scratch).copied().unwrap_or(1);
                if (in_loop || total_uses > 1 || state.reduce_scratch_seen.contains(scratch))
                    && !*trailing_barrier
                {
                    *trailing_barrier = true;
                    *trailing_barriers_inserted += 1;
                }
                state.reduce_scratch_seen.insert(scratch.clone());
                // BlockReduce executes internal CTA barriers; trailing_barrier leaves shared clean.
                if *trailing_barrier {
                    state.dirty_shared = false;
                }
            }
            BlockStmt::UniformIf {
                cond,
                then_body,
                else_body,
            } => {
                check_expr_mem_reads(cond, state, pdl_enabled, pdl_ro)?;
                let mut then_state = state.clone();
                synth_block_stmts(
                    then_body,
                    &mut then_state,
                    in_loop,
                    has_shared,
                    pdl_enabled,
                    pdl_ro,
                    reduce_counts,
                    barriers_synthesized,
                    trailing_barriers_inserted,
                )?;
                let mut else_state = state.clone();
                synth_block_stmts(
                    else_body,
                    &mut else_state,
                    in_loop,
                    has_shared,
                    pdl_enabled,
                    pdl_ro,
                    reduce_counts,
                    barriers_synthesized,
                    trailing_barriers_inserted,
                )?;
                *state = then_state;
                state.join_from(&else_state);
            }
            BlockStmt::UniformFor {
                start,
                end,
                step,
                body,
                ..
            } => {
                check_expr_mem_reads(start, state, pdl_enabled, pdl_ro)?;
                check_expr_mem_reads(end, state, pdl_enabled, pdl_ro)?;
                if let ForStep::Add(s) = step {
                    check_expr_mem_reads(s, state, pdl_enabled, pdl_ro)?;
                }
                // 2-pass loop fixed-point so back-edge dirty bits & scratch reuse synthesize properly.
                let mut iter_state = state.clone();
                let mut dummy_b = 0usize;
                synth_block_stmts(
                    body,
                    &mut iter_state,
                    true,
                    has_shared,
                    pdl_enabled,
                    pdl_ro,
                    reduce_counts,
                    &mut dummy_b,
                    trailing_barriers_inserted,
                )?;
                let mut pass2_state = state.clone();
                pass2_state.join_from(&iter_state);
                synth_block_stmts(
                    body,
                    &mut pass2_state,
                    true,
                    has_shared,
                    pdl_enabled,
                    pdl_ro,
                    reduce_counts,
                    barriers_synthesized,
                    trailing_barriers_inserted,
                )?;
                state.join_from(&pass2_state);
            }
            BlockStmt::LanePredicated { cond, body } => {
                check_expr_mem_reads(cond, state, pdl_enabled, pdl_ro)?;
                synth_lane_stmts(body, state, pdl_enabled, pdl_ro)?;
            }
            BlockStmt::LaneIf {
                cond,
                then_body,
                else_body,
            } => {
                check_expr_mem_reads(cond, state, pdl_enabled, pdl_ro)?;
                let mut ts = state.clone();
                synth_lane_stmts(then_body, &mut ts, pdl_enabled, pdl_ro)?;
                let mut es = state.clone();
                synth_lane_stmts(else_body, &mut es, pdl_enabled, pdl_ro)?;
                *state = ts;
                state.join_from(&es);
            }
            BlockStmt::LaneFor {
                start,
                end,
                step,
                body,
                ..
            } => {
                check_expr_mem_reads(start, state, pdl_enabled, pdl_ro)?;
                check_expr_mem_reads(end, state, pdl_enabled, pdl_ro)?;
                if let ForStep::Add(s) = step {
                    check_expr_mem_reads(s, state, pdl_enabled, pdl_ro)?;
                }
                let mut ls = state.clone();
                synth_lane_stmts(body, &mut ls, pdl_enabled, pdl_ro)?;
                state.join_from(&ls);
            }
            BlockStmt::MmaTile(mma) => {
                if pdl_enabled && !state.pdl_waited {
                    if mma.a_src == MmaSourceKind::DeviceTensor && !pdl_ro.contains(&mma.a_buf) {
                        return Err(BlockPassError::PdlPreWaitMutableRead {
                            buf: mma.a_buf.clone(),
                            detail: format!(
                                "MmaTile `{}` reads mutable device tensor `{}` before Pdl(Wait)",
                                mma.label, mma.a_buf
                            ),
                        });
                    }
                    if mma.b_src == MmaSourceKind::DeviceTensor && !pdl_ro.contains(&mma.b_buf) {
                        return Err(BlockPassError::PdlPreWaitMutableRead {
                            buf: mma.b_buf.clone(),
                            detail: format!(
                                "MmaTile `{}` reads mutable device tensor `{}` before Pdl(Wait)",
                                mma.label, mma.b_buf
                            ),
                        });
                    }
                }
                if (mma.a_src == MmaSourceKind::SharedTile
                    || mma.b_src == MmaSourceKind::SharedTile)
                    && (state.async_uncommitted
                        || state.async_in_flight
                        || state.async_waited_needs_sync)
                {
                    return Err(BlockPassError::UnwaitedAsyncCopy {
                        label: mma.label.clone(),
                        detail: "MmaTile reads shared tile while cp.async copies are still pending"
                            .to_owned(),
                    });
                }
                if let Some(comp) = &mma.compute {
                    check_expr_mem_reads(&comp.lda, state, pdl_enabled, pdl_ro)?;
                    check_expr_mem_reads(&comp.ldb, state, pdl_enabled, pdl_ro)?;
                    check_expr_mem_reads(&comp.a_offset, state, pdl_enabled, pdl_ro)?;
                    check_expr_mem_reads(&comp.b_offset, state, pdl_enabled, pdl_ro)?;
                    check_expr_mem_reads(&comp.m_valid, state, pdl_enabled, pdl_ro)?;
                    check_expr_mem_reads(&comp.n_valid, state, pdl_enabled, pdl_ro)?;
                    if let Some(d) = &comp.direct_dst {
                        check_expr_mem_reads(&d.ldc, state, pdl_enabled, pdl_ro)?;
                        check_expr_mem_reads(&d.c_offset, state, pdl_enabled, pdl_ro)?;
                        state.dirty_global = true;
                    } else {
                        state.dirty_shared = true;
                    }
                }
                if !mma.fast_body.is_empty() {
                    let mut fast_state = state.clone();
                    synth_block_stmts(
                        &mut mma.fast_body,
                        &mut fast_state,
                        in_loop,
                        has_shared,
                        pdl_enabled,
                        pdl_ro,
                        reduce_counts,
                        barriers_synthesized,
                        trailing_barriers_inserted,
                    )?;
                    state.join_from(&fast_state);
                }
                if let MmaTailGuard::UniformGuarded {
                    guard_cond,
                    tail_fallback,
                } = &mut mma.tail_guard
                {
                    check_expr_mem_reads(guard_cond, state, pdl_enabled, pdl_ro)?;
                    let mut fb_state = state.clone();
                    synth_block_stmts(
                        tail_fallback,
                        &mut fb_state,
                        in_loop,
                        has_shared,
                        pdl_enabled,
                        pdl_ro,
                        reduce_counts,
                        barriers_synthesized,
                        trailing_barriers_inserted,
                    )?;
                    state.join_from(&fb_state);
                }
            }
            BlockStmt::CopyTile(ct) => {
                check_expr_mem_reads(&ct.src_offset, state, pdl_enabled, pdl_ro)?;
                check_expr_mem_reads(&ct.src_stride, state, pdl_enabled, pdl_ro)?;
                check_expr_mem_reads(&ct.dst_offset, state, pdl_enabled, pdl_ro)?;
                check_expr_mem_reads(&ct.dst_stride, state, pdl_enabled, pdl_ro)?;
                if let Some(rl) = &ct.row_limit {
                    check_expr_mem_reads(rl, state, pdl_enabled, pdl_ro)?;
                }
                if let Some(cl) = &ct.col_limit {
                    check_expr_mem_reads(cl, state, pdl_enabled, pdl_ro)?;
                }
                if ct.src_space == MemSpace::Global
                    && pdl_enabled
                    && !state.pdl_waited
                    && !pdl_ro.contains(&ct.src_buf)
                {
                    return Err(BlockPassError::PdlPreWaitMutableRead {
                        buf: ct.src_buf.clone(),
                        detail: format!(
                            "CopyTile `{}` reads mutable global buffer `{}` before Pdl(Wait)",
                            ct.label, ct.src_buf
                        ),
                    });
                }
                if ct.src_space == MemSpace::Shared
                    && (state.async_uncommitted
                        || state.async_in_flight
                        || state.async_waited_needs_sync)
                {
                    return Err(BlockPassError::UnwaitedAsyncCopy {
                        label: ct.label.clone(),
                        detail:
                            "CopyTile reads shared tile while cp.async copies are still pending"
                                .to_owned(),
                    });
                }
                if ct.dst_space == MemSpace::Shared {
                    state.dirty_shared = true;
                } else if ct.dst_space == MemSpace::Global {
                    state.dirty_global = true;
                }
            }
            BlockStmt::MmaAccum(ma) => {
                check_expr_mem_reads(&ma.a_offset, state, pdl_enabled, pdl_ro)?;
                check_expr_mem_reads(&ma.a_stride, state, pdl_enabled, pdl_ro)?;
                check_expr_mem_reads(&ma.b_offset, state, pdl_enabled, pdl_ro)?;
                check_expr_mem_reads(&ma.b_stride, state, pdl_enabled, pdl_ro)?;
                if state.async_uncommitted || state.async_in_flight || state.async_waited_needs_sync
                {
                    return Err(BlockPassError::UnwaitedAsyncCopy {
                        label: ma.label.clone(),
                        detail:
                            "MmaAccum reads shared tiles while cp.async copies are still pending"
                                .to_owned(),
                    });
                }
            }
            BlockStmt::FragStore(fs) => {
                check_expr_mem_reads(&fs.dst_offset, state, pdl_enabled, pdl_ro)?;
                check_expr_mem_reads(&fs.dst_stride, state, pdl_enabled, pdl_ro)?;
                if let Some(rl) = &fs.row_limit {
                    check_expr_mem_reads(rl, state, pdl_enabled, pdl_ro)?;
                }
                if let Some(cl) = &fs.col_limit {
                    check_expr_mem_reads(cl, state, pdl_enabled, pdl_ro)?;
                }
                if fs.dst_space == MemSpace::Shared {
                    state.dirty_shared = true;
                } else if fs.dst_space == MemSpace::Global {
                    state.dirty_global = true;
                }
                if let Some(MmaTailGuard::UniformGuarded {
                    guard_cond,
                    tail_fallback,
                }) = &mut fs.guard
                {
                    check_expr_mem_reads(guard_cond, state, pdl_enabled, pdl_ro)?;
                    let mut fb_state = state.clone();
                    synth_block_stmts(
                        tail_fallback,
                        &mut fb_state,
                        in_loop,
                        has_shared,
                        pdl_enabled,
                        pdl_ro,
                        reduce_counts,
                        barriers_synthesized,
                        trailing_barriers_inserted,
                    )?;
                    state.join_from(&fb_state);
                }
            }
            BlockStmt::ComptimeIf { .. } | BlockStmt::ComptimeFor { .. } => {
                return Err(BlockPassError::UnspecializedComptime {
                    detail: "ComptimeIf/ComptimeFor must be specialized by Pass 0 before Pass 2"
                        .to_owned(),
                });
            }
        }
    }
    Ok(())
}

#[expect(
    clippy::too_many_lines,
    reason = "Tracks shared/global dirty bits and PDL wait ordering across all LaneStmt variants."
)]
fn synth_lane_stmts(
    stmts: &[LaneStmt],
    state: &mut MemFlowState,
    pdl_enabled: bool,
    pdl_ro: &BTreeSet<String>,
) -> Result<(), BlockPassError> {
    for stmt in stmts {
        match stmt {
            LaneStmt::Let { expr, .. } | LaneStmt::Assign { expr, .. } => {
                check_expr_mem_reads(expr, state, pdl_enabled, pdl_ro)?;
            }
            LaneStmt::LocalArray { .. } | LaneStmt::Comment(_) => {}
            LaneStmt::ComptimeIf { .. } | LaneStmt::ComptimeFor { .. } => {
                return Err(BlockPassError::UnspecializedComptime {
                    detail:
                        "LaneStmt ComptimeIf/ComptimeFor must be specialized by Pass 0 before Passes 2-4"
                            .to_owned(),
                });
            }
            LaneStmt::AtomicRmw {
                space,
                buf,
                index,
                value,
                ..
            } => {
                check_expr_mem_reads(index, state, pdl_enabled, pdl_ro)?;
                check_expr_mem_reads(value, state, pdl_enabled, pdl_ro)?;
                if *space == MemSpace::Global
                    && pdl_enabled
                    && !state.pdl_waited
                    && !pdl_ro.contains(buf)
                {
                    return Err(BlockPassError::PdlPreWaitMutableRead {
                        buf: buf.clone(),
                        detail: format!(
                            "lane global AtomicRmw on mutable buffer `{buf}` occurs before Pdl(Wait)"
                        ),
                    });
                }
                if *space == MemSpace::Shared
                    && (state.async_uncommitted
                        || state.async_in_flight
                        || state.async_waited_needs_sync)
                {
                    return Err(BlockPassError::UnwaitedAsyncCopy {
                        label: buf.clone(),
                        detail: format!(
                            "lane shared AtomicRmw on `{buf}` observes cp.async write without wait_group(0) + CTA Sync"
                        ),
                    });
                }
                match space {
                    MemSpace::Shared => state.dirty_shared = true,
                    MemSpace::Global => state.dirty_global = true,
                    MemSpace::Register | MemSpace::Constant => {}
                }
            }
            LaneStmt::Store {
                space,
                index,
                value,
                ..
            } => {
                check_expr_mem_reads(index, state, pdl_enabled, pdl_ro)?;
                check_expr_mem_reads(value, state, pdl_enabled, pdl_ro)?;
                match space {
                    MemSpace::Shared => state.dirty_shared = true,
                    MemSpace::Global => state.dirty_global = true,
                    MemSpace::Register | MemSpace::Constant => {}
                }
            }
            LaneStmt::VecStore(vs) => {
                check_expr_mem_reads(&vs.index, state, pdl_enabled, pdl_ro)?;
                if let Some(v) = &vs.value {
                    check_expr_mem_reads(v, state, pdl_enabled, pdl_ro)?;
                }
                match vs.space {
                    MemSpace::Shared => state.dirty_shared = true,
                    MemSpace::Global => state.dirty_global = true,
                    MemSpace::Register | MemSpace::Constant => {}
                }
            }
            LaneStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                check_expr_mem_reads(cond, state, pdl_enabled, pdl_ro)?;
                let mut ts = state.clone();
                synth_lane_stmts(then_body, &mut ts, pdl_enabled, pdl_ro)?;
                let mut es = state.clone();
                synth_lane_stmts(else_body, &mut es, pdl_enabled, pdl_ro)?;
                *state = ts;
                state.join_from(&es);
            }
            LaneStmt::For {
                start,
                end,
                step,
                body,
                ..
            } => {
                check_expr_mem_reads(start, state, pdl_enabled, pdl_ro)?;
                check_expr_mem_reads(end, state, pdl_enabled, pdl_ro)?;
                if let ForStep::Add(s) = step {
                    check_expr_mem_reads(s, state, pdl_enabled, pdl_ro)?;
                }
                let mut ls = state.clone();
                synth_lane_stmts(body, &mut ls, pdl_enabled, pdl_ro)?;
                state.join_from(&ls);
            }
        }
    }
    Ok(())
}

#[expect(
    clippy::too_many_lines,
    reason = "Recursively validates global PDL wait ordering and shared async-copy visibility across all BlockExpr forms."
)]
fn check_expr_mem_reads(
    expr: &BlockExpr,
    state: &MemFlowState,
    pdl_enabled: bool,
    pdl_ro: &BTreeSet<String>,
) -> Result<(), BlockPassError> {
    match expr {
        BlockExpr::IntLit(..)
        | BlockExpr::UIntLit(..)
        | BlockExpr::FloatLit(..)
        | BlockExpr::BoolLit(_)
        | BlockExpr::Var(_)
        | BlockExpr::Builtin(_) => Ok(()),
        BlockExpr::Cast { expr, .. }
        | BlockExpr::CodecConvert { expr, .. }
        | BlockExpr::Unary { expr, .. }
        | BlockExpr::WarpReduce { value: expr, .. } => {
            check_expr_mem_reads(expr, state, pdl_enabled, pdl_ro)
        }
        BlockExpr::Binary { lhs, rhs, .. }
        | BlockExpr::WarpShuffleXor {
            value: lhs,
            mask: rhs,
        } => {
            check_expr_mem_reads(lhs, state, pdl_enabled, pdl_ro)?;
            check_expr_mem_reads(rhs, state, pdl_enabled, pdl_ro)
        }
        BlockExpr::Fma { a, b, c } | BlockExpr::Dot4I8 { a, b, acc: c } => {
            check_expr_mem_reads(a, state, pdl_enabled, pdl_ro)?;
            check_expr_mem_reads(b, state, pdl_enabled, pdl_ro)?;
            check_expr_mem_reads(c, state, pdl_enabled, pdl_ro)
        }
        BlockExpr::Select {
            cond,
            then_val,
            else_val,
        } => {
            check_expr_mem_reads(cond, state, pdl_enabled, pdl_ro)?;
            check_expr_mem_reads(then_val, state, pdl_enabled, pdl_ro)?;
            check_expr_mem_reads(else_val, state, pdl_enabled, pdl_ro)
        }
        BlockExpr::Load {
            space, buf, index, ..
        } => {
            check_expr_mem_reads(index, state, pdl_enabled, pdl_ro)?;
            if *space == MemSpace::Global
                && pdl_enabled
                && !state.pdl_waited
                && !pdl_ro.contains(buf)
            {
                return Err(BlockPassError::PdlPreWaitMutableRead {
                    buf: buf.clone(),
                    detail: format!(
                        "global read of mutable buffer `{buf}` occurs before Pdl(Wait)"
                    ),
                });
            }
            if *space == MemSpace::Shared
                && (state.async_uncommitted
                    || state.async_in_flight
                    || state.async_waited_needs_sync)
            {
                return Err(BlockPassError::UnwaitedAsyncCopy {
                    label: buf.clone(),
                    detail: format!(
                        "generic shared load from `{buf}` observes cp.async write without wait_group(0) + CTA Sync"
                    ),
                });
            }
            Ok(())
        }
        BlockExpr::VecLoad(vl) => {
            check_expr_mem_reads(&vl.index, state, pdl_enabled, pdl_ro)?;
            if vl.space == MemSpace::Global
                && pdl_enabled
                && !state.pdl_waited
                && !pdl_ro.contains(&vl.buf)
            {
                return Err(BlockPassError::PdlPreWaitMutableRead {
                    buf: vl.buf.clone(),
                    detail: format!(
                        "vector global load `{}` of mutable buffer `{}` occurs before Pdl(Wait)",
                        vl.label, vl.buf
                    ),
                });
            }
            if vl.space == MemSpace::Shared
                && (state.async_uncommitted
                    || state.async_in_flight
                    || state.async_waited_needs_sync)
            {
                return Err(BlockPassError::UnwaitedAsyncCopy {
                    label: vl.label.clone(),
                    detail: format!(
                        "vector shared load `{}` observes cp.async write without wait_group(0) + CTA Sync",
                        vl.label
                    ),
                });
            }
            Ok(())
        }
        BlockExpr::VecExtract { vec, .. } => check_expr_mem_reads(vec, state, pdl_enabled, pdl_ro),
        BlockExpr::QuantRead(q) => {
            check_expr_mem_reads(&q.data_base, state, pdl_enabled, pdl_ro)?;
            check_expr_mem_reads(&q.scale_base, state, pdl_enabled, pdl_ro)?;
            check_expr_mem_reads(&q.block_index, state, pdl_enabled, pdl_ro)?;
            check_expr_mem_reads(&q.n_blocks, state, pdl_enabled, pdl_ro)?;
            check_expr_mem_reads(&q.elem_in_block, state, pdl_enabled, pdl_ro)?;
            if let Some(outer) = &q.outer_scale {
                check_expr_mem_reads(outer, state, pdl_enabled, pdl_ro)?;
            }
            if pdl_enabled && !state.pdl_waited {
                if !pdl_ro.contains(&q.data_buf) {
                    return Err(BlockPassError::PdlPreWaitMutableRead {
                        buf: q.data_buf.clone(),
                        detail: format!(
                            "BlockQuantAccess `{}` reads mutable data buffer `{}` before Pdl(Wait)",
                            q.label, q.data_buf
                        ),
                    });
                }
                if !pdl_ro.contains(&q.scale_buf) {
                    return Err(BlockPassError::PdlPreWaitMutableRead {
                        buf: q.scale_buf.clone(),
                        detail: format!(
                            "BlockQuantAccess `{}` reads mutable scale buffer `{}` before Pdl(Wait)",
                            q.label, q.scale_buf
                        ),
                    });
                }
            }
            Ok(())
        }
    }
}

fn synthesize_one_sync(op: &mut SyncOp, state: &mut MemFlowState, has_shared: bool) {
    let need_shared =
        state.dirty_shared || (op.mem_space == MemSpace::Shared && op.kind != SyncKind::ExecOnly);
    let need_global =
        state.dirty_global || (op.mem_space == MemSpace::Global && op.kind != SyncKind::ExecOnly);

    // Synthesize Vulkan GLSL memory barrier (eliminating missing memoryBarrierShared() bugs).
    op.synthesized.vulkan_mem = match (need_shared, need_global) {
        (true, true) => VulkanMemoryBarrier::Group,
        (true, false) => VulkanMemoryBarrier::Shared,
        (false, true) => VulkanMemoryBarrier::Buffer,
        (false, false) => {
            if has_shared && matches!(op.scope, SyncScope::Cta) {
                VulkanMemoryBarrier::Shared
            } else {
                VulkanMemoryBarrier::None
            }
        }
    };

    // Synthesize Metal mem_flags.
    op.synthesized.metal_flags = match (need_shared, need_global) {
        (true, true) => MetalMemFlags::DeviceAndThreadgroup,
        (true, false) => MetalMemFlags::Threadgroup,
        (false, true) => MetalMemFlags::Device,
        (false, false) => {
            if has_shared && matches!(op.scope, SyncScope::Cta) {
                MetalMemFlags::Threadgroup
            } else {
                MetalMemFlags::None
            }
        }
    };

    // Synthesize CUDA async-copy drain if cp.async preceded this CTA barrier.
    if matches!(op.scope, SyncScope::Cta | SyncScope::Cluster) {
        if state.async_uncommitted || state.async_in_flight {
            op.synthesized.cuda_drain_async_groups = Some(0);
            state.async_uncommitted = false;
            state.async_in_flight = false;
            state.async_waited_needs_sync = false;
        } else if state.async_waited_needs_sync {
            state.async_waited_needs_sync = false;
        }
        state.dirty_shared = false;
        if need_global {
            state.dirty_global = false;
        }
    }
}

// ============================================================================
// Pass 3 — Alignment, Bounds & Precision-Safety
// ============================================================================

#[derive(Clone, Default)]
struct ProofEnv {
    /// Known guaranteed positive divisor for each variable (e.g. `c = tid * 2` -> factor 2).
    known_factors: BTreeMap<String, usize>,
    /// Active dominating boolean guard expressions (`UniformIf`, `LanePredicated`, `LaneIf`, loop bounds).
    active_guards: Vec<BlockExpr>,
    /// Currently nested inside a dynamic-bound loop.
    in_dynamic_loop: bool,
    /// Declared register-resident [`BlockType::TileFragment`] accumulators: `name -> (rows, cols, elem_ty)`.
    fragments: BTreeMap<String, (u8, u8, ScalarType)>,
}

/// Runs Pass 3 (alignment proofs, `BlockQuantAccess` bounds, `MmaTileOp` tail guards,
/// and `F16 * 16384.0` overflow rejection).
///
/// # Errors
/// Returns a Pass 3 [`BlockPassError`] on the first proof or safety violation.
pub fn verify_alignment_bounds_and_codecs(
    kernel: &BlockKernel,
) -> Result<(usize, usize, usize), BlockPassError> {
    let mut env = ProofEnv::default();
    let mut vec_count = 0usize;
    let mut quant_count = 0usize;
    let mut mma_count = 0usize;
    verify_block_stmts_pass3(
        &kernel.body,
        &mut env,
        &mut vec_count,
        &mut quant_count,
        &mut mma_count,
    )?;
    Ok((vec_count, quant_count, mma_count))
}

#[expect(
    clippy::too_many_lines,
    reason = "Walks all BlockStmt forms maintaining dominating guard predicates, symbolic divisibility factors, and dynamic loop depth."
)]
fn verify_block_stmts_pass3(
    stmts: &[BlockStmt],
    env: &mut ProofEnv,
    vec_count: &mut usize,
    quant_count: &mut usize,
    mma_count: &mut usize,
) -> Result<(), BlockPassError> {
    for stmt in stmts {
        match stmt {
            BlockStmt::Let { name, expr, .. } => {
                verify_expr_pass3(expr, env, vec_count, quant_count)?;
                let factor = symbolic_factor(expr, &env.known_factors);
                env.known_factors.insert(name.clone(), factor);
            }
            BlockStmt::Assign { name, expr } => {
                verify_expr_pass3(expr, env, vec_count, quant_count)?;
                let factor = symbolic_factor(expr, &env.known_factors);
                let prev = env.known_factors.get(name).copied().unwrap_or(1);
                env.known_factors
                    .insert(name.clone(), gcd_usize(prev, factor));
            }
            BlockStmt::LocalArray { .. }
            | BlockStmt::Sync(_)
            | BlockStmt::Pdl(_)
            | BlockStmt::Comment(_)
            | BlockStmt::AsyncCopy(AsyncCopyOp::CommitGroup | AsyncCopyOp::WaitGroup { .. }) => {}
            BlockStmt::AtomicRmw {
                dst, index, value, ..
            } => {
                verify_expr_pass3(index, env, vec_count, quant_count)?;
                verify_expr_pass3(value, env, vec_count, quant_count)?;
                if let Some(var) = dst {
                    env.known_factors.insert(var.clone(), 1);
                }
            }
            BlockStmt::Store {
                elem_ty,
                index,
                value,
                align,
                buf,
                ..
            } => {
                verify_expr_pass3(index, env, vec_count, quant_count)?;
                verify_expr_pass3(value, env, vec_count, quant_count)?;
                verify_scalar_align(buf, *elem_ty, index, align, env)?;
            }
            BlockStmt::VecStore(vs) => {
                verify_expr_pass3(&vs.index, env, vec_count, quant_count)?;
                if let Some(v) = &vs.value {
                    verify_expr_pass3(v, env, vec_count, quant_count)?;
                }
                verify_vec_align(vs, env)?;
                *vec_count += 1;
            }
            BlockStmt::AsyncCopy(AsyncCopyOp::Copy {
                label,
                dst_index,
                src_index,
                bytes,
                align,
                ..
            }) => {
                verify_expr_pass3(dst_index, env, vec_count, quant_count)?;
                verify_expr_pass3(src_index, env, vec_count, quant_count)?;
                verify_align_proof(label, *bytes, 1, src_index, align, env)?;
                *vec_count += 1;
            }
            BlockStmt::BlockReduce { value, .. } => {
                verify_expr_pass3(value, env, vec_count, quant_count)?;
            }
            BlockStmt::UniformEarlyReturn { cond } => {
                verify_expr_pass3(cond, env, vec_count, quant_count)?;
                // Subsequent statements are dominated by `!cond`.
                env.active_guards.push(negate_guard(cond));
            }
            BlockStmt::UniformIf {
                cond,
                then_body,
                else_body,
            } => {
                verify_expr_pass3(cond, env, vec_count, quant_count)?;
                let mut then_env = env.clone();
                then_env.active_guards.push(cond.clone());
                verify_block_stmts_pass3(
                    then_body,
                    &mut then_env,
                    vec_count,
                    quant_count,
                    mma_count,
                )?;
                let mut else_env = env.clone();
                else_env.active_guards.push(negate_guard(cond));
                verify_block_stmts_pass3(
                    else_body,
                    &mut else_env,
                    vec_count,
                    quant_count,
                    mma_count,
                )?;
            }
            BlockStmt::UniformFor {
                var,
                start,
                end,
                step,
                body,
                ..
            } => {
                verify_expr_pass3(start, env, vec_count, quant_count)?;
                verify_expr_pass3(end, env, vec_count, quant_count)?;
                if let ForStep::Add(s) = step {
                    verify_expr_pass3(s, env, vec_count, quant_count)?;
                }
                let mut loop_env = env.clone();
                let is_dynamic = eval_const_u64(end).is_none();
                loop_env.in_dynamic_loop |= is_dynamic;
                let iv_factor = match step {
                    ForStep::Add(s) => gcd_usize(
                        symbolic_factor(start, &env.known_factors),
                        symbolic_factor(s, &env.known_factors),
                    ),
                    ForStep::Shr(_) => 1,
                };
                loop_env.known_factors.insert(var.clone(), iv_factor);
                if matches!(step, ForStep::Add(_)) {
                    loop_env
                        .active_guards
                        .push(BlockExpr::var(var.clone()).bin(BlockBinaryOp::Lt, end.clone()));
                }
                verify_block_stmts_pass3(body, &mut loop_env, vec_count, quant_count, mma_count)?;
            }
            BlockStmt::LanePredicated { cond, body } => {
                verify_expr_pass3(cond, env, vec_count, quant_count)?;
                let mut sub = env.clone();
                sub.active_guards.push(cond.clone());
                verify_lane_stmts_pass3(body, &mut sub, vec_count, quant_count)?;
            }
            BlockStmt::LaneIf {
                cond,
                then_body,
                else_body,
            } => {
                verify_expr_pass3(cond, env, vec_count, quant_count)?;
                let mut te = env.clone();
                te.active_guards.push(cond.clone());
                verify_lane_stmts_pass3(then_body, &mut te, vec_count, quant_count)?;
                let mut ee = env.clone();
                ee.active_guards.push(negate_guard(cond));
                verify_lane_stmts_pass3(else_body, &mut ee, vec_count, quant_count)?;
            }
            BlockStmt::LaneFor {
                var,
                start,
                end,
                step,
                body,
                ..
            } => {
                verify_expr_pass3(start, env, vec_count, quant_count)?;
                verify_expr_pass3(end, env, vec_count, quant_count)?;
                if let ForStep::Add(s) = step {
                    verify_expr_pass3(s, env, vec_count, quant_count)?;
                }
                let mut le = env.clone();
                let iv_factor = match step {
                    ForStep::Add(s) => gcd_usize(
                        symbolic_factor(start, &env.known_factors),
                        symbolic_factor(s, &env.known_factors),
                    ),
                    ForStep::Shr(_) => 1,
                };
                le.known_factors.insert(var.clone(), iv_factor);
                if matches!(step, ForStep::Add(_)) {
                    le.active_guards
                        .push(BlockExpr::var(var.clone()).bin(BlockBinaryOp::Lt, end.clone()));
                }
                verify_lane_stmts_pass3(body, &mut le, vec_count, quant_count)?;
            }
            BlockStmt::MmaTile(mma) => {
                if let Some(comp) = &mma.compute {
                    verify_expr_pass3(&comp.lda, env, vec_count, quant_count)?;
                    verify_expr_pass3(&comp.ldb, env, vec_count, quant_count)?;
                    verify_expr_pass3(&comp.a_offset, env, vec_count, quant_count)?;
                    verify_expr_pass3(&comp.b_offset, env, vec_count, quant_count)?;
                    verify_expr_pass3(&comp.m_valid, env, vec_count, quant_count)?;
                    verify_expr_pass3(&comp.n_valid, env, vec_count, quant_count)?;
                    if let Some(d) = &comp.direct_dst {
                        verify_expr_pass3(&d.ldc, env, vec_count, quant_count)?;
                        verify_expr_pass3(&d.c_offset, env, vec_count, quant_count)?;
                    }
                }
                verify_block_stmts_pass3(&mma.fast_body, env, vec_count, quant_count, mma_count)?;
                verify_mma_tail_guard(mma, env, vec_count, quant_count, mma_count)?;
                *mma_count += 1;
            }
            BlockStmt::CopyTile(ct) => {
                verify_copy_tile_pass3(ct, env, vec_count, quant_count)?;
            }
            BlockStmt::FragZero {
                name,
                rows,
                cols,
                elem_ty,
            } => {
                if *rows == 0 || *cols == 0 || !rows.is_multiple_of(8) || !cols.is_multiple_of(8) {
                    return Err(BlockPassError::InvalidTileFragment {
                        label: name.clone(),
                        detail: format!(
                            "FragZero `{name}` dimensions ({rows}x{cols}) must be non-zero multiples of 8"
                        ),
                    });
                }
                env.fragments.insert(name.clone(), (*rows, *cols, *elem_ty));
            }
            BlockStmt::MmaAccum(ma) => {
                verify_mma_accum_pass3(ma, env, vec_count, quant_count)?;
                *mma_count += 1;
            }
            BlockStmt::FragStore(fs) => {
                verify_frag_store_pass3(fs, env, vec_count, quant_count, mma_count)?;
            }
            BlockStmt::ComptimeIf { .. } | BlockStmt::ComptimeFor { .. } => {
                return Err(BlockPassError::UnspecializedComptime {
                    detail: "ComptimeIf/ComptimeFor must be specialized by Pass 0 before Pass 3"
                        .to_owned(),
                });
            }
        }
    }
    Ok(())
}

fn verify_lane_stmts_pass3(
    stmts: &[LaneStmt],
    env: &mut ProofEnv,
    vec_count: &mut usize,
    quant_count: &mut usize,
) -> Result<(), BlockPassError> {
    for stmt in stmts {
        match stmt {
            LaneStmt::Let { name, expr, .. } => {
                verify_expr_pass3(expr, env, vec_count, quant_count)?;
                let factor = symbolic_factor(expr, &env.known_factors);
                env.known_factors.insert(name.clone(), factor);
            }
            LaneStmt::Assign { name, expr } => {
                verify_expr_pass3(expr, env, vec_count, quant_count)?;
                let factor = symbolic_factor(expr, &env.known_factors);
                let prev = env.known_factors.get(name).copied().unwrap_or(1);
                env.known_factors
                    .insert(name.clone(), gcd_usize(prev, factor));
            }
            LaneStmt::LocalArray { .. } | LaneStmt::Comment(_) => {}
            LaneStmt::ComptimeIf { .. } | LaneStmt::ComptimeFor { .. } => {
                return Err(BlockPassError::UnspecializedComptime {
                    detail:
                        "LaneStmt ComptimeIf/ComptimeFor must be specialized by Pass 0 before Passes 2-4"
                            .to_owned(),
                });
            }
            LaneStmt::AtomicRmw {
                dst, index, value, ..
            } => {
                verify_expr_pass3(index, env, vec_count, quant_count)?;
                verify_expr_pass3(value, env, vec_count, quant_count)?;
                if let Some(var) = dst {
                    env.known_factors.insert(var.clone(), 1);
                }
            }
            LaneStmt::Store {
                elem_ty,
                index,
                value,
                align,
                buf,
                ..
            } => {
                verify_expr_pass3(index, env, vec_count, quant_count)?;
                verify_expr_pass3(value, env, vec_count, quant_count)?;
                verify_scalar_align(buf, *elem_ty, index, align, env)?;
            }
            LaneStmt::VecStore(vs) => {
                verify_expr_pass3(&vs.index, env, vec_count, quant_count)?;
                if let Some(v) = &vs.value {
                    verify_expr_pass3(v, env, vec_count, quant_count)?;
                }
                verify_vec_align(vs, env)?;
                *vec_count += 1;
            }
            LaneStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                verify_expr_pass3(cond, env, vec_count, quant_count)?;
                let mut te = env.clone();
                te.active_guards.push(cond.clone());
                verify_lane_stmts_pass3(then_body, &mut te, vec_count, quant_count)?;
                let mut ee = env.clone();
                ee.active_guards.push(negate_guard(cond));
                verify_lane_stmts_pass3(else_body, &mut ee, vec_count, quant_count)?;
            }
            LaneStmt::For {
                var,
                start,
                end,
                step,
                body,
                ..
            } => {
                verify_expr_pass3(start, env, vec_count, quant_count)?;
                verify_expr_pass3(end, env, vec_count, quant_count)?;
                if let ForStep::Add(s) = step {
                    verify_expr_pass3(s, env, vec_count, quant_count)?;
                }
                let mut le = env.clone();
                let iv_factor = match step {
                    ForStep::Add(s) => gcd_usize(
                        symbolic_factor(start, &env.known_factors),
                        symbolic_factor(s, &env.known_factors),
                    ),
                    ForStep::Shr(_) => 1,
                };
                le.known_factors.insert(var.clone(), iv_factor);
                if matches!(step, ForStep::Add(_)) {
                    le.active_guards
                        .push(BlockExpr::var(var.clone()).bin(BlockBinaryOp::Lt, end.clone()));
                }
                verify_lane_stmts_pass3(body, &mut le, vec_count, quant_count)?;
            }
        }
    }
    Ok(())
}

fn verify_expr_pass3(
    expr: &BlockExpr,
    env: &ProofEnv,
    vec_count: &mut usize,
    quant_count: &mut usize,
) -> Result<(), BlockPassError> {
    match expr {
        BlockExpr::IntLit(..)
        | BlockExpr::UIntLit(..)
        | BlockExpr::FloatLit(..)
        | BlockExpr::BoolLit(_)
        | BlockExpr::Var(_)
        | BlockExpr::Builtin(_) => Ok(()),
        BlockExpr::Cast { expr, .. }
        | BlockExpr::CodecConvert { expr, .. }
        | BlockExpr::Unary { expr, .. }
        | BlockExpr::WarpReduce { value: expr, .. } => {
            verify_expr_pass3(expr, env, vec_count, quant_count)
        }
        BlockExpr::Binary { op, lhs, rhs } => {
            if *op == BlockBinaryOp::Mul && (is_f16_16384_lit(lhs) || is_f16_16384_lit(rhs)) {
                return Err(BlockPassError::Fp16FastMathOverflow {
                    detail: "F16 multiplication by 16384.0 overflows under Metal fast-math; \
                             use QuantDecodeMode::BitConstructF16 or LutF32 instead"
                        .to_owned(),
                });
            }
            verify_expr_pass3(lhs, env, vec_count, quant_count)?;
            verify_expr_pass3(rhs, env, vec_count, quant_count)
        }
        BlockExpr::Fma { a, b, c } => {
            if is_f16_16384_lit(a) || is_f16_16384_lit(b) {
                return Err(BlockPassError::Fp16FastMathOverflow {
                    detail: "F16 FMA with 16384.0 overflows under Metal fast-math".to_owned(),
                });
            }
            verify_expr_pass3(a, env, vec_count, quant_count)?;
            verify_expr_pass3(b, env, vec_count, quant_count)?;
            verify_expr_pass3(c, env, vec_count, quant_count)
        }
        BlockExpr::Dot4I8 { a, b, acc } => {
            verify_expr_pass3(a, env, vec_count, quant_count)?;
            verify_expr_pass3(b, env, vec_count, quant_count)?;
            verify_expr_pass3(acc, env, vec_count, quant_count)
        }
        BlockExpr::Select {
            cond,
            then_val,
            else_val,
        } => {
            verify_expr_pass3(cond, env, vec_count, quant_count)?;
            verify_expr_pass3(then_val, env, vec_count, quant_count)?;
            verify_expr_pass3(else_val, env, vec_count, quant_count)
        }
        BlockExpr::Load {
            buf,
            elem_ty,
            index,
            align,
            ..
        } => {
            verify_expr_pass3(index, env, vec_count, quant_count)?;
            verify_scalar_align(buf, *elem_ty, index, align, env)
        }
        BlockExpr::VecLoad(vl) => {
            verify_expr_pass3(&vl.index, env, vec_count, quant_count)?;
            verify_vec_align(vl, env)?;
            *vec_count += 1;
            Ok(())
        }
        BlockExpr::VecExtract { vec, .. } => verify_expr_pass3(vec, env, vec_count, quant_count),
        BlockExpr::QuantRead(q) => {
            verify_expr_pass3(&q.data_base, env, vec_count, quant_count)?;
            verify_expr_pass3(&q.scale_base, env, vec_count, quant_count)?;
            verify_expr_pass3(&q.block_index, env, vec_count, quant_count)?;
            verify_expr_pass3(&q.n_blocks, env, vec_count, quant_count)?;
            verify_expr_pass3(&q.elem_in_block, env, vec_count, quant_count)?;
            if let Some(outer) = &q.outer_scale {
                verify_expr_pass3(outer, env, vec_count, quant_count)?;
            }
            verify_quant_access(q, env)?;
            *quant_count += 1;
            Ok(())
        }
        BlockExpr::WarpShuffleXor { value, mask } => {
            verify_expr_pass3(value, env, vec_count, quant_count)?;
            verify_expr_pass3(mask, env, vec_count, quant_count)
        }
    }
}

fn is_f16_16384_lit(expr: &BlockExpr) -> bool {
    match expr {
        BlockExpr::FloatLit(v, ScalarType::F16) => (v.abs() - 16384.0).abs() < 1e-6,
        BlockExpr::Cast {
            expr,
            to: ScalarType::F16,
        } => matches!(
            expr.as_ref(),
            BlockExpr::FloatLit(v, _) if (v.abs() - 16384.0).abs() < 1e-6
        ),
        _ => false,
    }
}

fn verify_scalar_align(
    buf: &str,
    elem_ty: ScalarType,
    index: &BlockExpr,
    align: &AlignProof,
    env: &ProofEnv,
) -> Result<(), BlockPassError> {
    match align {
        AlignProof::Unaligned => Ok(()),
        AlignProof::StaticMultiple(req) => {
            verify_align_proof(buf, *req, elem_ty.byte_size(), index, align, env)
        }
        AlignProof::RuntimeGuarded { alignment, .. } => {
            verify_align_proof(buf, *alignment, elem_ty.byte_size(), index, align, env)
        }
    }
}

fn verify_vec_align(vs: &VecLoadStore, env: &ProofEnv) -> Result<(), BlockPassError> {
    let required_bytes = vs.access_bytes();
    verify_align_proof(
        &vs.label,
        required_bytes,
        vs.elem_ty.byte_size(),
        &vs.index,
        &vs.align,
        env,
    )
}

fn verify_align_proof(
    label: &str,
    required_bytes: usize,
    elem_bytes: usize,
    index: &BlockExpr,
    align: &AlignProof,
    env: &ProofEnv,
) -> Result<(), BlockPassError> {
    if required_bytes <= elem_bytes && matches!(align, AlignProof::Unaligned) {
        return Ok(());
    }
    match align {
        AlignProof::Unaligned => Err(BlockPassError::UnalignedVectorAccess {
            label: label.to_owned(),
            required_bytes,
            detail: format!(
                "{required_bytes}-byte access `{label}` requires AlignProof::StaticMultiple or RuntimeGuarded"
            ),
        }),
        AlignProof::StaticMultiple(claimed) => {
            let need = required_bytes.max(*claimed);
            let idx_factor = symbolic_factor(index, &env.known_factors);
            let byte_factor = idx_factor.saturating_mul(elem_bytes);
            if need == 0 || !byte_factor.is_multiple_of(need) {
                return Err(BlockPassError::AlignmentProofFailed {
                    label: label.to_owned(),
                    required_bytes: need,
                    detail: format!(
                        "symbolic byte-offset factor is {byte_factor}B (elem={elem_bytes}B * idx_factor={idx_factor}), \
                         which is not a proven multiple of {need}B (e.g., dynamic odd stride / odd n_blk)"
                    ),
                });
            }
            Ok(())
        }
        AlignProof::RuntimeGuarded {
            alignment,
            guard_expr,
        } => {
            let need = required_bytes.max(*alignment);
            if !has_dominating_alignment_guard(&env.active_guards, guard_expr, need) {
                return Err(BlockPassError::MissingRuntimeAlignmentGuard {
                    label: label.to_owned(),
                    required_bytes: need,
                    guard_expr: guard_expr.clone(),
                });
            }
            Ok(())
        }
    }
}

fn verify_quant_access(q: &BlockQuantAccess, env: &ProofEnv) -> Result<(), BlockPassError> {
    if eval_const_u64(&q.n_blocks) == Some(0) {
        return Err(BlockPassError::UnguardedQuantAccess {
            label: q.label.clone(),
            detail: "BlockQuantAccess has trivial zero `n_blocks` bound".to_owned(),
        });
    }
    if q.predicated {
        return Ok(());
    }
    if has_dominating_upper_bound(&env.active_guards, &q.block_index, &q.n_blocks) {
        return Ok(());
    }
    Err(BlockPassError::UnguardedQuantAccess {
        label: q.label.clone(),
        detail: format!(
            "BlockQuantAccess `{}` on `{}`/`{}` is neither predicated nor dominated by a `< n_blocks` bounds guard",
            q.label, q.data_buf, q.scale_buf
        ),
    })
}

fn verify_swizzle_mode(label: &str, swizzle: SwizzleMode) -> Result<(), BlockPassError> {
    if let SwizzleMode::Xor { bits, shift, .. } = swizzle
        && (bits > 4 || shift < 1)
    {
        return Err(BlockPassError::InvalidSwizzle {
            label: label.to_owned(),
            detail: format!(
                "SwizzleMode::Xor requires bits <= 4 and shift >= 1, got bits={bits}, shift={shift}"
            ),
        });
    }
    Ok(())
}

fn verify_copy_tile_pass3(
    ct: &CopyTileOp,
    env: &ProofEnv,
    vec_count: &mut usize,
    quant_count: &mut usize,
) -> Result<(), BlockPassError> {
    if ct.rows == 0 || ct.cols == 0 {
        return Err(BlockPassError::InvalidTileFragment {
            label: ct.label.clone(),
            detail: format!(
                "CopyTile `{}` requires non-zero tile dimensions, got {}x{}",
                ct.label, ct.rows, ct.cols
            ),
        });
    }
    if !matches!(ct.src_space, MemSpace::Global | MemSpace::Shared)
        || !matches!(ct.dst_space, MemSpace::Global | MemSpace::Shared)
    {
        return Err(BlockPassError::InvalidTileFragment {
            label: ct.label.clone(),
            detail: format!(
                "CopyTile `{}` only supports Global/Shared transfers (got {:?} -> {:?})",
                ct.label, ct.src_space, ct.dst_space
            ),
        });
    }
    verify_swizzle_mode(&ct.label, ct.swizzle)?;
    verify_expr_pass3(&ct.src_offset, env, vec_count, quant_count)?;
    verify_expr_pass3(&ct.src_stride, env, vec_count, quant_count)?;
    verify_expr_pass3(&ct.dst_offset, env, vec_count, quant_count)?;
    verify_expr_pass3(&ct.dst_stride, env, vec_count, quant_count)?;
    if let Some(rl) = &ct.row_limit {
        verify_expr_pass3(rl, env, vec_count, quant_count)?;
    }
    if let Some(cl) = &ct.col_limit {
        verify_expr_pass3(cl, env, vec_count, quant_count)?;
    }
    if !matches!(ct.align, AlignProof::Unaligned) {
        let check_offset = if ct.src_space == MemSpace::Global {
            &ct.src_offset
        } else {
            &ct.dst_offset
        };
        verify_scalar_align(&ct.label, ct.elem_ty, check_offset, &ct.align, env)?;
        *vec_count += 1;
    }
    Ok(())
}

fn verify_mma_accum_pass3(
    ma: &MmaAccumOp,
    env: &ProofEnv,
    vec_count: &mut usize,
    quant_count: &mut usize,
) -> Result<(), BlockPassError> {
    verify_swizzle_mode(&ma.label, ma.a_swizzle)?;
    verify_swizzle_mode(&ma.label, ma.b_swizzle)?;
    if ma.m == 0
        || ma.n == 0
        || ma.k == 0
        || !ma.m.is_multiple_of(8)
        || !ma.n.is_multiple_of(8)
        || !ma.k.is_multiple_of(8)
    {
        return Err(BlockPassError::InvalidTileFragment {
            label: ma.label.clone(),
            detail: format!(
                "MmaAccum `{}` dimensions ({}x{}x{}) must be non-zero multiples of 8",
                ma.label, ma.m, ma.n, ma.k
            ),
        });
    }
    let Some(&(frag_rows, frag_cols, _)) = env.fragments.get(&ma.acc) else {
        return Err(BlockPassError::InvalidTileFragment {
            label: ma.label.clone(),
            detail: format!(
                "MmaAccum `{}` references undeclared TileFragment `{}` (declare with FragZero first)",
                ma.label, ma.acc
            ),
        });
    };
    if frag_rows != ma.m || frag_cols != ma.n {
        return Err(BlockPassError::InvalidTileFragment {
            label: ma.label.clone(),
            detail: format!(
                "MmaAccum `{}` dimensions ({}x{}) do not match TileFragment `{}` ({frag_rows}x{frag_cols})",
                ma.label, ma.m, ma.n, ma.acc
            ),
        });
    }
    verify_expr_pass3(&ma.a_offset, env, vec_count, quant_count)?;
    verify_expr_pass3(&ma.a_stride, env, vec_count, quant_count)?;
    verify_expr_pass3(&ma.b_offset, env, vec_count, quant_count)?;
    verify_expr_pass3(&ma.b_stride, env, vec_count, quant_count)?;
    Ok(())
}

fn verify_frag_store_pass3(
    fs: &FragStoreOp,
    env: &mut ProofEnv,
    vec_count: &mut usize,
    quant_count: &mut usize,
    mma_count: &mut usize,
) -> Result<(), BlockPassError> {
    if !matches!(fs.dst_space, MemSpace::Global | MemSpace::Shared) {
        return Err(BlockPassError::InvalidTileFragment {
            label: fs.label.clone(),
            detail: format!(
                "FragStore `{}` destination space must be Global or Shared (got {:?})",
                fs.label, fs.dst_space
            ),
        });
    }
    let Some(&(frag_rows, frag_cols, _)) = env.fragments.get(&fs.src) else {
        return Err(BlockPassError::InvalidTileFragment {
            label: fs.label.clone(),
            detail: format!(
                "FragStore `{}` references undeclared TileFragment `{}` (declare with FragZero first)",
                fs.label, fs.src
            ),
        });
    };
    if frag_rows != fs.m || frag_cols != fs.n {
        return Err(BlockPassError::InvalidTileFragment {
            label: fs.label.clone(),
            detail: format!(
                "FragStore `{}` dimensions ({}x{}) do not match TileFragment `{}` ({frag_rows}x{frag_cols})",
                fs.label, fs.m, fs.n, fs.src
            ),
        });
    }
    verify_expr_pass3(&fs.dst_offset, env, vec_count, quant_count)?;
    verify_expr_pass3(&fs.dst_stride, env, vec_count, quant_count)?;
    if let Some(rl) = &fs.row_limit {
        verify_expr_pass3(rl, env, vec_count, quant_count)?;
    }
    if let Some(cl) = &fs.col_limit {
        verify_expr_pass3(cl, env, vec_count, quant_count)?;
    }
    if let Some(MmaTailGuard::UniformGuarded {
        guard_cond,
        tail_fallback,
    }) = &fs.guard
    {
        verify_expr_pass3(guard_cond, env, vec_count, quant_count)?;
        let mut fe = env.clone();
        fe.active_guards.push(negate_guard(guard_cond));
        verify_block_stmts_pass3(tail_fallback, &mut fe, vec_count, quant_count, mma_count)?;
    }
    Ok(())
}

fn verify_mma_tail_guard(
    mma: &MmaTileOp,
    env: &ProofEnv,
    vec_count: &mut usize,
    quant_count: &mut usize,
    mma_count: &mut usize,
) -> Result<(), BlockPassError> {
    let touches_device =
        mma.a_src == MmaSourceKind::DeviceTensor || mma.b_src == MmaSourceKind::DeviceTensor;
    let dynamic_context = mma.in_dynamic_loop || env.in_dynamic_loop;

    match &mma.tail_guard {
        MmaTailGuard::StaticallyFull => {
            if touches_device && dynamic_context {
                return Err(BlockPassError::UncheckedMmaTail {
                    label: mma.label.clone(),
                    detail: format!(
                        "MmaTile `{}` reads DeviceTensor inside a dynamic/ring loop without UniformGuarded tail_fallback",
                        mma.label
                    ),
                });
            }
            Ok(())
        }
        MmaTailGuard::UniformGuarded {
            guard_cond,
            tail_fallback,
        } => {
            verify_expr_pass3(guard_cond, env, vec_count, quant_count)?;
            if touches_device && dynamic_context && tail_fallback.is_empty() {
                return Err(BlockPassError::UncheckedMmaTail {
                    label: mma.label.clone(),
                    detail: format!(
                        "MmaTile `{}` has empty tail_fallback for partial/ring-wrap DeviceTensor step",
                        mma.label
                    ),
                });
            }
            let mut fb_env = env.clone();
            fb_env.active_guards.push(negate_guard(guard_cond));
            verify_block_stmts_pass3(
                tail_fallback,
                &mut fb_env,
                vec_count,
                quant_count,
                mma_count,
            )
        }
    }
}

fn symbolic_factor(expr: &BlockExpr, known: &BTreeMap<String, usize>) -> usize {
    match expr {
        BlockExpr::IntLit(v, _) => usize::try_from(v.unsigned_abs()).unwrap_or(1),
        BlockExpr::UIntLit(v, _) => usize::try_from(*v).unwrap_or(1),
        BlockExpr::Var(name) => known.get(name).copied().unwrap_or(1),
        BlockExpr::Cast { expr, .. } => symbolic_factor(expr, known),
        BlockExpr::Binary { op, lhs, rhs } => match op {
            BlockBinaryOp::Mul => {
                symbolic_factor(lhs, known).saturating_mul(symbolic_factor(rhs, known))
            }
            BlockBinaryOp::Add | BlockBinaryOp::Sub => {
                gcd_usize(symbolic_factor(lhs, known), symbolic_factor(rhs, known))
            }
            BlockBinaryOp::Shl => {
                let lf = symbolic_factor(lhs, known);
                if let Some(shift) = eval_const_u64(rhs).and_then(|s| u32::try_from(s).ok()) {
                    lf.saturating_mul(1usize.checked_shl(shift).unwrap_or(1))
                } else {
                    lf
                }
            }
            _ => 1,
        },
        _ => 1,
    }
}

fn eval_const_u64(expr: &BlockExpr) -> Option<u64> {
    match expr {
        BlockExpr::UIntLit(v, _) => Some(*v),
        BlockExpr::IntLit(v, _) => u64::try_from(*v).ok(),
        BlockExpr::Cast { expr, .. } => eval_const_u64(expr),
        _ => None,
    }
}

const fn gcd_usize(mut a: usize, mut b: usize) -> usize {
    if a == 0 {
        return b;
    }
    if b == 0 {
        return a;
    }
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

fn negate_guard(cond: &BlockExpr) -> BlockExpr {
    match cond {
        BlockExpr::Binary { op, lhs, rhs } => {
            let inv = match op {
                BlockBinaryOp::Lt => Some(BlockBinaryOp::Ge),
                BlockBinaryOp::Le => Some(BlockBinaryOp::Gt),
                BlockBinaryOp::Gt => Some(BlockBinaryOp::Le),
                BlockBinaryOp::Ge => Some(BlockBinaryOp::Lt),
                BlockBinaryOp::Eq => Some(BlockBinaryOp::Ne),
                BlockBinaryOp::Ne => Some(BlockBinaryOp::Eq),
                _ => None,
            };
            if let Some(iop) = inv {
                return BlockExpr::Binary {
                    op: iop,
                    lhs: lhs.clone(),
                    rhs: rhs.clone(),
                };
            }
            cond.clone().unary(crate::dsl::block_ir::BlockUnaryOp::Not)
        }
        other => other.clone().unary(crate::dsl::block_ir::BlockUnaryOp::Not),
    }
}

fn has_dominating_alignment_guard(
    guards: &[BlockExpr],
    guard_expr: &str,
    required_bytes: usize,
) -> bool {
    let mask_needed = required_bytes.saturating_sub(1) as u64;
    for g in guards {
        if guard_proves_alignment(g, guard_expr, required_bytes as u64, mask_needed) {
            return true;
        }
    }
    false
}

fn guard_proves_alignment(
    guard: &BlockExpr,
    target_var: &str,
    required: u64,
    mask_needed: u64,
) -> bool {
    match guard {
        BlockExpr::Binary {
            op: BlockBinaryOp::And,
            lhs,
            rhs,
        } => {
            guard_proves_alignment(lhs, target_var, required, mask_needed)
                || guard_proves_alignment(rhs, target_var, required, mask_needed)
        }
        BlockExpr::Binary {
            op: BlockBinaryOp::Eq,
            lhs,
            rhs,
        } => {
            // Check `(target & mask) == 0` or `(target % align) == 0`
            let check_zero = |expr: &BlockExpr, zero: &BlockExpr| -> bool {
                if eval_const_u64(zero) != Some(0) {
                    return false;
                }
                match expr {
                    BlockExpr::Binary {
                        op: BlockBinaryOp::BitAnd,
                        lhs: a,
                        rhs: b,
                    } => {
                        (expr_mentions_var(a, target_var)
                            && eval_const_u64(b).is_some_and(|m| (m & mask_needed) == mask_needed))
                            || (expr_mentions_var(b, target_var)
                                && eval_const_u64(a)
                                    .is_some_and(|m| (m & mask_needed) == mask_needed))
                    }
                    BlockExpr::Binary {
                        op: BlockBinaryOp::Rem,
                        lhs: a,
                        rhs: b,
                    } => {
                        expr_mentions_var(a, target_var)
                            && eval_const_u64(b).is_some_and(|d| d > 0 && d % required == 0)
                    }
                    _ => false,
                }
            };
            check_zero(lhs, rhs) || check_zero(rhs, lhs)
        }
        _ => false,
    }
}

fn has_dominating_upper_bound(
    guards: &[BlockExpr],
    block_index: &BlockExpr,
    n_blocks: &BlockExpr,
) -> bool {
    for g in guards {
        if guard_proves_upper_bound(g, block_index, n_blocks) {
            return true;
        }
    }
    false
}

fn guard_proves_upper_bound(
    guard: &BlockExpr,
    block_index: &BlockExpr,
    n_blocks: &BlockExpr,
) -> bool {
    match guard {
        BlockExpr::Binary {
            op: BlockBinaryOp::And,
            lhs,
            rhs,
        } => {
            guard_proves_upper_bound(lhs, block_index, n_blocks)
                || guard_proves_upper_bound(rhs, block_index, n_blocks)
        }
        BlockExpr::Binary {
            op: BlockBinaryOp::Lt,
            lhs,
            rhs,
        } => {
            if lhs.as_ref() == block_index && rhs.as_ref() == n_blocks {
                return true;
            }
            // Also accept `(c < hidden)` when `block_index == (c >> k)` and `n_blocks == (hidden >> k)`.
            if let (
                BlockExpr::Binary {
                    op: BlockBinaryOp::Shr,
                    lhs: bi_base,
                    rhs: bi_sh,
                },
                BlockExpr::Binary {
                    op: BlockBinaryOp::Shr,
                    lhs: nb_base,
                    rhs: nb_sh,
                },
            ) = (block_index, n_blocks)
                && bi_sh == nb_sh
                && lhs.as_ref() == bi_base.as_ref()
                && rhs.as_ref() == nb_base.as_ref()
            {
                return true;
            }
            false
        }
        _ => false,
    }
}

fn expr_mentions_var(expr: &BlockExpr, name: &str) -> bool {
    match expr {
        BlockExpr::Var(v) => v == name,
        BlockExpr::Cast { expr, .. }
        | BlockExpr::CodecConvert { expr, .. }
        | BlockExpr::Unary { expr, .. } => expr_mentions_var(expr, name),
        BlockExpr::Binary { lhs, rhs, .. } => {
            expr_mentions_var(lhs, name) || expr_mentions_var(rhs, name)
        }
        _ => false,
    }
}

// ============================================================================
// Pass 4 — Shared-Memory Lifetime & Epoch Race Verification
// ============================================================================

/// Minimum number of shared-memory scratch slots required by [`BlockStmt::BlockReduce`] of
/// `width` lanes on `backend`.
///
/// - CUDA & Metal reduce within 32-lane warps/simdgroups first and store one partial per group.
/// - Vulkan performs a portable CTA-wide tree reduction indexing `0..width` (minimum 2 slots).
/// - CPU / Keel uses a single scalar slot (`1`).
#[must_use]
pub const fn required_reduce_slots(width: u32, backend: BackendMemoryModel) -> usize {
    match backend {
        BackendMemoryModel::Cuda | BackendMemoryModel::Metal => {
            let w = if width < 32 { 32 } else { width };
            w.div_ceil(32) as usize
        }
        BackendMemoryModel::Vulkan => {
            let w = if width < 2 { 2 } else { width };
            w as usize
        }
        BackendMemoryModel::Cpu => 1,
    }
}

/// Runs Pass 4: constructs [`CtaMemoryModel`] and `Vec<BackendSyncOp>` directly from
/// `kernel.shared_allocs` and `kernel.body`, checks SMEM capacity limits and `BlockReduce`
/// scratch sizing, and runs [`BackendMemoryModel::verify_ops`] across all 4 backends
/// (`Cuda`, `Metal`, `Vulkan`, `Cpu`).
///
/// # Errors
/// Returns [`BlockPassError::SmemCapacityExceeded`], [`BlockPassError::UndeclaredSharedAlloc`],
/// [`BlockPassError::ReduceScratchTooSmall`], or [`BlockPassError::MemoryModelViolation`] if any
/// backend detects a race, capacity overflow, or scratch-size hazard.
pub fn verify_shared_memory_epochs(
    kernel: &BlockKernel,
) -> Result<(usize, Vec<BackendMemoryModel>), BlockPassError> {
    let mut model = CtaMemoryModel::new();
    let mut region_map: BTreeMap<String, usize> = BTreeMap::new();
    let mut alloc_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut init_regions = Vec::new();
    for alloc in &kernel.shared_allocs {
        if let Some(vals) = &alloc.init_values
            && vals.len() > alloc.count
        {
            return Err(BlockPassError::InvalidSharedInit {
                name: alloc.name.clone(),
                detail: format!(
                    "init_values has {} elements, exceeding declared count {}",
                    vals.len(),
                    alloc.count
                ),
            });
        }
        let id = model.add_region(&alloc.name, alloc.offset_bytes, alloc.size_bytes());
        region_map.insert(alloc.name.clone(), id);
        alloc_counts.insert(alloc.name.clone(), alloc.count);
        if alloc.init_values.is_some() {
            init_regions.push((alloc.name.clone(), id));
        }
    }

    let total_smem = kernel.total_shared_bytes();
    let backends = [
        (BackendMemoryModel::Cuda, CUDA_MAX_SMEM_BYTES),
        (BackendMemoryModel::Metal, METAL_MAX_SMEM_BYTES),
        (BackendMemoryModel::Vulkan, VULKAN_MAX_SMEM_BYTES),
        (BackendMemoryModel::Cpu, usize::MAX),
    ];

    let mut verified = Vec::with_capacity(4);
    for (backend, limit) in backends {
        if total_smem > limit {
            return Err(BlockPassError::SmemCapacityExceeded {
                used_bytes: total_smem,
                limit_bytes: limit,
                backend,
            });
        }
        let mut ops = Vec::new();
        if !init_regions.is_empty() {
            for (name, region) in &init_regions {
                ops.push(BackendSyncOp::GenericAccess(SharedAccess {
                    label: format!("shared_init_{name}"),
                    region: *region,
                    kind: AccessKind::Write,
                    scope: AccessScope::CrossWarp,
                }));
            }
            match backend {
                BackendMemoryModel::Metal => {
                    ops.push(BackendSyncOp::MetalThreadgroupBarrier(
                        MetalMemFlags::Threadgroup,
                    ));
                }
                BackendMemoryModel::Vulkan => {
                    ops.push(BackendSyncOp::VulkanMemoryBarrier(
                        VulkanMemoryBarrier::Shared,
                    ));
                    ops.push(BackendSyncOp::VulkanExecBarrier);
                }
                BackendMemoryModel::Cuda | BackendMemoryModel::Cpu => {
                    ops.push(BackendSyncOp::CudaCtaBarrier);
                }
            }
        }
        collect_backend_ops_block(
            backend,
            &kernel.body,
            &region_map,
            &alloc_counts,
            kernel.pdl.enabled,
            &kernel.pdl_readonly_buffers,
            &mut ops,
        )?;
        if let Err(violations) = backend.verify_ops(&model, &ops) {
            return Err(BlockPassError::MemoryModelViolation {
                backend,
                violations,
            });
        }
        verified.push(backend);
    }

    Ok((total_smem, verified))
}

#[expect(
    clippy::too_many_lines,
    reason = "Projects every BlockStmt into exact per-backend BackendSyncOp sequences for Cuda, Metal, Vulkan, and Cpu."
)]
fn collect_backend_ops_block(
    backend: BackendMemoryModel,
    stmts: &[BlockStmt],
    regions: &BTreeMap<String, usize>,
    alloc_counts: &BTreeMap<String, usize>,
    pdl_enabled: bool,
    pdl_ro: &BTreeSet<String>,
    out: &mut Vec<BackendSyncOp>,
) -> Result<(), BlockPassError> {
    for stmt in stmts {
        match stmt {
            BlockStmt::Let { name, expr, .. } | BlockStmt::Assign { name, expr } => {
                collect_backend_ops_expr(backend, expr, name, regions, pdl_enabled, pdl_ro, out)?;
            }
            BlockStmt::LocalArray { .. }
            | BlockStmt::Comment(_)
            | BlockStmt::Pdl(PdlOp::Trigger)
            | BlockStmt::FragZero { .. } => {}
            BlockStmt::AtomicRmw {
                space,
                buf,
                index,
                value,
                ..
            } => {
                collect_backend_ops_expr(backend, index, buf, regions, pdl_enabled, pdl_ro, out)?;
                collect_backend_ops_expr(backend, value, buf, regions, pdl_enabled, pdl_ro, out)?;
                if *space == MemSpace::Shared {
                    let region =
                        *regions
                            .get(buf)
                            .ok_or_else(|| BlockPassError::UndeclaredSharedAlloc {
                                name: buf.clone(),
                            })?;
                    out.push(BackendSyncOp::GenericAccess(SharedAccess {
                        label: format!("atomic_rmw_{buf}"),
                        region,
                        kind: AccessKind::AtomicCommutative,
                        scope: AccessScope::CrossWarp,
                    }));
                } else if *space == MemSpace::Global
                    && backend == BackendMemoryModel::Cuda
                    && pdl_enabled
                {
                    out.push(BackendSyncOp::CudaGlobalLoad {
                        label: format!("global_atomic_{buf}"),
                        is_read_only: pdl_ro.contains(buf),
                    });
                }
            }
            BlockStmt::Store {
                space,
                buf,
                index,
                value,
                scope,
                ..
            } => {
                collect_backend_ops_expr(backend, index, buf, regions, pdl_enabled, pdl_ro, out)?;
                collect_backend_ops_expr(backend, value, buf, regions, pdl_enabled, pdl_ro, out)?;
                if *space == MemSpace::Shared {
                    let region =
                        *regions
                            .get(buf)
                            .ok_or_else(|| BlockPassError::UndeclaredSharedAlloc {
                                name: buf.clone(),
                            })?;
                    out.push(BackendSyncOp::GenericAccess(SharedAccess {
                        label: format!("store_{buf}"),
                        region,
                        kind: AccessKind::Write,
                        scope: *scope,
                    }));
                }
            }
            BlockStmt::VecStore(vs) => {
                collect_backend_ops_expr(
                    backend,
                    &vs.index,
                    &vs.label,
                    regions,
                    pdl_enabled,
                    pdl_ro,
                    out,
                )?;
                if let Some(val) = &vs.value {
                    collect_backend_ops_expr(
                        backend,
                        val,
                        &vs.label,
                        regions,
                        pdl_enabled,
                        pdl_ro,
                        out,
                    )?;
                }
                if vs.space == MemSpace::Shared {
                    let region = *regions.get(&vs.buf).ok_or_else(|| {
                        BlockPassError::UndeclaredSharedAlloc {
                            name: vs.buf.clone(),
                        }
                    })?;
                    out.push(BackendSyncOp::GenericAccess(SharedAccess {
                        label: format!("vec_store_{}", vs.label),
                        region,
                        kind: AccessKind::Write,
                        scope: AccessScope::CrossWarp,
                    }));
                }
            }
            BlockStmt::UniformEarlyReturn { cond } => {
                collect_backend_ops_expr(
                    backend,
                    cond,
                    "early_return",
                    regions,
                    pdl_enabled,
                    pdl_ro,
                    out,
                )?;
            }
            BlockStmt::UniformIf {
                cond,
                then_body,
                else_body,
            } => {
                collect_backend_ops_expr(
                    backend,
                    cond,
                    "uniform_if",
                    regions,
                    pdl_enabled,
                    pdl_ro,
                    out,
                )?;
                collect_backend_ops_block(
                    backend,
                    then_body,
                    regions,
                    alloc_counts,
                    pdl_enabled,
                    pdl_ro,
                    out,
                )?;
                collect_backend_ops_block(
                    backend,
                    else_body,
                    regions,
                    alloc_counts,
                    pdl_enabled,
                    pdl_ro,
                    out,
                )?;
            }
            BlockStmt::UniformFor {
                var,
                start,
                end,
                step,
                body,
                ..
            } => {
                collect_backend_ops_expr(backend, start, var, regions, pdl_enabled, pdl_ro, out)?;
                collect_backend_ops_expr(backend, end, var, regions, pdl_enabled, pdl_ro, out)?;
                if let ForStep::Add(s) = step {
                    collect_backend_ops_expr(backend, s, var, regions, pdl_enabled, pdl_ro, out)?;
                }
                let mut loop_ops = Vec::new();
                collect_backend_ops_block(
                    backend,
                    body,
                    regions,
                    alloc_counts,
                    pdl_enabled,
                    pdl_ro,
                    &mut loop_ops,
                )?;
                out.push(BackendSyncOp::Loop {
                    label: format!("uniform_for_{var}"),
                    body: loop_ops,
                });
            }
            BlockStmt::LanePredicated { cond, body } => {
                collect_backend_ops_expr(
                    backend,
                    cond,
                    "lane_pred",
                    regions,
                    pdl_enabled,
                    pdl_ro,
                    out,
                )?;
                collect_backend_ops_lane(backend, body, regions, pdl_enabled, pdl_ro, out)?;
            }
            BlockStmt::LaneIf {
                cond,
                then_body,
                else_body,
            } => {
                collect_backend_ops_expr(
                    backend,
                    cond,
                    "lane_if",
                    regions,
                    pdl_enabled,
                    pdl_ro,
                    out,
                )?;
                collect_backend_ops_lane(backend, then_body, regions, pdl_enabled, pdl_ro, out)?;
                collect_backend_ops_lane(backend, else_body, regions, pdl_enabled, pdl_ro, out)?;
            }
            BlockStmt::LaneFor {
                var,
                start,
                end,
                step,
                body,
                ..
            } => {
                collect_backend_ops_expr(backend, start, var, regions, pdl_enabled, pdl_ro, out)?;
                collect_backend_ops_expr(backend, end, var, regions, pdl_enabled, pdl_ro, out)?;
                if let ForStep::Add(s) = step {
                    collect_backend_ops_expr(backend, s, var, regions, pdl_enabled, pdl_ro, out)?;
                }
                let mut loop_ops = Vec::new();
                collect_backend_ops_lane(
                    backend,
                    body,
                    regions,
                    pdl_enabled,
                    pdl_ro,
                    &mut loop_ops,
                )?;
                out.push(BackendSyncOp::Loop {
                    label: format!("lane_for_{var}"),
                    body: loop_ops,
                });
            }
            BlockStmt::Sync(op) => {
                push_backend_sync_op(backend, op, out);
            }
            BlockStmt::BlockReduce {
                dst,
                value,
                scratch,
                width,
                trailing_barrier,
                ..
            } => {
                collect_backend_ops_expr(backend, value, dst, regions, pdl_enabled, pdl_ro, out)?;
                let region =
                    *regions
                        .get(scratch)
                        .ok_or_else(|| BlockPassError::UndeclaredSharedAlloc {
                            name: scratch.clone(),
                        })?;
                let allocated_slots = alloc_counts.get(scratch).copied().ok_or_else(|| {
                    BlockPassError::UndeclaredSharedAlloc {
                        name: scratch.clone(),
                    }
                })?;
                let required_slots = required_reduce_slots(*width, backend);
                if allocated_slots < required_slots {
                    return Err(BlockPassError::ReduceScratchTooSmall {
                        scratch: scratch.clone(),
                        allocated_slots,
                        required_slots,
                        width: *width,
                        backend,
                    });
                }
                // Phase 1: warp/thread writes disjoint slot in `scratch`.
                out.push(BackendSyncOp::GenericAccess(SharedAccess {
                    label: format!("reduce_{dst}_write_slot"),
                    region,
                    kind: AccessKind::Write,
                    scope: AccessScope::DisjointPerLane,
                }));
                push_cta_shared_barrier(backend, out);
                // Phase 2: thread 0 reads all slots and writes final result to `scratch[0]`.
                out.push(BackendSyncOp::GenericAccess(SharedAccess {
                    label: format!("reduce_{dst}_t0_reduce"),
                    region,
                    kind: AccessKind::Write,
                    scope: AccessScope::SingleThread,
                }));
                push_cta_shared_barrier(backend, out);
                // Phase 3: all threads broadcast-read `scratch[0]`.
                out.push(BackendSyncOp::GenericAccess(SharedAccess {
                    label: format!("reduce_{dst}_broadcast"),
                    region,
                    kind: AccessKind::Read,
                    scope: AccessScope::CrossWarp,
                }));
                if *trailing_barrier {
                    push_cta_shared_barrier(backend, out);
                }
            }
            BlockStmt::AsyncCopy(op) => match op {
                AsyncCopyOp::Copy {
                    label,
                    dst_shared,
                    bytes,
                    align,
                    ..
                } => {
                    let region = *regions.get(dst_shared).ok_or_else(|| {
                        BlockPassError::UndeclaredSharedAlloc {
                            name: dst_shared.clone(),
                        }
                    })?;
                    if backend == BackendMemoryModel::Cuda {
                        out.push(BackendSyncOp::CudaAsyncCopyWrite {
                            label: label.clone(),
                            region,
                            bytes: *bytes,
                            aligned_16b: !matches!(align, AlignProof::Unaligned),
                        });
                    } else {
                        out.push(BackendSyncOp::GenericAccess(SharedAccess {
                            label: label.clone(),
                            region,
                            kind: AccessKind::Write,
                            scope: AccessScope::DisjointPerLane,
                        }));
                    }
                }
                AsyncCopyOp::CommitGroup => {
                    if backend == BackendMemoryModel::Cuda {
                        out.push(BackendSyncOp::CudaAsyncCommitGroup);
                    }
                }
                AsyncCopyOp::WaitGroup { pending } => {
                    if backend == BackendMemoryModel::Cuda {
                        out.push(BackendSyncOp::CudaAsyncWaitGroup {
                            pending: *pending as usize,
                        });
                    }
                }
            },
            BlockStmt::MmaTile(mma) => {
                if backend == BackendMemoryModel::Metal {
                    let has_guard = matches!(
                        mma.tail_guard,
                        MmaTailGuard::UniformGuarded { ref tail_fallback, .. }
                        if !tail_fallback.is_empty()
                    ) || (mma.a_src == MmaSourceKind::SharedTile
                        && mma.b_src == MmaSourceKind::SharedTile);
                    out.push(BackendSyncOp::MetalMatmul2d {
                        label: mma.label.clone(),
                        has_tail_guard: has_guard,
                        uses_16384h_scale: false,
                    });
                }
                if let Some(comp) = &mma.compute {
                    for expr in [
                        &comp.lda,
                        &comp.ldb,
                        &comp.a_offset,
                        &comp.b_offset,
                        &comp.m_valid,
                        &comp.n_valid,
                    ] {
                        collect_backend_ops_expr(
                            backend,
                            expr,
                            &mma.label,
                            regions,
                            pdl_enabled,
                            pdl_ro,
                            out,
                        )?;
                    }
                    if mma.a_src == MmaSourceKind::SharedTile {
                        let a_reg = *regions.get(&mma.a_buf).ok_or_else(|| {
                            BlockPassError::UndeclaredSharedAlloc {
                                name: mma.a_buf.clone(),
                            }
                        })?;
                        out.push(BackendSyncOp::GenericAccess(SharedAccess {
                            label: format!("mma_read_a_{}", mma.label),
                            region: a_reg,
                            kind: AccessKind::Read,
                            scope: AccessScope::CrossWarp,
                        }));
                    }
                    if mma.b_src == MmaSourceKind::SharedTile {
                        let b_reg = *regions.get(&mma.b_buf).ok_or_else(|| {
                            BlockPassError::UndeclaredSharedAlloc {
                                name: mma.b_buf.clone(),
                            }
                        })?;
                        out.push(BackendSyncOp::GenericAccess(SharedAccess {
                            label: format!("mma_read_b_{}", mma.label),
                            region: b_reg,
                            kind: AccessKind::Read,
                            scope: AccessScope::CrossWarp,
                        }));
                    }
                    if let Some(d) = &comp.direct_dst {
                        for expr in [&d.ldc, &d.c_offset] {
                            collect_backend_ops_expr(
                                backend,
                                expr,
                                &mma.label,
                                regions,
                                pdl_enabled,
                                pdl_ro,
                                out,
                            )?;
                        }
                    } else {
                        let c_reg = *regions.get(&comp.c_shared).ok_or_else(|| {
                            BlockPassError::UndeclaredSharedAlloc {
                                name: comp.c_shared.clone(),
                            }
                        })?;
                        let c_count = alloc_counts.get(&comp.c_shared).copied().unwrap_or(0);
                        let required_c = (mma.m as usize) * (mma.n as usize);
                        if c_count < required_c {
                            return Err(BlockPassError::InvalidSharedInit {
                                name: comp.c_shared.clone(),
                                detail: format!(
                                    "MmaTile `{}` requires at least {} ({}x{}) f32 slots in `{}`, found {}",
                                    mma.label, required_c, mma.m, mma.n, comp.c_shared, c_count
                                ),
                            });
                        }
                        out.push(BackendSyncOp::GenericAccess(SharedAccess {
                            label: format!("mma_write_c_{}", mma.label),
                            region: c_reg,
                            kind: AccessKind::Write,
                            scope: AccessScope::CrossWarp,
                        }));
                    }
                }
                if !mma.fast_body.is_empty() {
                    collect_backend_ops_block(
                        backend,
                        &mma.fast_body,
                        regions,
                        alloc_counts,
                        pdl_enabled,
                        pdl_ro,
                        out,
                    )?;
                }
                if let MmaTailGuard::UniformGuarded { tail_fallback, .. } = &mma.tail_guard {
                    collect_backend_ops_block(
                        backend,
                        tail_fallback,
                        regions,
                        alloc_counts,
                        pdl_enabled,
                        pdl_ro,
                        out,
                    )?;
                }
            }
            BlockStmt::CopyTile(ct) => {
                for expr in [
                    Some(&ct.src_offset),
                    Some(&ct.src_stride),
                    Some(&ct.dst_offset),
                    Some(&ct.dst_stride),
                    ct.row_limit.as_ref(),
                    ct.col_limit.as_ref(),
                ]
                .into_iter()
                .flatten()
                {
                    collect_backend_ops_expr(
                        backend,
                        expr,
                        &ct.label,
                        regions,
                        pdl_enabled,
                        pdl_ro,
                        out,
                    )?;
                }
                if ct.src_space == MemSpace::Global
                    && backend == BackendMemoryModel::Cuda
                    && pdl_enabled
                {
                    out.push(BackendSyncOp::CudaGlobalLoad {
                        label: format!("copy_tile_src_{}", ct.label),
                        is_read_only: pdl_ro.contains(&ct.src_buf),
                    });
                }
                if ct.src_space == MemSpace::Shared {
                    let src_reg = *regions.get(&ct.src_buf).ok_or_else(|| {
                        BlockPassError::UndeclaredSharedAlloc {
                            name: ct.src_buf.clone(),
                        }
                    })?;
                    out.push(BackendSyncOp::GenericAccess(SharedAccess {
                        label: format!("copy_tile_read_{}", ct.label),
                        region: src_reg,
                        kind: AccessKind::Read,
                        scope: AccessScope::CrossWarp,
                    }));
                }
                if ct.dst_space == MemSpace::Shared {
                    let dst_reg = *regions.get(&ct.dst_buf).ok_or_else(|| {
                        BlockPassError::UndeclaredSharedAlloc {
                            name: ct.dst_buf.clone(),
                        }
                    })?;
                    let dst_count = alloc_counts.get(&ct.dst_buf).copied().unwrap_or(0);
                    let required = (ct.rows as usize) * (ct.cols as usize);
                    if dst_count < required {
                        return Err(BlockPassError::InvalidSharedInit {
                            name: ct.dst_buf.clone(),
                            detail: format!(
                                "CopyTile `{}` requires at least {} ({}x{}) slots in `{}`, found {}",
                                ct.label, required, ct.rows, ct.cols, ct.dst_buf, dst_count
                            ),
                        });
                    }
                    out.push(BackendSyncOp::GenericAccess(SharedAccess {
                        label: format!("copy_tile_write_{}", ct.label),
                        region: dst_reg,
                        kind: AccessKind::Write,
                        scope: AccessScope::CrossWarp,
                    }));
                }
            }
            BlockStmt::MmaAccum(ma) => {
                for expr in [&ma.a_offset, &ma.a_stride, &ma.b_offset, &ma.b_stride] {
                    collect_backend_ops_expr(
                        backend,
                        expr,
                        &ma.label,
                        regions,
                        pdl_enabled,
                        pdl_ro,
                        out,
                    )?;
                }
                let a_reg = *regions.get(&ma.a_buf).ok_or_else(|| {
                    BlockPassError::UndeclaredSharedAlloc {
                        name: ma.a_buf.clone(),
                    }
                })?;
                let b_reg = *regions.get(&ma.b_buf).ok_or_else(|| {
                    BlockPassError::UndeclaredSharedAlloc {
                        name: ma.b_buf.clone(),
                    }
                })?;
                let a_count = alloc_counts.get(&ma.a_buf).copied().unwrap_or(0);
                let req_a = usize::from(ma.m) * usize::from(ma.k);
                if a_count < req_a {
                    return Err(BlockPassError::InvalidSharedInit {
                        name: ma.a_buf.clone(),
                        detail: format!(
                            "MmaAccum `{}` requires at least {} ({}x{}) slots in `{}`, found {}",
                            ma.label, req_a, ma.m, ma.k, ma.a_buf, a_count
                        ),
                    });
                }
                let b_count = alloc_counts.get(&ma.b_buf).copied().unwrap_or(0);
                let req_b = usize::from(ma.n) * usize::from(ma.k);
                if b_count < req_b {
                    return Err(BlockPassError::InvalidSharedInit {
                        name: ma.b_buf.clone(),
                        detail: format!(
                            "MmaAccum `{}` requires at least {} ({}x{}) slots in `{}`, found {}",
                            ma.label, req_b, ma.n, ma.k, ma.b_buf, b_count
                        ),
                    });
                }
                out.push(BackendSyncOp::GenericAccess(SharedAccess {
                    label: format!("mma_accum_read_a_{}", ma.label),
                    region: a_reg,
                    kind: AccessKind::Read,
                    scope: AccessScope::CrossWarp,
                }));
                out.push(BackendSyncOp::GenericAccess(SharedAccess {
                    label: format!("mma_accum_read_b_{}", ma.label),
                    region: b_reg,
                    kind: AccessKind::Read,
                    scope: AccessScope::CrossWarp,
                }));
            }
            BlockStmt::FragStore(fs) => {
                for expr in [
                    Some(&fs.dst_offset),
                    Some(&fs.dst_stride),
                    fs.row_limit.as_ref(),
                    fs.col_limit.as_ref(),
                ]
                .into_iter()
                .flatten()
                {
                    collect_backend_ops_expr(
                        backend,
                        expr,
                        &fs.label,
                        regions,
                        pdl_enabled,
                        pdl_ro,
                        out,
                    )?;
                }
                if fs.dst_space == MemSpace::Shared {
                    let dst_reg = *regions.get(&fs.dst_buf).ok_or_else(|| {
                        BlockPassError::UndeclaredSharedAlloc {
                            name: fs.dst_buf.clone(),
                        }
                    })?;
                    let dst_count = alloc_counts.get(&fs.dst_buf).copied().unwrap_or(0);
                    let required = usize::from(fs.m) * usize::from(fs.n);
                    if dst_count < required {
                        return Err(BlockPassError::InvalidSharedInit {
                            name: fs.dst_buf.clone(),
                            detail: format!(
                                "FragStore `{}` requires at least {} ({}x{}) slots in `{}`, found {}",
                                fs.label, required, fs.m, fs.n, fs.dst_buf, dst_count
                            ),
                        });
                    }
                    out.push(BackendSyncOp::GenericAccess(SharedAccess {
                        label: format!("frag_store_write_{}", fs.label),
                        region: dst_reg,
                        kind: AccessKind::Write,
                        scope: AccessScope::CrossWarp,
                    }));
                }
                if let Some(MmaTailGuard::UniformGuarded {
                    guard_cond,
                    tail_fallback,
                }) = &fs.guard
                {
                    collect_backend_ops_expr(
                        backend,
                        guard_cond,
                        &fs.label,
                        regions,
                        pdl_enabled,
                        pdl_ro,
                        out,
                    )?;
                    collect_backend_ops_block(
                        backend,
                        tail_fallback,
                        regions,
                        alloc_counts,
                        pdl_enabled,
                        pdl_ro,
                        out,
                    )?;
                }
            }
            BlockStmt::ComptimeIf { .. } | BlockStmt::ComptimeFor { .. } => {
                return Err(BlockPassError::UnspecializedComptime {
                    detail: "ComptimeIf/ComptimeFor must be specialized by Pass 0 before Pass 4"
                        .to_owned(),
                });
            }
            BlockStmt::Pdl(PdlOp::Wait) => {
                if backend == BackendMemoryModel::Cuda {
                    out.push(BackendSyncOp::CudaPdlWait);
                }
            }
        }
    }
    Ok(())
}

#[expect(
    clippy::too_many_lines,
    reason = "Projects every LaneStmt into per-backend BackendSyncOp sequences."
)]
fn collect_backend_ops_lane(
    backend: BackendMemoryModel,
    stmts: &[LaneStmt],
    regions: &BTreeMap<String, usize>,
    pdl_enabled: bool,
    pdl_ro: &BTreeSet<String>,
    out: &mut Vec<BackendSyncOp>,
) -> Result<(), BlockPassError> {
    for stmt in stmts {
        match stmt {
            LaneStmt::Let { name, expr, .. } | LaneStmt::Assign { name, expr } => {
                collect_backend_ops_expr(backend, expr, name, regions, pdl_enabled, pdl_ro, out)?;
            }
            LaneStmt::LocalArray { .. } | LaneStmt::Comment(_) => {}
            LaneStmt::ComptimeIf { .. } | LaneStmt::ComptimeFor { .. } => {
                return Err(BlockPassError::UnspecializedComptime {
                    detail:
                        "LaneStmt ComptimeIf/ComptimeFor must be specialized by Pass 0 before Passes 2-4"
                            .to_owned(),
                });
            }
            LaneStmt::AtomicRmw {
                space,
                buf,
                index,
                value,
                ..
            } => {
                collect_backend_ops_expr(backend, index, buf, regions, pdl_enabled, pdl_ro, out)?;
                collect_backend_ops_expr(backend, value, buf, regions, pdl_enabled, pdl_ro, out)?;
                if *space == MemSpace::Shared {
                    let region =
                        *regions
                            .get(buf)
                            .ok_or_else(|| BlockPassError::UndeclaredSharedAlloc {
                                name: buf.clone(),
                            })?;
                    out.push(BackendSyncOp::GenericAccess(SharedAccess {
                        label: format!("lane_atomic_rmw_{buf}"),
                        region,
                        kind: AccessKind::AtomicCommutative,
                        scope: AccessScope::CrossWarp,
                    }));
                } else if *space == MemSpace::Global
                    && backend == BackendMemoryModel::Cuda
                    && pdl_enabled
                {
                    out.push(BackendSyncOp::CudaGlobalLoad {
                        label: format!("lane_global_atomic_{buf}"),
                        is_read_only: pdl_ro.contains(buf),
                    });
                }
            }
            LaneStmt::Store {
                space,
                buf,
                index,
                value,
                scope,
                ..
            } => {
                collect_backend_ops_expr(backend, index, buf, regions, pdl_enabled, pdl_ro, out)?;
                collect_backend_ops_expr(backend, value, buf, regions, pdl_enabled, pdl_ro, out)?;
                if *space == MemSpace::Shared {
                    let region =
                        *regions
                            .get(buf)
                            .ok_or_else(|| BlockPassError::UndeclaredSharedAlloc {
                                name: buf.clone(),
                            })?;
                    out.push(BackendSyncOp::GenericAccess(SharedAccess {
                        label: format!("lane_store_{buf}"),
                        region,
                        kind: AccessKind::Write,
                        scope: *scope,
                    }));
                }
            }
            LaneStmt::VecStore(vs) => {
                collect_backend_ops_expr(
                    backend,
                    &vs.index,
                    &vs.label,
                    regions,
                    pdl_enabled,
                    pdl_ro,
                    out,
                )?;
                if let Some(val) = &vs.value {
                    collect_backend_ops_expr(
                        backend,
                        val,
                        &vs.label,
                        regions,
                        pdl_enabled,
                        pdl_ro,
                        out,
                    )?;
                }
                if vs.space == MemSpace::Shared {
                    let region = *regions.get(&vs.buf).ok_or_else(|| {
                        BlockPassError::UndeclaredSharedAlloc {
                            name: vs.buf.clone(),
                        }
                    })?;
                    out.push(BackendSyncOp::GenericAccess(SharedAccess {
                        label: format!("lane_vec_store_{}", vs.label),
                        region,
                        kind: AccessKind::Write,
                        scope: AccessScope::CrossWarp,
                    }));
                }
            }
            LaneStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                collect_backend_ops_expr(
                    backend,
                    cond,
                    "lane_if",
                    regions,
                    pdl_enabled,
                    pdl_ro,
                    out,
                )?;
                collect_backend_ops_lane(backend, then_body, regions, pdl_enabled, pdl_ro, out)?;
                collect_backend_ops_lane(backend, else_body, regions, pdl_enabled, pdl_ro, out)?;
            }
            LaneStmt::For {
                var,
                start,
                end,
                step,
                body,
                ..
            } => {
                collect_backend_ops_expr(backend, start, var, regions, pdl_enabled, pdl_ro, out)?;
                collect_backend_ops_expr(backend, end, var, regions, pdl_enabled, pdl_ro, out)?;
                if let ForStep::Add(s) = step {
                    collect_backend_ops_expr(backend, s, var, regions, pdl_enabled, pdl_ro, out)?;
                }
                let mut loop_ops = Vec::new();
                collect_backend_ops_lane(
                    backend,
                    body,
                    regions,
                    pdl_enabled,
                    pdl_ro,
                    &mut loop_ops,
                )?;
                if !loop_ops.is_empty() {
                    out.push(BackendSyncOp::Loop {
                        label: format!("lane_for_{var}"),
                        body: loop_ops,
                    });
                }
            }
        }
    }
    Ok(())
}

#[expect(
    clippy::too_many_lines,
    reason = "Projects every BlockExpr memory read into per-backend BackendSyncOp sequences."
)]
fn collect_backend_ops_expr(
    backend: BackendMemoryModel,
    expr: &BlockExpr,
    ctx_label: &str,
    regions: &BTreeMap<String, usize>,
    pdl_enabled: bool,
    pdl_ro: &BTreeSet<String>,
    out: &mut Vec<BackendSyncOp>,
) -> Result<(), BlockPassError> {
    match expr {
        BlockExpr::IntLit(..)
        | BlockExpr::UIntLit(..)
        | BlockExpr::FloatLit(..)
        | BlockExpr::BoolLit(_)
        | BlockExpr::Var(_)
        | BlockExpr::Builtin(_) => Ok(()),
        BlockExpr::Cast { expr, .. }
        | BlockExpr::CodecConvert { expr, .. }
        | BlockExpr::Unary { expr, .. }
        | BlockExpr::WarpReduce { value: expr, .. } => {
            collect_backend_ops_expr(backend, expr, ctx_label, regions, pdl_enabled, pdl_ro, out)
        }
        BlockExpr::Binary { lhs, rhs, .. }
        | BlockExpr::WarpShuffleXor {
            value: lhs,
            mask: rhs,
        } => {
            collect_backend_ops_expr(backend, lhs, ctx_label, regions, pdl_enabled, pdl_ro, out)?;
            collect_backend_ops_expr(backend, rhs, ctx_label, regions, pdl_enabled, pdl_ro, out)
        }
        BlockExpr::Fma { a, b, c } | BlockExpr::Dot4I8 { a, b, acc: c } => {
            collect_backend_ops_expr(backend, a, ctx_label, regions, pdl_enabled, pdl_ro, out)?;
            collect_backend_ops_expr(backend, b, ctx_label, regions, pdl_enabled, pdl_ro, out)?;
            collect_backend_ops_expr(backend, c, ctx_label, regions, pdl_enabled, pdl_ro, out)
        }
        BlockExpr::Select {
            cond,
            then_val,
            else_val,
        } => {
            collect_backend_ops_expr(backend, cond, ctx_label, regions, pdl_enabled, pdl_ro, out)?;
            collect_backend_ops_expr(
                backend,
                then_val,
                ctx_label,
                regions,
                pdl_enabled,
                pdl_ro,
                out,
            )?;
            collect_backend_ops_expr(
                backend,
                else_val,
                ctx_label,
                regions,
                pdl_enabled,
                pdl_ro,
                out,
            )
        }
        BlockExpr::Load {
            space,
            buf,
            index,
            scope,
            ..
        } => {
            collect_backend_ops_expr(backend, index, ctx_label, regions, pdl_enabled, pdl_ro, out)?;
            if *space == MemSpace::Shared {
                let region = *regions
                    .get(buf)
                    .ok_or_else(|| BlockPassError::UndeclaredSharedAlloc { name: buf.clone() })?;
                out.push(BackendSyncOp::GenericAccess(SharedAccess {
                    label: format!("load_{buf}_in_{ctx_label}"),
                    region,
                    kind: AccessKind::Read,
                    scope: *scope,
                }));
            } else if *space == MemSpace::Global
                && backend == BackendMemoryModel::Cuda
                && pdl_enabled
            {
                out.push(BackendSyncOp::CudaGlobalLoad {
                    label: format!("global_load_{buf}"),
                    is_read_only: pdl_ro.contains(buf),
                });
            }
            Ok(())
        }
        BlockExpr::VecLoad(vl) => {
            collect_backend_ops_expr(
                backend,
                &vl.index,
                &vl.label,
                regions,
                pdl_enabled,
                pdl_ro,
                out,
            )?;
            if vl.space == MemSpace::Shared {
                let region =
                    *regions
                        .get(&vl.buf)
                        .ok_or_else(|| BlockPassError::UndeclaredSharedAlloc {
                            name: vl.buf.clone(),
                        })?;
                out.push(BackendSyncOp::GenericAccess(SharedAccess {
                    label: format!("vec_load_{}", vl.label),
                    region,
                    kind: AccessKind::Read,
                    scope: AccessScope::CrossWarp,
                }));
            } else if vl.space == MemSpace::Global
                && backend == BackendMemoryModel::Cuda
                && pdl_enabled
            {
                out.push(BackendSyncOp::CudaGlobalLoad {
                    label: vl.label.clone(),
                    is_read_only: pdl_ro.contains(&vl.buf),
                });
            }
            Ok(())
        }
        BlockExpr::VecExtract { vec, .. } => {
            collect_backend_ops_expr(backend, vec, ctx_label, regions, pdl_enabled, pdl_ro, out)
        }
        BlockExpr::QuantRead(q) => {
            collect_backend_ops_expr(
                backend,
                &q.data_base,
                &q.label,
                regions,
                pdl_enabled,
                pdl_ro,
                out,
            )?;
            collect_backend_ops_expr(
                backend,
                &q.scale_base,
                &q.label,
                regions,
                pdl_enabled,
                pdl_ro,
                out,
            )?;
            collect_backend_ops_expr(
                backend,
                &q.block_index,
                &q.label,
                regions,
                pdl_enabled,
                pdl_ro,
                out,
            )?;
            collect_backend_ops_expr(
                backend,
                &q.elem_in_block,
                &q.label,
                regions,
                pdl_enabled,
                pdl_ro,
                out,
            )?;
            if backend == BackendMemoryModel::Cuda && pdl_enabled {
                out.push(BackendSyncOp::CudaGlobalLoad {
                    label: format!("quant_data_{}", q.label),
                    is_read_only: pdl_ro.contains(&q.data_buf),
                });
                out.push(BackendSyncOp::CudaGlobalLoad {
                    label: format!("quant_scale_{}", q.label),
                    is_read_only: pdl_ro.contains(&q.scale_buf),
                });
            }
            Ok(())
        }
    }
}

fn push_backend_sync_op(backend: BackendMemoryModel, op: &SyncOp, out: &mut Vec<BackendSyncOp>) {
    match backend {
        BackendMemoryModel::Cuda => {
            if let Some(pending) = op.synthesized.cuda_drain_async_groups {
                out.push(BackendSyncOp::CudaAsyncCommitGroup);
                out.push(BackendSyncOp::CudaAsyncWaitGroup {
                    pending: pending as usize,
                });
            }
            match op.scope {
                SyncScope::Cta | SyncScope::Device => out.push(BackendSyncOp::CudaCtaBarrier),
                SyncScope::Cluster => out.push(BackendSyncOp::CudaClusterBarrier),
                SyncScope::Warp => {}
            }
        }
        BackendMemoryModel::Metal => match op.scope {
            SyncScope::Warp => {
                out.push(BackendSyncOp::MetalSimdgroupBarrier(
                    op.synthesized.metal_flags,
                ));
            }
            SyncScope::Cta | SyncScope::Cluster | SyncScope::Device => {
                out.push(BackendSyncOp::MetalThreadgroupBarrier(
                    op.synthesized.metal_flags,
                ));
            }
        },
        BackendMemoryModel::Vulkan => {
            if op.synthesized.vulkan_mem != VulkanMemoryBarrier::None {
                out.push(BackendSyncOp::VulkanMemoryBarrier(
                    op.synthesized.vulkan_mem,
                ));
            }
            if !matches!(op.kind, SyncKind::MemOnly) {
                out.push(BackendSyncOp::VulkanExecBarrier);
            }
        }
        BackendMemoryModel::Cpu => {
            // Sequentialized SPMD barrier clears intra-CTA epoch state.
            out.push(BackendSyncOp::VulkanExecBarrier);
        }
    }
}

fn push_cta_shared_barrier(backend: BackendMemoryModel, out: &mut Vec<BackendSyncOp>) {
    match backend {
        BackendMemoryModel::Cuda => out.push(BackendSyncOp::CudaCtaBarrier),
        BackendMemoryModel::Metal => {
            out.push(BackendSyncOp::MetalThreadgroupBarrier(
                MetalMemFlags::Threadgroup,
            ));
        }
        BackendMemoryModel::Vulkan => {
            out.push(BackendSyncOp::VulkanMemoryBarrier(
                VulkanMemoryBarrier::Shared,
            ));
            out.push(BackendSyncOp::VulkanExecBarrier);
        }
        BackendMemoryModel::Cpu => out.push(BackendSyncOp::VulkanExecBarrier),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dsl::{
        abi::{KernelAbi, ScalarParam},
        block_ir::{
            BlockBuiltin, BlockReduceOp, BlockType, LaunchGeometry, QuantDecodeMode, SharedAlloc,
        },
        memory_model::{BackendViolationKind, HazardKind},
        schedule::PdlPolicy,
        spec::{ArgRole, KernelArgSpec, MemLayout, QuantEncoding},
    };

    fn base_kernel(name: &str) -> BlockKernel {
        let abi = KernelAbi::from_parts(
            &[
                KernelArgSpec {
                    name: "x".to_owned(),
                    role: ArgRole::ActivationIn,
                    encoding: QuantEncoding::Bf16,
                    layout: MemLayout::RowMajor,
                    read_only: true,
                    shape: None,
                },
                KernelArgSpec {
                    name: "w".to_owned(),
                    role: ArgRole::ReadOnlyWeight,
                    encoding: QuantEncoding::Nvfp4,
                    layout: MemLayout::RowMajor,
                    read_only: true,
                    shape: None,
                },
                KernelArgSpec {
                    name: "s".to_owned(),
                    role: ArgRole::ReadOnlyWeight,
                    encoding: QuantEncoding::Fp8E4m3,
                    layout: MemLayout::RowMajor,
                    read_only: true,
                    shape: None,
                },
                KernelArgSpec {
                    name: "y".to_owned(),
                    role: ArgRole::Output,
                    encoding: QuantEncoding::Bf16,
                    layout: MemLayout::RowMajor,
                    read_only: false,
                    shape: None,
                },
            ],
            &[
                ScalarParam::new("rows", QuantEncoding::U32),
                ScalarParam::new("n_blk", QuantEncoding::U32),
            ],
            &[],
        );
        let mut k = BlockKernel {
            name: name.to_owned(),
            abi,
            pdl_readonly_buffers: BTreeSet::new(),
            launch: LaunchGeometry::default(),
            pdl: PdlPolicy::disabled(),
            shared_allocs: vec![SharedAlloc::new("s_buf", ScalarType::F32, 256, 0)],
            body: Vec::new(),
        };
        k.populate_pdl_readonly_from_abi();
        k
    }

    #[test]
    fn pass1_rejects_divergent_early_return() {
        let mut k = base_kernel("div_ret");
        k.body.push(BlockStmt::UniformEarlyReturn {
            cond: BlockExpr::Builtin(BlockBuiltin::ThreadIdxX)
                .bin(BlockBinaryOp::Ge, BlockExpr::var("n_blk")),
        });
        let err = run_block_passes(&mut k).expect_err("must reject divergent early return");
        assert!(matches!(err, BlockPassError::DivergentEarlyReturn { .. }));
    }

    #[test]
    fn pass1_rejects_tainted_uniform_if_from_lane_predicated() {
        let mut k = base_kernel("tainted_if");
        k.body.push(BlockStmt::Let {
            name: "flag".to_owned(),
            ty: BlockType::scalar(ScalarType::U32),
            expr: BlockExpr::u32_lit(0),
        });
        k.body.push(BlockStmt::LanePredicated {
            cond: BlockExpr::Builtin(BlockBuiltin::ThreadIdxX)
                .bin(BlockBinaryOp::Lt, BlockExpr::u32_lit(16)),
            body: vec![LaneStmt::Assign {
                name: "flag".to_owned(),
                expr: BlockExpr::u32_lit(1),
            }],
        });
        k.body.push(BlockStmt::UniformIf {
            cond: BlockExpr::var("flag").bin(BlockBinaryOp::Ne, BlockExpr::u32_lit(0)),
            then_body: vec![BlockStmt::Sync(SyncOp::cta_shared())],
            else_body: Vec::new(),
        });
        let err = run_block_passes(&mut k).expect_err("must reject tainted UniformIf");
        assert!(matches!(
            err,
            BlockPassError::NonUniformControlFlow { ref construct, .. } if construct == "UniformIf"
        ));
    }

    #[test]
    fn pass2_synthesizes_vulkan_memory_barrier_shared_and_metal_threadgroup_flags() {
        let mut k = base_kernel("synth_bar");
        k.body.push(BlockStmt::Store {
            space: MemSpace::Shared,
            buf: "s_buf".to_owned(),
            elem_ty: ScalarType::F32,
            index: BlockExpr::Builtin(BlockBuiltin::ThreadIdxX),
            value: BlockExpr::f32_lit(1.0),
            scope: AccessScope::DisjointPerLane,
            align: AlignProof::Unaligned,
        });
        // Start with execution-only barrier (no Vulkan memoryBarrierShared, no Metal threadgroup flag).
        k.body.push(BlockStmt::Sync(SyncOp::cta_exec_only()));
        k.body.push(BlockStmt::Let {
            name: "v".to_owned(),
            ty: BlockType::scalar(ScalarType::F32),
            expr: BlockExpr::load_shared(
                "s_buf",
                ScalarType::F32,
                BlockExpr::u32_lit(0),
                AccessScope::CrossWarp,
            ),
        });

        let report = run_block_passes(&mut k).expect("Pass 2 must auto-fix barrier flags");
        assert_eq!(report.barriers_synthesized, 1);
        assert_eq!(report.verified_backends.len(), 4);
        let BlockStmt::Sync(sync) = &k.body[1] else {
            panic!("expected Sync");
        };
        assert_eq!(sync.synthesized.vulkan_mem, VulkanMemoryBarrier::Shared);
        assert_eq!(sync.synthesized.metal_flags, MetalMemFlags::Threadgroup);
    }

    #[test]
    fn pass2_rejects_unwaited_cp_async_and_synthesizes_drain_when_synced() {
        let mut bad = base_kernel("unwaited_async");
        bad.body.push(BlockStmt::AsyncCopy(AsyncCopyOp::Copy {
            label: "copy_tile".to_owned(),
            dst_shared: "s_buf".to_owned(),
            dst_index: BlockExpr::Builtin(BlockBuiltin::ThreadIdxX)
                .bin(BlockBinaryOp::Mul, BlockExpr::u32_lit(16)),
            src_global: "w".to_owned(),
            src_index: BlockExpr::Builtin(BlockBuiltin::ThreadIdxX)
                .bin(BlockBinaryOp::Mul, BlockExpr::u32_lit(16)),
            bytes: 16,
            align: AlignProof::StaticMultiple(16),
        }));
        // Read directly without wait_group or Sync!
        bad.body.push(BlockStmt::Let {
            name: "v".to_owned(),
            ty: BlockType::scalar(ScalarType::F32),
            expr: BlockExpr::load_shared(
                "s_buf",
                ScalarType::F32,
                BlockExpr::u32_lit(0),
                AccessScope::CrossWarp,
            ),
        });
        let err = run_block_passes(&mut bad).expect_err("must reject unwaited cp.async");
        assert!(matches!(err, BlockPassError::UnwaitedAsyncCopy { .. }));

        // Now add a Sync -> Pass 2 synthesizes cuda_drain_async_groups = Some(0) and all 4 backends pass!
        let mut good = base_kernel("synced_async");
        good.body.push(BlockStmt::AsyncCopy(AsyncCopyOp::Copy {
            label: "copy_tile".to_owned(),
            dst_shared: "s_buf".to_owned(),
            dst_index: BlockExpr::Builtin(BlockBuiltin::ThreadIdxX)
                .bin(BlockBinaryOp::Mul, BlockExpr::u32_lit(16)),
            src_global: "w".to_owned(),
            src_index: BlockExpr::Builtin(BlockBuiltin::ThreadIdxX)
                .bin(BlockBinaryOp::Mul, BlockExpr::u32_lit(16)),
            bytes: 16,
            align: AlignProof::StaticMultiple(16),
        }));
        good.body.push(BlockStmt::Sync(SyncOp::cta_shared()));
        good.body.push(BlockStmt::Let {
            name: "v".to_owned(),
            ty: BlockType::scalar(ScalarType::F32),
            expr: BlockExpr::load_shared(
                "s_buf",
                ScalarType::F32,
                BlockExpr::u32_lit(0),
                AccessScope::CrossWarp,
            ),
        });
        run_block_passes(&mut good).expect("synced cp.async must pass all 4 passes");
        let BlockStmt::Sync(sync) = &good.body[1] else {
            panic!("expected Sync");
        };
        assert_eq!(sync.synthesized.cuda_drain_async_groups, Some(0));
    }

    #[test]
    fn pass2_rejects_pdl_pre_wait_mutable_read_and_accepts_readonly_preload() {
        let mut bad = base_kernel("pdl_bad");
        bad.pdl.enabled = true;
        // `x` is ActivationIn (mutable) -> forbidden before Pdl(Wait)!
        bad.body.push(BlockStmt::Let {
            name: "xv".to_owned(),
            ty: BlockType::scalar(ScalarType::Bf16),
            expr: BlockExpr::load_global("x", ScalarType::Bf16, BlockExpr::u32_lit(0)),
        });
        bad.body.push(BlockStmt::Pdl(PdlOp::Wait));
        let err = run_block_passes(&mut bad).expect_err("must reject pre-wait mutable read");
        assert!(matches!(
            err,
            BlockPassError::PdlPreWaitMutableRead { ref buf, .. } if buf == "x"
        ));

        let mut good = base_kernel("pdl_good");
        good.pdl.enabled = true;
        // `w` is ReadOnlyWeight -> allowed before Pdl(Wait); `x` read after Pdl(Wait).
        good.body.push(BlockStmt::Let {
            name: "wv".to_owned(),
            ty: BlockType::scalar(ScalarType::U8),
            expr: BlockExpr::load_global("w", ScalarType::U8, BlockExpr::u32_lit(0)),
        });
        good.body.push(BlockStmt::Pdl(PdlOp::Wait));
        good.body.push(BlockStmt::Let {
            name: "xv".to_owned(),
            ty: BlockType::scalar(ScalarType::Bf16),
            expr: BlockExpr::load_global("x", ScalarType::Bf16, BlockExpr::u32_lit(0)),
        });
        run_block_passes(&mut good).expect("PDL readonly preload + post-wait activation must pass");
    }

    #[test]
    fn pass3_catches_odd_n_blk_misaligned_uint4_and_accepts_runtime_guard() {
        let mut bad = base_kernel("odd_nblk_bad");
        // row * n_blk has factor 1 (n_blk can be odd!) -> uint4 (16B) StaticMultiple(16) fails!
        bad.body.push(BlockStmt::Let {
            name: "v".to_owned(),
            ty: BlockType::Vector {
                elem: ScalarType::U32,
                lanes: 4,
            },
            expr: BlockExpr::VecLoad(Box::new(VecLoadStore {
                label: "load_u4".to_owned(),
                space: MemSpace::Global,
                buf: "w".to_owned(),
                elem_ty: ScalarType::U32,
                lanes: 4,
                index: BlockExpr::Builtin(BlockBuiltin::BlockIdxX)
                    .bin(BlockBinaryOp::Mul, BlockExpr::var("n_blk")),
                value: None,
                align: AlignProof::StaticMultiple(16),
            })),
        });
        let err = run_block_passes(&mut bad).expect_err("must catch odd-n_blk misaligned uint4");
        assert!(matches!(err, BlockPassError::AlignmentProofFailed { .. }));

        // RuntimeGuarded without dominating guard must also fail.
        let mut unguarded = base_kernel("odd_nblk_unguarded");
        unguarded.body.push(BlockStmt::Let {
            name: "v".to_owned(),
            ty: BlockType::Vector {
                elem: ScalarType::U32,
                lanes: 4,
            },
            expr: BlockExpr::VecLoad(Box::new(VecLoadStore {
                label: "load_u4".to_owned(),
                space: MemSpace::Global,
                buf: "w".to_owned(),
                elem_ty: ScalarType::U32,
                lanes: 4,
                index: BlockExpr::Builtin(BlockBuiltin::BlockIdxX)
                    .bin(BlockBinaryOp::Mul, BlockExpr::var("n_blk")),
                value: None,
                align: AlignProof::RuntimeGuarded {
                    alignment: 16,
                    guard_expr: "n_blk".to_owned(),
                },
            })),
        });
        let err2 = run_block_passes(&mut unguarded).expect_err("must reject missing runtime guard");
        assert!(matches!(
            err2,
            BlockPassError::MissingRuntimeAlignmentGuard { .. }
        ));

        // Dominating `(n_blk & 15) == 0` guard makes RuntimeGuarded pass!
        let mut guarded = base_kernel("odd_nblk_guarded");
        guarded.body.push(BlockStmt::UniformIf {
            cond: BlockExpr::var("n_blk")
                .bin(BlockBinaryOp::BitAnd, BlockExpr::u32_lit(15))
                .bin(BlockBinaryOp::Eq, BlockExpr::u32_lit(0)),
            then_body: vec![BlockStmt::Let {
                name: "v".to_owned(),
                ty: BlockType::Vector {
                    elem: ScalarType::U32,
                    lanes: 4,
                },
                expr: BlockExpr::VecLoad(Box::new(VecLoadStore {
                    label: "load_u4".to_owned(),
                    space: MemSpace::Global,
                    buf: "w".to_owned(),
                    elem_ty: ScalarType::U32,
                    lanes: 4,
                    index: BlockExpr::Builtin(BlockBuiltin::BlockIdxX)
                        .bin(BlockBinaryOp::Mul, BlockExpr::var("n_blk")),
                    value: None,
                    align: AlignProof::RuntimeGuarded {
                        alignment: 16,
                        guard_expr: "n_blk".to_owned(),
                    },
                })),
            }],
            else_body: Vec::new(),
        });
        let rep = run_block_passes(&mut guarded).expect("dominating guard must verify cleanly");
        assert_eq!(rep.checked_vec_accesses, 1);
    }

    #[test]
    fn pass3_catches_unguarded_block_quant_access_and_accepts_guarded() {
        let mk_quant = |predicated: bool| {
            BlockExpr::QuantRead(Box::new(BlockQuantAccess {
                label: "mxfp4_read".to_owned(),
                format: QuantEncoding::Nvfp4,
                data_buf: "w".to_owned(),
                scale_buf: "s".to_owned(),
                outer_scale: None,
                data_base: Box::new(BlockExpr::u32_lit(0)),
                scale_base: Box::new(BlockExpr::u32_lit(0)),
                block_index: Box::new(BlockExpr::var("b")),
                n_blocks: Box::new(BlockExpr::var("n_blk")),
                elem_in_block: Box::new(BlockExpr::u32_lit(0)),
                decode_mode: QuantDecodeMode::LutF32,
                predicated,
            }))
        };

        let mut bad = base_kernel("quant_oob");
        bad.body.push(BlockStmt::Let {
            name: "b".to_owned(),
            ty: BlockType::scalar(ScalarType::U32),
            expr: BlockExpr::Builtin(BlockBuiltin::ThreadIdxX),
        });
        bad.body.push(BlockStmt::Let {
            name: "q".to_owned(),
            ty: BlockType::scalar(ScalarType::F32),
            expr: mk_quant(false),
        });
        let err = run_block_passes(&mut bad).expect_err("must catch unguarded BlockQuantAccess");
        assert!(matches!(err, BlockPassError::UnguardedQuantAccess { .. }));

        // Dominated by `LanePredicated(b < n_blk)` -> passes!
        let mut good = base_kernel("quant_ok");
        good.body.push(BlockStmt::Let {
            name: "b".to_owned(),
            ty: BlockType::scalar(ScalarType::U32),
            expr: BlockExpr::Builtin(BlockBuiltin::ThreadIdxX),
        });
        good.body.push(BlockStmt::LanePredicated {
            cond: BlockExpr::var("b").bin(BlockBinaryOp::Lt, BlockExpr::var("n_blk")),
            body: vec![LaneStmt::Let {
                name: "q".to_owned(),
                ty: BlockType::scalar(ScalarType::F32),
                expr: mk_quant(false),
            }],
        });
        let rep = run_block_passes(&mut good).expect("guarded BlockQuantAccess must pass");
        assert_eq!(rep.checked_quant_accesses, 1);
    }

    #[test]
    fn pass3_catches_unchecked_metal4_matmul2d_tail_and_f16_16384_overflow() {
        let mut bad_mma = base_kernel("bad_mma");
        bad_mma.body.push(BlockStmt::MmaTile(MmaTileOp {
            label: "kv_matmul2d".to_owned(),
            m: 16,
            n: 16,
            k: 64,
            a_src: MmaSourceKind::SharedTile,
            b_src: MmaSourceKind::DeviceTensor,
            a_buf: "s_buf".to_owned(),
            b_buf: "w".to_owned(),
            in_dynamic_loop: true,
            compute: None,
            fast_body: Vec::new(),
            tail_guard: MmaTailGuard::StaticallyFull,
        }));
        let err = run_block_passes(&mut bad_mma).expect_err("must catch unchecked matmul2d tail");
        assert!(matches!(err, BlockPassError::UncheckedMmaTail { .. }));

        let mut good_mma = base_kernel("good_mma");
        good_mma.body.push(BlockStmt::MmaTile(MmaTileOp {
            label: "kv_matmul2d".to_owned(),
            m: 16,
            n: 16,
            k: 64,
            a_src: MmaSourceKind::SharedTile,
            b_src: MmaSourceKind::DeviceTensor,
            a_buf: "s_buf".to_owned(),
            b_buf: "w".to_owned(),
            in_dynamic_loop: true,
            compute: None,
            fast_body: Vec::new(),
            tail_guard: MmaTailGuard::UniformGuarded {
                guard_cond: BlockExpr::var("n_blk").bin(BlockBinaryOp::Ge, BlockExpr::u32_lit(64)),
                tail_fallback: vec![BlockStmt::Comment("scalar tail fallback".to_owned())],
            },
        }));
        let rep = run_block_passes(&mut good_mma).expect("UniformGuarded matmul2d must pass");
        assert_eq!(rep.checked_mma_ops, 1);

        let mut bad_f16 = base_kernel("bad_f16");
        bad_f16.body.push(BlockStmt::Let {
            name: "scaled".to_owned(),
            ty: BlockType::scalar(ScalarType::F16),
            expr: BlockExpr::f16_lit(1.5).bin(BlockBinaryOp::Mul, BlockExpr::f16_lit(16384.0)),
        });
        let err = run_block_passes(&mut bad_f16).expect_err("must reject F16 * 16384.0");
        assert!(matches!(err, BlockPassError::Fp16FastMathOverflow { .. }));
    }

    #[test]
    fn pass4_catches_loop_backedge_war_race_and_overlapping_shared_alloc_race() {
        // 1. Loop back-edge WAR race: write -> barrier -> cross-warp read -> NO trailing barrier!
        let mut backedge_race = base_kernel("backedge_war");
        backedge_race.body.push(BlockStmt::UniformFor {
            var: "iter".to_owned(),
            ty: ScalarType::U32,
            start: BlockExpr::u32_lit(0),
            end: BlockExpr::var("rows"),
            step: ForStep::Add(BlockExpr::u32_lit(1)),
            unroll: None,
            body: vec![
                BlockStmt::Store {
                    space: MemSpace::Shared,
                    buf: "s_buf".to_owned(),
                    elem_ty: ScalarType::F32,
                    index: BlockExpr::Builtin(BlockBuiltin::ThreadIdxX),
                    value: BlockExpr::f32_lit(1.0),
                    scope: AccessScope::DisjointPerLane,
                    align: AlignProof::Unaligned,
                },
                BlockStmt::Sync(SyncOp::cta_shared()),
                BlockStmt::Let {
                    name: "bcast".to_owned(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: BlockExpr::load_shared(
                        "s_buf",
                        ScalarType::F32,
                        BlockExpr::u32_lit(0),
                        AccessScope::CrossWarp,
                    ),
                },
            ],
        });
        let err = run_block_passes(&mut backedge_race).expect_err("must catch back-edge WAR race");
        match err {
            BlockPassError::MemoryModelViolation { violations, .. } => {
                assert!(
                    violations
                        .iter()
                        .any(|v| v.kind == BackendViolationKind::SharedMemoryRace(HazardKind::War)),
                    "expected WAR race, got {violations:?}"
                );
            }
            other => panic!("expected MemoryModelViolation, got {other:?}"),
        }

        // 2. Overlapping SharedAlloc race: s_a [0..64) overlaps s_b [32..96) in same epoch.
        let mut overlap_race = base_kernel("overlap_smem");
        overlap_race.shared_allocs = vec![
            SharedAlloc::new("s_a", ScalarType::F32, 16, 0),
            SharedAlloc::new("s_b", ScalarType::F32, 16, 32),
        ];
        overlap_race.body.push(BlockStmt::Store {
            space: MemSpace::Shared,
            buf: "s_a".to_owned(),
            elem_ty: ScalarType::F32,
            index: BlockExpr::u32_lit(0),
            value: BlockExpr::f32_lit(2.0),
            scope: AccessScope::SingleThread,
            align: AlignProof::Unaligned,
        });
        overlap_race.body.push(BlockStmt::Let {
            name: "x".to_owned(),
            ty: BlockType::scalar(ScalarType::F32),
            expr: BlockExpr::load_shared(
                "s_b",
                ScalarType::F32,
                BlockExpr::u32_lit(0),
                AccessScope::CrossWarp,
            ),
        });
        let err =
            run_block_passes(&mut overlap_race).expect_err("must catch overlapping alloc race");
        assert!(matches!(err, BlockPassError::MemoryModelViolation { .. }));

        // 3. BlockReduce inside a loop automatically receives trailing_barrier = true in Pass 2
        //    so Pass 4 proves it race-free across all 4 backends!
        let mut reduce_loop = base_kernel("reduce_loop_ok");
        reduce_loop.body.push(BlockStmt::UniformFor {
            var: "iter".to_owned(),
            ty: ScalarType::U32,
            start: BlockExpr::u32_lit(0),
            end: BlockExpr::var("rows"),
            step: ForStep::Add(BlockExpr::u32_lit(1)),
            unroll: None,
            body: vec![BlockStmt::BlockReduce {
                dst: "tot".to_owned(),
                op: BlockReduceOp::Sum,
                value: BlockExpr::f32_lit(1.0),
                scratch: "s_buf".to_owned(),
                width: 256,
                trailing_barrier: false,
            }],
        });
        let report = run_block_passes(&mut reduce_loop)
            .expect("Pass 2 trailing_barrier must satisfy Pass 4");
        assert_eq!(report.trailing_barriers_inserted, 1);
        assert_eq!(report.verified_backends.len(), 4);
    }

    #[test]
    fn pass4_rejects_undersized_block_reduce_scratch() {
        // Undersized BlockReduce scratch (8 slots for width=256 fails Vulkan's 256-slot check).
        let mut small_scratch = base_kernel("reduce_scratch_too_small");
        small_scratch.shared_allocs = vec![SharedAlloc::new("s_small", ScalarType::F32, 8, 0)];
        small_scratch.body.push(BlockStmt::BlockReduce {
            dst: "tot".to_owned(),
            op: BlockReduceOp::Sum,
            value: BlockExpr::f32_lit(1.0),
            scratch: "s_small".to_owned(),
            width: 256,
            trailing_barrier: false,
        });
        let err = run_block_passes(&mut small_scratch)
            .expect_err("Pass 4 must reject undersized BlockReduce scratch for Vulkan");
        assert!(matches!(
            err,
            BlockPassError::ReduceScratchTooSmall {
                allocated_slots: 8,
                required_slots: 256,
                width: 256,
                backend: BackendMemoryModel::Vulkan,
                ..
            }
        ));
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    fn any_uniformity() -> Uniformity {
        match kani::any::<u8>() % 3 {
            0 => Uniformity::CtaUniform,
            1 => Uniformity::WarpUniform,
            _ => Uniformity::LaneVarying,
        }
    }

    fn any_backend() -> BackendMemoryModel {
        match kani::any::<u8>() & 3 {
            0 => BackendMemoryModel::Cuda,
            1 => BackendMemoryModel::Metal,
            2 => BackendMemoryModel::Vulkan,
            _ => BackendMemoryModel::Cpu,
        }
    }

    /// Proves that `Uniformity::join` satisfies all bounded join-semilattice axioms
    /// (idempotence, commutativity, associativity, bottom/top identities) and order
    /// monotonicity across all 3 lattice elements (`CtaUniform < WarpUniform < LaneVarying`).
    #[kani::proof]
    fn proof_uniformity_lattice_laws_and_monotonicity() {
        let a = any_uniformity();
        let b = any_uniformity();
        let c = any_uniformity();

        // Idempotence, commutativity, associativity.
        assert!(a.join(a) == a);
        assert!(a.join(b) == b.join(a));
        assert!(a.join(b).join(c) == a.join(b.join(c)));

        // Bottom (CtaUniform) identity and Top (LaneVarying) absorber.
        assert!(Uniformity::CtaUniform.join(a) == a);
        assert!(Uniformity::LaneVarying.join(a) == Uniformity::LaneVarying);

        // Upper-bound & monotonicity laws.
        assert!(a <= a.join(b));
        assert!(b <= a.join(b));
        if a <= b {
            assert!(a.join(c) <= b.join(c));
        }
    }

    /// Proves `gcd_usize` mathematical correctness and soundness of Pass 3's
    /// `AlignProof::StaticMultiple` divisibility rules for linear index arithmetic.
    #[kani::proof]
    #[kani::unwind(9)]
    fn proof_gcd_and_static_multiple_align_soundness() {
        let f0 = usize::from((kani::any::<u8>() & 0x1F).max(1)); // 1..=31
        let f1 = usize::from((kani::any::<u8>() & 0x1F).max(1)); // 1..=31
        let x = usize::from(kani::any::<u8>() & 0x07); // 0..=7
        let y = usize::from(kani::any::<u8>() & 0x07); // 0..=7
        let elem_bytes: usize = 1usize << (kani::any::<u8>() % 5); // 1, 2, 4, 8, 16
        let req_bytes: usize = 1usize << (kani::any::<u8>() % 5); // 1, 2, 4, 8, 16

        // GCD base cases, commutativity, and exact divisibility.
        assert!(gcd_usize(0, f0) == f0);
        assert!(gcd_usize(f0, 0) == f0);
        let g = gcd_usize(f0, f1);
        assert!(g == gcd_usize(f1, f0));
        assert!(g > 0 && g <= f0 && g <= f1);
        assert!(f0 % g == 0);
        assert!(f1 % g == 0);

        // Pass 3 Add/Sub symbolic factor soundness: `gcd(f0, f1)` divides `f0*x ± f1*y`.
        let idx0 = f0 * x;
        let idx1 = f1 * y;
        let sum_idx = idx0 + idx1;
        let diff_idx = idx0.abs_diff(idx1);
        assert!(sum_idx % g == 0);
        assert!(diff_idx % g == 0);

        // Pass 3 `StaticMultiple` alignment soundness: whenever `g * elem_bytes` is a multiple
        // of power-of-two `req_bytes`, EVERY concrete byte offset is aligned to `req_bytes`.
        let byte_factor = g.saturating_mul(elem_bytes);
        if byte_factor.is_multiple_of(req_bytes) {
            assert!((sum_idx * elem_bytes).is_multiple_of(req_bytes));
            assert!((diff_idx * elem_bytes).is_multiple_of(req_bytes));
        }

        // Pass 3 Mul alignment soundness: `(f0 * f1) * elem_bytes` divides `(f0*x)*(f1*y)*elem_bytes`.
        let mul_factor = f0.saturating_mul(f1).saturating_mul(elem_bytes);
        if mul_factor.is_multiple_of(req_bytes) {
            assert!((idx0 * idx1 * elem_bytes).is_multiple_of(req_bytes));
        }
    }

    /// Proves that whenever Pass 4 accepts `alloc_slots >= required_reduce_slots(width, backend)`,
    /// every thread index, warp/simdgroup slot, tree-reduction partner, and broadcast index
    /// emitted by CUDA, Metal, Vulkan, and CPU `BlockReduce` printers stays strictly in bounds.
    #[kani::proof]
    fn proof_block_reduce_scratch_bounds_safety() {
        let width: u32 = u32::from((kani::any::<u16>() & 0x03FF).max(1)); // 1..=1023
        let backend = any_backend();
        let alloc_slots = usize::from(kani::any::<u16>() & 0x07FF); // 0..=2047

        let req = required_reduce_slots(width, backend);
        assert!(req >= 1);

        // Vulkan always needs at least as many slots as CUDA/Metal, and >= CPU.
        assert!(
            required_reduce_slots(width, BackendMemoryModel::Vulkan)
                >= required_reduce_slots(width, BackendMemoryModel::Cuda)
        );
        assert!(
            required_reduce_slots(width, BackendMemoryModel::Cuda)
                == required_reduce_slots(width, BackendMemoryModel::Metal)
        );
        assert!(
            required_reduce_slots(width, BackendMemoryModel::Cuda)
                >= required_reduce_slots(width, BackendMemoryModel::Cpu)
        );

        // Monotonicity in width.
        let width2: u32 = u32::from((kani::any::<u16>() & 0x03FF).max(1));
        if width <= width2 {
            assert!(
                required_reduce_slots(width, backend) <= required_reduce_slots(width2, backend)
            );
        }

        kani::assume(alloc_slots >= req);

        // Broadcast slot `0` is always in bounds across all 4 backends.
        assert!(0 < alloc_slots);

        let tid: u32 = u32::from(kani::any::<u16>() & 0x03FF);
        kani::assume(tid < width);

        match backend {
            BackendMemoryModel::Cuda | BackendMemoryModel::Metal => {
                // Warp / simdgroup slot write: `scratch[tid >> 5]`.
                let sg = (tid >> 5) as usize;
                assert!(sg < alloc_slots);
                // Thread 0 loop over `0..width.max(32).div_ceil(32)`.
                let groups = width.max(32).div_ceil(32);
                let g = u32::from(kani::any::<u8>());
                kani::assume(g < groups);
                assert!((g as usize) < alloc_slots);
            }
            BackendMemoryModel::Vulkan => {
                // Initial lane write: `scratch[tid]`.
                assert!((tid as usize) < alloc_slots);
                // Tree-reduction step: `stride <= width.max(2) / 2` and `tid < stride`.
                let half = width.max(2) / 2;
                let stride: u32 = u32::from((kani::any::<u16>() & 0x03FF).max(1));
                kani::assume(stride <= half);
                if tid < stride {
                    assert!((tid as usize) < alloc_slots);
                    assert!(((tid + stride) as usize) < alloc_slots);
                }
            }
            BackendMemoryModel::Cpu => {
                assert!(alloc_slots >= 1);
            }
        }
    }
}
