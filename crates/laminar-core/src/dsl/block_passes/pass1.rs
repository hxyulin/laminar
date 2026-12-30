//! Pass 1 — Uniformity & Barrier Legality (`CtaUniform < WarpUniform < LaneVarying`).

use std::collections::BTreeMap;

use crate::dsl::{
    abi::KernelAbiParam,
    block_ir::{
        BlockExpr, BlockKernel, BlockStmt, CommonLeafStmtRef, ForStep, LaneStmt, MemSpace,
        MmaTailGuard, Uniformity,
    },
};

use super::BlockPassError;

/// The operation whose tail guard is checked.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GuardedOp {
    /// `mma_tile`
    MmaTile,
    /// `frag_store`
    FragStore,
}

/// The reason a block kernel breaks the uniformity rules of Pass 1.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum UniformityIssue {
    /// The condition of an early return varies between threads.
    EarlyReturn(Uniformity),
    /// The condition of a uniform branch varies between threads.
    If(Uniformity),
    /// A bound or the step of a uniform loop varies between threads.
    For {
        /// Induction variable.
        var: String,
        /// Uniformity of the start, the end and the step.
        bounds: [Uniformity; 3],
    },
    /// An operand of a collective operation varies between threads.
    Field {
        /// The operation, such as `CopyTile`.
        construct: &'static str,
        /// Label of the operation.
        label: String,
        /// The operand, such as `src_stride`.
        field: &'static str,
        /// Uniformity of the operand.
        found: Uniformity,
    },
    /// The condition of a tail guard varies between threads.
    Guard {
        /// The guarded operation.
        op: GuardedOp,
        /// Label of the operation.
        label: String,
        /// Uniformity of the condition.
        found: Uniformity,
    },
    /// A tile fragment is declared where threads can diverge.
    FragZero {
        /// Name of the fragment.
        name: String,
        /// Uniformity of the surrounding control flow.
        control: Uniformity,
    },
}

impl From<UniformityIssue> for BlockPassError {
    fn from(issue: UniformityIssue) -> Self {
        let (construct, detail) = match issue {
            UniformityIssue::EarlyReturn(found) => {
                return Self::DivergentEarlyReturn {
                    detail: format!(
                        "UniformEarlyReturn predicate has uniformity {found:?} (expected CtaUniform); \
                         a thread-divergent early return deadlocks subsequent CTA barriers"
                    ),
                };
            }
            UniformityIssue::If(found) => (
                "UniformIf".to_owned(),
                format!(
                    "UniformIf condition has uniformity {found:?} (expected CtaUniform); \
                     use LanePredicated or LaneIf for lane-varying conditions"
                ),
            ),
            UniformityIssue::For {
                var,
                bounds: [start, end, step],
            } => (
                "UniformFor".to_owned(),
                format!(
                    "UniformFor `{var}` bounds/step uniformity ({start:?}, {end:?}, {step:?}) \
                     must all be CtaUniform; use LaneFor for lane-varying loops"
                ),
            ),
            UniformityIssue::Field {
                construct,
                label,
                field,
                found,
            } => (
                format!("{construct}::{field}"),
                format!(
                    "{construct} `{label}` field `{field}` has uniformity {found:?} (expected CtaUniform)"
                ),
            ),
            UniformityIssue::Guard { op, label, found } => {
                let (construct, guard) = match op {
                    GuardedOp::MmaTile => ("MmaTile", "MMA"),
                    GuardedOp::FragStore => ("FragStore", "FragStore"),
                };
                (
                    format!("{construct}::UniformGuarded"),
                    format!(
                        "{guard} tail guard `{label}` has uniformity {found:?} (expected CtaUniform)"
                    ),
                )
            }
            UniformityIssue::FragZero { name, control } => (
                "FragZero".to_owned(),
                format!("FragZero `{name}` executed under non-CtaUniform control ({control:?})"),
            ),
        };
        Self::NonUniformControlFlow { construct, detail }
    }
}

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
        BlockExpr::Load { space, index, .. } => load_uniformity(*space, index, env),
        BlockExpr::VecLoad(v) => load_uniformity(v.space, &v.index, env),
        BlockExpr::VecExtract { vec, .. } => expr_uniformity(vec, env),
        BlockExpr::QuantRead(q) => {
            let mut u = expr_uniformity(&q.data_base, env)
                .join(expr_uniformity(&q.scale_base, env))
                .join(expr_uniformity(&q.block_index, env))
                .join(expr_uniformity(&q.n_blocks, env))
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

/// Each thread has its own copy of a register array.
fn load_uniformity(
    space: MemSpace,
    index: &BlockExpr,
    env: &BTreeMap<String, Uniformity>,
) -> Uniformity {
    match space {
        MemSpace::Register => Uniformity::LaneVarying,
        MemSpace::Global | MemSpace::Shared | MemSpace::Constant => expr_uniformity(index, env),
    }
}

fn check_common_leaf_uniformity(
    leaf: CommonLeafStmtRef<'_>,
    ctrl: Uniformity,
    env: &mut BTreeMap<String, Uniformity>,
) {
    match leaf {
        CommonLeafStmtRef::Let { name, expr, .. } => {
            let u = expr_uniformity(expr, env).join(ctrl);
            env.insert(name.to_owned(), u);
        }
        CommonLeafStmtRef::LocalArray { name, .. } => {
            env.insert(name.to_owned(), Uniformity::LaneVarying);
        }
        CommonLeafStmtRef::Assign { name, expr } => {
            let prev = env.get(name).copied().unwrap_or(Uniformity::CtaUniform);
            let u = prev.join(expr_uniformity(expr, env)).join(ctrl);
            env.insert(name.to_owned(), u);
        }
        CommonLeafStmtRef::AtomicRmw { dst, .. } => {
            if let Some(var) = dst {
                env.insert(var.to_owned(), Uniformity::LaneVarying);
            }
        }
        CommonLeafStmtRef::Store { .. }
        | CommonLeafStmtRef::VecStore(_)
        | CommonLeafStmtRef::Comment(_) => {}
    }
}

fn require_cta_uniform_fields(
    construct: &'static str,
    label: &str,
    fields: &[(&'static str, Option<&BlockExpr>)],
    ctrl: Uniformity,
    env: &BTreeMap<String, Uniformity>,
) -> Result<(), BlockPassError> {
    for &(field, maybe_expr) in fields {
        if let Some(expr) = maybe_expr {
            let found = expr_uniformity(expr, env).join(ctrl);
            if found != Uniformity::CtaUniform {
                let label = label.to_owned();
                return Err(UniformityIssue::Field {
                    construct,
                    label,
                    field,
                    found,
                }
                .into());
            }
        }
    }
    Ok(())
}

#[expect(
    clippy::too_many_lines,
    reason = "Propagates and validates CTA/warp/lane uniformity across all BlockStmt variants."
)]
fn check_block_stmts_uniformity(
    stmts: &[BlockStmt],
    ctrl: Uniformity,
    env: &mut BTreeMap<String, Uniformity>,
) -> Result<(), BlockPassError> {
    for stmt in stmts {
        if let Some(leaf) = stmt.as_common_leaf() {
            check_common_leaf_uniformity(leaf, ctrl, env);
            continue;
        }
        match stmt {
            BlockStmt::Sync(_) | BlockStmt::AsyncCopy(_) | BlockStmt::Pdl(_) => {}
            BlockStmt::BlockReduce { dst, .. } => {
                env.insert(dst.clone(), Uniformity::CtaUniform);
            }
            BlockStmt::UniformEarlyReturn { cond } => {
                let u = expr_uniformity(cond, env).join(ctrl);
                if u != Uniformity::CtaUniform {
                    return Err(UniformityIssue::EarlyReturn(u).into());
                }
            }
            BlockStmt::UniformIf {
                cond,
                then_body,
                else_body,
            } => {
                let u = expr_uniformity(cond, env).join(ctrl);
                if u != Uniformity::CtaUniform {
                    return Err(UniformityIssue::If(u).into());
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
                let bounds = [su, eu, step_u];
                if bounds != [Uniformity::CtaUniform; 3] {
                    let var = var.clone();
                    return Err(UniformityIssue::For { var, bounds }.into());
                }
                env.insert(var.clone(), Uniformity::CtaUniform);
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
                    require_cta_uniform_fields(
                        "MmaTile::compute",
                        &mma.label,
                        &[
                            ("lda", Some(&comp.lda)),
                            ("ldb", Some(&comp.ldb)),
                            ("a_offset", Some(&comp.a_offset)),
                            ("b_offset", Some(&comp.b_offset)),
                            ("m_valid", Some(&comp.m_valid)),
                            ("n_valid", Some(&comp.n_valid)),
                        ],
                        ctrl,
                        env,
                    )?;
                    if let Some(d) = &comp.direct_dst {
                        require_cta_uniform_fields(
                            "MmaTile::compute::direct_dst",
                            &mma.label,
                            &[("ldc", Some(&d.ldc)), ("c_offset", Some(&d.c_offset))],
                            ctrl,
                            env,
                        )?;
                    }
                }
                check_block_stmts_uniformity(&mma.fast_body, ctrl, env)?;
                if let MmaTailGuard::UniformGuarded {
                    guard_cond,
                    tail_fallback,
                } = &mma.tail_guard
                {
                    let found = expr_uniformity(guard_cond, env).join(ctrl);
                    if found != Uniformity::CtaUniform {
                        return Err(UniformityIssue::Guard {
                            op: GuardedOp::MmaTile,
                            label: mma.label.clone(),
                            found,
                        }
                        .into());
                    }
                    check_block_stmts_uniformity(tail_fallback, ctrl, env)?;
                }
            }
            BlockStmt::CopyTile(ct) => {
                require_cta_uniform_fields(
                    "CopyTile",
                    &ct.label,
                    &[
                        ("src_offset", Some(&ct.src_offset)),
                        ("src_stride", Some(&ct.src_stride)),
                        ("dst_offset", Some(&ct.dst_offset)),
                        ("dst_stride", Some(&ct.dst_stride)),
                        ("row_limit", ct.row_limit.as_ref()),
                        ("col_limit", ct.col_limit.as_ref()),
                    ],
                    ctrl,
                    env,
                )?;
            }
            BlockStmt::FragZero { name, .. } => {
                if ctrl != Uniformity::CtaUniform {
                    return Err(UniformityIssue::FragZero {
                        name: name.clone(),
                        control: ctrl,
                    }
                    .into());
                }
                env.insert(name.clone(), Uniformity::LaneVarying);
            }
            BlockStmt::MmaAccum(ma) => {
                require_cta_uniform_fields(
                    "MmaAccum",
                    &ma.label,
                    &[
                        ("a_offset", Some(&ma.a_offset)),
                        ("a_stride", Some(&ma.a_stride)),
                        ("b_offset", Some(&ma.b_offset)),
                        ("b_stride", Some(&ma.b_stride)),
                    ],
                    ctrl,
                    env,
                )?;
            }
            BlockStmt::FragStore(fs) => {
                require_cta_uniform_fields(
                    "FragStore",
                    &fs.label,
                    &[
                        ("dst_offset", Some(&fs.dst_offset)),
                        ("dst_stride", Some(&fs.dst_stride)),
                        ("row_limit", fs.row_limit.as_ref()),
                        ("col_limit", fs.col_limit.as_ref()),
                    ],
                    ctrl,
                    env,
                )?;
                if let Some(MmaTailGuard::UniformGuarded {
                    guard_cond,
                    tail_fallback,
                }) = &fs.guard
                {
                    let found = expr_uniformity(guard_cond, env).join(ctrl);
                    if found != Uniformity::CtaUniform {
                        return Err(UniformityIssue::Guard {
                            op: GuardedOp::FragStore,
                            label: fs.label.clone(),
                            found,
                        }
                        .into());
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
            BlockStmt::Let { .. }
            | BlockStmt::LocalArray { .. }
            | BlockStmt::Assign { .. }
            | BlockStmt::Store { .. }
            | BlockStmt::VecStore(_)
            | BlockStmt::AtomicRmw { .. }
            | BlockStmt::Comment(_) => unreachable!("handled by as_common_leaf"),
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
        if let Some(leaf) = stmt.as_common_leaf() {
            check_common_leaf_uniformity(leaf, ctrl, env);
            continue;
        }
        match stmt {
            LaneStmt::ComptimeIf { .. } | LaneStmt::ComptimeFor { .. } => {}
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
            LaneStmt::Let { .. }
            | LaneStmt::LocalArray { .. }
            | LaneStmt::Assign { .. }
            | LaneStmt::Store { .. }
            | LaneStmt::VecStore(_)
            | LaneStmt::AtomicRmw { .. }
            | LaneStmt::Comment(_) => unreachable!("handled by as_common_leaf"),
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
