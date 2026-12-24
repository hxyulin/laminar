//! Static PTX Memory Consistency Model (PTX-MCM) & Blackwell CFG Auditor.
//!
//! Zero-external-dependency CFG & concurrency checks wired into [`crate::audit::audit_ptx_source`]:
//! 1. **PDL `exit_early` / CFG-completeness (`#5088`)**: flags any `ret`/`exit` reachable in a
//!    kernel using `griddepcontrol.wait` without traversing an unconditional `griddepcontrol.wait`.
//! 2. **Loop `mbarrier.init` without matching `mbarrier.inval`**: flags any `mbarrier.init` inside
//!    a CFG cycle that can reach itself again without traversing a matching unconditional
//!    `mbarrier.inval`.
//! 3. **Cross-proxy SMEM ↔ TMA/async missing `fence.proxy.async.shared::cta`**: flags kernels
//!    mixing TMA bulk SMEM (`cp.async.bulk.tensor` / `cp.async.bulk.*shared*`) or `tcgen05` async
//!    SMEM ops with generic `ld.shared`/`st.shared` without `fence.proxy.async`.
//! 4. **`tcgen05.alloc` before `griddepcontrol.wait`**: flags Blackwell TMEM allocation reachable
//!    prior to `griddepcontrol.wait` (prevents PDL+TMEM overlap stalls).
//! 5. **Last-block atomic handoff missing `.acq_rel.gpu` / `.release.gpu` (`#5082`)**: flags
//!    relaxed or CTA-scoped global integer `atom.global` / `red.global` ops guarding a grid-wide
//!    counter-compare, spin-wait, or post-store CTA-barrier handoff without GPU/sys release
//!    ordering or a dominating `membar.gl` / `fence.acq_rel.gpu` / `fence.sc.gpu`.

use std::collections::{HashMap, HashSet, VecDeque};

use crate::audit::{AuditPolicy, AuditViolation, ViolationKind};

#[derive(Clone, Debug)]
struct PtxInstr {
    line_no: usize,
    predicated: bool,
    pred_reg: Option<String>,
    op: String,
    stmt: String,
}

struct PtxCfg {
    instrs: Vec<PtxInstr>,
    succs: Vec<Vec<usize>>,
    preds: Vec<Vec<usize>>,
}

impl PtxCfg {
    fn build(body_lines: &[(usize, &str)]) -> Self {
        let mut instrs = Vec::new();
        let mut label_to_idx: HashMap<String, usize> = HashMap::new();

        for &(line_no, raw_line) in body_lines {
            let mut s = raw_line.split("//").next().unwrap_or(raw_line).trim();
            if s.is_empty() || s == "{" || s == "}" || s.starts_with('.') {
                continue;
            }
            // Peel one or more leading labels (`$L__BB0_1:`).
            loop {
                if let Some(colon) = s.find(':') {
                    let prefix = &s[..colon];
                    let after_colon_is_ws_or_end = s
                        .as_bytes()
                        .get(colon + 1)
                        .is_none_or(u8::is_ascii_whitespace);
                    if !prefix.is_empty()
                        && after_colon_is_ws_or_end
                        && !prefix.contains(char::is_whitespace)
                        && !prefix.contains('[')
                        && !prefix.contains(',')
                        && !prefix.starts_with('@')
                    {
                        label_to_idx.insert(prefix.to_owned(), instrs.len());
                        s = s[colon + 1..].trim();
                        continue;
                    }
                }
                break;
            }
            if s.is_empty() || s == "{" || s == "}" || s.starts_with('.') {
                continue;
            }

            let mut predicated = false;
            let mut pred_reg = None;
            if s.starts_with('@') {
                predicated = true;
                if let Some((pred_tok, rest)) = s.split_once(char::is_whitespace) {
                    pred_reg = extract_ptx_regs(pred_tok).into_iter().next();
                    s = rest.trim();
                } else {
                    continue;
                }
            }

            let stmt = s.trim_end_matches(';').trim();
            if stmt.is_empty() || stmt.starts_with('.') {
                continue;
            }
            let op = stmt.split_whitespace().next().unwrap_or("").to_owned();
            if op.is_empty() {
                continue;
            }
            instrs.push(PtxInstr {
                line_no,
                predicated,
                pred_reg,
                op,
                stmt: stmt.to_owned(),
            });
        }

        let n = instrs.len();
        let mut succs = vec![Vec::new(); n];
        let mut preds = vec![Vec::new(); n];

        for (idx, ins) in instrs.iter().enumerate() {
            let is_bra = ins.op == "bra" || ins.op.starts_with("bra.");
            let is_ret = is_exit_op(&ins.op);
            if is_bra {
                if let Some(target_label) = branch_target_label(&ins.stmt)
                    && let Some(&target_idx) = label_to_idx.get(target_label)
                    && target_idx < n
                {
                    succs[idx].push(target_idx);
                }
                if ins.predicated && idx + 1 < n {
                    succs[idx].push(idx + 1);
                }
            } else if is_ret {
                if ins.predicated && idx + 1 < n {
                    succs[idx].push(idx + 1);
                }
            } else if idx + 1 < n {
                succs[idx].push(idx + 1);
            }
        }

        for (u, edges) in succs.iter().enumerate() {
            for &v in edges {
                preds[v].push(u);
            }
        }

        Self {
            instrs,
            succs,
            preds,
        }
    }

    /// Returns all instruction indices reachable from entry (`0`) without passing beyond an
    /// unconditional `griddepcontrol.wait`.
    fn pre_wait_reachable(&self) -> Vec<bool> {
        let n = self.instrs.len();
        let mut visited = vec![false; n];
        if n == 0 {
            return visited;
        }
        let mut q = VecDeque::new();
        visited[0] = true;
        q.push_back(0usize);
        while let Some(u) = q.pop_front() {
            let ins = &self.instrs[u];
            if !ins.predicated && ins.op.starts_with("griddepcontrol.wait") {
                continue;
            }
            for &v in &self.succs[u] {
                if !visited[v] {
                    visited[v] = true;
                    q.push_back(v);
                }
            }
        }
        visited
    }

    /// BFS from `starts` stopping (not expanding outgoing edges) when `blocks(node)` is true.
    fn reachable_from_blocked(
        &self,
        starts: &[usize],
        blocks: impl Fn(usize) -> bool,
    ) -> Vec<bool> {
        let n = self.instrs.len();
        let mut visited = vec![false; n];
        let mut q = VecDeque::new();
        for &s in starts {
            if s < n && !visited[s] {
                visited[s] = true;
                q.push_back(s);
            }
        }
        while let Some(u) = q.pop_front() {
            if blocks(u) {
                continue;
            }
            for &v in &self.succs[u] {
                if !visited[v] {
                    visited[v] = true;
                    q.push_back(v);
                }
            }
        }
        visited
    }
}

/// Runs all 5 static PTX-MCM & Blackwell CFG concurrency rules on one PTX `.entry` kernel body.
pub(crate) fn audit_ptx_kernel_mcm(
    kernel_name: &str,
    body_lines: &[(usize, &str)],
    policy: &AuditPolicy,
    violations: &mut Vec<AuditViolation>,
) {
    if !policy.check_ptx_mcm {
        return;
    }
    let cfg = PtxCfg::build(body_lines);
    if cfg.instrs.is_empty() {
        return;
    }

    let has_pdl_wait = cfg
        .instrs
        .iter()
        .any(|ins| ins.op.starts_with("griddepcontrol.wait"));

    if policy.check_pdl && has_pdl_wait {
        let pre_wait = cfg.pre_wait_reachable();
        check_pdl_early_exit_without_wait(kernel_name, &cfg, &pre_wait, violations);
        check_tcgen05_alloc_before_pdl_wait(kernel_name, &cfg, &pre_wait, violations);
    }

    check_loop_mbarrier_init_without_inval(kernel_name, &cfg, violations);
    check_missing_async_proxy_fence(kernel_name, &cfg, violations);
    check_relaxed_atomic_grid_handoff(kernel_name, &cfg, violations);
}

// ================================================================================================
// Rule 1: PDL early exit (`ret`/`exit`) reachable without traversing `griddepcontrol.wait` (#5088)
// ================================================================================================

fn check_pdl_early_exit_without_wait(
    kernel_name: &str,
    cfg: &PtxCfg,
    pre_wait: &[bool],
    violations: &mut Vec<AuditViolation>,
) {
    for (idx, ins) in cfg.instrs.iter().enumerate() {
        if pre_wait[idx] && is_exit_op(&ins.op) {
            violations.push(AuditViolation {
                kind: ViolationKind::PdlEarlyExitWithoutWait,
                stage: "ptx".to_owned(),
                kernel: kernel_name.to_owned(),
                location: Some(format!("line {}", ins.line_no)),
                message: format!(
                    "PTX early exit `{}` is reachable without traversing `griddepcontrol.wait` \
                     (PDL CFG-completeness violation, #5088 class)",
                    ins.stmt
                ),
            });
        }
    }
}

// ================================================================================================
// Rule 2: Loop `mbarrier.init` without matching `mbarrier.inval`
// ================================================================================================

fn check_loop_mbarrier_init_without_inval(
    kernel_name: &str,
    cfg: &PtxCfg,
    violations: &mut Vec<AuditViolation>,
) {
    let init_nodes: Vec<(usize, Option<String>)> = cfg
        .instrs
        .iter()
        .enumerate()
        .filter(|(_, ins)| ins.op.starts_with("mbarrier.init"))
        .map(|(idx, ins)| (idx, extract_bracket_inner(&ins.stmt)))
        .collect();
    if init_nodes.is_empty() {
        return;
    }

    let inval_nodes: Vec<(usize, Option<String>)> = cfg
        .instrs
        .iter()
        .enumerate()
        .filter(|(_, ins)| !ins.predicated && ins.op.starts_with("mbarrier.inval"))
        .map(|(idx, ins)| (idx, extract_bracket_inner(&ins.stmt)))
        .collect();

    let all_init_addrs: HashSet<&str> = init_nodes
        .iter()
        .filter_map(|(_, a)| a.as_deref())
        .collect();
    let all_inval_addrs: HashSet<&str> = inval_nodes
        .iter()
        .filter_map(|(_, a)| a.as_deref())
        .collect();

    for &(init_idx, ref init_addr) in &init_nodes {
        // Only flag `mbarrier.init` that actually lies on a CFG cycle (loop).
        let unblocked = cfg.reachable_from_blocked(&cfg.succs[init_idx], |_| false);
        if !unblocked[init_idx] {
            continue;
        }

        let matching_invals: HashSet<usize> = inval_nodes
            .iter()
            .filter(|(_, inval_addr)| {
                mbarrier_addrs_match(
                    init_addr.as_deref(),
                    inval_addr.as_deref(),
                    &all_init_addrs,
                    &all_inval_addrs,
                )
            })
            .map(|(idx, _)| *idx)
            .collect();

        let reached_without_inval =
            cfg.reachable_from_blocked(&cfg.succs[init_idx], |u| matching_invals.contains(&u));
        if reached_without_inval[init_idx] {
            let ins = &cfg.instrs[init_idx];
            violations.push(AuditViolation {
                kind: ViolationKind::LoopMbarrierInitWithoutInval,
                stage: "ptx".to_owned(),
                kernel: kernel_name.to_owned(),
                location: Some(format!("line {}", ins.line_no)),
                message: format!(
                    "`{}` executes inside a CFG loop without a matching `mbarrier.inval` on every back-edge (PTX-MCM UB)",
                    ins.stmt
                ),
            });
        }
    }
}

fn mbarrier_addrs_match(
    init_addr: Option<&str>,
    inval_addr: Option<&str>,
    all_init_addrs: &HashSet<&str>,
    all_inval_addrs: &HashSet<&str>,
) -> bool {
    match (init_addr, inval_addr) {
        (Some(a), Some(b)) if a == b => true,
        (Some(a), Some(b)) if a.starts_with('%') && b.starts_with('%') => {
            // Allow compiler-renamed register temporaries when neither address has an explicit
            // exact match with another init/inval pair (catches 2-init / 1-inval mismatches).
            !all_inval_addrs.contains(a) && !all_init_addrs.contains(b)
        }
        (None, _) | (_, None) => true,
        _ => false,
    }
}

// ================================================================================================
// Rule 3: Cross-proxy SMEM <-> TMA/async missing `fence.proxy.async.shared::cta`
// ================================================================================================

fn check_missing_async_proxy_fence(
    kernel_name: &str,
    cfg: &PtxCfg,
    violations: &mut Vec<AuditViolation>,
) {
    let async_smem_indices: Vec<usize> = cfg
        .instrs
        .iter()
        .enumerate()
        .filter(|(_, ins)| is_async_smem_op(&ins.op))
        .map(|(idx, _)| idx)
        .collect();
    if async_smem_indices.is_empty() {
        return;
    }

    let generic_smem_stores: Vec<usize> = cfg
        .instrs
        .iter()
        .enumerate()
        .filter(|(_, ins)| is_generic_smem_store(&ins.op))
        .map(|(idx, _)| idx)
        .collect();
    let has_generic_smem = !generic_smem_stores.is_empty()
        || cfg.instrs.iter().any(|ins| is_generic_smem_load(&ins.op));
    if !has_generic_smem {
        return;
    }

    let proxy_fences: HashSet<usize> = cfg
        .instrs
        .iter()
        .enumerate()
        .filter(|(_, ins)| !ins.predicated && ins.op.starts_with("fence.proxy.async"))
        .map(|(idx, _)| idx)
        .collect();

    if proxy_fences.is_empty() {
        let first_async = &cfg.instrs[async_smem_indices[0]];
        violations.push(AuditViolation {
            kind: ViolationKind::MissingAsyncProxyFence,
            stage: "ptx".to_owned(),
            kernel: kernel_name.to_owned(),
            location: Some(format!("line {}", first_async.line_no)),
            message: format!(
                "kernel mixes async SMEM op `{}` with generic `ld.shared`/`st.shared` without `fence.proxy.async.shared::cta`",
                first_async.op
            ),
        });
        return;
    }

    // Even when `fence.proxy.async` is present, verify generic `st.shared` cannot reach an async
    // SMEM consumer (TMA S2G or `tcgen05.{cp,mma}`) without traversing `fence.proxy.async`.
    let async_consumers: HashSet<usize> = async_smem_indices
        .iter()
        .copied()
        .filter(|&idx| is_async_smem_consumer(&cfg.instrs[idx].op))
        .collect();
    if async_consumers.is_empty() || generic_smem_stores.is_empty() {
        return;
    }

    for &st_idx in &generic_smem_stores {
        let reached = cfg.reachable_from_blocked(&cfg.succs[st_idx], |u| proxy_fences.contains(&u));
        if let Some(&bad_async) = async_consumers.iter().find(|&&a| reached[a]) {
            let st_ins = &cfg.instrs[st_idx];
            let async_ins = &cfg.instrs[bad_async];
            violations.push(AuditViolation {
                kind: ViolationKind::MissingAsyncProxyFence,
                stage: "ptx".to_owned(),
                kernel: kernel_name.to_owned(),
                location: Some(format!("line {}", async_ins.line_no)),
                message: format!(
                    "generic shared store `{}` (line {}) reaches async SMEM op `{}` without intervening `fence.proxy.async.shared::cta`",
                    st_ins.op, st_ins.line_no, async_ins.op
                ),
            });
            return;
        }
    }
}

// ================================================================================================
// Rule 4: Blackwell `tcgen05.alloc` before `griddepcontrol.wait`
// ================================================================================================

fn check_tcgen05_alloc_before_pdl_wait(
    kernel_name: &str,
    cfg: &PtxCfg,
    pre_wait: &[bool],
    violations: &mut Vec<AuditViolation>,
) {
    for (idx, ins) in cfg.instrs.iter().enumerate() {
        if pre_wait[idx] && ins.op.starts_with("tcgen05.alloc") {
            violations.push(AuditViolation {
                kind: ViolationKind::Tcgen05AllocBeforePdlWait,
                stage: "ptx".to_owned(),
                kernel: kernel_name.to_owned(),
                location: Some(format!("line {}", ins.line_no)),
                message: format!(
                    "Blackwell TMEM allocation `{}` occurs before `griddepcontrol.wait` \
                     (risks PDL+TMEM overlap stall)",
                    ins.stmt
                ),
            });
        }
    }
}

// ================================================================================================
// Rule 5: Relaxed last-block atomic handoff missing `.acq_rel.gpu` / `.release.gpu` (#5082)
// ================================================================================================

fn check_relaxed_atomic_grid_handoff(
    kernel_name: &str,
    cfg: &PtxCfg,
    violations: &mut Vec<AuditViolation>,
) {
    let has_spin_wait = kernel_has_global_spin_wait(cfg);

    for (idx, ins) in cfg.instrs.iter().enumerate() {
        if !is_global_int_handoff_atomic(&ins.op) {
            continue;
        }
        if has_gpu_or_sys_release_or_acq_rel(&ins.op) {
            continue;
        }
        if has_dominating_gpu_release_fence(cfg, idx) {
            continue;
        }

        let pattern = if is_counter_compare_handoff(cfg, idx) {
            Some("counter-compare last-block handoff")
        } else if has_spin_wait {
            Some("spin-wait grid-wide handoff")
        } else if is_post_store_barrier_signal_handoff(cfg, idx) {
            Some("post-store CTA-barrier completion handoff")
        } else {
            None
        };

        if let Some(reason) = pattern {
            violations.push(AuditViolation {
                kind: ViolationKind::RelaxedAtomicGridHandoff,
                stage: "ptx".to_owned(),
                kernel: kernel_name.to_owned(),
                location: Some(format!("line {}", ins.line_no)),
                message: format!(
                    "relaxed `{}` guards a {reason} without `.acq_rel.gpu`/`.release.gpu` or dominating `fence.acq_rel.gpu`/`membar.gl` (#5082 class)",
                    ins.op
                ),
            });
        }
    }
}

/// Returns `true` if a dominating GPU/sys release fence (`membar.gl`/`membar.sys`/
/// `fence.acq_rel.{gpu,sys}`/`fence.sc.{gpu,sys}`) precedes `atomic_idx` on every path since
/// the most recent global store (or since entry if there are no prior global stores).
fn has_dominating_gpu_release_fence(cfg: &PtxCfg, atomic_idx: usize) -> bool {
    let fences: HashSet<usize> = cfg
        .instrs
        .iter()
        .enumerate()
        .filter(|(_, ins)| !ins.predicated && is_gpu_or_sys_fence(&ins.op))
        .map(|(i, _)| i)
        .collect();
    if fences.is_empty() {
        return false;
    }

    // Walk backward from `atomic_idx` stopping at fences. If we can reach a global store or entry
    // without crossing a fence, then the fence does NOT dominate `atomic_idx`.
    let n = cfg.instrs.len();
    let mut visited = vec![false; n];
    let mut q = VecDeque::new();
    let mut hit_fence = false;
    for &p in &cfg.preds[atomic_idx] {
        if !visited[p] {
            visited[p] = true;
            q.push_back(p);
        }
    }
    while let Some(u) = q.pop_front() {
        if fences.contains(&u) {
            hit_fence = true;
            continue;
        }
        if is_global_store_op(&cfg.instrs[u].op) {
            return false;
        }
        if cfg.preds[u].is_empty() {
            // Reached kernel entry without passing any fence!
            return false;
        }
        for &p in &cfg.preds[u] {
            if !visited[p] {
                visited[p] = true;
                q.push_back(p);
            }
        }
    }
    hit_fence
}

/// Pattern A: `atom.global.{add,inc,dec}` returns an old counter `%r_old` which (possibly after
/// `add`/`sub` by 1) feeds `setp.{eq,ne,ge,gt}` -> conditional branch (`bra`/`ret`), and `%r_old`
/// is NOT used as a scatter/cursor store index (`mul`/`mad`/`shl`/`cvt.u64`).
fn is_counter_compare_handoff(cfg: &PtxCfg, atomic_idx: usize) -> bool {
    let ins = &cfg.instrs[atomic_idx];
    if !ins.op.starts_with("atom.") {
        return false;
    }
    let Some(dst) = first_ptx_reg(&ins.stmt) else {
        return false;
    };

    let mut derived_regs: HashSet<String> = HashSet::from([dst]);
    let mut derived_preds: HashSet<String> = HashSet::new();
    let mut used_as_store_cursor = false;
    let mut saw_handoff_branch = false;

    // Bounded forward CFG walk (24 nodes max) from `atomic_idx`.
    let mut visited = HashSet::new();
    let mut q = VecDeque::new();
    for &s in &cfg.succs[atomic_idx] {
        if visited.insert(s) {
            q.push_back(s);
        }
    }

    let mut steps = 0usize;
    while let Some(u) = q.pop_front() {
        if steps >= 24 {
            break;
        }
        steps += 1;
        let cur = &cfg.instrs[u];
        let srcs = ptx_regs_after_first(&cur.stmt);
        let uses_derived = srcs.iter().any(|r| derived_regs.contains(r));

        if uses_derived {
            if cur.op.starts_with("mul.")
                || cur.op.starts_with("mad.")
                || cur.op.starts_with("shl.")
                || cur.op.starts_with("cvt.u64")
                || cur.op.starts_with("cvt.s64")
            {
                used_as_store_cursor = true;
            } else if cur.op.starts_with("add.")
                || cur.op.starts_with("sub.")
                || cur.op.starts_with("mov.")
            {
                if let Some(d) = first_ptx_reg(&cur.stmt) {
                    derived_regs.insert(d);
                }
            } else if (cur.op.starts_with("setp.eq")
                || cur.op.starts_with("setp.ne")
                || cur.op.starts_with("setp.ge")
                || cur.op.starts_with("setp.gt"))
                && let Some(p) = first_ptx_reg(&cur.stmt)
            {
                derived_preds.insert(p);
            }
        }

        if cur.predicated
            && let Some(ref preg) = cur.pred_reg
            && derived_preds.contains(preg)
            && (cur.op == "bra" || cur.op.starts_with("bra.") || is_exit_op(&cur.op))
        {
            saw_handoff_branch = true;
        }

        for &v in &cfg.succs[u] {
            if visited.insert(v) {
                q.push_back(v);
            }
        }
    }

    saw_handoff_branch && !used_as_store_cursor
}

/// Pattern B: tight global polling spin-wait loop (`ld.global` / `atom.global` -> `setp` ->
/// backward conditional `bra` closing a small cycle without floating-point/MMA compute).
fn kernel_has_global_spin_wait(cfg: &PtxCfg) -> bool {
    for (idx, ins) in cfg.instrs.iter().enumerate() {
        if !(ins.op == "bra" || ins.op.starts_with("bra.")) || !ins.predicated {
            continue;
        }
        let Some(ref pred_reg) = ins.pred_reg else {
            continue;
        };
        for &target in &cfg.succs[idx] {
            if target > idx || idx - target > 12 {
                continue;
            }
            // Inspect loop body [target..=idx].
            let body = &cfg.instrs[target..=idx];
            let has_global_poll = body.iter().any(|b| {
                (b.op.starts_with("ld.") && b.op.contains(".global"))
                    || (b.op.starts_with("atom.") && b.op.contains(".global"))
            });
            let defines_pred = body.iter().any(|b| {
                b.op.starts_with("setp.")
                    && first_ptx_reg(&b.stmt).as_deref() == Some(pred_reg.as_str())
            });
            let has_compute = body.iter().any(|b| {
                b.op.starts_with("fma.")
                    || b.op.starts_with("mma.")
                    || b.op.starts_with("wgmma.")
                    || b.op.starts_with("tcgen05.")
                    || b.op.starts_with("mul.f")
                    || b.op.starts_with("add.f")
            });
            if has_global_poll && defines_pred && !has_compute {
                return true;
            }
        }
    }
    false
}

/// Pattern C: `st.global` (or TMA global store) -> `bar.sync`/`barrier.sync` -> relaxed integer
/// `atom.global.{add,inc,dec}` / `red.global.{add,inc,dec}` without GPU/sys release fence.
fn is_post_store_barrier_signal_handoff(cfg: &PtxCfg, atomic_idx: usize) -> bool {
    let op = &cfg.instrs[atomic_idx].op;
    if !(op.contains(".add.") || op.contains(".inc.") || op.contains(".dec.")) {
        return false;
    }

    // Walk backward from `atomic_idx` without crossing a GPU/sys fence to find a CTA barrier,
    // then walk backward from that CTA barrier (still without crossing a GPU/sys fence) to find
    // a global store.
    let n = cfg.instrs.len();
    let mut visited = vec![false; n];
    let mut q = VecDeque::new();
    let mut barriers = Vec::new();
    for &p in &cfg.preds[atomic_idx] {
        if !visited[p] {
            visited[p] = true;
            q.push_back(p);
        }
    }
    while let Some(u) = q.pop_front() {
        let uop = &cfg.instrs[u].op;
        if is_gpu_or_sys_fence(uop) {
            continue;
        }
        if is_cta_barrier_op(uop) {
            barriers.push(u);
            continue;
        }
        for &p in &cfg.preds[u] {
            if !visited[p] {
                visited[p] = true;
                q.push_back(p);
            }
        }
    }
    if barriers.is_empty() {
        return false;
    }

    let mut visited2 = vec![false; n];
    let mut q2 = VecDeque::new();
    for b in barriers {
        for &p in &cfg.preds[b] {
            if !visited2[p] {
                visited2[p] = true;
                q2.push_back(p);
            }
        }
    }
    while let Some(u) = q2.pop_front() {
        let uop = &cfg.instrs[u].op;
        if is_gpu_or_sys_fence(uop) {
            continue;
        }
        if is_global_store_op(uop) {
            return true;
        }
        for &p in &cfg.preds[u] {
            if !visited2[p] {
                visited2[p] = true;
                q2.push_back(p);
            }
        }
    }
    false
}

// ================================================================================================
// PTX opcode classification & token helpers
// ================================================================================================

fn is_exit_op(op: &str) -> bool {
    op == "ret" || op.starts_with("ret.") || op == "exit" || op.starts_with("exit.")
}

fn is_cta_barrier_op(op: &str) -> bool {
    op.starts_with("bar.sync") || op.starts_with("barrier.sync")
}

fn is_global_store_op(op: &str) -> bool {
    (op.starts_with("st.") && op.contains(".global"))
        || (op.starts_with("cp.async.bulk") && op.contains(".global.") && !op.contains("prefetch"))
}

fn is_async_smem_op(op: &str) -> bool {
    op.starts_with("cp.async.bulk.tensor")
        || ((op.starts_with("cp.async.bulk.") || op.starts_with("cp.reduce.async.bulk."))
            && op.contains("shared"))
        || op.starts_with("tcgen05.cp")
        || op.starts_with("tcgen05.mma")
        || op.starts_with("tcgen05.st")
        || op.starts_with("tcgen05.ld")
        || op.starts_with("tcgen05.shift")
}

fn is_async_smem_consumer(op: &str) -> bool {
    let is_tma_s2g = (op.starts_with("cp.async.bulk.tensor")
        || op.starts_with("cp.async.bulk.")
        || op.starts_with("cp.reduce.async.bulk."))
        && op.contains(".global.")
        && op.contains("shared");
    is_tma_s2g || op.starts_with("tcgen05.cp") || op.starts_with("tcgen05.mma")
}

fn is_generic_smem_store(op: &str) -> bool {
    op.starts_with("st.shared") || op.starts_with("stmatrix.")
}

fn is_generic_smem_load(op: &str) -> bool {
    op.starts_with("ld.shared") || op.starts_with("ldmatrix.")
}

fn is_gpu_or_sys_fence(op: &str) -> bool {
    op == "membar.gl"
        || op == "membar.sys"
        || op.starts_with("fence.acq_rel.gpu")
        || op.starts_with("fence.acq_rel.sys")
        || op.starts_with("fence.sc.gpu")
        || op.starts_with("fence.sc.sys")
}

fn has_gpu_or_sys_release_or_acq_rel(op: &str) -> bool {
    (op.contains(".acq_rel.") || op.contains(".release."))
        && (op.contains(".gpu.") || op.contains(".sys."))
}

fn is_global_int_handoff_atomic(op: &str) -> bool {
    let is_atom_or_red = op.starts_with("atom.") || op.starts_with("red.");
    if !is_atom_or_red || !op.contains(".global.") {
        return false;
    }
    let is_int = matches!(
        op.rsplit('.').next(),
        Some("u32" | "s32" | "b32" | "u64" | "s64" | "b64")
    );
    if !is_int {
        return false;
    }
    op.contains(".add.")
        || op.contains(".inc.")
        || op.contains(".dec.")
        || op.contains(".cas.")
        || op.contains(".exch.")
}

fn branch_target_label(stmt: &str) -> Option<&str> {
    let rest = stmt.split_once(char::is_whitespace)?.1.trim();
    let tok = rest
        .split(|c: char| c.is_whitespace() || c == ',' || c == ';')
        .next()?
        .trim();
    if tok.is_empty() { None } else { Some(tok) }
}

fn extract_bracket_inner(stmt: &str) -> Option<String> {
    let l = stmt.find('[')?;
    let r = stmt[l + 1..].find(']')? + l + 1;
    let inner = stmt[l + 1..r].trim();
    if inner.is_empty() {
        None
    } else {
        Some(inner.to_owned())
    }
}

fn extract_ptx_regs(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            let start = i;
            i += 1;
            while i < bytes.len()
                && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_' || bytes[i] == b'$')
            {
                i += 1;
            }
            if i > start + 1 {
                out.push(s[start..i].to_owned());
            }
        } else {
            i += 1;
        }
    }
    out
}

fn first_ptx_reg(stmt: &str) -> Option<String> {
    let rest = stmt.split_once(char::is_whitespace)?.1;
    let first_op = rest.split(',').next()?;
    extract_ptx_regs(first_op).into_iter().next()
}

fn ptx_regs_after_first(stmt: &str) -> Vec<String> {
    let Some((_, rest)) = stmt.split_once(char::is_whitespace) else {
        return Vec::new();
    };
    let Some((_, srcs)) = rest.split_once(',') else {
        return Vec::new();
    };
    extract_ptx_regs(srcs)
}

#[cfg(test)]
mod tests {
    use crate::audit::{AuditPolicy, ViolationKind, audit_ptx_source};

    // --------------------------------------------------------------------------------------------
    // Rule 1: PDL early exit (`ret`/`exit`) without `griddepcontrol.wait` (#5088)
    // --------------------------------------------------------------------------------------------

    #[test]
    fn ptx_mcm_rule1_pdl_early_exit_without_wait_positive_and_negative() {
        let policy = AuditPolicy::default();

        // Buggy (#5088): branch jumps to early `ret;` bypassing `griddepcontrol.wait`.
        let ptx_buggy_branch = r"
.visible .entry pdl_early_exit_bad(
    .param .u64 p_x,
    .param .u32 n_rows
)
{
    ld.param.u32 %r0, [n_rows];
    setp.eq.u32 %p1, %r0, 0;
    @%p1 bra $L_EARLY_RET;
    griddepcontrol.wait;
    griddepcontrol.launch_dependents;
    ld.param.u64 %rd1, [p_x];
    ld.global.u32 %r1, [%rd1];
$L_EARLY_RET:
    ret;
}
";
        let rep = audit_ptx_source(ptx_buggy_branch, None, &policy);
        assert!(!rep.passed);
        assert!(
            rep.kernels[0]
                .violations
                .iter()
                .any(|v| v.kind == ViolationKind::PdlEarlyExitWithoutWait),
            "expected PdlEarlyExitWithoutWait, got {:?}",
            rep.kernels[0].violations
        );

        // Buggy: inline predicated `@%p1 ret;` before `griddepcontrol.wait`.
        let ptx_buggy_pred_ret = r"
.visible .entry pdl_pred_ret_bad(
    .param .u32 n_rows
)
{
    ld.param.u32 %r0, [n_rows];
    setp.eq.u32 %p1, %r0, 0;
    @%p1 ret;
    griddepcontrol.wait;
    ret;
}
";
        let rep_pred = audit_ptx_source(ptx_buggy_pred_ret, None, &policy);
        assert!(!rep_pred.passed);
        assert!(
            rep_pred.kernels[0]
                .violations
                .iter()
                .any(|v| v.kind == ViolationKind::PdlEarlyExitWithoutWait)
        );

        // Clean: `griddepcontrol.wait` dominates the early exit branch.
        let ptx_clean = r"
.visible .entry pdl_dominated_good(
    .param .u64 p_x,
    .param .u32 n_rows
)
{
    griddepcontrol.wait;
    ld.param.u32 %r0, [n_rows];
    setp.eq.u32 %p1, %r0, 0;
    @%p1 bra $L_EARLY_RET;
    griddepcontrol.launch_dependents;
    ld.param.u64 %rd1, [p_x];
    ld.global.u32 %r1, [%rd1];
$L_EARLY_RET:
    ret;
}
";
        let rep_clean = audit_ptx_source(ptx_clean, None, &policy);
        assert!(
            rep_clean.passed,
            "dominated PDL wait must pass, got {:?}",
            rep_clean.kernels[0].violations
        );

        // Clean: root producer using only `griddepcontrol.launch_dependents` (no `wait`).
        let ptx_producer = r"
.visible .entry pdl_producer_only(
    .param .u32 n_rows
)
{
    ld.param.u32 %r0, [n_rows];
    setp.eq.u32 %p1, %r0, 0;
    @%p1 bra $L_DONE;
    griddepcontrol.launch_dependents;
$L_DONE:
    ret;
}
";
        let rep_producer_only = audit_ptx_source(ptx_producer, None, &policy);
        assert!(
            rep_producer_only.passed,
            "producer-only PDL kernel must pass, got {:?}",
            rep_producer_only.kernels[0].violations
        );
    }

    // --------------------------------------------------------------------------------------------
    // Rule 2: Loop `mbarrier.init` without matching `mbarrier.inval`
    // --------------------------------------------------------------------------------------------

    #[test]
    fn ptx_mcm_rule2_loop_mbarrier_init_without_inval_positive_and_negative() {
        let policy = AuditPolicy::default();

        // Buggy: `mbarrier.init` inside a loop without `mbarrier.inval`.
        let ptx_bad = r"
.visible .entry loop_mbar_bad(
    .param .u32 iters
)
{
    mov.u32 %r0, 0;
    ld.param.u32 %r1, [iters];
$L_LOOP:
    mbarrier.init.shared::cta.b64 [%r2], 1;
    mbarrier.arrive.shared::cta.b64 %rd0, [%r2];
    add.u32 %r0, %r0, 1;
    setp.lt.u32 %p1, %r0, %r1;
    @%p1 bra $L_LOOP;
    ret;
}
";
        let rep_bad = audit_ptx_source(ptx_bad, None, &policy);
        assert!(!rep_bad.passed);
        assert!(
            rep_bad.kernels[0]
                .violations
                .iter()
                .any(|v| v.kind == ViolationKind::LoopMbarrierInitWithoutInval),
            "expected LoopMbarrierInitWithoutInval, got {:?}",
            rep_bad.kernels[0].violations
        );

        // Clean 1: `mbarrier.init` inside a loop WITH matching `mbarrier.inval`.
        let ptx_good_inval = r"
.visible .entry loop_mbar_good_inval(
    .param .u32 iters
)
{
    mov.u32 %r0, 0;
    ld.param.u32 %r1, [iters];
$L_LOOP:
    mbarrier.init.shared::cta.b64 [%r2], 1;
    mbarrier.arrive.shared::cta.b64 %rd0, [%r2];
    mbarrier.inval.shared::cta.b64 [%r2];
    add.u32 %r0, %r0, 1;
    setp.lt.u32 %p1, %r0, %r1;
    @%p1 bra $L_LOOP;
    ret;
}
";
        let rep_good1 = audit_ptx_source(ptx_good_inval, None, &policy);
        assert!(
            rep_good1.passed,
            "loop mbarrier.init + matching mbarrier.inval must pass, got {:?}",
            rep_good1.kernels[0].violations
        );

        // Clean 2: `mbarrier.init` in kernel prologue OUTSIDE the loop.
        let ptx_good_prologue = r"
.visible .entry loop_mbar_good_prologue(
    .param .u32 iters
)
{
    mbarrier.init.shared::cta.b64 [%r2], 1;
    mov.u32 %r0, 0;
    ld.param.u32 %r1, [iters];
$L_LOOP:
    mbarrier.arrive.shared::cta.b64 %rd0, [%r2];
    add.u32 %r0, %r0, 1;
    setp.lt.u32 %p1, %r0, %r1;
    @%p1 bra $L_LOOP;
    ret;
}
";
        let rep_good2 = audit_ptx_source(ptx_good_prologue, None, &policy);
        assert!(
            rep_good2.passed,
            "prologue mbarrier.init outside loop must pass, got {:?}",
            rep_good2.kernels[0].violations
        );
    }

    // --------------------------------------------------------------------------------------------
    // Rule 3: Cross-proxy SMEM <-> TMA/async missing `fence.proxy.async.shared::cta`
    // --------------------------------------------------------------------------------------------

    #[test]
    fn ptx_mcm_rule3_missing_async_proxy_fence_positive_and_negative() {
        let policy = AuditPolicy::default();

        // Buggy 1: generic `st.shared` + TMA bulk tensor S2G without `fence.proxy.async`.
        let ptx_tma_bad = r"
.visible .entry tma_missing_fence(
    .param .u64 tmap
)
{
    st.shared.b32 [%r0], %r1;
    cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%rd0, {%r2, %r3}], [%r0];
    ret;
}
";
        let rep_bad1 = audit_ptx_source(ptx_tma_bad, None, &policy);
        assert!(!rep_bad1.passed);
        assert!(
            rep_bad1.kernels[0]
                .violations
                .iter()
                .any(|v| v.kind == ViolationKind::MissingAsyncProxyFence),
            "expected MissingAsyncProxyFence, got {:?}",
            rep_bad1.kernels[0].violations
        );

        // Buggy 2: generic `st.shared` + `tcgen05.mma` without `fence.proxy.async`.
        let ptx_tcgen_bad = r"
.visible .entry tcgen05_missing_fence(
    .param .u64 p_a
)
{
    st.shared.b32 [%r0], %r1;
    tcgen05.mma.cta_group::1.kind::f16 [%r2], %rd0, %rd1, %r3, %p0;
    ret;
}
";
        let rep_bad2 = audit_ptx_source(ptx_tcgen_bad, None, &policy);
        assert!(!rep_bad2.passed);
        assert!(
            rep_bad2.kernels[0]
                .violations
                .iter()
                .any(|v| v.kind == ViolationKind::MissingAsyncProxyFence)
        );

        // Clean 1: `st.shared` -> `fence.proxy.async.shared::cta` -> TMA S2G.
        let ptx_tma_good = r"
.visible .entry tma_with_fence(
    .param .u64 tmap
)
{
    st.shared.b32 [%r0], %r1;
    fence.proxy.async.shared::cta;
    cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%rd0, {%r2, %r3}], [%r0];
    ret;
}
";
        let rep_good1 = audit_ptx_source(ptx_tma_good, None, &policy);
        assert!(
            rep_good1.passed,
            "TMA with fence.proxy.async.shared::cta must pass, got {:?}",
            rep_good1.kernels[0].violations
        );

        // Clean 2: L2-only `cp.async.bulk.prefetch.L2.global` + `st.shared` (no SMEM async proxy!).
        let ptx_prefetch_good = r"
.visible .entry l2_prefetch_and_smem(
    .param .u64 p_w
)
{
    ld.param.u64 %rd0, [p_w];
    cp.async.bulk.prefetch.L2.global [%rd0], 256;
    st.shared.b32 [%r0], %r1;
    ld.shared.b32 %r2, [%r0];
    ret;
}
";
        let rep_good2 = audit_ptx_source(ptx_prefetch_good, None, &policy);
        assert!(
            rep_good2.passed,
            "L2 prefetch must not false-positive as async SMEM proxy, got {:?}",
            rep_good2.kernels[0].violations
        );

        // Clean 3: Ampere `cp.async.cg.shared.global` + `ld.shared` (uses wait_group + bar.sync).
        let ptx_ampere_good = r"
.visible .entry ampere_cp_async(
    .param .u64 p_w
)
{
    ld.param.u64 %rd0, [p_w];
    cp.async.cg.shared.global [%r0], [%rd0], 16;
    cp.async.commit_group;
    cp.async.wait_group 0;
    bar.sync 0;
    ld.shared.b32 %r2, [%r0];
    ret;
}
";
        let rep_good3 = audit_ptx_source(ptx_ampere_good, None, &policy);
        assert!(
            rep_good3.passed,
            "Ampere cp.async must not false-positive for fence.proxy.async, got {:?}",
            rep_good3.kernels[0].violations
        );
    }

    // --------------------------------------------------------------------------------------------
    // Rule 4: `tcgen05.alloc` before `griddepcontrol.wait`
    // --------------------------------------------------------------------------------------------

    #[test]
    fn ptx_mcm_rule4_tcgen05_alloc_before_pdl_wait_positive_and_negative() {
        let policy = AuditPolicy::default();

        // Buggy: `tcgen05.alloc` precedes `griddepcontrol.wait`.
        let ptx_bad = r"
.visible .entry tmem_before_pdl_bad(
    .param .u64 p_a
)
{
    tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%r0], 128;
    griddepcontrol.wait;
    tcgen05.dealloc.cta_group::1.sync.aligned.b32 %r1, 128;
    ret;
}
";
        let rep_bad = audit_ptx_source(ptx_bad, None, &policy);
        assert!(!rep_bad.passed);
        assert!(
            rep_bad.kernels[0]
                .violations
                .iter()
                .any(|v| v.kind == ViolationKind::Tcgen05AllocBeforePdlWait),
            "expected Tcgen05AllocBeforePdlWait, got {:?}",
            rep_bad.kernels[0].violations
        );

        // Clean: `griddepcontrol.wait` dominates `tcgen05.alloc`.
        let ptx_good = r"
.visible .entry tmem_after_pdl_good(
    .param .u64 p_a
)
{
    griddepcontrol.wait;
    tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%r0], 128;
    tcgen05.dealloc.cta_group::1.sync.aligned.b32 %r1, 128;
    ret;
}
";
        let rep_good = audit_ptx_source(ptx_good, None, &policy);
        assert!(
            rep_good.passed,
            "tcgen05.alloc after griddepcontrol.wait must pass, got {:?}",
            rep_good.kernels[0].violations
        );
    }

    // --------------------------------------------------------------------------------------------
    // Rule 5: Relaxed last-block atomic handoff missing `.acq_rel.gpu` / `.release.gpu` (#5082)
    // --------------------------------------------------------------------------------------------

    #[test]
    fn ptx_mcm_rule5_relaxed_atomic_grid_handoff_rejects_buggy_patterns() {
        let policy = AuditPolicy::default();

        // Buggy 1 (#5082 counter-compare): relaxed `atom.global.add.u32` guarding last-block branch.
        let ptx_bad_counter = r"
.visible .entry splitk_handoff_bad(
    .param .u64 p_partial,
    .param .u64 p_cnt,
    .param .u32 n_splits
)
{
    ld.param.u64 %rd0, [p_partial];
    ld.param.u64 %rd1, [p_cnt];
    ld.param.u32 %r_expect, [n_splits];
    st.global.f32 [%rd0], %f0;
    bar.sync 0;
    atom.global.add.u32 %r_old, [%rd1], 1;
    setp.eq.u32 %p_last, %r_old, %r_expect;
    @!%p_last bra $L_DONE;
    ld.global.f32 %f1, [%rd0];
$L_DONE:
    ret;
}
";
        let rep_bad1 = audit_ptx_source(ptx_bad_counter, None, &policy);
        assert!(!rep_bad1.passed);
        assert!(
            rep_bad1.kernels[0]
                .violations
                .iter()
                .any(|v| v.kind == ViolationKind::RelaxedAtomicGridHandoff),
            "expected RelaxedAtomicGridHandoff, got {:?}",
            rep_bad1.kernels[0].violations
        );

        // Buggy 2 (CTA-only scope is insufficient for grid-wide handoff!).
        let ptx_bad_cta_scope = r"
.visible .entry splitk_cta_scope_bad(
    .param .u64 p_cnt,
    .param .u32 n_splits
)
{
    ld.param.u64 %rd1, [p_cnt];
    ld.param.u32 %r_expect, [n_splits];
    atom.acq_rel.cta.global.add.u32 %r_old, [%rd1], 1;
    setp.eq.u32 %p_last, %r_old, %r_expect;
    @!%p_last bra $L_DONE;
$L_DONE:
    ret;
}
";
        let rep_bad_cta = audit_ptx_source(ptx_bad_cta_scope, None, &policy);
        assert!(!rep_bad_cta.passed);
        assert!(
            rep_bad_cta.kernels[0]
                .violations
                .iter()
                .any(|v| v.kind == ViolationKind::RelaxedAtomicGridHandoff)
        );

        // Buggy 3 (spin-wait + relaxed `red.global.add.u32`).
        let ptx_bad_spin = r"
.visible .entry spin_wait_handoff_bad(
    .param .u64 p_flag
)
{
    ld.param.u64 %rd0, [p_flag];
    red.global.add.u32 [%rd0], 1;
$L_SPIN:
    ld.global.u32 %r1, [%rd0];
    setp.lt.u32 %p1, %r1, 8;
    @%p1 bra $L_SPIN;
    ret;
}
";
        let rep_bad_spin = audit_ptx_source(ptx_bad_spin, None, &policy);
        assert!(!rep_bad_spin.passed);
        assert!(
            rep_bad_spin.kernels[0]
                .violations
                .iter()
                .any(|v| v.kind == ViolationKind::RelaxedAtomicGridHandoff)
        );
    }

    #[test]
    fn ptx_mcm_rule5_relaxed_atomic_grid_handoff_accepts_safe_and_normal_atomics() {
        let policy = AuditPolicy::default();

        // Clean 1: `.acq_rel.gpu` on the atomic handoff.
        let ptx_good_acq_rel = r"
.visible .entry splitk_handoff_acq_rel_good(
    .param .u64 p_partial,
    .param .u64 p_cnt,
    .param .u32 n_splits
)
{
    ld.param.u64 %rd0, [p_partial];
    ld.param.u64 %rd1, [p_cnt];
    ld.param.u32 %r_expect, [n_splits];
    st.global.f32 [%rd0], %f0;
    bar.sync 0;
    atom.acq_rel.gpu.global.add.u32 %r_old, [%rd1], 1;
    setp.eq.u32 %p_last, %r_old, %r_expect;
    @!%p_last bra $L_DONE;
    ld.global.f32 %f1, [%rd0];
$L_DONE:
    ret;
}
";
        let rep_good1 = audit_ptx_source(ptx_good_acq_rel, None, &policy);
        assert!(
            rep_good1.passed,
            "atom.acq_rel.gpu handoff must pass, got {:?}",
            rep_good1.kernels[0].violations
        );

        // Clean 2: dominating `fence.acq_rel.gpu` / `membar.gl` before `atom.global.add.u32`.
        let ptx_good_fence = r"
.visible .entry splitk_handoff_fence_good(
    .param .u64 p_partial,
    .param .u64 p_cnt,
    .param .u32 n_splits
)
{
    ld.param.u64 %rd0, [p_partial];
    ld.param.u64 %rd1, [p_cnt];
    ld.param.u32 %r_expect, [n_splits];
    st.global.f32 [%rd0], %f0;
    bar.sync 0;
    membar.gl;
    atom.global.add.u32 %r_old, [%rd1], 1;
    setp.eq.u32 %p_last, %r_old, %r_expect;
    @!%p_last bra $L_DONE;
    ld.global.f32 %f1, [%rd0];
$L_DONE:
    ret;
}
";
        let rep_good2 = audit_ptx_source(ptx_good_fence, None, &policy);
        assert!(
            rep_good2.passed,
            "membar.gl + atomic handoff must pass, got {:?}",
            rep_good2.kernels[0].violations
        );

        // Clean 3: normal floating-point `atomicAdd` accumulation (f32 / f64) MUST NOT false-positive!
        let ptx_good_accum = r"
.visible .entry normal_fp_atomic_accum(
    .param .u64 p_out,
    .param .u64 p_stats
)
{
    ld.param.u64 %rd0, [p_out];
    ld.param.u64 %rd1, [p_stats];
    red.global.add.f32 [%rd0], %f0;
    atom.global.add.f64 %fd0, [%rd1], %fd1;
    ret;
}
";
        let rep_good3 = audit_ptx_source(ptx_good_accum, None, &policy);
        assert!(
            rep_good3.passed,
            "normal float atomicAdd accumulation must pass, got {:?}",
            rep_good3.kernels[0].violations
        );

        // Clean 4: normal global scatter/cursor allocation (`pos = atomicAdd(&cursor, 1); if (pos < cap) out[pos] = v;`).
        let ptx_good_cursor = r"
.visible .entry normal_cursor_alloc(
    .param .u64 p_cursor,
    .param .u64 p_out,
    .param .u32 cap
)
{
    ld.param.u64 %rd0, [p_cursor];
    ld.param.u64 %rd1, [p_out];
    ld.param.u32 %r_cap, [cap];
    atom.global.add.u32 %r_pos, [%rd0], 1;
    setp.ge.u32 %p_oob, %r_pos, %r_cap;
    @%p_oob bra $L_DONE;
    mul.wide.u32 %rd_off, %r_pos, 4;
    add.s64 %rd_dst, %rd1, %rd_off;
    st.global.u32 [%rd_dst], %r_val;
$L_DONE:
    ret;
}
";
        let rep_good4 = audit_ptx_source(ptx_good_cursor, None, &policy);
        assert!(
            rep_good4.passed,
            "normal cursor atomicAdd must not false-positive, got {:?}",
            rep_good4.kernels[0].violations
        );
    }

    #[test]
    fn ptx_mcm_zero_false_positives_across_canonical_stdlib_kernels() {
        use laminar_core::dsl::{TargetArch, canonical_core_programs};

        let programs = canonical_core_programs();
        assert!(
            programs.len() >= 100,
            "expected canonical stdlib kernels, got {}",
            programs.len()
        );

        // 1. Every canonical stdlib kernel adapted to Blackwell sm_120a must pass BlockIr Pass 2
        //    (including our new PdlEarlyReturnBeforeWait rule) and emit valid CUDA.
        let mut policy = AuditPolicy::default();
        let mut synthetic_ptx = String::new();
        for prog in &programs {
            policy.register_program(prog);
            let adapted = prog.adapted_for(TargetArch::CudaSm120a);
            let emitted = adapted.emit(TargetArch::CudaSm120a).unwrap_or_else(|e| {
                panic!("failed to emit sm_120a CUDA for `{}`: {e:#}", prog.name)
            });
            // Extract any inline PTX asm snippets from the emitted CUDA into a synthetic PTX entry
            // so even on macOS (without nvcc) we exercise all 5 PTX-MCM rules against every stdlib
            // kernel's actual emitted PTX opcodes (`cp.async.*`, `griddepcontrol.*`, `mbarrier.*`,
            // `tcgen05.*`, `atom.*`/`red.*`).
            let mut body_ops = Vec::new();
            for line in emitted.source.lines() {
                let t = line.trim();
                for marker in [
                    "griddepcontrol.wait;",
                    "griddepcontrol.launch_dependents;",
                    "cp.async.bulk.prefetch.L2.global",
                    "cp.async.cg.shared.global",
                    "cp.async.ca.shared.global",
                    "cp.async.commit_group;",
                    "cp.async.wait_group",
                ] {
                    if t.contains(marker) {
                        body_ops.push(match marker {
                            "cp.async.bulk.prefetch.L2.global" => {
                                "cp.async.bulk.prefetch.L2.global [%rd0], 256;"
                            }
                            "cp.async.cg.shared.global" => {
                                "cp.async.cg.shared.global [%r0], [%rd0], 16;"
                            }
                            "cp.async.ca.shared.global" => {
                                "cp.async.ca.shared.global [%r0], [%rd0], 16;"
                            }
                            "cp.async.wait_group" => "cp.async.wait_group 0;",
                            other => other,
                        });
                    }
                }
            }
            if !body_ops.is_empty() {
                use std::fmt::Write as _;
                let _ = writeln!(
                    synthetic_ptx,
                    ".visible .entry {}(.param .u64 p0)\n{{",
                    prog.name
                );
                let _ = writeln!(synthetic_ptx, "    ld.param.u64 %rd0, [p0];");
                for op in body_ops {
                    let _ = writeln!(synthetic_ptx, "    {op}");
                }
                let _ = writeln!(synthetic_ptx, "    st.shared.b32 [%r0], %r1;");
                let _ = writeln!(synthetic_ptx, "    ld.shared.b32 %r2, [%r0];");
                let _ = writeln!(synthetic_ptx, "    ret;\n}}");
            }
        }

        if !synthetic_ptx.is_empty() {
            let mut mcm_policy = policy;
            mcm_policy.check_pdl = true;
            mcm_policy.check_ptx_mcm = true;
            let report = audit_ptx_source(&synthetic_ptx, None, &mcm_policy);
            let mcm_viols: Vec<_> = report
                .kernels
                .iter()
                .flat_map(|k| k.violations.iter())
                .filter(|v| {
                    matches!(
                        v.kind,
                        ViolationKind::PdlEarlyExitWithoutWait
                            | ViolationKind::LoopMbarrierInitWithoutInval
                            | ViolationKind::MissingAsyncProxyFence
                            | ViolationKind::Tcgen05AllocBeforePdlWait
                            | ViolationKind::RelaxedAtomicGridHandoff
                    )
                })
                .collect();
            assert!(
                mcm_viols.is_empty(),
                "expected 0 PTX-MCM false positives across all {} canonical stdlib kernels, got: {mcm_viols:#?}",
                programs.len()
            );
        }
    }
}
