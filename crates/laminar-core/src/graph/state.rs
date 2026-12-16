//! Whole-model persistent state contract derivation and rewrite-agreement auditing.
//!
//! Analyzes a [`ModelGraph`] to derive deterministic, architecture-agnostic state metadata:
//! - **Producer-keyed sharing & union retention**: groups consumers reading the same KV/state
//!   producer (keyed on producer node / state buffer identity, never shared weight keys) and
//!   merges consumer demands by taking the widest suffix union (`NewestOnly < Window(w) < FullPrefix`).
//! - **Joint prefix recoverability (`R(S) = ⋂_i R_i(S_i)`)**: intersects per-state recoverability
//!   contracts across the whole model so pure full-KV graphs permit backward truncation while
//!   hybrid graphs containing any recurrent carry or bounded ring restrict recovery to exact
//!   saved snapshots.
//! - **Shift-invariance checks**: flags bounded windows fed by absolute positional ops (such as
//!   `Rope`) where naive suffix renumbering to index `0` would corrupt relative/absolute positions.
//! - **Prefill–decode / co-opt state agreement**: verifies that graph fusion and co-optimization
//!   rewrites preserve joint recoverability and every persistent state slot's dtype/retention.

use std::collections::{BTreeMap, HashMap};

use anyhow::ensure;
use serde::{Deserialize, Serialize};

use super::ir::{BufferKind, DType, MemoryTier, ModelGraph, NodeId, OpKind, TensorId};

/// Minimum historical token retention required by a state consumer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", content = "width", rename_all = "snake_case")]
pub enum StateRetention {
    /// Reads only the current step's value (`min(1, t)`).
    NewestOnly,
    /// Reads a bounded trailing suffix of `w` positions (`min(w, t)`).
    Window(usize),
    /// Reads the entire committed prefix `[0..t)`.
    FullPrefix,
}

impl StateRetention {
    /// Merges two consumers reading the same producer state by taking the widest suffix union.
    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        match (self, other) {
            (Self::FullPrefix, _) | (_, Self::FullPrefix) => Self::FullPrefix,
            (Self::Window(a), Self::Window(b)) => {
                if a >= b {
                    Self::Window(a)
                } else {
                    Self::Window(b)
                }
            }
            (Self::Window(w), Self::NewestOnly) | (Self::NewestOnly, Self::Window(w)) => {
                Self::Window(w)
            }
            (Self::NewestOnly, Self::NewestOnly) => Self::NewestOnly,
        }
    }

    /// Number of historical rows retained for a committed prefix of length `prefix_len`.
    #[must_use]
    pub const fn retained_tokens(self, prefix_len: usize) -> usize {
        match self {
            Self::NewestOnly => {
                if prefix_len == 0 {
                    0
                } else {
                    1
                }
            }
            Self::Window(w) => {
                if w < prefix_len {
                    w
                } else {
                    prefix_len
                }
            }
            Self::FullPrefix => prefix_len,
        }
    }
}

/// Set of prefix lengths directly recoverable from a cached state without full recomputation.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", content = "block_size", rename_all = "snake_case")]
pub enum StateRecoverability {
    /// Complete prefix-stable history: any shorter prefix `0..=committed` is recoverable by
    /// cursor rewind / backward truncation.
    #[default]
    Truncatable,
    /// Closed-block stable history: only multiples of `block_size` (or exact snapshots) are
    /// directly recoverable.
    ClosedBlock(usize),
    /// Non-rewindable carry, summary, or bounded ring: only saved snapshot positions are
    /// directly recoverable.
    SnapshotOnly,
}

const fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

const fn lcm_saturating(a: usize, b: usize) -> usize {
    if a == 0 || b == 0 {
        return 0;
    }
    (a / gcd(a, b)).saturating_mul(b)
}

impl StateRecoverability {
    /// Intersects two state recoverability contracts (`R_a ∩ R_b`).
    #[must_use]
    pub const fn intersect(self, other: Self) -> Self {
        match (self, other) {
            (Self::SnapshotOnly, _) | (_, Self::SnapshotOnly) => Self::SnapshotOnly,
            (Self::Truncatable, x) | (x, Self::Truncatable) => x,
            (Self::ClosedBlock(a), Self::ClosedBlock(b)) => {
                let l = lcm_saturating(a, b);
                if l == 0 || l == usize::MAX {
                    Self::SnapshotOnly
                } else {
                    Self::ClosedBlock(l)
                }
            }
        }
    }

    /// Intersects an iterator of per-state contracts (`R(S) = ⋂_i R_i(S_i)`).
    #[must_use]
    pub fn intersect_all(iter: impl IntoIterator<Item = Self>) -> Self {
        iter.into_iter().fold(Self::Truncatable, Self::intersect)
    }

    /// Returns `true` if backward truncation from a longer cached prefix is valid.
    #[must_use]
    pub const fn allows_backward_truncation(self) -> bool {
        matches!(self, Self::Truncatable | Self::ClosedBlock(_))
    }

    /// Short human-readable label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Truncatable => "truncatable",
            Self::ClosedBlock(_) => "closed-block",
            Self::SnapshotOnly => "snapshot-only",
        }
    }
}

/// Structural classification of a persistent inference state slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum StateKind {
    /// Full-prefix causal KV history bank.
    FullKv,
    /// Bounded sliding-window KV ring (`window` positions).
    SlidingWindowKv { window: usize },
    /// Sparse / compressed-index KV history bank (e.g. Qwen Sparse Attention).
    SparseKv { topk: usize, compress_ratio: usize },
    /// Fixed-width causal 1D convolution rolling ring (`kernel_size`, `dilation`).
    CausalConv { kernel_size: usize, dilation: usize },
    /// Fixed-size recurrent carry / summary accumulator (e.g. GDN, Mamba SSM, linear attention).
    RecurrentCarry,
}

/// Derived contract for one producer-keyed persistent state slot in a [`ModelGraph`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StateSlotContract {
    /// Primary persistent state tensor in the graph (`KvCache` or `RecurrentState`).
    pub state_tensor: TensorId,
    /// Human-readable tensor name.
    pub name: String,
    /// Storage element/block dtype of the persistent state.
    pub dtype: DType,
    /// Physical memory tier placement (`vram`, `host-pinned`, `unified`, etc.).
    pub placement: MemoryTier,
    /// Producer-keyed sharing identity (derived from upstream K/V producer or state buffer, never weight keys).
    pub producer_key: String,
    /// Optional layer index of the first consumer.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layer: Option<usize>,
    /// Structural state family.
    pub kind: StateKind,
    /// Union of all consumer read demands (`NewestOnly < Window(w) < FullPrefix`).
    pub retention: StateRetention,
    /// Direct prefix recoverability of this state slot.
    pub recoverability: StateRecoverability,
    /// Whether suffix renumbering preserves positional semantics (`false` when absolute RoPE precedes a bounded window).
    pub shift_invariant: bool,
    /// Topological node IDs reading/updating this state slot.
    pub consumers: Vec<NodeId>,
    /// Number of distinct consumers sharing this producer state (`> 1` indicates cross-branch/layer sharing).
    pub shared_consumers: usize,
}

/// Whole-model persistent state contract derived automatically from a [`ModelGraph`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelStateContract {
    /// Source model/graph name.
    pub model_name: String,
    /// Ordered producer-keyed persistent state slots.
    pub slots: Vec<StateSlotContract>,
    /// Whole-model joint prefix recoverability `R(S) = ⋂_i R_i(S_i)`.
    pub joint_recoverability: StateRecoverability,
    /// Number of producer-keyed state slots shared across 2 or more consumers.
    pub shared_producer_groups: usize,
    /// Count of full-prefix KV slots (full SDPA + sparse QSA).
    pub full_kv_count: usize,
    /// Count of bounded-window slots (sliding-window KV + causal convolutions).
    pub bounded_state_count: usize,
    /// Count of fixed-size non-rewindable recurrent carries (GDN, SSM, linear attention).
    pub recurrent_carry_count: usize,
    /// Number of bounded-window slots where absolute positional ops prevent naive index renumbering.
    pub non_shift_invariant_windows: usize,
}

impl ModelStateContract {
    /// Compact one-line summary for CLI reports and diagnostics.
    #[must_use]
    pub fn summary_line(&self) -> String {
        format!(
            "state-contract {}: {} slots (full_kv={}, bounded={}, carries={}, shared_groups={}, recoverability={})",
            self.model_name,
            self.slots.len(),
            self.full_kv_count,
            self.bounded_state_count,
            self.recurrent_carry_count,
            self.shared_producer_groups,
            self.joint_recoverability.label(),
        )
    }
}

struct SlotAccum {
    state_tensor: TensorId,
    name: String,
    dtype: DType,
    placement: MemoryTier,
    producer_key: String,
    layer: Option<usize>,
    kind: StateKind,
    retention: StateRetention,
    recoverability: StateRecoverability,
    shift_invariant: bool,
    consumers: Vec<NodeId>,
}

/// Derives the complete [`ModelStateContract`] for `graph` by inspecting every stateful operator
/// and persistent buffer (`KvCache` / `RecurrentState`).
///
/// Consumers reading the same physical state tensor or the same upstream `(K, V)` producer node
/// are merged into a single producer-keyed [`StateSlotContract`] whose retention is the union of
/// all consumer demands. Joint prefix recoverability is the intersection across all slots.
#[must_use]
#[expect(
    clippy::too_many_lines,
    reason = "Inspects all stateful ModelGraph operators and merges producer-keyed contracts."
)]
pub fn analyze_state_contract(graph: &ModelGraph) -> ModelStateContract {
    // Map each produced tensor to its defining node so we can identify shared KV producers and
    // upstream positional embeddings (e.g. Rope).
    let mut tensor_def: HashMap<TensorId, NodeId> = HashMap::new();
    for node in &graph.nodes {
        for &out in &node.outputs {
            tensor_def.insert(out, node.id);
        }
    }

    let has_upstream_rope = |tid: TensorId| -> bool {
        let Some(&def_id) = tensor_def.get(&tid) else {
            return false;
        };
        let node = &graph.nodes[def_id.index()];
        if matches!(node.op, OpKind::Rope { .. }) {
            return true;
        }
        node.inputs.iter().any(|&inp| {
            tensor_def
                .get(&inp)
                .is_some_and(|&pid| matches!(graph.nodes[pid.index()].op, OpKind::Rope { .. }))
        })
    };

    // Producer-keyed accumulator preserving deterministic ordering via BTreeMap.
    let mut groups: BTreeMap<String, SlotAccum> = BTreeMap::new();
    let mut touched_state_tensors: HashMap<TensorId, String> = HashMap::new();

    let mut record = |key: String,
                      state_tensor: TensorId,
                      layer: Option<usize>,
                      kind: StateKind,
                      retention: StateRetention,
                      recoverability: StateRecoverability,
                      shift_invariant: bool,
                      consumer: NodeId| {
        let desc = &graph.tensors[state_tensor.index()];
        touched_state_tensors.insert(state_tensor, key.clone());
        groups
            .entry(key.clone())
            .and_modify(|acc| {
                acc.retention = acc.retention.union(retention);
                acc.recoverability = acc.recoverability.intersect(recoverability);
                acc.shift_invariant &= shift_invariant;
                // Promote SlidingWindowKv to FullKv when a full-prefix consumer shares the bank.
                if matches!(acc.kind, StateKind::SlidingWindowKv { .. })
                    && matches!(kind, StateKind::FullKv | StateKind::SparseKv { .. })
                {
                    acc.kind = kind;
                }
                if !acc.consumers.contains(&consumer) {
                    acc.consumers.push(consumer);
                }
            })
            .or_insert_with(|| SlotAccum {
                state_tensor,
                name: desc.name.clone(),
                dtype: desc.dtype,
                placement: desc.placement,
                producer_key: key,
                layer,
                kind,
                retention,
                recoverability,
                shift_invariant,
                consumers: vec![consumer],
            });
    };

    for node in &graph.nodes {
        match &node.op {
            OpKind::Sdpa {
                sliding_window,
                causal,
                ..
            } => {
                // inputs = [q, k, v, kv_cache(, cu_seqlens)]
                if let Some(&kv_tid) = node.inputs.get(3) {
                    // Key by upstream K+V producer pair if both are graph-produced (detects
                    // cross-branch/cross-layer KV sharing even when separate logical state handles
                    // point to the same projected K/V), otherwise by the state tensor itself.
                    let key = match (node.inputs.get(1), node.inputs.get(2)) {
                        (Some(&k_tid), Some(&v_tid))
                            if tensor_def.contains_key(&k_tid)
                                && tensor_def.contains_key(&v_tid) =>
                        {
                            format!("kv_prod:t{}_t{}", k_tid.0, v_tid.0)
                        }
                        _ => format!("state:t{}", kv_tid.0),
                    };
                    let (kind, retention, recoverability, shift_invariant) =
                        if let Some(w) = sliding_window {
                            let rope_upstream =
                                node.inputs.get(1).copied().is_some_and(has_upstream_rope);
                            (
                                StateKind::SlidingWindowKv { window: *w },
                                StateRetention::Window(*w),
                                StateRecoverability::SnapshotOnly,
                                !rope_upstream,
                            )
                        } else if *causal {
                            (
                                StateKind::FullKv,
                                StateRetention::FullPrefix,
                                StateRecoverability::Truncatable,
                                true,
                            )
                        } else {
                            // Non-causal full attention cannot incrementally truncate.
                            (
                                StateKind::FullKv,
                                StateRetention::FullPrefix,
                                StateRecoverability::SnapshotOnly,
                                true,
                            )
                        };
                    record(
                        key,
                        kv_tid,
                        node.layer,
                        kind,
                        retention,
                        recoverability,
                        shift_invariant,
                        node.id,
                    );
                }
            }
            OpKind::Qsa {
                topk,
                compress_ratio,
                ..
            } => {
                if let Some(&kv_tid) = node.inputs.get(3) {
                    let key = match (node.inputs.get(1), node.inputs.get(2)) {
                        (Some(&k_tid), Some(&v_tid))
                            if tensor_def.contains_key(&k_tid)
                                && tensor_def.contains_key(&v_tid) =>
                        {
                            format!("kv_prod:t{}_t{}", k_tid.0, v_tid.0)
                        }
                        _ => format!("state:t{}", kv_tid.0),
                    };
                    record(
                        key,
                        kv_tid,
                        node.layer,
                        StateKind::SparseKv {
                            topk: *topk,
                            compress_ratio: *compress_ratio,
                        },
                        StateRetention::FullPrefix,
                        StateRecoverability::Truncatable,
                        true,
                        node.id,
                    );
                }
            }
            OpKind::Conv1d {
                kernel_size,
                dilation,
                ..
            } => {
                // inputs = [x, weight, conv_state]
                if let Some(&st_tid) = node.inputs.get(2) {
                    let width = kernel_size
                        .saturating_sub(1)
                        .saturating_mul((*dilation).max(1))
                        .max(1);
                    record(
                        format!("state:t{}", st_tid.0),
                        st_tid,
                        node.layer,
                        StateKind::CausalConv {
                            kernel_size: *kernel_size,
                            dilation: *dilation,
                        },
                        StateRetention::Window(width),
                        StateRecoverability::SnapshotOnly,
                        true,
                        node.id,
                    );
                }
            }
            OpKind::GdnRecurrent { .. } | OpKind::RecurrentStateStep { .. } => {
                // inputs = [qkv, recurrent_state]
                if let Some(&st_tid) = node.inputs.get(1) {
                    record(
                        format!("state:t{}", st_tid.0),
                        st_tid,
                        node.layer,
                        StateKind::RecurrentCarry,
                        StateRetention::NewestOnly,
                        StateRecoverability::SnapshotOnly,
                        true,
                        node.id,
                    );
                }
            }
            OpKind::FusedConv1dGdn { kernel_size, .. } => {
                // inputs = [qkvz, conv_weight, conv_state, rec_state, ab]
                if let Some(&conv_tid) = node.inputs.get(2) {
                    let width = kernel_size.saturating_sub(1).max(1);
                    record(
                        format!("state:t{}", conv_tid.0),
                        conv_tid,
                        node.layer,
                        StateKind::CausalConv {
                            kernel_size: *kernel_size,
                            dilation: 1,
                        },
                        StateRetention::Window(width),
                        StateRecoverability::SnapshotOnly,
                        true,
                        node.id,
                    );
                }
                if let Some(&rec_tid) = node.inputs.get(3) {
                    record(
                        format!("state:t{}", rec_tid.0),
                        rec_tid,
                        node.layer,
                        StateKind::RecurrentCarry,
                        StateRetention::NewestOnly,
                        StateRecoverability::SnapshotOnly,
                        true,
                        node.id,
                    );
                }
            }
            _ => {}
        }
    }

    // Include any declared KvCache/RecurrentState tensors not yet attached to a known op (e.g.
    // Custom ops or external state buffers) conservatively.
    for desc in &graph.tensors {
        if touched_state_tensors.contains_key(&desc.id) {
            continue;
        }
        match desc.kind {
            BufferKind::KvCache => {
                let consumers: Vec<NodeId> = graph
                    .nodes
                    .iter()
                    .filter(|n| n.inputs.contains(&desc.id))
                    .map(|n| n.id)
                    .collect();
                groups.insert(
                    format!("state:t{}", desc.id.0),
                    SlotAccum {
                        state_tensor: desc.id,
                        name: desc.name.clone(),
                        dtype: desc.dtype,
                        placement: desc.placement,
                        producer_key: format!("state:t{}", desc.id.0),
                        layer: None,
                        kind: StateKind::FullKv,
                        retention: StateRetention::FullPrefix,
                        recoverability: StateRecoverability::Truncatable,
                        shift_invariant: true,
                        consumers,
                    },
                );
            }
            BufferKind::RecurrentState => {
                let consumers: Vec<NodeId> = graph
                    .nodes
                    .iter()
                    .filter(|n| n.inputs.contains(&desc.id))
                    .map(|n| n.id)
                    .collect();
                groups.insert(
                    format!("state:t{}", desc.id.0),
                    SlotAccum {
                        state_tensor: desc.id,
                        name: desc.name.clone(),
                        dtype: desc.dtype,
                        placement: desc.placement,
                        producer_key: format!("state:t{}", desc.id.0),
                        layer: None,
                        kind: StateKind::RecurrentCarry,
                        retention: StateRetention::NewestOnly,
                        recoverability: StateRecoverability::SnapshotOnly,
                        shift_invariant: true,
                        consumers,
                    },
                );
            }
            _ => {}
        }
    }

    let mut slots: Vec<StateSlotContract> = groups
        .into_values()
        .map(|acc| {
            let shared_consumers = acc.consumers.len();
            StateSlotContract {
                state_tensor: acc.state_tensor,
                name: acc.name,
                dtype: acc.dtype,
                placement: acc.placement,
                producer_key: acc.producer_key,
                layer: acc.layer,
                kind: acc.kind,
                retention: acc.retention,
                recoverability: acc.recoverability,
                shift_invariant: acc.shift_invariant,
                consumers: acc.consumers,
                shared_consumers,
            }
        })
        .collect();
    slots.sort_by_key(|s| s.state_tensor.0);

    let joint_recoverability =
        StateRecoverability::intersect_all(slots.iter().map(|s| s.recoverability));
    let shared_producer_groups = slots.iter().filter(|s| s.shared_consumers >= 2).count();
    let full_kv_count = slots
        .iter()
        .filter(|s| matches!(s.kind, StateKind::FullKv | StateKind::SparseKv { .. }))
        .count();
    let bounded_state_count = slots
        .iter()
        .filter(|s| {
            matches!(
                s.kind,
                StateKind::SlidingWindowKv { .. } | StateKind::CausalConv { .. }
            )
        })
        .count();
    let recurrent_carry_count = slots
        .iter()
        .filter(|s| matches!(s.kind, StateKind::RecurrentCarry))
        .count();
    let non_shift_invariant_windows = slots
        .iter()
        .filter(|s| matches!(s.retention, StateRetention::Window(_)) && !s.shift_invariant)
        .count();

    ModelStateContract {
        model_name: graph.name.clone(),
        slots,
        joint_recoverability,
        shared_producer_groups,
        full_kv_count,
        bounded_state_count,
        recurrent_carry_count,
        non_shift_invariant_windows,
    }
}

/// Verifies InferGen §7.1 substitution condition (3): a graph rewrite or prefill/decode lowering
/// must preserve whole-model joint prefix recoverability, total state slot count, and every state
/// slot's dtype and retention semantics (matched by state tensor name).
///
/// # Errors
///
/// Returns an error if a rewrite silently drops/adds a persistent state slot, changes its dtype
/// or retention bound, or alters the model's joint prefix recoverability.
pub fn verify_state_agreement(
    before: &ModelStateContract,
    after: &ModelStateContract,
) -> anyhow::Result<()> {
    ensure!(
        before.joint_recoverability == after.joint_recoverability,
        "state-agreement violation on {}: joint_recoverability drifted {:?} -> {:?}",
        before.model_name,
        before.joint_recoverability,
        after.joint_recoverability
    );
    ensure!(
        before.slots.len() == after.slots.len(),
        "state-agreement violation on {}: state slot count changed {} -> {}",
        before.model_name,
        before.slots.len(),
        after.slots.len()
    );
    let after_by_name: HashMap<&str, &StateSlotContract> =
        after.slots.iter().map(|s| (s.name.as_str(), s)).collect();
    for slot in &before.slots {
        let Some(post) = after_by_name.get(slot.name.as_str()) else {
            anyhow::bail!(
                "state-agreement violation on {}: persistent state `{}` missing after rewrite",
                before.model_name,
                slot.name
            );
        };
        ensure!(
            slot.dtype == post.dtype,
            "state-agreement violation on {}: state `{}` dtype drifted {:?} -> {:?}",
            before.model_name,
            slot.name,
            slot.dtype,
            post.dtype
        );
        ensure!(
            slot.retention == post.retention,
            "state-agreement violation on {}: state `{}` retention drifted {:?} -> {:?}",
            before.model_name,
            slot.name,
            slot.retention,
            post.retention
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::models::GraphBuildOptions;
    use crate::graph::solver::model_config_preset;
    use crate::graph::{Dim, Shape, build_qwen4_graph, build_transformer_graph};

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "Builds the multi-branch InferGen running example graph inline."
    )]
    fn shared_producer_merges_window_and_full_attention_and_intersects_recoverability() {
        // InferGen Figure 2 running example: shared QKV -> sliding-window attn + full attn (+ carry).
        let mut graph = ModelGraph::new("infergen_running_example");
        let x_in = graph.add_input(
            "x",
            DType::Bf16,
            Shape::new([Dim::BatchSeq, Dim::Const(64)]),
        );
        let w_q = graph.add_weight(
            "wq",
            DType::Bf16,
            Shape::new([Dim::Const(64), Dim::Const(64)]),
            None,
        );
        let w_k = graph.add_weight(
            "wk",
            DType::Bf16,
            Shape::new([Dim::Const(64), Dim::Const(64)]),
            None,
        );
        let w_v = graph.add_weight(
            "wv",
            DType::Bf16,
            Shape::new([Dim::Const(64), Dim::Const(64)]),
            None,
        );
        let q_act = graph.add_activation(
            "q",
            DType::Bf16,
            Shape::new([Dim::BatchSeq, Dim::Const(64)]),
        );
        let k_act = graph.add_activation(
            "k",
            DType::Bf16,
            Shape::new([Dim::BatchSeq, Dim::Const(64)]),
        );
        let v_act = graph.add_activation(
            "v",
            DType::Bf16,
            Shape::new([Dim::BatchSeq, Dim::Const(64)]),
        );
        let kv = graph.add_kv_cache(
            "shared_kv",
            DType::Bf16,
            Shape::new([
                Dim::Batch,
                Dim::Const(2),
                Dim::Const(4),
                Dim::SeqLen,
                Dim::Const(16),
            ]),
        );
        let a_out = graph.add_activation(
            "win_out",
            DType::Bf16,
            Shape::new([Dim::BatchSeq, Dim::Const(64)]),
        );
        let b_out = graph.add_activation(
            "full_out",
            DType::Bf16,
            Shape::new([Dim::BatchSeq, Dim::Const(64)]),
        );

        graph.add_node(
            OpKind::Linear {
                in_features: 64,
                out_features: 64,
                weight_dtype: DType::Bf16,
                has_bias: false,
            },
            vec![x_in, w_q],
            vec![q_act],
            Some(0),
            "q_proj",
        );
        graph.add_node(
            OpKind::Linear {
                in_features: 64,
                out_features: 64,
                weight_dtype: DType::Bf16,
                has_bias: false,
            },
            vec![x_in, w_k],
            vec![k_act],
            Some(0),
            "k_proj",
        );
        graph.add_node(
            OpKind::Linear {
                in_features: 64,
                out_features: 64,
                weight_dtype: DType::Bf16,
                has_bias: false,
            },
            vec![x_in, w_v],
            vec![v_act],
            Some(0),
            "v_proj",
        );
        graph.add_node(
            OpKind::Sdpa {
                num_q_heads: 4,
                num_kv_heads: 4,
                head_dim: 16,
                causal: true,
                sliding_window: Some(128),
                kv_dtype: DType::Bf16,
                varlen: false,
            },
            vec![q_act, k_act, v_act, kv],
            vec![a_out],
            Some(0),
            "window_attn",
        );
        graph.add_node(
            OpKind::Sdpa {
                num_q_heads: 4,
                num_kv_heads: 4,
                head_dim: 16,
                causal: true,
                sliding_window: None,
                kv_dtype: DType::Bf16,
                varlen: false,
            },
            vec![q_act, k_act, v_act, kv],
            vec![b_out],
            Some(0),
            "full_attn",
        );

        let contract = analyze_state_contract(&graph);
        // Both branches share ONE producer-keyed KV bank with FullPrefix union retention!
        assert_eq!(contract.slots.len(), 1);
        assert_eq!(contract.shared_producer_groups, 1);
        assert_eq!(contract.slots[0].shared_consumers, 2);
        assert_eq!(contract.slots[0].retention, StateRetention::FullPrefix);
        // Window branch intersects recoverability to SnapshotOnly.
        assert_eq!(
            contract.joint_recoverability,
            StateRecoverability::SnapshotOnly
        );

        // Add a recurrent carry: joint recoverability remains SnapshotOnly, carry count becomes 1.
        let carry = graph.add_state(
            "value_carry",
            DType::F32,
            Shape::new([Dim::Batch, Dim::Const(64)]),
        );
        let c_out = graph.add_activation(
            "c_out",
            DType::Bf16,
            Shape::new([Dim::BatchSeq, Dim::Const(64)]),
        );
        graph.add_node(
            OpKind::RecurrentStateStep {
                head_dim: 16,
                num_heads: 4,
            },
            vec![v_act, carry],
            vec![c_out],
            Some(0),
            "cumsum_carry",
        );
        let with_carry = analyze_state_contract(&graph);
        assert_eq!(with_carry.slots.len(), 2);
        assert_eq!(with_carry.recurrent_carry_count, 1);
        assert_eq!(
            with_carry.joint_recoverability,
            StateRecoverability::SnapshotOnly
        );
    }

    #[test]
    fn dense_transformer_is_truncatable_and_hybrid_qwen4_is_snapshot_only() {
        let crate::ModelConfig::Transformer(_, llama_cfg) =
            model_config_preset("llama3-8b").expect("llama3-8b preset")
        else {
            panic!("expected transformer");
        };
        let llama_graph =
            build_transformer_graph(&llama_cfg, &GraphBuildOptions::default()).expect("llama");
        let llama_state = analyze_state_contract(&llama_graph);
        assert_eq!(
            llama_state.joint_recoverability,
            StateRecoverability::Truncatable
        );
        assert_eq!(llama_state.full_kv_count, llama_cfg.num_hidden_layers);
        assert_eq!(llama_state.recurrent_carry_count, 0);

        let crate::ModelConfig::Qwen4Moe(qwen4_cfg) =
            model_config_preset("qwen4-35b-a3b").expect("qwen4 preset")
        else {
            panic!("expected qwen4");
        };
        let qwen4_graph =
            build_qwen4_graph(&qwen4_cfg, &GraphBuildOptions::default()).expect("qwen4");
        let qwen4_state = analyze_state_contract(&qwen4_graph);
        assert_eq!(
            qwen4_state.joint_recoverability,
            StateRecoverability::SnapshotOnly
        );
        assert!(qwen4_state.full_kv_count > 0);
        assert!(qwen4_state.recurrent_carry_count > 0);
        assert!(qwen4_state.bounded_state_count > 0);
    }
}
