//! Reverse-mode static autodiff, activation checkpointing (rematerialization), and optimizer
//! lowering over [`ModelGraph`].
//!
//! Given a forward [`ModelGraph`], a scalar loss [`TensorId`], and a [`TrainConfig`],
//! [`build_training_graph`] produces a single validated SSA [`ModelGraph`] executing:
//!
//! ```text
//! forward -> loss -> [recompute checkpointed spans + backward VJPs] -> [grad clip] -> [optimizer step]
//! ```
//!
//! Parameters with `requires_grad == false` (such as frozen 4-bit/8-bit QLoRA base weights)
//! automatically skip weight-gradient (`LinearBwdWeight` / `EmbedBwd`) and optimizer-state
//! generation while still propagating activation gradients (`LinearBwdInput`) to upstream
//! trainable adapters.

use std::collections::{BTreeMap, HashMap, HashSet};

use anyhow::{Context as _, bail, ensure};
use serde::{Deserialize, Serialize};

use crate::TargetSpec;

use super::{
    ir::{BufferKind, DType, Dim, MemoryTier, ModelGraph, OpKind, Shape, StreamId, TensorId},
    planner::{MemoryPlan, plan_memory},
};

/// Optimizer algorithm lowered at the end of a training step graph.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum OptimizerKind {
    /// Compute parameter gradients only (no optimizer state or weight update nodes).
    None,
    /// Decoupled AdamW (`m`, `v` moments + bias correction + weight decay).
    AdamW {
        /// Learning rate.
        lr: f32,
        /// First-moment decay (`beta1`, typically `0.9`).
        beta1: f32,
        /// Second-moment decay (`beta2`, typically `0.999` or `0.95`).
        beta2: f32,
        /// Numerical stability denominator epsilon (typically `1e-8`).
        eps: f32,
        /// Decoupled weight decay coefficient.
        weight_decay: f32,
        /// 1-indexed optimizer step counter for bias correction.
        step: u32,
        /// Storage dtype for optimizer moments (`F32` by default; `Bf16`/`Fp8E4m3` for compact states).
        state_dtype: DType,
    },
    /// Stochastic gradient descent with optional momentum and L2 weight decay.
    Sgd {
        /// Learning rate.
        lr: f32,
        /// Momentum coefficient (`0.0` disables velocity state buffer).
        momentum: f32,
        /// L2 weight decay coefficient.
        weight_decay: f32,
    },
}

/// Activation checkpointing (rematerialization) policy for trading compute for VRAM.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum CheckpointPolicy {
    /// Save all forward activations needed by backward (fastest, highest activation memory).
    #[default]
    None,
    /// Rematerialize only explicit [`CheckpointSpan`] blocks registered by the caller.
    Explicit,
    /// Automatically rematerialize every decoder layer (`node.layer == Some(l)`).
    EveryLayer,
    /// Automatically enable layer-level rematerialization when device memory exceeds 85% of usable VRAM.
    AutoVram,
}

/// Placement policy for persistent optimizer state buffers (`AdamW` `m`/`v`, `Sgd` velocity).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum OffloadPolicy {
    /// Keep optimizer states on the primary accelerator (`Vram` or `Unified`).
    #[default]
    DeviceOnly,
    /// Offload optimizer states to page-locked host RAM (`MemoryTier::HostPinned`, ZeRO-Offload style).
    HostPinned,
    /// Automatically offload optimizer states to `HostPinned` on discrete GPUs when VRAM exceeds 85%.
    Auto,
}

/// Contiguous node range `[start_node, end_node)` eligible for backward rematerialization.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CheckpointSpan {
    /// Human-readable label (e.g. `"layer_0"`).
    pub label: String,
    /// Inclusive first forward node index.
    pub start_node: usize,
    /// Exclusive end forward node index.
    pub end_node: usize,
}

/// High-level training compilation configuration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrainConfig {
    /// Optimizer lowering mode.
    pub optimizer: OptimizerKind,
    /// Optional per-parameter L2 gradient clipping threshold (`None` disables clipping).
    pub grad_clip_norm: Option<f32>,
    /// Activation checkpointing policy.
    pub checkpointing: CheckpointPolicy,
    /// Optimizer state memory placement policy.
    pub optimizer_offload: OffloadPolicy,
    /// Explicit forward checkpoint spans (used by [`CheckpointPolicy::Explicit`] and [`CheckpointPolicy::AutoVram`]).
    #[serde(default)]
    pub checkpoint_spans: Vec<CheckpointSpan>,
    /// Micro-batch size used for static arena planning and VRAM budget checks.
    pub batch: usize,
    /// Sequence length used for static arena planning and VRAM budget checks.
    pub seq_len: usize,
    /// Whether to mark all parameter gradient tensors as graph outputs (e.g. for grad accumulation or gradcheck).
    pub export_gradients: bool,
}

impl Default for TrainConfig {
    fn default() -> Self {
        Self::adamw(1e-4)
    }
}

impl TrainConfig {
    /// Creates a standard AdamW training configuration (`beta1=0.9, beta2=0.999, eps=1e-8, wd=0.01`).
    #[must_use]
    pub fn adamw(lr: f32) -> Self {
        Self {
            optimizer: OptimizerKind::AdamW {
                lr,
                beta1: 0.9,
                beta2: 0.999,
                eps: 1e-8,
                weight_decay: 0.01,
                step: 1,
                state_dtype: DType::F32,
            },
            grad_clip_norm: None,
            checkpointing: CheckpointPolicy::None,
            optimizer_offload: OffloadPolicy::DeviceOnly,
            checkpoint_spans: Vec::new(),
            batch: 1,
            seq_len: 128,
            export_gradients: false,
        }
    }

    /// Creates an SGD training configuration (`momentum=0.0, weight_decay=0.0`).
    #[must_use]
    pub fn sgd(lr: f32) -> Self {
        Self {
            optimizer: OptimizerKind::Sgd {
                lr,
                momentum: 0.0,
                weight_decay: 0.0,
            },
            grad_clip_norm: None,
            checkpointing: CheckpointPolicy::None,
            optimizer_offload: OffloadPolicy::DeviceOnly,
            checkpoint_spans: Vec::new(),
            batch: 1,
            seq_len: 128,
            export_gradients: false,
        }
    }

    /// Creates a gradients-only configuration (forward + backward, no optimizer step).
    #[must_use]
    pub fn grads_only() -> Self {
        Self {
            optimizer: OptimizerKind::None,
            grad_clip_norm: None,
            checkpointing: CheckpointPolicy::None,
            optimizer_offload: OffloadPolicy::DeviceOnly,
            checkpoint_spans: Vec::new(),
            batch: 1,
            seq_len: 128,
            export_gradients: true,
        }
    }

    /// Sets decoupled / L2 weight decay on AdamW or SGD.
    #[must_use]
    pub fn weight_decay(mut self, wd: f32) -> Self {
        match &mut self.optimizer {
            OptimizerKind::AdamW { weight_decay, .. } | OptimizerKind::Sgd { weight_decay, .. } => {
                *weight_decay = wd;
            }
            OptimizerKind::None => {}
        }
        self
    }

    /// Sets `(beta1, beta2)` on AdamW.
    #[must_use]
    pub fn betas(mut self, b1: f32, b2: f32) -> Self {
        if let OptimizerKind::AdamW { beta1, beta2, .. } = &mut self.optimizer {
            *beta1 = b1;
            *beta2 = b2;
        }
        self
    }

    /// Sets AdamW step counter (1-indexed).
    #[must_use]
    pub fn step(mut self, step_idx: u32) -> Self {
        if let OptimizerKind::AdamW { step, .. } = &mut self.optimizer {
            *step = step_idx.max(1);
        }
        self
    }

    /// Sets SGD momentum.
    #[must_use]
    pub fn momentum(mut self, m: f32) -> Self {
        if let OptimizerKind::Sgd { momentum, .. } = &mut self.optimizer {
            *momentum = m;
        }
        self
    }

    /// Enables L2 gradient clipping at `max_norm`.
    #[must_use]
    pub fn grad_clip(mut self, max_norm: f32) -> Self {
        self.grad_clip_norm = Some(max_norm);
        self
    }

    /// Sets activation checkpointing policy.
    #[must_use]
    pub fn checkpointing(mut self, policy: CheckpointPolicy) -> Self {
        self.checkpointing = policy;
        self
    }

    /// Sets optimizer-state memory placement policy.
    #[must_use]
    pub fn optimizer_offload(mut self, policy: OffloadPolicy) -> Self {
        self.optimizer_offload = policy;
        self
    }

    /// Sets micro-batch size and sequence length for memory planning.
    #[must_use]
    pub fn shape(mut self, batch: usize, seq_len: usize) -> Self {
        self.batch = batch.max(1);
        self.seq_len = seq_len.max(1);
        self
    }

    /// Marks parameter gradient tensors as graph outputs in addition to updated parameters.
    #[must_use]
    pub fn export_gradients(mut self, export: bool) -> Self {
        self.export_gradients = export;
        self
    }
}

/// Result of lowering a forward [`ModelGraph`] into a complete training step graph.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainingGraphResult {
    /// Complete validated forward + backward (+ rematerialization + optimizer) [`ModelGraph`].
    pub graph: ModelGraph,
    /// Planned static memory layout for `(batch, seq_len)`.
    pub memory_plan: MemoryPlan,
    /// Scalar loss tensor identifier.
    pub loss_tensor: TensorId,
    /// Parameter key/name -> computed gradient tensor identifier.
    pub param_grads: BTreeMap<String, TensorId>,
    /// Parameter key/name -> updated parameter output tensor identifier (non-empty when optimizer active).
    pub updated_params: BTreeMap<String, TensorId>,
    /// Parameter key/name -> optimizer state tensor identifiers (`[m, v]` for AdamW, `[vel]` for SGD).
    pub optimizer_states: BTreeMap<String, Vec<TensorId>>,
    /// Labels of forward spans rematerialized during backward.
    pub recomputed_spans: Vec<String>,
    /// Effective optimizer state placement tier chosen by the policy/solver.
    pub optimizer_state_tier: MemoryTier,
    /// Count of trainable parameter tensors (`requires_grad == true`).
    pub trainable_param_count: usize,
    /// Count of frozen parameter tensors (`requires_grad == false`).
    pub frozen_param_count: usize,
    /// Total scalar elements across trainable parameters.
    pub trainable_param_elems: usize,
    /// Total scalar elements across frozen parameters.
    pub frozen_param_elems: usize,
}

/// Lowers `forward` into a complete training [`ModelGraph`] with reverse-mode autodiff,
/// optional activation checkpointing, gradient clipping, and optimizer updates.
pub fn build_training_graph(
    forward: &ModelGraph,
    loss_tensor: TensorId,
    cfg: &TrainConfig,
    target: Option<&TargetSpec>,
) -> anyhow::Result<TrainingGraphResult> {
    forward.validate()?;
    ensure!(
        loss_tensor.index() < forward.tensors.len(),
        "loss tensor {loss_tensor} out of bounds"
    );

    let default_tier = if target.is_some_and(|t| t.unified_memory) {
        MemoryTier::Unified
    } else {
        MemoryTier::Vram
    };

    let initial_opt_tier = match cfg.optimizer_offload {
        OffloadPolicy::DeviceOnly | OffloadPolicy::Auto => default_tier,
        OffloadPolicy::HostPinned => MemoryTier::HostPinned,
    };

    let initial_spans = resolve_checkpoint_spans(forward, cfg, false);
    let mut res =
        build_training_graph_pass(forward, loss_tensor, cfg, &initial_spans, initial_opt_tier)?;

    // AutoVram / Auto offload refinement when a TargetSpec budget is provided.
    if let Some(t) = target {
        let budget_bytes = t.usable_vram_gib * 0.85 * 1024.0 * 1024.0 * 1024.0;
        let over_budget = (res.memory_plan.total_device_bytes() as f64) > budget_bytes;
        if over_budget {
            let need_ckpt = matches!(cfg.checkpointing, CheckpointPolicy::AutoVram);
            let need_offload =
                matches!(cfg.optimizer_offload, OffloadPolicy::Auto) && !t.unified_memory;
            if need_ckpt || need_offload {
                let refined_spans = resolve_checkpoint_spans(forward, cfg, need_ckpt);
                let refined_tier = if need_offload {
                    MemoryTier::HostPinned
                } else {
                    initial_opt_tier
                };
                res = build_training_graph_pass(
                    forward,
                    loss_tensor,
                    cfg,
                    &refined_spans,
                    refined_tier,
                )?;
            }
        }
    }

    Ok(res)
}

fn resolve_checkpoint_spans(
    forward: &ModelGraph,
    cfg: &TrainConfig,
    force_auto_layers: bool,
) -> Vec<CheckpointSpan> {
    match cfg.checkpointing {
        CheckpointPolicy::None => Vec::new(),
        CheckpointPolicy::Explicit => cfg.checkpoint_spans.clone(),
        CheckpointPolicy::EveryLayer => {
            if cfg.checkpoint_spans.is_empty() {
                detect_layer_spans(forward)
            } else {
                cfg.checkpoint_spans.clone()
            }
        }
        CheckpointPolicy::AutoVram => {
            if !force_auto_layers {
                Vec::new()
            } else if cfg.checkpoint_spans.is_empty() {
                detect_layer_spans(forward)
            } else {
                cfg.checkpoint_spans.clone()
            }
        }
    }
}

fn detect_layer_spans(forward: &ModelGraph) -> Vec<CheckpointSpan> {
    let mut spans = Vec::new();
    let mut i = 0usize;
    while i < forward.nodes.len() {
        if let Some(layer_idx) = forward.nodes[i].layer {
            let start = i;
            while i < forward.nodes.len() && forward.nodes[i].layer == Some(layer_idx) {
                i += 1;
            }
            if i - start >= 2 {
                spans.push(CheckpointSpan {
                    label: format!("layer_{layer_idx}"),
                    start_node: start,
                    end_node: i,
                });
            }
        } else {
            i += 1;
        }
    }
    spans
}

#[expect(
    clippy::too_many_lines,
    clippy::similar_names,
    reason = "complete reverse-mode SSA autodiff pass with activation rematerialization and standard gradient/moment naming"
)]
fn build_training_graph_pass(
    forward: &ModelGraph,
    loss_tensor: TensorId,
    cfg: &TrainConfig,
    checkpoint_spans: &[CheckpointSpan],
    opt_state_tier: MemoryTier,
) -> anyhow::Result<TrainingGraphResult> {
    let mut g = forward.clone();
    g.name = format!("{}_train", forward.name);
    g.mark_output(loss_tensor);

    // 1. Compute which tensors depend on any `requires_grad` leaf (forward activity analysis).
    let mut needs_grad = vec![false; forward.tensors.len()];
    let mut trainable_param_count = 0usize;
    let mut frozen_param_count = 0usize;
    let mut trainable_param_elems = 0usize;
    let mut frozen_param_elems = 0usize;

    for desc in &forward.tensors {
        if desc.requires_grad {
            needs_grad[desc.id.index()] = true;
        }
        if desc.kind == BufferKind::Weight {
            let elems = desc.shape.numel(1, 1);
            if desc.requires_grad {
                trainable_param_count += 1;
                trainable_param_elems = trainable_param_elems.saturating_add(elems);
            } else {
                frozen_param_count += 1;
                frozen_param_elems = frozen_param_elems.saturating_add(elems);
            }
        }
    }

    for node in &forward.nodes {
        let active = node.inputs.iter().any(|id| needs_grad[id.index()]);
        if active {
            for &out_id in &node.outputs {
                needs_grad[out_id.index()] = true;
            }
        }
    }

    ensure!(
        needs_grad[loss_tensor.index()],
        "loss tensor {} ({}) does not depend on any tensor with requires_grad=true",
        loss_tensor,
        forward.tensor(loss_tensor).name
    );

    // Build lookup from forward node index -> checkpoint span index.
    let mut node_to_span: HashMap<usize, usize> = HashMap::new();
    for (sidx, span) in checkpoint_spans.iter().enumerate() {
        if span.start_node < span.end_node && span.end_node <= forward.nodes.len() {
            for ni in span.start_node..span.end_node {
                node_to_span.insert(ni, sidx);
            }
        }
    }

    // Track tensors defined inside each checkpoint span so backward rematerializes them on demand.
    let mut span_defined_tensors: Vec<HashSet<TensorId>> =
        vec![HashSet::new(); checkpoint_spans.len()];
    for (sidx, span) in checkpoint_spans.iter().enumerate() {
        let end = span.end_node.min(forward.nodes.len());
        if span.start_node < end {
            for node in &forward.nodes[span.start_node..end] {
                for &out_id in &node.outputs {
                    span_defined_tensors[sidx].insert(out_id);
                }
            }
        }
    }

    // Track rematerialized tensor mapping for active spans.
    let mut remat_done: HashSet<usize> = HashSet::new();
    let mut remat_map: HashMap<TensorId, TensorId> = HashMap::new();
    let mut recomputed_spans: Vec<String> = Vec::new();

    // Reverse-mode gradient map: forward TensorId -> accumulated gradient TensorId in `g`.
    let mut grads: HashMap<TensorId, TensorId> = HashMap::new();

    // Track which forward tensors are read directly during backward (non-rematerialized) so
    // we can tag them `BufferKind::SavedActivation` for accurate training memory accounting.
    let mut saved_fwd_activations: HashSet<TensorId> = HashSet::new();

    // Helper: accumulate `contrib` into `grads[target]`.
    let accumulate_grad = |g: &mut ModelGraph,
                           grads: &mut HashMap<TensorId, TensorId>,
                           target: TensorId,
                           contrib: TensorId,
                           layer: Option<usize>,
                           label_prefix: &str| {
        if let Some(&prev) = grads.get(&target) {
            let desc = g.tensor(target).clone();
            let sum_id = g.add_activation(
                format!("{}.grad_acc_{}", desc.name, g.nodes.len()),
                desc.dtype,
                desc.shape,
            );
            g.add_node(
                OpKind::Add,
                vec![prev, contrib],
                vec![sum_id],
                layer,
                format!("{label_prefix}_grad_accum"),
            );
            grads.insert(target, sum_id);
        } else {
            grads.insert(target, contrib);
        }
    };

    // 2. Walk forward nodes in reverse topological order.
    let mut loss_seeded = false;

    for (fwd_idx, fwd_node) in forward.nodes.iter().enumerate().rev() {
        // Seed loss gradient when we reach the node that produced `loss_tensor`.
        let produces_loss = fwd_node.outputs.contains(&loss_tensor);
        if produces_loss {
            loss_seeded = true;
        }

        // Skip nodes that have no gradient flowing into any output (unless it is the loss op itself).
        let has_upstream_grad = produces_loss
            || fwd_node
                .outputs
                .iter()
                .any(|out_id| grads.contains_key(out_id));
        if !has_upstream_grad {
            continue;
        }

        // Skip nodes where no input requires grad (dead backward branch).
        if !fwd_node.inputs.iter().any(|id| needs_grad[id.index()]) {
            continue;
        }

        // If this node belongs to a checkpointed span and hasn't been rematerialized yet,
        // clone the span's forward subgraph right now!
        if let Some(&sidx) = node_to_span.get(&fwd_idx)
            && !remat_done.contains(&sidx)
        {
            remat_done.insert(sidx);
            let span = &checkpoint_spans[sidx];
            recomputed_spans.push(span.label.clone());
            let mut local_map: HashMap<TensorId, TensorId> = HashMap::new();
            for ni in span.start_node..span.end_node {
                let src_node = &forward.nodes[ni];
                let mapped_inputs: Vec<TensorId> = src_node
                    .inputs
                    .iter()
                    .map(|&tid| {
                        if let Some(&remapped) = local_map.get(&tid) {
                            remapped
                        } else {
                            if forward.tensor(tid).kind == BufferKind::Activation {
                                saved_fwd_activations.insert(tid);
                            }
                            tid
                        }
                    })
                    .collect();
                let mut mapped_outputs = Vec::with_capacity(src_node.outputs.len());
                for &oid in &src_node.outputs {
                    let odesc = forward.tensor(oid);
                    let fresh = g.add_activation(
                        format!("{}.remat", odesc.name),
                        odesc.dtype,
                        odesc.shape.clone(),
                    );
                    local_map.insert(oid, fresh);
                    mapped_outputs.push(fresh);
                }
                g.add_node_on_stream(
                    src_node.op.clone(),
                    mapped_inputs,
                    mapped_outputs,
                    src_node.layer,
                    StreamId::MAIN,
                    format!("{}_remat", src_node.label),
                );
            }
            for (orig, remapped) in local_map {
                remat_map.insert(orig, remapped);
            }
        }

        // Resolve forward tensor read for backward (using rematerialized copy when available).
        let resolve_fwd = |tid: TensorId, saved: &mut HashSet<TensorId>| -> TensorId {
            if let Some(&remapped) = remat_map.get(&tid) {
                remapped
            } else {
                if forward.tensor(tid).kind == BufferKind::Activation {
                    saved.insert(tid);
                }
                tid
            }
        };

        let layer = fwd_node.layer;
        let lbl = &fwd_node.label;

        match &fwd_node.op {
            OpKind::CrossEntropyLoss {
                vocab_size,
                ignore_index,
            } => {
                let logits_id = fwd_node.inputs[0];
                let targets_id = fwd_node.inputs[1];
                if needs_grad[logits_id.index()] {
                    let logits_ref = resolve_fwd(logits_id, &mut saved_fwd_activations);
                    let ldesc = forward.tensor(logits_id);
                    let d_logits = g.add_activation(
                        format!("{}.grad", ldesc.name),
                        ldesc.dtype,
                        ldesc.shape.clone(),
                    );
                    let mut bwd_inputs = vec![logits_ref, targets_id];
                    if let Some(&dl) = grads.get(&fwd_node.outputs[0]) {
                        bwd_inputs.push(dl);
                    }
                    g.add_node(
                        OpKind::CrossEntropyBwd {
                            vocab_size: *vocab_size,
                            ignore_index: *ignore_index,
                        },
                        bwd_inputs,
                        vec![d_logits],
                        layer,
                        format!("{lbl}_bwd"),
                    );
                    accumulate_grad(&mut g, &mut grads, logits_id, d_logits, layer, lbl);
                }
            }

            OpKind::Linear {
                in_features,
                out_features,
                weight_dtype,
                ..
            } => {
                let x_id = fwd_node.inputs[0];
                let w_id = fwd_node.inputs[1];
                let Some(&d_y) = grads.get(&fwd_node.outputs[0]) else {
                    continue;
                };
                if needs_grad[x_id.index()] {
                    let xdesc = forward.tensor(x_id);
                    let d_x = g.add_activation(
                        format!("{}.grad_{}", xdesc.name, g.nodes.len()),
                        xdesc.dtype,
                        xdesc.shape.clone(),
                    );
                    g.add_node(
                        OpKind::LinearBwdInput {
                            in_features: *in_features,
                            out_features: *out_features,
                            weight_dtype: *weight_dtype,
                        },
                        vec![d_y, w_id],
                        vec![d_x],
                        layer,
                        format!("{lbl}_bwd_x"),
                    );
                    accumulate_grad(&mut g, &mut grads, x_id, d_x, layer, lbl);
                }
                if needs_grad[w_id.index()] {
                    let x_ref = resolve_fwd(x_id, &mut saved_fwd_activations);
                    let wdesc = forward.tensor(w_id);
                    let grad_dtype = if wdesc.dtype.is_quantized() {
                        DType::F32
                    } else {
                        wdesc.dtype
                    };
                    let d_w = g.add_gradient(
                        format!("{}.grad", wdesc.name),
                        grad_dtype,
                        wdesc.shape.clone(),
                    );
                    g.add_node(
                        OpKind::LinearBwdWeight {
                            in_features: *in_features,
                            out_features: *out_features,
                            accumulate: false,
                        },
                        vec![d_y, x_ref],
                        vec![d_w],
                        layer,
                        format!("{lbl}_bwd_w"),
                    );
                    accumulate_grad(&mut g, &mut grads, w_id, d_w, layer, lbl);
                }
            }

            OpKind::LmHead {
                vocab_size,
                hidden_size,
                weight_dtype,
            } => {
                let x_id = fwd_node.inputs[0];
                let w_id = fwd_node.inputs[1];
                let Some(&d_y) = grads.get(&fwd_node.outputs[0]) else {
                    continue;
                };
                if needs_grad[x_id.index()] {
                    let xdesc = forward.tensor(x_id);
                    let d_x = g.add_activation(
                        format!("{}.grad_{}", xdesc.name, g.nodes.len()),
                        xdesc.dtype,
                        xdesc.shape.clone(),
                    );
                    g.add_node(
                        OpKind::LinearBwdInput {
                            in_features: *hidden_size,
                            out_features: *vocab_size,
                            weight_dtype: *weight_dtype,
                        },
                        vec![d_y, w_id],
                        vec![d_x],
                        layer,
                        format!("{lbl}_bwd_x"),
                    );
                    accumulate_grad(&mut g, &mut grads, x_id, d_x, layer, lbl);
                }
                if needs_grad[w_id.index()] {
                    let x_ref = resolve_fwd(x_id, &mut saved_fwd_activations);
                    let wdesc = forward.tensor(w_id);
                    let grad_dtype = if wdesc.dtype.is_quantized() {
                        DType::F32
                    } else {
                        wdesc.dtype
                    };
                    let d_w = g.add_gradient(
                        format!("{}.grad", wdesc.name),
                        grad_dtype,
                        wdesc.shape.clone(),
                    );
                    g.add_node(
                        OpKind::LinearBwdWeight {
                            in_features: *hidden_size,
                            out_features: *vocab_size,
                            accumulate: false,
                        },
                        vec![d_y, x_ref],
                        vec![d_w],
                        layer,
                        format!("{lbl}_bwd_w"),
                    );
                    accumulate_grad(&mut g, &mut grads, w_id, d_w, layer, lbl);
                }
            }

            OpKind::RmsNorm {
                eps,
                one_plus_weight,
            } => {
                let x_id = fwd_node.inputs[0];
                let w_id = fwd_node.inputs[1];
                let Some(&d_y) = grads.get(&fwd_node.outputs[0]) else {
                    continue;
                };
                let x_ref = resolve_fwd(x_id, &mut saved_fwd_activations);
                let xdesc = forward.tensor(x_id);
                let wdesc = forward.tensor(w_id);
                let d_x = g.add_activation(
                    format!("{}.grad_{}", xdesc.name, g.nodes.len()),
                    xdesc.dtype,
                    xdesc.shape.clone(),
                );
                let mut outs = vec![d_x];
                let d_w_opt = if needs_grad[w_id.index()] {
                    let d_w = g.add_gradient(
                        format!("{}.grad", wdesc.name),
                        wdesc.dtype,
                        wdesc.shape.clone(),
                    );
                    outs.push(d_w);
                    Some(d_w)
                } else {
                    None
                };
                g.add_node(
                    OpKind::RmsNormBwd {
                        eps: *eps,
                        one_plus_weight: *one_plus_weight,
                    },
                    vec![d_y, x_ref, w_id],
                    outs,
                    layer,
                    format!("{lbl}_bwd"),
                );
                if needs_grad[x_id.index()] {
                    accumulate_grad(&mut g, &mut grads, x_id, d_x, layer, lbl);
                }
                if let Some(d_w) = d_w_opt {
                    accumulate_grad(&mut g, &mut grads, w_id, d_w, layer, lbl);
                }
            }

            OpKind::SiluMul => {
                let gate_id = fwd_node.inputs[0];
                let up_id = fwd_node.inputs[1];
                let Some(&d_y) = grads.get(&fwd_node.outputs[0]) else {
                    continue;
                };
                let gate_ref = resolve_fwd(gate_id, &mut saved_fwd_activations);
                let up_ref = resolve_fwd(up_id, &mut saved_fwd_activations);
                let gdesc = forward.tensor(gate_id);
                let udesc = forward.tensor(up_id);
                let d_gate = g.add_activation(
                    format!("{}.grad_{}", gdesc.name, g.nodes.len()),
                    gdesc.dtype,
                    gdesc.shape.clone(),
                );
                let d_up = g.add_activation(
                    format!("{}.grad_{}", udesc.name, g.nodes.len()),
                    udesc.dtype,
                    udesc.shape.clone(),
                );
                g.add_node(
                    OpKind::SiluMulBwd,
                    vec![d_y, gate_ref, up_ref],
                    vec![d_gate, d_up],
                    layer,
                    format!("{lbl}_bwd"),
                );
                if needs_grad[gate_id.index()] {
                    accumulate_grad(&mut g, &mut grads, gate_id, d_gate, layer, lbl);
                }
                if needs_grad[up_id.index()] {
                    accumulate_grad(&mut g, &mut grads, up_id, d_up, layer, lbl);
                }
            }

            OpKind::Gelu => {
                let x_id = fwd_node.inputs[0];
                let Some(&d_y) = grads.get(&fwd_node.outputs[0]) else {
                    continue;
                };
                if needs_grad[x_id.index()] {
                    let x_ref = resolve_fwd(x_id, &mut saved_fwd_activations);
                    let xdesc = forward.tensor(x_id);
                    let d_x = g.add_activation(
                        format!("{}.grad_{}", xdesc.name, g.nodes.len()),
                        xdesc.dtype,
                        xdesc.shape.clone(),
                    );
                    g.add_node(
                        OpKind::GeluBwd,
                        vec![d_y, x_ref],
                        vec![d_x],
                        layer,
                        format!("{lbl}_bwd"),
                    );
                    accumulate_grad(&mut g, &mut grads, x_id, d_x, layer, lbl);
                }
            }

            OpKind::Add => {
                let lhs_id = fwd_node.inputs[0];
                let rhs_id = fwd_node.inputs[1];
                let Some(&d_y) = grads.get(&fwd_node.outputs[0]) else {
                    continue;
                };
                if needs_grad[lhs_id.index()] {
                    accumulate_grad(&mut g, &mut grads, lhs_id, d_y, layer, lbl);
                }
                if needs_grad[rhs_id.index()] {
                    accumulate_grad(&mut g, &mut grads, rhs_id, d_y, layer, lbl);
                }
            }

            OpKind::Mul => {
                let lhs_id = fwd_node.inputs[0];
                let rhs_id = fwd_node.inputs[1];
                let Some(&d_y) = grads.get(&fwd_node.outputs[0]) else {
                    continue;
                };
                if needs_grad[lhs_id.index()] {
                    let rhs_ref = resolve_fwd(rhs_id, &mut saved_fwd_activations);
                    let ldesc = forward.tensor(lhs_id);
                    let d_lhs = g.add_activation(
                        format!("{}.grad_{}", ldesc.name, g.nodes.len()),
                        ldesc.dtype,
                        ldesc.shape.clone(),
                    );
                    g.add_node(
                        OpKind::Mul,
                        vec![d_y, rhs_ref],
                        vec![d_lhs],
                        layer,
                        format!("{lbl}_bwd_lhs"),
                    );
                    accumulate_grad(&mut g, &mut grads, lhs_id, d_lhs, layer, lbl);
                }
                if needs_grad[rhs_id.index()] {
                    let lhs_ref = resolve_fwd(lhs_id, &mut saved_fwd_activations);
                    let rdesc = forward.tensor(rhs_id);
                    let d_rhs = g.add_activation(
                        format!("{}.grad_{}", rdesc.name, g.nodes.len()),
                        rdesc.dtype,
                        rdesc.shape.clone(),
                    );
                    g.add_node(
                        OpKind::Mul,
                        vec![d_y, lhs_ref],
                        vec![d_rhs],
                        layer,
                        format!("{lbl}_bwd_rhs"),
                    );
                    accumulate_grad(&mut g, &mut grads, rhs_id, d_rhs, layer, lbl);
                }
            }

            OpKind::Scale { factor } => {
                let x_id = fwd_node.inputs[0];
                let Some(&d_y) = grads.get(&fwd_node.outputs[0]) else {
                    continue;
                };
                if needs_grad[x_id.index()] {
                    let xdesc = forward.tensor(x_id);
                    let d_x = g.add_activation(
                        format!("{}.grad_{}", xdesc.name, g.nodes.len()),
                        xdesc.dtype,
                        xdesc.shape.clone(),
                    );
                    g.add_node(
                        OpKind::Scale { factor: *factor },
                        vec![d_y],
                        vec![d_x],
                        layer,
                        format!("{lbl}_bwd"),
                    );
                    accumulate_grad(&mut g, &mut grads, x_id, d_x, layer, lbl);
                }
            }

            OpKind::Rope {
                head_dim,
                rope_theta,
                partial_rotary_dim,
                mrope,
            } => {
                let q_id = fwd_node.inputs[0];
                let k_id = fwd_node.inputs[1];
                let dq_opt = grads.get(&fwd_node.outputs[0]).copied();
                let dk_opt = grads.get(&fwd_node.outputs[1]).copied();
                if let (Some(d_q), Some(d_k)) = (dq_opt, dk_opt) {
                    let qdesc = forward.tensor(q_id);
                    let kdesc = forward.tensor(k_id);
                    let dq_in = g.add_activation(
                        format!("{}.grad_{}", qdesc.name, g.nodes.len()),
                        qdesc.dtype,
                        qdesc.shape.clone(),
                    );
                    let dk_in = g.add_activation(
                        format!("{}.grad_{}", kdesc.name, g.nodes.len()),
                        kdesc.dtype,
                        kdesc.shape.clone(),
                    );
                    g.add_node(
                        OpKind::RopeBwd {
                            head_dim: *head_dim,
                            rope_theta: *rope_theta,
                            partial_rotary_dim: *partial_rotary_dim,
                            mrope: *mrope,
                        },
                        vec![d_q, d_k],
                        vec![dq_in, dk_in],
                        layer,
                        format!("{lbl}_bwd"),
                    );
                    if needs_grad[q_id.index()] {
                        accumulate_grad(&mut g, &mut grads, q_id, dq_in, layer, lbl);
                    }
                    if needs_grad[k_id.index()] {
                        accumulate_grad(&mut g, &mut grads, k_id, dk_in, layer, lbl);
                    }
                }
            }

            OpKind::Sdpa {
                num_q_heads,
                num_kv_heads,
                head_dim,
                causal,
                sliding_window,
                ..
            } => {
                let q_id = fwd_node.inputs[0];
                let k_id = fwd_node.inputs[1];
                let v_id = fwd_node.inputs[2];
                let out_id = fwd_node.outputs[0];
                let Some(&d_out) = grads.get(&out_id) else {
                    continue;
                };
                let q_ref = resolve_fwd(q_id, &mut saved_fwd_activations);
                let k_ref = resolve_fwd(k_id, &mut saved_fwd_activations);
                let v_ref = resolve_fwd(v_id, &mut saved_fwd_activations);
                let out_ref = resolve_fwd(out_id, &mut saved_fwd_activations);
                let qdesc = forward.tensor(q_id);
                let kdesc = forward.tensor(k_id);
                let vdesc = forward.tensor(v_id);
                let d_q = g.add_activation(
                    format!("{}.grad_{}", qdesc.name, g.nodes.len()),
                    qdesc.dtype,
                    qdesc.shape.clone(),
                );
                let d_k = g.add_activation(
                    format!("{}.grad_{}", kdesc.name, g.nodes.len()),
                    kdesc.dtype,
                    kdesc.shape.clone(),
                );
                let d_v = g.add_activation(
                    format!("{}.grad_{}", vdesc.name, g.nodes.len()),
                    vdesc.dtype,
                    vdesc.shape.clone(),
                );
                g.add_node(
                    OpKind::SdpaBwd {
                        num_q_heads: *num_q_heads,
                        num_kv_heads: *num_kv_heads,
                        head_dim: *head_dim,
                        causal: *causal,
                        sliding_window: *sliding_window,
                    },
                    vec![d_out, q_ref, k_ref, v_ref, out_ref],
                    vec![d_q, d_k, d_v],
                    layer,
                    format!("{lbl}_bwd"),
                );
                if needs_grad[q_id.index()] {
                    accumulate_grad(&mut g, &mut grads, q_id, d_q, layer, lbl);
                }
                if needs_grad[k_id.index()] {
                    accumulate_grad(&mut g, &mut grads, k_id, d_k, layer, lbl);
                }
                if needs_grad[v_id.index()] {
                    accumulate_grad(&mut g, &mut grads, v_id, d_v, layer, lbl);
                }
            }

            OpKind::Embed {
                vocab_size,
                hidden_size,
            } => {
                let tok_id = fwd_node.inputs[0];
                let w_id = fwd_node.inputs[1];
                let Some(&d_h) = grads.get(&fwd_node.outputs[0]) else {
                    continue;
                };
                if needs_grad[w_id.index()] {
                    let wdesc = forward.tensor(w_id);
                    let d_w = g.add_gradient(
                        format!("{}.grad", wdesc.name),
                        wdesc.dtype,
                        wdesc.shape.clone(),
                    );
                    g.add_node(
                        OpKind::EmbedBwd {
                            vocab_size: *vocab_size,
                            hidden_size: *hidden_size,
                        },
                        vec![d_h, tok_id],
                        vec![d_w],
                        layer,
                        format!("{lbl}_bwd"),
                    );
                    accumulate_grad(&mut g, &mut grads, w_id, d_w, layer, lbl);
                }
            }

            OpKind::CastQuant { .. } | OpKind::AsyncCopy { .. } | OpKind::Prefetch { .. } => {
                let x_id = fwd_node.inputs[0];
                if let Some(&d_y) = grads.get(&fwd_node.outputs[0])
                    && needs_grad[x_id.index()]
                {
                    accumulate_grad(&mut g, &mut grads, x_id, d_y, layer, lbl);
                }
            }

            other => {
                bail!(
                    "autodiff does not yet have a backward VJP rule for op {} (node {lbl}); \
                     freeze upstream parameters or supply a custom VJP",
                    other.canonical_name()
                );
            }
        }
    }

    ensure!(
        loss_seeded,
        "loss tensor {loss_tensor} ({}) was not produced by any node in forward graph",
        forward.tensor(loss_tensor).name
    );

    // Promote retained forward activations to BufferKind::SavedActivation so MemoryPlan reports them.
    for tid in saved_fwd_activations {
        if g.tensors[tid.index()].kind == BufferKind::Activation {
            g.tensors[tid.index()].kind = BufferKind::SavedActivation;
        }
    }

    // 3. Collect trainable parameter gradients, optionally clip, and emit optimizer step nodes.
    let mut param_grads: BTreeMap<String, TensorId> = BTreeMap::new();
    let mut updated_params: BTreeMap<String, TensorId> = BTreeMap::new();
    let mut optimizer_states: BTreeMap<String, Vec<TensorId>> = BTreeMap::new();

    for desc in &forward.tensors {
        if desc.kind != BufferKind::Weight || !desc.requires_grad {
            continue;
        }
        let Some(&raw_grad_id) = grads.get(&desc.id) else {
            continue;
        };
        let key = desc.weight_key.clone().unwrap_or_else(|| desc.name.clone());

        // Ensure final parameter gradient carries BufferKind::Gradient.
        if g.tensors[raw_grad_id.index()].kind == BufferKind::Activation {
            g.tensors[raw_grad_id.index()].kind = BufferKind::Gradient;
        }

        let grad_id = if let Some(max_norm) = cfg.grad_clip_norm {
            let clipped = g.add_gradient(
                format!("{}.grad_clipped", desc.name),
                g.tensor(raw_grad_id).dtype,
                desc.shape.clone(),
            );
            g.add_node(
                OpKind::GradClipNorm { max_norm },
                vec![raw_grad_id],
                vec![clipped],
                None,
                format!("{}_grad_clip", desc.name),
            );
            clipped
        } else {
            raw_grad_id
        };

        param_grads.insert(key.clone(), grad_id);
        if cfg.export_gradients || matches!(cfg.optimizer, OptimizerKind::None) {
            g.mark_output(grad_id);
        }

        match cfg.optimizer {
            OptimizerKind::None => {}
            OptimizerKind::AdamW {
                lr,
                beta1,
                beta2,
                eps,
                weight_decay,
                step,
                state_dtype,
            } => {
                let m_id = g.add_optimizer_state(
                    format!("{}.adam_m", desc.name),
                    state_dtype,
                    desc.shape.clone(),
                    opt_state_tier,
                );
                let v_id = g.add_optimizer_state(
                    format!("{}.adam_v", desc.name),
                    state_dtype,
                    desc.shape.clone(),
                    opt_state_tier,
                );
                let p_out = g.add_tensor(
                    format!("{}.updated", desc.name),
                    desc.dtype,
                    desc.shape.clone(),
                    BufferKind::Output,
                    desc.weight_key.clone(),
                    desc.align,
                );
                g.add_node(
                    OpKind::AdamWStep {
                        lr,
                        beta1,
                        beta2,
                        eps,
                        weight_decay,
                        step,
                    },
                    vec![desc.id, grad_id, m_id, v_id],
                    vec![p_out, m_id, v_id],
                    None,
                    format!("{}_adamw", desc.name),
                );
                g.mark_output(p_out);
                updated_params.insert(key.clone(), p_out);
                optimizer_states.insert(key, vec![m_id, v_id]);
            }
            OptimizerKind::Sgd {
                lr,
                momentum,
                weight_decay,
            } => {
                let p_out = g.add_tensor(
                    format!("{}.updated", desc.name),
                    desc.dtype,
                    desc.shape.clone(),
                    BufferKind::Output,
                    desc.weight_key.clone(),
                    desc.align,
                );
                let mut inputs = vec![desc.id, grad_id];
                let mut outputs = vec![p_out];
                if momentum > 0.0 {
                    let vel_id = g.add_optimizer_state(
                        format!("{}.sgd_v", desc.name),
                        DType::F32,
                        desc.shape.clone(),
                        opt_state_tier,
                    );
                    inputs.push(vel_id);
                    outputs.push(vel_id);
                    optimizer_states.insert(key.clone(), vec![vel_id]);
                }
                g.add_node(
                    OpKind::SgdStep {
                        lr,
                        momentum,
                        weight_decay,
                    },
                    inputs,
                    outputs,
                    None,
                    format!("{}_sgd", desc.name),
                );
                g.mark_output(p_out);
                updated_params.insert(key, p_out);
            }
        }
    }

    g.validate()
        .context("generated training graph failed SSA/topological validation")?;
    let memory_plan = plan_memory(&g, cfg.batch, cfg.seq_len, 0)
        .context("failed to plan memory for training graph")?;

    Ok(TrainingGraphResult {
        graph: g,
        memory_plan,
        loss_tensor,
        param_grads,
        updated_params,
        optimizer_states,
        recomputed_spans,
        optimizer_state_tier: opt_state_tier,
        trainable_param_count,
        frozen_param_count,
        trainable_param_elems,
        frozen_param_elems,
    })
}

/// Convenience helper: creates a scalar `[1]` F32 shape for loss tensors.
#[must_use]
pub fn scalar_loss_shape() -> Shape {
    Shape(vec![Dim::Const(1)])
}
