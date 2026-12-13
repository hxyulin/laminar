//! Backend execution contract ([`GraphBackend`]) and reference CPU `f32` interpreter
//! ([`ReferenceCpuBackend`]).
//!
//! Future backends (`siphon-metal`, `siphon-cpu`, `siphon-vulkan`, `siphon-cuda`) implement
//! [`GraphBackend`] against a [`ModelGraph`] and its static [`MemoryPlan`].
//! [`ReferenceCpuBackend`] executes directly on the planned shared activation arena buffer,
//! validating both numerical equivalence across fusion passes and arena zero-aliasing at runtime.

use std::{
    collections::{BTreeMap, HashMap},
    sync::Arc,
};

use anyhow::{Context as _, bail, ensure};

use super::{
    ir::{BufferKind, CustomAttr, ModelGraph, OpKind, PointwiseOp, ReduceOp, TensorId},
    lowering::BackendCaps,
    planner::MemoryPlan,
};

/// Callback type for user-registered [`OpKind::Custom`] CPU reference execution.
pub type CustomCpuFn = Arc<
    dyn Fn(&[Vec<f32>], &BTreeMap<String, CustomAttr>) -> anyhow::Result<Vec<Vec<f32>>>
        + Send
        + Sync,
>;

/// Host-side typed tensor payload passed into or returned from a [`GraphBackend`].
#[derive(Debug, Clone, PartialEq)]
pub enum TensorData {
    /// 32-bit floating point elements.
    F32(Vec<f32>),
    /// Unsigned 32-bit integer elements (e.g. token IDs, MoE expert indices).
    U32(Vec<u32>),
    /// Signed 32-bit integer elements (e.g. position IDs).
    I32(Vec<i32>),
}

impl TensorData {
    /// Borrows the underlying `f32` slice, or returns an error if the variant differs.
    pub fn as_f32(&self) -> anyhow::Result<&[f32]> {
        match self {
            Self::F32(v) => Ok(v),
            _ => bail!("expected TensorData::F32, got different variant"),
        }
    }

    /// Borrows the underlying `u32` slice, or returns an error if the variant differs.
    pub fn as_u32(&self) -> anyhow::Result<&[u32]> {
        match self {
            Self::U32(v) => Ok(v),
            _ => bail!("expected TensorData::U32, got different variant"),
        }
    }
}

/// Inputs and parameter weights supplied to [`GraphBackend::execute`].
#[derive(Debug, Clone, Default)]
pub struct GraphInputs {
    /// Concrete batch size `B` (must match [`MemoryPlan::batch`]).
    pub batch: usize,
    /// Concrete sequence length `S` (must match [`MemoryPlan::seq_len`]).
    pub seq_len: usize,
    /// Graph-level input tensor payloads keyed by [`TensorId`].
    pub tensors: HashMap<TensorId, TensorData>,
    /// Parameter weights keyed by `weight_key` (or tensor `name` fallback), stored as `f32`.
    pub weights: HashMap<String, Vec<f32>>,
    /// Persistent optimizer state buffers keyed by tensor `name` (defaults to zeros if absent).
    pub optimizer_states: HashMap<String, Vec<f32>>,
}

/// Outputs produced by [`GraphBackend::execute`].
#[derive(Debug, Clone, Default)]
pub struct GraphOutputs {
    /// Materialized graph output tensors keyed by [`TensorId`].
    pub tensors: HashMap<TensorId, TensorData>,
}

/// Execution backend contract for lowered [`ModelGraph`]s.
pub trait GraphBackend {
    /// Human-readable backend identifier (e.g. `"reference-cpu"`, `"metal"`, `"cuda-sm120"`).
    fn name(&self) -> &'static str;

    /// Fusion and hardware placement capabilities advertised by this backend.
    fn caps(&self) -> BackendCaps;

    /// Executes `graph` using `plan`'s static activation arena layout on `inputs`.
    fn execute(
        &mut self,
        graph: &ModelGraph,
        plan: &MemoryPlan,
        inputs: &GraphInputs,
    ) -> anyhow::Result<GraphOutputs>;
}

/// Pure-Rust `f32` reference graph interpreter executing directly on [`MemoryPlan::arena`].
#[derive(Clone)]
pub struct ReferenceCpuBackend {
    caps: BackendCaps,
    custom_ops: HashMap<String, CustomCpuFn>,
}

impl std::fmt::Debug for ReferenceCpuBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ReferenceCpuBackend")
            .field("caps", &self.caps)
            .field("custom_ops", &self.custom_ops.keys().collect::<Vec<_>>())
            .finish()
    }
}

impl Default for ReferenceCpuBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl ReferenceCpuBackend {
    /// Creates a reference CPU backend advertising full fusion support so both unfused and
    /// fused graphs can be executed and numerically compared.
    #[must_use]
    pub fn new() -> Self {
        Self {
            caps: BackendCaps::cpu_simd(),
            custom_ops: HashMap::new(),
        }
    }

    /// Creates a reference CPU backend with custom [`BackendCaps`].
    #[must_use]
    pub fn with_caps(caps: BackendCaps) -> Self {
        Self {
            caps,
            custom_ops: HashMap::new(),
        }
    }

    /// Registers a CPU reference evaluator for [`OpKind::Custom`] with operator `name`.
    pub fn register_custom_op<F>(&mut self, name: impl Into<String>, f: F)
    where
        F: Fn(&[Vec<f32>], &BTreeMap<String, CustomAttr>) -> anyhow::Result<Vec<Vec<f32>>>
            + Send
            + Sync
            + 'static,
    {
        self.custom_ops.insert(name.into(), Arc::new(f));
    }
}

impl GraphBackend for ReferenceCpuBackend {
    fn name(&self) -> &'static str {
        "reference-cpu-f32"
    }

    fn caps(&self) -> BackendCaps {
        self.caps
    }

    #[expect(
        clippy::too_many_lines,
        clippy::similar_names,
        clippy::many_single_char_names,
        reason = "reference interpreter dispatch over canonical, fused, and training graph operators with standard ML variable names"
    )]
    fn execute(
        &mut self,
        graph: &ModelGraph,
        plan: &MemoryPlan,
        inputs: &GraphInputs,
    ) -> anyhow::Result<GraphOutputs> {
        graph.validate()?;
        plan.verify_no_overlap()?;
        ensure!(
            inputs.batch == plan.batch && inputs.seq_len == plan.seq_len,
            "input dims ({}, {}) do not match memory plan ({}, {})",
            inputs.batch,
            inputs.seq_len,
            plan.batch,
            plan.seq_len
        );

        let rows = inputs.batch * inputs.seq_len;
        let mut arena = vec![0u8; plan.arena_bytes];
        let mut side_f32: HashMap<TensorId, Vec<f32>> = HashMap::new();

        for node in &graph.nodes {
            match &node.op {
                OpKind::Embed {
                    vocab_size,
                    hidden_size,
                } => {
                    let tokens = read_u32(graph, plan, inputs, &arena, node.inputs[0])?;
                    let w = read_f32(graph, plan, inputs, &arena, &side_f32, node.inputs[1])?;
                    ensure!(
                        w.len() == vocab_size * hidden_size,
                        "embed weight len {} != {}*{}",
                        w.len(),
                        vocab_size,
                        hidden_size
                    );
                    let mut out = vec![0.0_f32; tokens.len() * hidden_size];
                    for (r, &tok) in tokens.iter().enumerate() {
                        let t = tok as usize;
                        ensure!(t < *vocab_size, "token id {t} >= vocab_size {vocab_size}");
                        out[r * hidden_size..(r + 1) * hidden_size]
                            .copy_from_slice(&w[t * hidden_size..(t + 1) * hidden_size]);
                    }
                    write_f32(
                        graph,
                        plan,
                        &mut arena,
                        &mut side_f32,
                        node.outputs[0],
                        &out,
                    )?;
                }

                OpKind::RmsNorm {
                    eps,
                    one_plus_weight,
                }
                | OpKind::FusedRmsNormQuant {
                    eps,
                    one_plus_weight,
                    ..
                } => {
                    let x = read_f32(graph, plan, inputs, &arena, &side_f32, node.inputs[0])?;
                    let w = read_f32(graph, plan, inputs, &arena, &side_f32, node.inputs[1])?;
                    let out = rms_norm_rows(&x, &w, rows, *eps, *one_plus_weight)?;
                    write_f32(
                        graph,
                        plan,
                        &mut arena,
                        &mut side_f32,
                        node.outputs[0],
                        &out,
                    )?;
                }

                OpKind::Linear {
                    in_features,
                    out_features,
                    has_bias,
                    ..
                } => {
                    let x = read_f32(graph, plan, inputs, &arena, &side_f32, node.inputs[0])?;
                    let w = read_f32(graph, plan, inputs, &arena, &side_f32, node.inputs[1])?;
                    let bias = if *has_bias {
                        Some(read_f32(
                            graph,
                            plan,
                            inputs,
                            &arena,
                            &side_f32,
                            node.inputs[2],
                        )?)
                    } else {
                        None
                    };
                    let out =
                        linear_rows(&x, &w, bias.as_deref(), rows, *in_features, *out_features)?;
                    write_f32(
                        graph,
                        plan,
                        &mut arena,
                        &mut side_f32,
                        node.outputs[0],
                        &out,
                    )?;
                }

                OpKind::Rope {
                    head_dim,
                    rope_theta,
                    partial_rotary_dim,
                    ..
                } => {
                    let q = read_f32(graph, plan, inputs, &arena, &side_f32, node.inputs[0])?;
                    let k = read_f32(graph, plan, inputs, &arena, &side_f32, node.inputs[1])?;
                    let rot_dim = partial_rotary_dim.unwrap_or(*head_dim);
                    let q_rot = apply_rope(
                        &q,
                        inputs.batch,
                        inputs.seq_len,
                        *head_dim,
                        rot_dim,
                        *rope_theta,
                    )?;
                    let k_rot = apply_rope(
                        &k,
                        inputs.batch,
                        inputs.seq_len,
                        *head_dim,
                        rot_dim,
                        *rope_theta,
                    )?;
                    write_f32(
                        graph,
                        plan,
                        &mut arena,
                        &mut side_f32,
                        node.outputs[0],
                        &q_rot,
                    )?;
                    write_f32(
                        graph,
                        plan,
                        &mut arena,
                        &mut side_f32,
                        node.outputs[1],
                        &k_rot,
                    )?;
                }

                OpKind::Sdpa {
                    num_q_heads,
                    num_kv_heads,
                    head_dim,
                    causal,
                    sliding_window,
                    varlen,
                    ..
                } => {
                    let q = read_f32(graph, plan, inputs, &arena, &side_f32, node.inputs[0])?;
                    let k = read_f32(graph, plan, inputs, &arena, &side_f32, node.inputs[1])?;
                    let v = read_f32(graph, plan, inputs, &arena, &side_f32, node.inputs[2])?;
                    let out = if *varlen && node.inputs.len() >= 5 {
                        let cu = read_u32(graph, plan, inputs, &arena, node.inputs[4])?;
                        sdpa_varlen_f32(
                            &q,
                            &k,
                            &v,
                            &cu,
                            *num_q_heads,
                            *num_kv_heads,
                            *head_dim,
                            *causal,
                            *sliding_window,
                        )?
                    } else {
                        sdpa_f32(
                            &q,
                            &k,
                            &v,
                            inputs.batch,
                            inputs.seq_len,
                            *num_q_heads,
                            *num_kv_heads,
                            *head_dim,
                            *causal,
                            *sliding_window,
                        )?
                    };
                    write_f32(
                        graph,
                        plan,
                        &mut arena,
                        &mut side_f32,
                        node.outputs[0],
                        &out,
                    )?;
                }

                OpKind::SiluMul => {
                    let gate = read_f32(graph, plan, inputs, &arena, &side_f32, node.inputs[0])?;
                    let up = read_f32(graph, plan, inputs, &arena, &side_f32, node.inputs[1])?;
                    ensure!(gate.len() == up.len(), "SiluMul shape mismatch");
                    let out: Vec<f32> = gate.iter().zip(&up).map(|(&g, &u)| silu(g) * u).collect();
                    write_f32(
                        graph,
                        plan,
                        &mut arena,
                        &mut side_f32,
                        node.outputs[0],
                        &out,
                    )?;
                }

                OpKind::Gelu => {
                    let x = read_f32(graph, plan, inputs, &arena, &side_f32, node.inputs[0])?;
                    let out: Vec<f32> = x.iter().map(|&v| gelu_tanh(v)).collect();
                    write_f32(
                        graph,
                        plan,
                        &mut arena,
                        &mut side_f32,
                        node.outputs[0],
                        &out,
                    )?;
                }

                OpKind::Add => {
                    let lhs = read_f32(graph, plan, inputs, &arena, &side_f32, node.inputs[0])?;
                    let rhs = read_f32(graph, plan, inputs, &arena, &side_f32, node.inputs[1])?;
                    ensure!(lhs.len() == rhs.len(), "Add shape mismatch");
                    let out: Vec<f32> = lhs.iter().zip(&rhs).map(|(&a, &b)| a + b).collect();
                    write_f32(
                        graph,
                        plan,
                        &mut arena,
                        &mut side_f32,
                        node.outputs[0],
                        &out,
                    )?;
                }

                OpKind::Mul => {
                    let lhs = read_f32(graph, plan, inputs, &arena, &side_f32, node.inputs[0])?;
                    let rhs = read_f32(graph, plan, inputs, &arena, &side_f32, node.inputs[1])?;
                    ensure!(lhs.len() == rhs.len(), "Mul shape mismatch");
                    let out: Vec<f32> = lhs.iter().zip(&rhs).map(|(&a, &b)| a * b).collect();
                    write_f32(
                        graph,
                        plan,
                        &mut arena,
                        &mut side_f32,
                        node.outputs[0],
                        &out,
                    )?;
                }

                OpKind::CastQuant { .. } | OpKind::AsyncCopy { .. } => {
                    let x = read_f32(graph, plan, inputs, &arena, &side_f32, node.inputs[0])?;
                    write_f32(graph, plan, &mut arena, &mut side_f32, node.outputs[0], &x)?;
                }

                OpKind::MoeRoute {
                    num_experts,
                    top_k,
                    norm_topk_prob,
                }
                | OpKind::FusedRouterTopK {
                    num_experts,
                    top_k,
                    norm_topk_prob,
                } => {
                    let x = read_f32(graph, plan, inputs, &arena, &side_f32, node.inputs[0])?;
                    let w = read_f32(graph, plan, inputs, &arena, &side_f32, node.inputs[1])?;
                    let hidden = x.len() / rows;
                    let logits = linear_rows(&x, &w, None, rows, hidden, *num_experts)?;
                    let (indices, weights) =
                        moe_route_rows(&logits, rows, *num_experts, *top_k, *norm_topk_prob)?;
                    write_u32(plan, &mut arena, node.outputs[0], &indices)?;
                    write_f32(
                        graph,
                        plan,
                        &mut arena,
                        &mut side_f32,
                        node.outputs[1],
                        &weights,
                    )?;
                }

                OpKind::MoeExpertFfn {
                    num_experts,
                    top_k,
                    hidden_size,
                    intermediate_size,
                    ..
                } => {
                    let x = read_f32(graph, plan, inputs, &arena, &side_f32, node.inputs[0])?;
                    let indices = read_u32(graph, plan, inputs, &arena, node.inputs[1])?;
                    let weights = read_f32(graph, plan, inputs, &arena, &side_f32, node.inputs[2])?;
                    let experts_w =
                        read_f32(graph, plan, inputs, &arena, &side_f32, node.inputs[3])?;
                    let out = moe_expert_ffn_rows(
                        &x,
                        &indices,
                        &weights,
                        &experts_w,
                        rows,
                        *num_experts,
                        *top_k,
                        *hidden_size,
                        *intermediate_size,
                    )?;
                    write_f32(
                        graph,
                        plan,
                        &mut arena,
                        &mut side_f32,
                        node.outputs[0],
                        &out,
                    )?;
                }

                OpKind::LmHead {
                    vocab_size,
                    hidden_size,
                    ..
                } => {
                    let x = read_f32(graph, plan, inputs, &arena, &side_f32, node.inputs[0])?;
                    let w = read_f32(graph, plan, inputs, &arena, &side_f32, node.inputs[1])?;
                    let out = linear_rows(&x, &w, None, rows, *hidden_size, *vocab_size)?;
                    write_f32(
                        graph,
                        plan,
                        &mut arena,
                        &mut side_f32,
                        node.outputs[0],
                        &out,
                    )?;
                }

                OpKind::Sample => {
                    let logits = read_f32(graph, plan, inputs, &arena, &side_f32, node.inputs[0])?;
                    let vocab = logits.len() / rows;
                    let mut toks = Vec::with_capacity(rows);
                    for r in 0..rows {
                        let row = &logits[r * vocab..(r + 1) * vocab];
                        let best = row
                            .iter()
                            .enumerate()
                            .max_by(|(_, a), (_, b)| a.total_cmp(b))
                            .map_or(0, |(idx, _)| idx);
                        toks.push(u32::try_from(best).expect("vocab index fits u32"));
                    }
                    write_u32(plan, &mut arena, node.outputs[0], &toks)?;
                }

                OpKind::FusedAddRmsNorm {
                    eps,
                    one_plus_weight,
                } => {
                    let lhs = read_f32(graph, plan, inputs, &arena, &side_f32, node.inputs[0])?;
                    let rhs = read_f32(graph, plan, inputs, &arena, &side_f32, node.inputs[1])?;
                    let w = read_f32(graph, plan, inputs, &arena, &side_f32, node.inputs[2])?;
                    ensure!(lhs.len() == rhs.len(), "FusedAddRmsNorm shape mismatch");
                    let sum: Vec<f32> = lhs.iter().zip(&rhs).map(|(&a, &b)| a + b).collect();
                    let out = rms_norm_rows(&sum, &w, rows, *eps, *one_plus_weight)?;
                    write_f32(
                        graph,
                        plan,
                        &mut arena,
                        &mut side_f32,
                        node.outputs[0],
                        &out,
                    )?;
                    if let Some(&res_out) = node.outputs.get(1) {
                        write_f32(graph, plan, &mut arena, &mut side_f32, res_out, &sum)?;
                    }
                }

                OpKind::FusedHorizontalLinear {
                    in_features,
                    out_splits,
                    ..
                } => {
                    ensure!(
                        node.inputs.len() == out_splits.len() + 1
                            && node.outputs.len() == out_splits.len(),
                        "FusedHorizontalLinear arity mismatch: {} weights / {} outputs for {} splits",
                        node.inputs.len().saturating_sub(1),
                        node.outputs.len(),
                        out_splits.len()
                    );
                    let x = read_f32(graph, plan, inputs, &arena, &side_f32, node.inputs[0])?;
                    for (i, &out_features) in out_splits.iter().enumerate() {
                        let w =
                            read_f32(graph, plan, inputs, &arena, &side_f32, node.inputs[i + 1])?;
                        let out = linear_rows(&x, &w, None, rows, *in_features, out_features)?;
                        write_f32(
                            graph,
                            plan,
                            &mut arena,
                            &mut side_f32,
                            node.outputs[i],
                            &out,
                        )?;
                    }
                }

                OpKind::Conv1d {
                    channels,
                    kernel_size,
                    ..
                } => {
                    let x = read_f32(graph, plan, inputs, &arena, &side_f32, node.inputs[0])?;
                    let w = read_f32(graph, plan, inputs, &arena, &side_f32, node.inputs[1])?;
                    let out = causal_conv1d_rows(&x, &w, rows, *channels, *kernel_size)?;
                    write_f32(
                        graph,
                        plan,
                        &mut arena,
                        &mut side_f32,
                        node.outputs[0],
                        &out,
                    )?;
                }

                OpKind::GdnRecurrent {
                    num_key_heads,
                    num_value_heads,
                    head_dim,
                    ..
                } => {
                    let qkv = read_f32(graph, plan, inputs, &arena, &side_f32, node.inputs[0])?;
                    let ab = node
                        .inputs
                        .get(2)
                        .map(|&id| read_f32(graph, plan, inputs, &arena, &side_f32, id))
                        .transpose()?;
                    let out = gdn_recurrent_rows(
                        &qkv,
                        ab.as_deref(),
                        rows,
                        *num_key_heads,
                        *num_value_heads,
                        *head_dim,
                    )?;
                    write_f32(
                        graph,
                        plan,
                        &mut arena,
                        &mut side_f32,
                        node.outputs[0],
                        &out,
                    )?;
                }

                OpKind::FusedConv1dGdn {
                    channels,
                    kernel_size,
                    num_key_heads,
                    num_value_heads,
                    head_dim,
                    ..
                } => {
                    let qkvz = read_f32(graph, plan, inputs, &arena, &side_f32, node.inputs[0])?;
                    let conv_w = read_f32(graph, plan, inputs, &arena, &side_f32, node.inputs[1])?;
                    let ab = node
                        .inputs
                        .get(4)
                        .map(|&id| read_f32(graph, plan, inputs, &arena, &side_f32, id))
                        .transpose()?;
                    let conv_out =
                        causal_conv1d_rows(&qkvz, &conv_w, rows, *channels, *kernel_size)?;
                    let out = gdn_recurrent_rows(
                        &conv_out,
                        ab.as_deref(),
                        rows,
                        *num_key_heads,
                        *num_value_heads,
                        *head_dim,
                    )?;
                    write_f32(
                        graph,
                        plan,
                        &mut arena,
                        &mut side_f32,
                        node.outputs[0],
                        &out,
                    )?;
                }

                OpKind::FusedGateUpSilu {
                    in_features,
                    intermediate_size,
                    ..
                } => {
                    let x = read_f32(graph, plan, inputs, &arena, &side_f32, node.inputs[0])?;
                    let gate_w = read_f32(graph, plan, inputs, &arena, &side_f32, node.inputs[1])?;
                    let up_w = read_f32(graph, plan, inputs, &arena, &side_f32, node.inputs[2])?;
                    let gate =
                        linear_rows(&x, &gate_w, None, rows, *in_features, *intermediate_size)?;
                    let up = linear_rows(&x, &up_w, None, rows, *in_features, *intermediate_size)?;
                    let out: Vec<f32> = gate.iter().zip(&up).map(|(&g, &u)| silu(g) * u).collect();
                    write_f32(
                        graph,
                        plan,
                        &mut arena,
                        &mut side_f32,
                        node.outputs[0],
                        &out,
                    )?;
                }

                OpKind::FusedLinearAdd {
                    in_features,
                    out_features,
                    ..
                } => {
                    let x = read_f32(graph, plan, inputs, &arena, &side_f32, node.inputs[0])?;
                    let w = read_f32(graph, plan, inputs, &arena, &side_f32, node.inputs[1])?;
                    let res = read_f32(graph, plan, inputs, &arena, &side_f32, node.inputs[2])?;
                    let mut out = linear_rows(&x, &w, None, rows, *in_features, *out_features)?;
                    ensure!(out.len() == res.len(), "FusedLinearAdd residual mismatch");
                    for (o, &r) in out.iter_mut().zip(&res) {
                        *o += r;
                    }
                    write_f32(
                        graph,
                        plan,
                        &mut arena,
                        &mut side_f32,
                        node.outputs[0],
                        &out,
                    )?;
                }

                OpKind::Prefetch { .. } => {
                    if let (Some(&in_id), Some(&out_id)) =
                        (node.inputs.first(), node.outputs.first())
                    {
                        let x = read_f32(graph, plan, inputs, &arena, &side_f32, in_id)?;
                        write_f32(graph, plan, &mut arena, &mut side_f32, out_id, &x)?;
                    }
                }

                OpKind::WarpReduce { op } => {
                    let x = read_f32(graph, plan, inputs, &arena, &side_f32, node.inputs[0])?;
                    ensure!(
                        rows > 0 && x.len().is_multiple_of(rows),
                        "WarpReduce input length {} not divisible by rows {rows}",
                        x.len()
                    );
                    let cols = x.len() / rows;
                    ensure!(cols > 0, "WarpReduce requires non-empty inner dimension");
                    match op {
                        ReduceOp::Sum => {
                            let out: Vec<f32> = (0..rows)
                                .map(|r| x[r * cols..(r + 1) * cols].iter().sum())
                                .collect();
                            write_f32(
                                graph,
                                plan,
                                &mut arena,
                                &mut side_f32,
                                node.outputs[0],
                                &out,
                            )?;
                        }
                        ReduceOp::Mean => {
                            let inv = 1.0 / (cols as f32);
                            let out: Vec<f32> = (0..rows)
                                .map(|r| x[r * cols..(r + 1) * cols].iter().sum::<f32>() * inv)
                                .collect();
                            write_f32(
                                graph,
                                plan,
                                &mut arena,
                                &mut side_f32,
                                node.outputs[0],
                                &out,
                            )?;
                        }
                        ReduceOp::Max => {
                            let out: Vec<f32> = (0..rows)
                                .map(|r| {
                                    x[r * cols..(r + 1) * cols]
                                        .iter()
                                        .copied()
                                        .fold(f32::NEG_INFINITY, f32::max)
                                })
                                .collect();
                            write_f32(
                                graph,
                                plan,
                                &mut arena,
                                &mut side_f32,
                                node.outputs[0],
                                &out,
                            )?;
                        }
                        ReduceOp::Min => {
                            let out: Vec<f32> = (0..rows)
                                .map(|r| {
                                    x[r * cols..(r + 1) * cols]
                                        .iter()
                                        .copied()
                                        .fold(f32::INFINITY, f32::min)
                                })
                                .collect();
                            write_f32(
                                graph,
                                plan,
                                &mut arena,
                                &mut side_f32,
                                node.outputs[0],
                                &out,
                            )?;
                        }
                        ReduceOp::ArgMax => {
                            let out: Vec<u32> = (0..rows)
                                .map(|r| {
                                    let best = x[r * cols..(r + 1) * cols]
                                        .iter()
                                        .enumerate()
                                        .max_by(|(_, a), (_, b)| a.total_cmp(b))
                                        .map_or(0, |(idx, _)| idx);
                                    u32::try_from(best).expect("reduce index fits u32")
                                })
                                .collect();
                            write_u32(plan, &mut arena, node.outputs[0], &out)?;
                        }
                    }
                }

                OpKind::Scale { factor } => {
                    let x = read_f32(graph, plan, inputs, &arena, &side_f32, node.inputs[0])?;
                    let out: Vec<f32> = x.iter().map(|&v| v * *factor).collect();
                    write_f32(
                        graph,
                        plan,
                        &mut arena,
                        &mut side_f32,
                        node.outputs[0],
                        &out,
                    )?;
                }

                OpKind::CrossEntropyLoss {
                    vocab_size,
                    ignore_index,
                } => {
                    let logits = read_f32(graph, plan, inputs, &arena, &side_f32, node.inputs[0])?;
                    let targets = read_u32(graph, plan, inputs, &arena, node.inputs[1])?;
                    let loss =
                        cross_entropy_loss_f32(&logits, &targets, *vocab_size, *ignore_index)?;
                    write_f32(
                        graph,
                        plan,
                        &mut arena,
                        &mut side_f32,
                        node.outputs[0],
                        &[loss],
                    )?;
                }

                OpKind::LinearBwdInput {
                    in_features,
                    out_features,
                    ..
                } => {
                    let d_y = read_f32(graph, plan, inputs, &arena, &side_f32, node.inputs[0])?;
                    let w = read_f32(graph, plan, inputs, &arena, &side_f32, node.inputs[1])?;
                    let d_x = linear_bwd_input(&d_y, &w, rows, *in_features, *out_features)?;
                    write_f32(
                        graph,
                        plan,
                        &mut arena,
                        &mut side_f32,
                        node.outputs[0],
                        &d_x,
                    )?;
                }

                OpKind::LinearBwdWeight {
                    in_features,
                    out_features,
                    ..
                } => {
                    let d_y = read_f32(graph, plan, inputs, &arena, &side_f32, node.inputs[0])?;
                    let x = read_f32(graph, plan, inputs, &arena, &side_f32, node.inputs[1])?;
                    let d_w = linear_bwd_weight(&d_y, &x, rows, *in_features, *out_features)?;
                    write_f32(
                        graph,
                        plan,
                        &mut arena,
                        &mut side_f32,
                        node.outputs[0],
                        &d_w,
                    )?;
                }

                OpKind::RmsNormBwd {
                    eps,
                    one_plus_weight,
                } => {
                    let d_y = read_f32(graph, plan, inputs, &arena, &side_f32, node.inputs[0])?;
                    let x = read_f32(graph, plan, inputs, &arena, &side_f32, node.inputs[1])?;
                    let w = read_f32(graph, plan, inputs, &arena, &side_f32, node.inputs[2])?;
                    let (d_x, d_w) = rms_norm_bwd_rows(&d_y, &x, &w, rows, *eps, *one_plus_weight)?;
                    write_f32(
                        graph,
                        plan,
                        &mut arena,
                        &mut side_f32,
                        node.outputs[0],
                        &d_x,
                    )?;
                    if let Some(&dw_id) = node.outputs.get(1) {
                        write_f32(graph, plan, &mut arena, &mut side_f32, dw_id, &d_w)?;
                    }
                }

                OpKind::SiluMulBwd => {
                    let d_y = read_f32(graph, plan, inputs, &arena, &side_f32, node.inputs[0])?;
                    let gate = read_f32(graph, plan, inputs, &arena, &side_f32, node.inputs[1])?;
                    let up = read_f32(graph, plan, inputs, &arena, &side_f32, node.inputs[2])?;
                    ensure!(
                        d_y.len() == gate.len() && gate.len() == up.len(),
                        "SiluMulBwd shape mismatch"
                    );
                    let mut d_gate = vec![0.0_f32; gate.len()];
                    let mut d_up = vec![0.0_f32; up.len()];
                    for i in 0..gate.len() {
                        let g = gate[i];
                        let u = up[i];
                        let sig = 1.0 / (1.0 + (-g).exp());
                        let s = g * sig;
                        let dsilu = sig * (1.0 + g * (1.0 - sig));
                        d_gate[i] = d_y[i] * u * dsilu;
                        d_up[i] = d_y[i] * s;
                    }
                    write_f32(
                        graph,
                        plan,
                        &mut arena,
                        &mut side_f32,
                        node.outputs[0],
                        &d_gate,
                    )?;
                    write_f32(
                        graph,
                        plan,
                        &mut arena,
                        &mut side_f32,
                        node.outputs[1],
                        &d_up,
                    )?;
                }

                OpKind::GeluBwd => {
                    let d_y = read_f32(graph, plan, inputs, &arena, &side_f32, node.inputs[0])?;
                    let x = read_f32(graph, plan, inputs, &arena, &side_f32, node.inputs[1])?;
                    ensure!(d_y.len() == x.len(), "GeluBwd shape mismatch");
                    let d_x: Vec<f32> = d_y
                        .iter()
                        .zip(&x)
                        .map(|(&dy, &v)| dy * gelu_tanh_grad(v))
                        .collect();
                    write_f32(
                        graph,
                        plan,
                        &mut arena,
                        &mut side_f32,
                        node.outputs[0],
                        &d_x,
                    )?;
                }

                OpKind::RopeBwd {
                    head_dim,
                    rope_theta,
                    partial_rotary_dim,
                    ..
                } => {
                    let d_q = read_f32(graph, plan, inputs, &arena, &side_f32, node.inputs[0])?;
                    let d_k = read_f32(graph, plan, inputs, &arena, &side_f32, node.inputs[1])?;
                    let rot_dim = partial_rotary_dim.unwrap_or(*head_dim);
                    let dq_in = apply_rope_bwd(
                        &d_q,
                        inputs.batch,
                        inputs.seq_len,
                        *head_dim,
                        rot_dim,
                        *rope_theta,
                    )?;
                    let dk_in = apply_rope_bwd(
                        &d_k,
                        inputs.batch,
                        inputs.seq_len,
                        *head_dim,
                        rot_dim,
                        *rope_theta,
                    )?;
                    write_f32(
                        graph,
                        plan,
                        &mut arena,
                        &mut side_f32,
                        node.outputs[0],
                        &dq_in,
                    )?;
                    write_f32(
                        graph,
                        plan,
                        &mut arena,
                        &mut side_f32,
                        node.outputs[1],
                        &dk_in,
                    )?;
                }

                OpKind::SdpaBwd {
                    num_q_heads,
                    num_kv_heads,
                    head_dim,
                    causal,
                    sliding_window,
                    varlen,
                } => {
                    let d_out = read_f32(graph, plan, inputs, &arena, &side_f32, node.inputs[0])?;
                    let q = read_f32(graph, plan, inputs, &arena, &side_f32, node.inputs[1])?;
                    let k = read_f32(graph, plan, inputs, &arena, &side_f32, node.inputs[2])?;
                    let v = read_f32(graph, plan, inputs, &arena, &side_f32, node.inputs[3])?;
                    let out = read_f32(graph, plan, inputs, &arena, &side_f32, node.inputs[4])?;
                    let (dq, dk, dv) = if *varlen && node.inputs.len() >= 6 {
                        let cu = read_u32(graph, plan, inputs, &arena, node.inputs[5])?;
                        sdpa_varlen_bwd_f32(
                            &d_out,
                            &q,
                            &k,
                            &v,
                            &out,
                            &cu,
                            *num_q_heads,
                            *num_kv_heads,
                            *head_dim,
                            *causal,
                            *sliding_window,
                        )?
                    } else {
                        sdpa_bwd_f32(
                            &d_out,
                            &q,
                            &k,
                            &v,
                            &out,
                            inputs.batch,
                            inputs.seq_len,
                            *num_q_heads,
                            *num_kv_heads,
                            *head_dim,
                            *causal,
                            *sliding_window,
                        )?
                    };
                    write_f32(graph, plan, &mut arena, &mut side_f32, node.outputs[0], &dq)?;
                    write_f32(graph, plan, &mut arena, &mut side_f32, node.outputs[1], &dk)?;
                    write_f32(graph, plan, &mut arena, &mut side_f32, node.outputs[2], &dv)?;
                }

                OpKind::EmbedBwd {
                    vocab_size,
                    hidden_size,
                } => {
                    let d_hidden =
                        read_f32(graph, plan, inputs, &arena, &side_f32, node.inputs[0])?;
                    let tokens = read_u32(graph, plan, inputs, &arena, node.inputs[1])?;
                    let mut d_embed = vec![0.0_f32; vocab_size * hidden_size];
                    for (r, &tok) in tokens.iter().enumerate() {
                        let t = tok as usize;
                        ensure!(t < *vocab_size, "EmbedBwd token {t} >= vocab {vocab_size}");
                        for c in 0..*hidden_size {
                            d_embed[t * hidden_size + c] += d_hidden[r * hidden_size + c];
                        }
                    }
                    write_f32(
                        graph,
                        plan,
                        &mut arena,
                        &mut side_f32,
                        node.outputs[0],
                        &d_embed,
                    )?;
                }

                OpKind::CrossEntropyBwd {
                    vocab_size,
                    ignore_index,
                } => {
                    let logits = read_f32(graph, plan, inputs, &arena, &side_f32, node.inputs[0])?;
                    let targets = read_u32(graph, plan, inputs, &arena, node.inputs[1])?;
                    let d_loss = if let Some(&dl_id) = node.inputs.get(2) {
                        read_f32(graph, plan, inputs, &arena, &side_f32, dl_id)?
                            .first()
                            .copied()
                            .unwrap_or(1.0)
                    } else {
                        1.0
                    };
                    let d_logits = cross_entropy_bwd_f32(
                        &logits,
                        &targets,
                        *vocab_size,
                        *ignore_index,
                        d_loss,
                    )?;
                    write_f32(
                        graph,
                        plan,
                        &mut arena,
                        &mut side_f32,
                        node.outputs[0],
                        &d_logits,
                    )?;
                }

                OpKind::GradClipNorm { max_norm } => {
                    let g = read_f32(graph, plan, inputs, &arena, &side_f32, node.inputs[0])?;
                    let norm_sq: f64 = g.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
                    let norm = norm_sq.sqrt() as f32;
                    let scale = if norm > *max_norm && norm > 0.0 {
                        *max_norm / norm
                    } else {
                        1.0
                    };
                    let out: Vec<f32> = g.iter().map(|&v| v * scale).collect();
                    write_f32(
                        graph,
                        plan,
                        &mut arena,
                        &mut side_f32,
                        node.outputs[0],
                        &out,
                    )?;
                }

                OpKind::AdamWStep {
                    lr,
                    beta1,
                    beta2,
                    eps,
                    weight_decay,
                    step,
                } => {
                    let param = read_f32(graph, plan, inputs, &arena, &side_f32, node.inputs[0])?;
                    let grad = read_f32(graph, plan, inputs, &arena, &side_f32, node.inputs[1])?;
                    let m_in = read_f32(graph, plan, inputs, &arena, &side_f32, node.inputs[2])?;
                    let v_in = read_f32(graph, plan, inputs, &arena, &side_f32, node.inputs[3])?;
                    ensure!(
                        param.len() == grad.len()
                            && param.len() == m_in.len()
                            && param.len() == v_in.len(),
                        "AdamWStep buffer length mismatch"
                    );
                    let t = i32::try_from((*step).max(1)).unwrap_or(i32::MAX);
                    let bc1 = 1.0 - beta1.powi(t);
                    let bc2 = 1.0 - beta2.powi(t);
                    let mut p_out = vec![0.0_f32; param.len()];
                    let mut m_out = vec![0.0_f32; param.len()];
                    let mut v_out = vec![0.0_f32; param.len()];
                    for i in 0..param.len() {
                        let g = grad[i];
                        let m = *beta1 * m_in[i] + (1.0 - *beta1) * g;
                        let v = *beta2 * v_in[i] + (1.0 - *beta2) * g * g;
                        let m_hat = m / bc1;
                        let v_hat = v / bc2;
                        let p = param[i] * (1.0 - *lr * *weight_decay)
                            - *lr * m_hat / (v_hat.sqrt() + *eps);
                        p_out[i] = p;
                        m_out[i] = m;
                        v_out[i] = v;
                    }
                    write_f32(
                        graph,
                        plan,
                        &mut arena,
                        &mut side_f32,
                        node.outputs[0],
                        &p_out,
                    )?;
                    if let Some(&m_id) = node.outputs.get(1) {
                        write_f32(graph, plan, &mut arena, &mut side_f32, m_id, &m_out)?;
                    }
                    if let Some(&v_id) = node.outputs.get(2) {
                        write_f32(graph, plan, &mut arena, &mut side_f32, v_id, &v_out)?;
                    }
                }

                OpKind::SgdStep {
                    lr,
                    momentum,
                    weight_decay,
                } => {
                    let param = read_f32(graph, plan, inputs, &arena, &side_f32, node.inputs[0])?;
                    let grad = read_f32(graph, plan, inputs, &arena, &side_f32, node.inputs[1])?;
                    ensure!(param.len() == grad.len(), "SgdStep length mismatch");
                    let vel_in = if let Some(&v_id) = node.inputs.get(2) {
                        Some(read_f32(graph, plan, inputs, &arena, &side_f32, v_id)?)
                    } else {
                        None
                    };
                    let mut p_out = vec![0.0_f32; param.len()];
                    let mut v_out = vec![0.0_f32; param.len()];
                    for i in 0..param.len() {
                        let g = grad[i] + *weight_decay * param[i];
                        let v = if let Some(ref vel) = vel_in {
                            *momentum * vel[i] + g
                        } else {
                            g
                        };
                        v_out[i] = v;
                        p_out[i] = param[i] - *lr * v;
                    }
                    write_f32(
                        graph,
                        plan,
                        &mut arena,
                        &mut side_f32,
                        node.outputs[0],
                        &p_out,
                    )?;
                    if let Some(&v_id) = node.outputs.get(1) {
                        write_f32(graph, plan, &mut arena, &mut side_f32, v_id, &v_out)?;
                    }
                }

                OpKind::BiasBwd { features } => {
                    let dy = read_f32(graph, plan, inputs, &arena, &side_f32, node.inputs[0])?;
                    ensure!(
                        *features > 0 && dy.len().is_multiple_of(*features),
                        "BiasBwd shape mismatch: len={}, features={features}",
                        dy.len()
                    );
                    let r = dy.len() / *features;
                    let mut db = vec![0.0_f32; *features];
                    for row in 0..r {
                        for j in 0..*features {
                            db[j] += dy[row * *features + j];
                        }
                    }
                    write_f32(graph, plan, &mut arena, &mut side_f32, node.outputs[0], &db)?;
                }

                OpKind::Fill { value } => {
                    let n = graph
                        .tensor(node.outputs[0])
                        .shape
                        .numel(inputs.batch, inputs.seq_len);
                    let out = vec![*value; n];
                    write_f32(
                        graph,
                        plan,
                        &mut arena,
                        &mut side_f32,
                        node.outputs[0],
                        &out,
                    )?;
                }

                OpKind::Unary { op } => {
                    let x = read_f32(graph, plan, inputs, &arena, &side_f32, node.inputs[0])?;
                    let out: Vec<f32> = x.iter().map(|&v| eval_pointwise(*op, &[v])).collect();
                    write_f32(
                        graph,
                        plan,
                        &mut arena,
                        &mut side_f32,
                        node.outputs[0],
                        &out,
                    )?;
                }

                OpKind::Binary { op } => {
                    let lhs = read_f32(graph, plan, inputs, &arena, &side_f32, node.inputs[0])?;
                    let rhs = read_f32(graph, plan, inputs, &arena, &side_f32, node.inputs[1])?;
                    let n = lhs.len().max(rhs.len());
                    let out: Vec<f32> = (0..n)
                        .map(|i| {
                            let a = lhs[i % lhs.len()];
                            let b = rhs[i % rhs.len()];
                            eval_pointwise(*op, &[a, b])
                        })
                        .collect();
                    write_f32(
                        graph,
                        plan,
                        &mut arena,
                        &mut side_f32,
                        node.outputs[0],
                        &out,
                    )?;
                }

                OpKind::Where => {
                    let cond = read_f32(graph, plan, inputs, &arena, &side_f32, node.inputs[0])?;
                    let a = read_f32(graph, plan, inputs, &arena, &side_f32, node.inputs[1])?;
                    let b = read_f32(graph, plan, inputs, &arena, &side_f32, node.inputs[2])?;
                    let n = a.len().max(b.len());
                    let out: Vec<f32> = (0..n)
                        .map(|i| {
                            if cond[i % cond.len()] == 0.0 {
                                b[i % b.len()]
                            } else {
                                a[i % a.len()]
                            }
                        })
                        .collect();
                    write_f32(
                        graph,
                        plan,
                        &mut arena,
                        &mut side_f32,
                        node.outputs[0],
                        &out,
                    )?;
                }

                OpKind::FusedPointwise {
                    num_inputs,
                    steps,
                    output_steps,
                } => {
                    ensure!(
                        node.inputs.len() == *num_inputs,
                        "FusedPointwise expected {num_inputs} inputs, got {}",
                        node.inputs.len()
                    );
                    let mut ins = Vec::with_capacity(*num_inputs);
                    for &tid in &node.inputs {
                        ins.push(read_f32(graph, plan, inputs, &arena, &side_f32, tid)?);
                    }
                    let n = ins.iter().map(Vec::len).max().unwrap_or(0);
                    let mut outs: Vec<Vec<f32>> =
                        output_steps.iter().map(|_| vec![0.0_f32; n]).collect();
                    let mut vals = vec![0.0_f32; num_inputs + steps.len()];
                    let mut args_buf = [0.0_f32; 4];
                    for i in 0..n {
                        for k in 0..*num_inputs {
                            vals[k] = ins[k][i % ins[k].len()];
                        }
                        for (si, step) in steps.iter().enumerate() {
                            for (ai, &arg_idx) in step.args.iter().enumerate() {
                                args_buf[ai] = vals[arg_idx];
                            }
                            vals[num_inputs + si] =
                                eval_pointwise(step.op, &args_buf[..step.args.len()]);
                        }
                        for (oi, &out_step) in output_steps.iter().enumerate() {
                            outs[oi][i] = vals[num_inputs + out_step];
                        }
                    }
                    for (oid, data) in node.outputs.iter().zip(outs.iter()) {
                        write_f32(graph, plan, &mut arena, &mut side_f32, *oid, data)?;
                    }
                }

                OpKind::AxisReduce { op, axis, .. } => {
                    let x = read_f32(graph, plan, inputs, &arena, &side_f32, node.inputs[0])?;
                    let x_dims: Vec<usize> = graph
                        .tensor(node.inputs[0])
                        .shape
                        .0
                        .iter()
                        .map(|d| d.resolve(inputs.batch, inputs.seq_len).max(1))
                        .collect();
                    let out = axis_reduce_f32(&x, &x_dims, *op, *axis)?;
                    write_f32(
                        graph,
                        plan,
                        &mut arena,
                        &mut side_f32,
                        node.outputs[0],
                        &out,
                    )?;
                }

                OpKind::AxisReduceBwd {
                    op,
                    axis,
                    reduce_len,
                } => {
                    let dy = read_f32(graph, plan, inputs, &arena, &side_f32, node.inputs[0])?;
                    let x = read_f32(graph, plan, inputs, &arena, &side_f32, node.inputs[1])?;
                    let y = read_f32(graph, plan, inputs, &arena, &side_f32, node.inputs[2])?;
                    let x_dims: Vec<usize> = graph
                        .tensor(node.inputs[1])
                        .shape
                        .0
                        .iter()
                        .map(|d| d.resolve(inputs.batch, inputs.seq_len).max(1))
                        .collect();
                    let dx = axis_reduce_bwd_f32(&dy, &x, &y, &x_dims, *op, *axis, *reduce_len)?;
                    write_f32(graph, plan, &mut arena, &mut side_f32, node.outputs[0], &dx)?;
                }

                OpKind::LayerNorm { eps, has_bias } => {
                    let x = read_f32(graph, plan, inputs, &arena, &side_f32, node.inputs[0])?;
                    let w = read_f32(graph, plan, inputs, &arena, &side_f32, node.inputs[1])?;
                    let b = if *has_bias && node.inputs.len() >= 3 {
                        Some(read_f32(
                            graph,
                            plan,
                            inputs,
                            &arena,
                            &side_f32,
                            node.inputs[2],
                        )?)
                    } else {
                        None
                    };
                    let cols = w.len();
                    ensure!(
                        cols > 0 && x.len().is_multiple_of(cols),
                        "LayerNorm mismatch"
                    );
                    let r = x.len() / cols;
                    let mut out = vec![0.0_f32; x.len()];
                    for row in 0..r {
                        let base = row * cols;
                        let mean = x[base..base + cols].iter().sum::<f32>() / (cols as f32);
                        let var = x[base..base + cols]
                            .iter()
                            .map(|&v| {
                                let d = v - mean;
                                d * d
                            })
                            .sum::<f32>()
                            / (cols as f32);
                        let inv = 1.0 / (var + *eps).sqrt();
                        for c in 0..cols {
                            let mut val = (x[base + c] - mean) * inv * w[c];
                            if let Some(ref bias) = b {
                                val += bias[c];
                            }
                            out[base + c] = val;
                        }
                    }
                    write_f32(
                        graph,
                        plan,
                        &mut arena,
                        &mut side_f32,
                        node.outputs[0],
                        &out,
                    )?;
                }

                OpKind::LayerNormBwd { eps, has_bias } => {
                    let dy = read_f32(graph, plan, inputs, &arena, &side_f32, node.inputs[0])?;
                    let x = read_f32(graph, plan, inputs, &arena, &side_f32, node.inputs[1])?;
                    let w = read_f32(graph, plan, inputs, &arena, &side_f32, node.inputs[2])?;
                    let cols = w.len();
                    ensure!(
                        cols > 0 && x.len().is_multiple_of(cols),
                        "LayerNormBwd mismatch"
                    );
                    let r = x.len() / cols;
                    let mut dx = vec![0.0_f32; x.len()];
                    let mut dw = vec![0.0_f32; cols];
                    let mut db = vec![0.0_f32; cols];
                    for row in 0..r {
                        let base = row * cols;
                        let mean = x[base..base + cols].iter().sum::<f32>() / (cols as f32);
                        let var = x[base..base + cols]
                            .iter()
                            .map(|&v| {
                                let d = v - mean;
                                d * d
                            })
                            .sum::<f32>()
                            / (cols as f32);
                        let inv = 1.0 / (var + *eps).sqrt();
                        let mut sum_dy_w = 0.0_f32;
                        let mut sum_dy_w_xh = 0.0_f32;
                        for c in 0..cols {
                            let xh = (x[base + c] - mean) * inv;
                            let dyw = dy[base + c] * w[c];
                            sum_dy_w += dyw;
                            sum_dy_w_xh += dyw * xh;
                            dw[c] += dy[base + c] * xh;
                            if *has_bias {
                                db[c] += dy[base + c];
                            }
                        }
                        let inv_cols = 1.0 / (cols as f32);
                        for c in 0..cols {
                            let xh = (x[base + c] - mean) * inv;
                            let dyw = dy[base + c] * w[c];
                            dx[base + c] =
                                inv * (dyw - sum_dy_w * inv_cols - xh * sum_dy_w_xh * inv_cols);
                        }
                    }
                    write_f32(graph, plan, &mut arena, &mut side_f32, node.outputs[0], &dx)?;
                    if let Some(&dw_id) = node.outputs.get(1) {
                        write_f32(graph, plan, &mut arena, &mut side_f32, dw_id, &dw)?;
                    }
                    if *has_bias && let Some(&db_id) = node.outputs.get(2) {
                        write_f32(graph, plan, &mut arena, &mut side_f32, db_id, &db)?;
                    }
                }

                OpKind::Softmax { .. } => {
                    let x = read_f32(graph, plan, inputs, &arena, &side_f32, node.inputs[0])?;
                    let cols = graph
                        .tensor(node.inputs[0])
                        .shape
                        .0
                        .last()
                        .map_or(x.len(), |d| d.resolve(inputs.batch, inputs.seq_len).max(1));
                    let r = x.len() / cols;
                    let mut out = vec![0.0_f32; x.len()];
                    for row in 0..r {
                        let base = row * cols;
                        let mx = x[base..base + cols]
                            .iter()
                            .copied()
                            .fold(f32::NEG_INFINITY, f32::max);
                        let mut sum = 0.0_f32;
                        for c in 0..cols {
                            let e = (x[base + c] - mx).exp();
                            out[base + c] = e;
                            sum += e;
                        }
                        let inv = 1.0 / sum;
                        for c in 0..cols {
                            out[base + c] *= inv;
                        }
                    }
                    write_f32(
                        graph,
                        plan,
                        &mut arena,
                        &mut side_f32,
                        node.outputs[0],
                        &out,
                    )?;
                }

                OpKind::SoftmaxBwd { .. } => {
                    let dy = read_f32(graph, plan, inputs, &arena, &side_f32, node.inputs[0])?;
                    let y = read_f32(graph, plan, inputs, &arena, &side_f32, node.inputs[1])?;
                    let cols = graph
                        .tensor(node.inputs[1])
                        .shape
                        .0
                        .last()
                        .map_or(y.len(), |d| d.resolve(inputs.batch, inputs.seq_len).max(1));
                    let r = y.len() / cols;
                    let mut dx = vec![0.0_f32; y.len()];
                    for row in 0..r {
                        let base = row * cols;
                        let dot: f32 = (0..cols).map(|c| dy[base + c] * y[base + c]).sum();
                        for c in 0..cols {
                            dx[base + c] = y[base + c] * (dy[base + c] - dot);
                        }
                    }
                    write_f32(graph, plan, &mut arena, &mut side_f32, node.outputs[0], &dx)?;
                }

                OpKind::Dropout { p, seed } => {
                    let x = read_f32(graph, plan, inputs, &arena, &side_f32, node.inputs[0])?;
                    let scale = if *p < 1.0 { 1.0 / (1.0 - *p) } else { 0.0 };
                    let out: Vec<f32> = x
                        .iter()
                        .enumerate()
                        .map(|(i, &v)| {
                            if philox_uniform(*seed, i as u64) >= *p {
                                v * scale
                            } else {
                                0.0
                            }
                        })
                        .collect();
                    write_f32(
                        graph,
                        plan,
                        &mut arena,
                        &mut side_f32,
                        node.outputs[0],
                        &out,
                    )?;
                }

                OpKind::DropoutBwd { p, seed } => {
                    let dy = read_f32(graph, plan, inputs, &arena, &side_f32, node.inputs[0])?;
                    let scale = if *p < 1.0 { 1.0 / (1.0 - *p) } else { 0.0 };
                    let dx: Vec<f32> = dy
                        .iter()
                        .enumerate()
                        .map(|(i, &v)| {
                            if philox_uniform(*seed, i as u64) >= *p {
                                v * scale
                            } else {
                                0.0
                            }
                        })
                        .collect();
                    write_f32(graph, plan, &mut arena, &mut side_f32, node.outputs[0], &dx)?;
                }

                OpKind::MseLoss => {
                    let pred = read_f32(graph, plan, inputs, &arena, &side_f32, node.inputs[0])?;
                    let target = read_f32(graph, plan, inputs, &arena, &side_f32, node.inputs[1])?;
                    ensure!(pred.len() == target.len(), "MseLoss length mismatch");
                    let n = pred.len().max(1) as f32;
                    let loss: f32 = pred
                        .iter()
                        .zip(&target)
                        .map(|(&p, &t)| {
                            let d = p - t;
                            d * d
                        })
                        .sum::<f32>()
                        / n;
                    write_f32(
                        graph,
                        plan,
                        &mut arena,
                        &mut side_f32,
                        node.outputs[0],
                        &[loss],
                    )?;
                }

                OpKind::MseLossBwd => {
                    let pred = read_f32(graph, plan, inputs, &arena, &side_f32, node.inputs[0])?;
                    let target = read_f32(graph, plan, inputs, &arena, &side_f32, node.inputs[1])?;
                    let d_loss = read_f32(graph, plan, inputs, &arena, &side_f32, node.inputs[2])?;
                    let dl = d_loss.first().copied().unwrap_or(1.0);
                    let scale = 2.0 * dl / (pred.len().max(1) as f32);
                    let d_pred: Vec<f32> = pred
                        .iter()
                        .zip(&target)
                        .map(|(&p, &t)| (p - t) * scale)
                        .collect();
                    write_f32(
                        graph,
                        plan,
                        &mut arena,
                        &mut side_f32,
                        node.outputs[0],
                        &d_pred,
                    )?;
                }

                OpKind::Bmm { trans_a, trans_b } => {
                    let a = read_f32(graph, plan, inputs, &arena, &side_f32, node.inputs[0])?;
                    let b = read_f32(graph, plan, inputs, &arena, &side_f32, node.inputs[1])?;
                    let a_dims: Vec<usize> = graph
                        .tensor(node.inputs[0])
                        .shape
                        .0
                        .iter()
                        .map(|d| d.resolve(inputs.batch, inputs.seq_len).max(1))
                        .collect();
                    let b_dims: Vec<usize> = graph
                        .tensor(node.inputs[1])
                        .shape
                        .0
                        .iter()
                        .map(|d| d.resolve(inputs.batch, inputs.seq_len).max(1))
                        .collect();
                    ensure!(a_dims.len() >= 2 && b_dims.len() >= 2, "Bmm requires >= 2D");
                    let (a_r, a_c) = (a_dims[a_dims.len() - 2], a_dims[a_dims.len() - 1]);
                    let (b_r, b_c) = (b_dims[b_dims.len() - 2], b_dims[b_dims.len() - 1]);
                    let (m, k_a) = if *trans_a { (a_c, a_r) } else { (a_r, a_c) };
                    let (k_b, n) = if *trans_b { (b_c, b_r) } else { (b_r, b_c) };
                    ensure!(k_a == k_b, "Bmm K mismatch: {k_a} vs {k_b}");
                    let batches = a.len() / (a_r * a_c);
                    let mut out = vec![0.0_f32; batches * m * n];
                    for batch in 0..batches {
                        let a_off = batch * a_r * a_c;
                        let b_off = batch * b_r * b_c;
                        let c_off = batch * m * n;
                        for i in 0..m {
                            for j in 0..n {
                                let mut acc = 0.0_f32;
                                for kk in 0..k_a {
                                    let av = if *trans_a {
                                        a[a_off + kk * a_c + i]
                                    } else {
                                        a[a_off + i * a_c + kk]
                                    };
                                    let bv = if *trans_b {
                                        b[b_off + j * b_c + kk]
                                    } else {
                                        b[b_off + kk * b_c + j]
                                    };
                                    acc += av * bv;
                                }
                                out[c_off + i * n + j] = acc;
                            }
                        }
                    }
                    write_f32(
                        graph,
                        plan,
                        &mut arena,
                        &mut side_f32,
                        node.outputs[0],
                        &out,
                    )?;
                }

                OpKind::Reshape { .. }
                | OpKind::AllReduce { .. }
                | OpKind::AllGather { .. }
                | OpKind::ReduceScatter { .. }
                | OpKind::AllToAll { .. } => {
                    let x = read_f32(graph, plan, inputs, &arena, &side_f32, node.inputs[0])?;
                    let target_len = graph
                        .tensor(node.outputs[0])
                        .shape
                        .numel(inputs.batch, inputs.seq_len);
                    let out = match x.len().cmp(&target_len) {
                        std::cmp::Ordering::Equal => x,
                        std::cmp::Ordering::Greater => x[..target_len].to_vec(),
                        std::cmp::Ordering::Less => {
                            let mut v = vec![0.0_f32; target_len];
                            for (i, dst) in v.iter_mut().enumerate() {
                                *dst = x[i % x.len()];
                            }
                            v
                        }
                    };
                    write_f32(
                        graph,
                        plan,
                        &mut arena,
                        &mut side_f32,
                        node.outputs[0],
                        &out,
                    )?;
                }

                OpKind::Transpose { dim0, dim1 } => {
                    let x = read_f32(graph, plan, inputs, &arena, &side_f32, node.inputs[0])?;
                    let dims: Vec<usize> = graph
                        .tensor(node.inputs[0])
                        .shape
                        .0
                        .iter()
                        .map(|d| d.resolve(inputs.batch, inputs.seq_len).max(1))
                        .collect();
                    let out = transpose_nd(&x, &dims, *dim0, *dim1)?;
                    write_f32(
                        graph,
                        plan,
                        &mut arena,
                        &mut side_f32,
                        node.outputs[0],
                        &out,
                    )?;
                }

                OpKind::Slice { axis, start, len } => {
                    let x = read_f32(graph, plan, inputs, &arena, &side_f32, node.inputs[0])?;
                    let dims: Vec<usize> = graph
                        .tensor(node.inputs[0])
                        .shape
                        .0
                        .iter()
                        .map(|d| d.resolve(inputs.batch, inputs.seq_len).max(1))
                        .collect();
                    let out = slice_nd(&x, &dims, *axis, *start, *len)?;
                    write_f32(
                        graph,
                        plan,
                        &mut arena,
                        &mut side_f32,
                        node.outputs[0],
                        &out,
                    )?;
                }

                OpKind::Concat { axis } => {
                    let mut parts = Vec::with_capacity(node.inputs.len());
                    let mut shapes = Vec::with_capacity(node.inputs.len());
                    for &tid in &node.inputs {
                        parts.push(read_f32(graph, plan, inputs, &arena, &side_f32, tid)?);
                        shapes.push(
                            graph
                                .tensor(tid)
                                .shape
                                .0
                                .iter()
                                .map(|d| d.resolve(inputs.batch, inputs.seq_len).max(1))
                                .collect::<Vec<_>>(),
                        );
                    }
                    let out = concat_nd(&parts, &shapes, *axis)?;
                    write_f32(
                        graph,
                        plan,
                        &mut arena,
                        &mut side_f32,
                        node.outputs[0],
                        &out,
                    )?;
                }

                OpKind::Custom { name, attrs, .. } => {
                    let Some(func) = self.custom_ops.get(name) else {
                        bail!(
                            "ReferenceCpuBackend has no registered CustomCpuFn for custom op {name:?} (node {})",
                            node.label
                        );
                    };
                    let mut ins = Vec::with_capacity(node.inputs.len());
                    for &tid in &node.inputs {
                        ins.push(read_f32(graph, plan, inputs, &arena, &side_f32, tid)?);
                    }
                    let outs = func(&ins, attrs)?;
                    ensure!(
                        outs.len() == node.outputs.len(),
                        "custom op {name:?} returned {} outputs, expected {}",
                        outs.len(),
                        node.outputs.len()
                    );
                    for (&oid, data) in node.outputs.iter().zip(outs.iter()) {
                        write_f32(graph, plan, &mut arena, &mut side_f32, oid, data)?;
                    }
                }

                other => {
                    bail!(
                        "ReferenceCpuBackend does not yet implement op {} (node {})",
                        other.canonical_name(),
                        node.label
                    );
                }
            }
        }

        let mut outputs = HashMap::new();
        for &out_id in &graph.outputs {
            let desc = graph.tensor(out_id);
            let data = match desc.dtype {
                super::ir::DType::U32 => {
                    TensorData::U32(read_u32(graph, plan, inputs, &arena, out_id)?)
                }
                _ => TensorData::F32(read_f32(graph, plan, inputs, &arena, &side_f32, out_id)?),
            };
            outputs.insert(out_id, data);
        }

        Ok(GraphOutputs { tensors: outputs })
    }
}

fn read_f32(
    graph: &ModelGraph,
    plan: &MemoryPlan,
    inputs: &GraphInputs,
    arena: &[u8],
    side_f32: &HashMap<TensorId, Vec<f32>>,
    id: TensorId,
) -> anyhow::Result<Vec<f32>> {
    if let Some(buf) = side_f32.get(&id) {
        return Ok(buf.clone());
    }
    let desc = graph.tensor(id);
    match desc.kind {
        BufferKind::Input => inputs
            .tensors
            .get(&id)
            .with_context(|| format!("missing graph input {id} ({})", desc.name))?
            .as_f32()
            .map(<[f32]>::to_vec),
        BufferKind::Weight => {
            let key = desc.weight_key.as_deref().unwrap_or(&desc.name);
            inputs
                .weights
                .get(key)
                .or_else(|| inputs.weights.get(&desc.name))
                .cloned()
                .with_context(|| format!("missing weight {key:?} (tensor {})", desc.name))
        }
        BufferKind::OptimizerState => {
            if let Some(buf) = inputs.optimizer_states.get(&desc.name) {
                Ok(buf.clone())
            } else {
                let n = desc.shape.numel(plan.batch, plan.seq_len);
                Ok(vec![0.0_f32; n])
            }
        }
        BufferKind::Activation | BufferKind::SavedActivation | BufferKind::Gradient => {
            let alloc = plan
                .arena
                .get(id)
                .with_context(|| format!("activation {id} ({}) missing from arena", desc.name))?;
            let bytes = &arena[alloc.offset..alloc.offset + alloc.byte_size];
            ensure!(
                bytes.len().is_multiple_of(4),
                "f32 activation {} byte_size {} not divisible by 4",
                desc.name,
                bytes.len()
            );
            Ok(bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c))
                .collect())
        }
        other => bail!(
            "unsupported read_f32 buffer kind {other:?} for {}",
            desc.name
        ),
    }
}

fn read_u32(
    graph: &ModelGraph,
    plan: &MemoryPlan,
    inputs: &GraphInputs,
    arena: &[u8],
    id: TensorId,
) -> anyhow::Result<Vec<u32>> {
    let desc = graph.tensor(id);
    match desc.kind {
        BufferKind::Input => inputs
            .tensors
            .get(&id)
            .with_context(|| format!("missing graph input {id} ({})", desc.name))?
            .as_u32()
            .map(<[u32]>::to_vec),
        BufferKind::Activation => {
            let alloc = plan
                .arena
                .get(id)
                .with_context(|| format!("activation {id} ({}) missing from arena", desc.name))?;
            let bytes = &arena[alloc.offset..alloc.offset + alloc.byte_size];
            ensure!(
                bytes.len().is_multiple_of(4),
                "u32 activation {} byte_size {} not divisible by 4",
                desc.name,
                bytes.len()
            );
            Ok(bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| u32::from_le_bytes(c))
                .collect())
        }
        other => bail!(
            "unsupported read_u32 buffer kind {other:?} for {}",
            desc.name
        ),
    }
}

fn write_f32(
    graph: &ModelGraph,
    plan: &MemoryPlan,
    arena: &mut [u8],
    side_f32: &mut HashMap<TensorId, Vec<f32>>,
    id: TensorId,
    data: &[f32],
) -> anyhow::Result<()> {
    let kind = graph.tensor(id).kind;
    if matches!(kind, BufferKind::Output | BufferKind::OptimizerState) {
        side_f32.insert(id, data.to_vec());
        return Ok(());
    }
    let alloc = plan
        .arena
        .get(id)
        .with_context(|| format!("activation {id} missing from memory plan"))?;
    let expected = data.len() * 4;
    ensure!(
        alloc.byte_size == expected,
        "arena write mismatch for {id} ({}): planned {} B, writing {} B",
        alloc.name,
        alloc.byte_size,
        expected
    );
    let dst = &mut arena[alloc.offset..alloc.offset + alloc.byte_size];
    for (chunk, &val) in dst.as_chunks_mut::<4>().0.iter_mut().zip(data) {
        *chunk = val.to_le_bytes();
    }
    Ok(())
}

fn write_u32(
    plan: &MemoryPlan,
    arena: &mut [u8],
    id: TensorId,
    data: &[u32],
) -> anyhow::Result<()> {
    let alloc = plan
        .arena
        .get(id)
        .with_context(|| format!("activation {id} missing from memory plan"))?;
    let expected = data.len() * 4;
    ensure!(
        alloc.byte_size == expected,
        "arena write mismatch for {id} ({}): planned {} B, writing {} B",
        alloc.name,
        alloc.byte_size,
        expected
    );
    let dst = &mut arena[alloc.offset..alloc.offset + alloc.byte_size];
    for (chunk, &val) in dst.as_chunks_mut::<4>().0.iter_mut().zip(data) {
        *chunk = val.to_le_bytes();
    }
    Ok(())
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn gelu_tanh(x: f32) -> f32 {
    const SQRT_2_OVER_PI: f32 = 0.797_884_6;
    0.5 * x * (1.0 + (SQRT_2_OVER_PI * (x + 0.044_715 * x * x * x)).tanh())
}

fn rms_norm_rows(
    x: &[f32],
    w: &[f32],
    rows: usize,
    eps: f32,
    one_plus_weight: bool,
) -> anyhow::Result<Vec<f32>> {
    ensure!(
        rows > 0 && x.len().is_multiple_of(rows),
        "invalid rmsnorm rows"
    );
    let cols = x.len() / rows;
    ensure!(w.len() == cols, "rmsnorm weight len {} != {cols}", w.len());
    let mut out = vec![0.0_f32; x.len()];
    for r in 0..rows {
        let row = &x[r * cols..(r + 1) * cols];
        let mean_sq = row.iter().map(|&v| v * v).sum::<f32>() / (cols as f32);
        let inv_rms = 1.0 / (mean_sq + eps).sqrt();
        let dst = &mut out[r * cols..(r + 1) * cols];
        for c in 0..cols {
            let scale = if one_plus_weight { 1.0 + w[c] } else { w[c] };
            dst[c] = row[c] * inv_rms * scale;
        }
    }
    Ok(out)
}

fn linear_rows(
    x: &[f32],
    w: &[f32],
    bias: Option<&[f32]>,
    rows: usize,
    in_features: usize,
    out_features: usize,
) -> anyhow::Result<Vec<f32>> {
    ensure!(
        x.len() == rows * in_features,
        "linear input len {} != {}*{}",
        x.len(),
        rows,
        in_features
    );
    ensure!(
        w.len() == out_features * in_features,
        "linear weight len {} != {}*{}",
        w.len(),
        out_features,
        in_features
    );
    if let Some(b) = bias {
        ensure!(b.len() == out_features, "linear bias len mismatch");
    }
    let mut out = vec![0.0_f32; rows * out_features];
    for r in 0..rows {
        let x_row = &x[r * in_features..(r + 1) * in_features];
        for o in 0..out_features {
            let w_row = &w[o * in_features..(o + 1) * in_features];
            let mut acc = bias.map_or(0.0, |b| b[o]);
            for k in 0..in_features {
                acc += x_row[k] * w_row[k];
            }
            out[r * out_features + o] = acc;
        }
    }
    Ok(out)
}

fn apply_rope(
    x: &[f32],
    batch: usize,
    seq_len: usize,
    head_dim: usize,
    rot_dim: usize,
    theta: f64,
) -> anyhow::Result<Vec<f32>> {
    let rows = batch * seq_len;
    ensure!(
        x.len().is_multiple_of(rows * head_dim),
        "rope shape mismatch"
    );
    let num_heads = x.len() / (rows * head_dim);
    let half = rot_dim / 2;
    let mut out = x.to_vec();

    for b in 0..batch {
        for s in 0..seq_len {
            let row = b * seq_len + s;
            let pos = s as f64;
            for h in 0..num_heads {
                let base = (row * num_heads + h) * head_dim;
                for i in 0..half {
                    let freq = 1.0 / theta.powf((2 * i) as f64 / (rot_dim as f64));
                    let angle = pos * freq;
                    let (sin_a, cos_a) = (angle.sin() as f32, angle.cos() as f32);
                    let x0 = x[base + i];
                    let x1 = x[base + i + half];
                    out[base + i] = x0 * cos_a - x1 * sin_a;
                    out[base + i + half] = x0 * sin_a + x1 * cos_a;
                }
            }
        }
    }
    Ok(out)
}

#[expect(
    clippy::too_many_arguments,
    reason = "self-contained reference GQA scaled dot-product attention kernel"
)]
fn sdpa_f32(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    batch: usize,
    seq_len: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    causal: bool,
    sliding_window: Option<usize>,
) -> anyhow::Result<Vec<f32>> {
    ensure!(
        num_q_heads.is_multiple_of(num_kv_heads),
        "invalid GQA ratio"
    );
    let group_size = num_q_heads / num_kv_heads;
    let scale = 1.0 / (head_dim as f32).sqrt();
    let mut out = vec![0.0_f32; batch * seq_len * num_q_heads * head_dim];

    for b in 0..batch {
        for q_pos in 0..seq_len {
            let k_end = if causal { q_pos + 1 } else { seq_len };
            let k_start = sliding_window.map_or(0, |w| k_end.saturating_sub(w));
            for qh in 0..num_q_heads {
                let kvh = qh / group_size;
                let q_off = ((b * seq_len + q_pos) * num_q_heads + qh) * head_dim;
                let q_vec = &q[q_off..q_off + head_dim];

                let mut scores = Vec::with_capacity(k_end - k_start);
                let mut max_score = f32::NEG_INFINITY;
                for k_pos in k_start..k_end {
                    let k_off = ((b * seq_len + k_pos) * num_kv_heads + kvh) * head_dim;
                    let k_vec = &k[k_off..k_off + head_dim];
                    let dot: f32 = q_vec.iter().zip(k_vec).map(|(&a, &c)| a * c).sum();
                    let s = dot * scale;
                    max_score = max_score.max(s);
                    scores.push(s);
                }

                let mut denom = 0.0_f32;
                for s in &mut scores {
                    *s = (*s - max_score).exp();
                    denom += *s;
                }

                let o_off = ((b * seq_len + q_pos) * num_q_heads + qh) * head_dim;
                for (idx, k_pos) in (k_start..k_end).enumerate() {
                    let prob = scores[idx] / denom;
                    let v_off = ((b * seq_len + k_pos) * num_kv_heads + kvh) * head_dim;
                    for d in 0..head_dim {
                        out[o_off + d] += prob * v[v_off + d];
                    }
                }
            }
        }
    }
    Ok(out)
}

fn moe_route_rows(
    logits: &[f32],
    rows: usize,
    num_experts: usize,
    top_k: usize,
    norm_topk_prob: bool,
) -> anyhow::Result<(Vec<u32>, Vec<f32>)> {
    ensure!(
        top_k <= num_experts,
        "top_k {top_k} > num_experts {num_experts}"
    );
    let mut indices = Vec::with_capacity(rows * top_k);
    let mut weights = Vec::with_capacity(rows * top_k);

    for r in 0..rows {
        let row = &logits[r * num_experts..(r + 1) * num_experts];
        let max_v = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = row.iter().map(|&v| (v - max_v).exp()).collect();
        let sum: f32 = exps.iter().sum();
        let mut pairs: Vec<(usize, f32)> = exps
            .iter()
            .enumerate()
            .map(|(i, &e)| (i, e / sum))
            .collect();
        pairs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        pairs.truncate(top_k);
        let norm = if norm_topk_prob {
            pairs.iter().map(|(_, p)| *p).sum::<f32>().max(1e-12)
        } else {
            1.0
        };
        for (idx, prob) in pairs {
            indices.push(u32::try_from(idx).expect("expert idx fits u32"));
            weights.push(prob / norm);
        }
    }
    Ok((indices, weights))
}

#[expect(
    clippy::too_many_arguments,
    reason = "reference routed SwiGLU MoE expert FFN execution"
)]
fn moe_expert_ffn_rows(
    x: &[f32],
    indices: &[u32],
    weights: &[f32],
    experts_w: &[f32],
    rows: usize,
    num_experts: usize,
    top_k: usize,
    hidden_size: usize,
    intermediate_size: usize,
) -> anyhow::Result<Vec<f32>> {
    let mat_elems = intermediate_size * hidden_size;
    let expert_stride = 3 * mat_elems;
    ensure!(
        experts_w.len() == num_experts * expert_stride,
        "experts weight len {} != {}*3*{}*{}",
        experts_w.len(),
        num_experts,
        intermediate_size,
        hidden_size
    );
    let mut out = vec![0.0_f32; rows * hidden_size];
    for r in 0..rows {
        let x_row = &x[r * hidden_size..(r + 1) * hidden_size];
        for slot in 0..top_k {
            let e = indices[r * top_k + slot] as usize;
            let w_scale = weights[r * top_k + slot];
            let base = e * expert_stride;
            let gate_w = &experts_w[base..base + mat_elems];
            let up_w = &experts_w[base + mat_elems..base + 2 * mat_elems];
            let down_w = &experts_w[base + 2 * mat_elems..base + 3 * mat_elems];

            let mut act = vec![0.0_f32; intermediate_size];
            for i in 0..intermediate_size {
                let g_row = &gate_w[i * hidden_size..(i + 1) * hidden_size];
                let u_row = &up_w[i * hidden_size..(i + 1) * hidden_size];
                let mut g = 0.0_f32;
                let mut u = 0.0_f32;
                for k in 0..hidden_size {
                    g += x_row[k] * g_row[k];
                    u += x_row[k] * u_row[k];
                }
                act[i] = silu(g) * u;
            }
            for o in 0..hidden_size {
                let d_row = &down_w[o * intermediate_size..(o + 1) * intermediate_size];
                let mut acc = 0.0_f32;
                for i in 0..intermediate_size {
                    acc += act[i] * d_row[i];
                }
                out[r * hidden_size + o] += w_scale * acc;
            }
        }
    }
    Ok(out)
}

fn causal_conv1d_rows(
    x: &[f32],
    w: &[f32],
    rows: usize,
    channels: usize,
    kernel_size: usize,
) -> anyhow::Result<Vec<f32>> {
    ensure!(
        rows > 0 && x.len().is_multiple_of(rows),
        "Conv1d input len {} not divisible by rows {rows}",
        x.len()
    );
    let in_cols = x.len() / rows;
    ensure!(
        in_cols >= channels,
        "Conv1d input cols {in_cols} < channels {channels}"
    );
    let k = kernel_size.max(1);
    ensure!(
        w.len() == channels * k,
        "Conv1d weight len {} != {channels}*{k}",
        w.len()
    );
    let mut out = vec![0.0_f32; rows * channels];
    for r in 0..rows {
        for c in 0..channels {
            let mut acc = 0.0_f32;
            for tap in 0..k {
                let offset = k - 1 - tap;
                if r >= offset {
                    let src_r = r - offset;
                    acc += x[src_r * in_cols + c] * w[c * k + tap];
                }
            }
            out[r * channels + c] = silu(acc);
        }
    }
    Ok(out)
}

fn gdn_recurrent_rows(
    qkv: &[f32],
    ab: Option<&[f32]>,
    rows: usize,
    num_key_heads: usize,
    num_value_heads: usize,
    head_dim: usize,
) -> anyhow::Result<Vec<f32>> {
    ensure!(
        rows > 0 && qkv.len().is_multiple_of(rows),
        "GdnRecurrent input len {} not divisible by rows {rows}",
        qkv.len()
    );
    let cols = qkv.len() / rows;
    let k_dim = num_key_heads * head_dim;
    let v_dim = num_value_heads * head_dim;
    ensure!(
        cols >= 2 * k_dim + v_dim,
        "GdnRecurrent cols {cols} < 2*{k_dim}+{v_dim}"
    );
    let group = (num_value_heads / num_key_heads.max(1)).max(1);
    let mut state = vec![0.0_f32; num_value_heads * head_dim * head_dim];
    let mut out = vec![0.0_f32; rows * v_dim];

    for r in 0..rows {
        let row = &qkv[r * cols..(r + 1) * cols];
        let q_all = &row[0..k_dim];
        let k_all = &row[k_dim..2 * k_dim];
        let v_all = &row[2 * k_dim..2 * k_dim + v_dim];
        for vh in 0..num_value_heads {
            let kh = vh / group;
            let q_vec = &q_all[kh * head_dim..(kh + 1) * head_dim];
            let k_vec = &k_all[kh * head_dim..(kh + 1) * head_dim];
            let v_vec = &v_all[vh * head_dim..(vh + 1) * head_dim];
            let (decay, beta) = if let Some(ab_buf) = ab {
                let ab_row = &ab_buf[r * 2 * num_value_heads..(r + 1) * 2 * num_value_heads];
                let a_val = ab_row[vh];
                let b_val = ab_row[num_value_heads + vh];
                ((-a_val.abs().min(4.0)).exp(), 1.0 / (1.0 + (-b_val).exp()))
            } else {
                (0.95_f32, 0.5_f32)
            };
            let st = &mut state[vh * head_dim * head_dim..(vh + 1) * head_dim * head_dim];
            // Delta rule: S = decay * S + beta * (v - decay * S^T k) k^T; o = S^T q
            let mut pred = vec![0.0_f32; head_dim];
            for d_i in 0..head_dim {
                let mut s_k = 0.0_f32;
                for d_j in 0..head_dim {
                    st[d_i * head_dim + d_j] *= decay;
                    s_k += st[d_i * head_dim + d_j] * k_vec[d_j];
                }
                pred[d_i] = s_k;
            }
            let out_slice = &mut out[r * v_dim + vh * head_dim..r * v_dim + (vh + 1) * head_dim];
            for d_i in 0..head_dim {
                let delta = beta * (v_vec[d_i] - pred[d_i]);
                let mut acc = 0.0_f32;
                for d_j in 0..head_dim {
                    st[d_i * head_dim + d_j] += delta * k_vec[d_j];
                    acc += st[d_i * head_dim + d_j] * q_vec[d_j];
                }
                out_slice[d_i] = acc;
            }
        }
    }
    Ok(out)
}

fn gelu_tanh_grad(x: f32) -> f32 {
    const SQRT_2_OVER_PI: f32 = 0.797_884_6;
    const K: f32 = 0.044_715;
    let inner = SQRT_2_OVER_PI * (x + K * x * x * x);
    let t = inner.tanh();
    let sech2 = 1.0 - t * t;
    let d_inner = SQRT_2_OVER_PI * (1.0 + 3.0 * K * x * x);
    0.5 * (1.0 + t + x * sech2 * d_inner)
}

fn cross_entropy_loss_f32(
    logits: &[f32],
    targets: &[u32],
    vocab_size: usize,
    ignore_index: Option<u32>,
) -> anyhow::Result<f32> {
    ensure!(
        vocab_size > 0 && logits.len() == targets.len() * vocab_size,
        "CrossEntropyLoss shape mismatch: logits {} != targets {} * vocab {}",
        logits.len(),
        targets.len(),
        vocab_size
    );
    let mut total = 0.0_f64;
    let mut count = 0usize;
    for (r, &tgt) in targets.iter().enumerate() {
        if ignore_index == Some(tgt) {
            continue;
        }
        let t = tgt as usize;
        ensure!(t < vocab_size, "target {t} >= vocab_size {vocab_size}");
        let row = &logits[r * vocab_size..(r + 1) * vocab_size];
        let max_v = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let sum_exp: f64 = row.iter().map(|&v| f64::from(v - max_v).exp()).sum();
        let lse = f64::from(max_v) + sum_exp.ln();
        total += lse - f64::from(row[t]);
        count += 1;
    }
    if count == 0 {
        Ok(0.0)
    } else {
        Ok((total / count as f64) as f32)
    }
}

fn cross_entropy_bwd_f32(
    logits: &[f32],
    targets: &[u32],
    vocab_size: usize,
    ignore_index: Option<u32>,
    d_loss: f32,
) -> anyhow::Result<Vec<f32>> {
    ensure!(
        vocab_size > 0 && logits.len() == targets.len() * vocab_size,
        "CrossEntropyBwd shape mismatch"
    );
    let valid_count = targets.iter().filter(|&&t| ignore_index != Some(t)).count();
    let mut d_logits = vec![0.0_f32; logits.len()];
    if valid_count == 0 {
        return Ok(d_logits);
    }
    let scale = f64::from(d_loss) / valid_count as f64;
    for (r, &tgt) in targets.iter().enumerate() {
        if ignore_index == Some(tgt) {
            continue;
        }
        let t = tgt as usize;
        ensure!(t < vocab_size, "target {t} >= vocab_size {vocab_size}");
        let row = &logits[r * vocab_size..(r + 1) * vocab_size];
        let max_v = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f64> = row.iter().map(|&v| f64::from(v - max_v).exp()).collect();
        let inv_sum = 1.0 / exps.iter().sum::<f64>();
        let dst = &mut d_logits[r * vocab_size..(r + 1) * vocab_size];
        for (c, &e) in exps.iter().enumerate() {
            let p = e * inv_sum;
            let diff = if c == t { p - 1.0 } else { p };
            dst[c] = (diff * scale) as f32;
        }
    }
    Ok(d_logits)
}

#[expect(
    clippy::similar_names,
    reason = "standard ML linear backward row slices (dy_row, dx_row)"
)]
fn linear_bwd_input(
    d_y: &[f32],
    w: &[f32],
    rows: usize,
    in_features: usize,
    out_features: usize,
) -> anyhow::Result<Vec<f32>> {
    ensure!(
        d_y.len() == rows * out_features && w.len() == out_features * in_features,
        "LinearBwdInput shape mismatch"
    );
    let mut d_x = vec![0.0_f32; rows * in_features];
    for r in 0..rows {
        let dy_row = &d_y[r * out_features..(r + 1) * out_features];
        let dx_row = &mut d_x[r * in_features..(r + 1) * in_features];
        for o in 0..out_features {
            let dy_o = dy_row[o];
            let w_row = &w[o * in_features..(o + 1) * in_features];
            for k in 0..in_features {
                dx_row[k] += dy_o * w_row[k];
            }
        }
    }
    Ok(d_x)
}

#[expect(
    clippy::similar_names,
    reason = "standard ML linear backward row slices (dy_row, dw_row)"
)]
fn linear_bwd_weight(
    d_y: &[f32],
    x: &[f32],
    rows: usize,
    in_features: usize,
    out_features: usize,
) -> anyhow::Result<Vec<f32>> {
    ensure!(
        d_y.len() == rows * out_features && x.len() == rows * in_features,
        "LinearBwdWeight shape mismatch"
    );
    let mut d_w = vec![0.0_f32; out_features * in_features];
    for r in 0..rows {
        let dy_row = &d_y[r * out_features..(r + 1) * out_features];
        let x_row = &x[r * in_features..(r + 1) * in_features];
        for o in 0..out_features {
            let dy_o = dy_row[o];
            let dw_row = &mut d_w[o * in_features..(o + 1) * in_features];
            for k in 0..in_features {
                dw_row[k] += dy_o * x_row[k];
            }
        }
    }
    Ok(d_w)
}

fn rms_norm_bwd_rows(
    d_y: &[f32],
    x: &[f32],
    w: &[f32],
    rows: usize,
    eps: f32,
    one_plus_weight: bool,
) -> anyhow::Result<(Vec<f32>, Vec<f32>)> {
    ensure!(
        rows > 0 && x.len() == d_y.len() && x.len().is_multiple_of(rows),
        "RmsNormBwd shape mismatch"
    );
    let cols = x.len() / rows;
    ensure!(
        w.len() == cols,
        "RmsNormBwd weight len {} != {cols}",
        w.len()
    );
    let mut d_x = vec![0.0_f32; x.len()];
    let mut d_w = vec![0.0_f32; cols];
    for r in 0..rows {
        let xr = &x[r * cols..(r + 1) * cols];
        let dyr = &d_y[r * cols..(r + 1) * cols];
        let mean_sq: f64 =
            xr.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / cols as f64;
        let inv_rms = 1.0 / (mean_sq + f64::from(eps)).sqrt();
        let mut dot = 0.0_f64;
        for c in 0..cols {
            let eff_w = if one_plus_weight {
                1.0 + f64::from(w[c])
            } else {
                f64::from(w[c])
            };
            dot += f64::from(dyr[c]) * eff_w * f64::from(xr[c]);
            d_w[c] += (f64::from(dyr[c]) * f64::from(xr[c]) * inv_rms) as f32;
        }
        let coeff = dot * inv_rms * inv_rms * inv_rms / cols as f64;
        let dxr = &mut d_x[r * cols..(r + 1) * cols];
        for c in 0..cols {
            let eff_w = if one_plus_weight {
                1.0 + f64::from(w[c])
            } else {
                f64::from(w[c])
            };
            dxr[c] = (f64::from(dyr[c]) * eff_w * inv_rms - f64::from(xr[c]) * coeff) as f32;
        }
    }
    Ok((d_x, d_w))
}

fn apply_rope_bwd(
    d_y: &[f32],
    batch: usize,
    seq_len: usize,
    head_dim: usize,
    rot_dim: usize,
    theta: f64,
) -> anyhow::Result<Vec<f32>> {
    let rows = batch * seq_len;
    ensure!(
        d_y.len().is_multiple_of(rows * head_dim),
        "RopeBwd shape mismatch"
    );
    let num_heads = d_y.len() / (rows * head_dim);
    let half = rot_dim / 2;
    let mut out = d_y.to_vec();

    for b in 0..batch {
        for s in 0..seq_len {
            let row = b * seq_len + s;
            let pos = s as f64;
            for h in 0..num_heads {
                let base = (row * num_heads + h) * head_dim;
                for i in 0..half {
                    let freq = 1.0 / theta.powf((2 * i) as f64 / (rot_dim as f64));
                    let angle = pos * freq;
                    let (sin_a, cos_a) = (angle.sin() as f32, angle.cos() as f32);
                    let dy0 = d_y[base + i];
                    let dy1 = d_y[base + i + half];
                    // Transpose of rotation matrix [[cos, -sin], [sin, cos]] is [[cos, sin], [-sin, cos]]
                    out[base + i] = dy0 * cos_a + dy1 * sin_a;
                    out[base + i + half] = -dy0 * sin_a + dy1 * cos_a;
                }
            }
        }
    }
    Ok(out)
}

#[expect(
    clippy::too_many_arguments,
    reason = "self-contained reference GQA scaled dot-product attention backward kernel"
)]
fn sdpa_bwd_f32(
    d_out: &[f32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    out: &[f32],
    batch: usize,
    seq_len: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    causal: bool,
    sliding_window: Option<usize>,
) -> anyhow::Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
    ensure!(
        num_q_heads.is_multiple_of(num_kv_heads),
        "invalid GQA ratio in SdpaBwd"
    );
    let group_size = num_q_heads / num_kv_heads;
    let scale = 1.0_f64 / (head_dim as f64).sqrt();
    let mut dq = vec![0.0_f32; q.len()];
    let mut dk = vec![0.0_f32; k.len()];
    let mut dv = vec![0.0_f32; v.len()];

    for b in 0..batch {
        for q_pos in 0..seq_len {
            let k_end = if causal { q_pos + 1 } else { seq_len };
            let k_start = sliding_window.map_or(0, |w| k_end.saturating_sub(w));
            for qh in 0..num_q_heads {
                let kvh = qh / group_size;
                let q_off = ((b * seq_len + q_pos) * num_q_heads + qh) * head_dim;
                let q_vec = &q[q_off..q_off + head_dim];
                let do_vec = &d_out[q_off..q_off + head_dim];
                let o_vec = &out[q_off..q_off + head_dim];

                let d_scalar: f64 = do_vec
                    .iter()
                    .zip(o_vec)
                    .map(|(&a, &c)| f64::from(a) * f64::from(c))
                    .sum();

                let mut scores = Vec::with_capacity(k_end - k_start);
                let mut max_score = f64::NEG_INFINITY;
                for k_pos in k_start..k_end {
                    let k_off = ((b * seq_len + k_pos) * num_kv_heads + kvh) * head_dim;
                    let k_vec = &k[k_off..k_off + head_dim];
                    let dot: f64 = q_vec
                        .iter()
                        .zip(k_vec)
                        .map(|(&a, &c)| f64::from(a) * f64::from(c))
                        .sum();
                    let s = dot * scale;
                    max_score = max_score.max(s);
                    scores.push(s);
                }

                let mut probs = Vec::with_capacity(scores.len());
                let mut denom = 0.0_f64;
                for &s in &scores {
                    let e = (s - max_score).exp();
                    denom += e;
                    probs.push(e);
                }
                for p in &mut probs {
                    *p /= denom;
                }

                for (idx, k_pos) in (k_start..k_end).enumerate() {
                    let p = probs[idx];
                    let k_off = ((b * seq_len + k_pos) * num_kv_heads + kvh) * head_dim;
                    let v_off = k_off;
                    let mut dp = 0.0_f64;
                    for d in 0..head_dim {
                        dp += f64::from(do_vec[d]) * f64::from(v[v_off + d]);
                        dv[v_off + d] += (p * f64::from(do_vec[d])) as f32;
                    }
                    let ds = p * (dp - d_scalar) * scale;
                    for d in 0..head_dim {
                        dq[q_off + d] += (ds * f64::from(k[k_off + d])) as f32;
                        dk[k_off + d] += (ds * f64::from(q_vec[d])) as f32;
                    }
                }
            }
        }
    }
    Ok((dq, dk, dv))
}

fn eval_pointwise(op: PointwiseOp, args: &[f32]) -> f32 {
    match op {
        PointwiseOp::Neg => -args[0],
        PointwiseOp::Abs => args[0].abs(),
        PointwiseOp::Exp => args[0].exp(),
        PointwiseOp::Log => args[0].ln(),
        PointwiseOp::Sqrt => args[0].sqrt(),
        PointwiseOp::Rsqrt => 1.0 / args[0].sqrt(),
        PointwiseOp::Sin => args[0].sin(),
        PointwiseOp::Cos => args[0].cos(),
        PointwiseOp::Tanh => args[0].tanh(),
        PointwiseOp::Sigmoid => 1.0 / (1.0 + (-args[0]).exp()),
        PointwiseOp::Relu => args[0].max(0.0),
        PointwiseOp::Relu2 => {
            let r = args[0].max(0.0);
            r * r
        }
        PointwiseOp::Silu => args[0] / (1.0 + (-args[0]).exp()),
        PointwiseOp::Gelu => {
            let x = args[0];
            let k = 0.797_884_6_f32 * (x + 0.044_715_f32 * x * x * x);
            0.5 * x * (1.0 + k.tanh())
        }
        PointwiseOp::Square => args[0] * args[0],
        PointwiseOp::Recip => 1.0 / args[0],
        PointwiseOp::Scale(c) => args[0] * c,
        PointwiseOp::AddScalar(c) => args[0] + c,
        PointwiseOp::Clamp { min, max } => args[0].clamp(min, max),
        PointwiseOp::LeakyRelu(alpha) => {
            if args[0] >= 0.0 {
                args[0]
            } else {
                args[0] * alpha
            }
        }
        PointwiseOp::Cast(_) => args[0],
        PointwiseOp::Add => args[0] + args[1],
        PointwiseOp::Sub => args[0] - args[1],
        PointwiseOp::Mul => args[0] * args[1],
        PointwiseOp::Div => args[0] / args[1],
        PointwiseOp::Max => args[0].max(args[1]),
        PointwiseOp::Min => args[0].min(args[1]),
        PointwiseOp::Pow => args[0].powf(args[1]),
        PointwiseOp::Where => {
            if args[0] == 0.0 {
                args[2]
            } else {
                args[1]
            }
        }
    }
}

/// Deterministic counter-based Philox-style uniform PRNG in `[0, 1)` matching GPU/CPU lowering.
fn philox_uniform(seed: u64, idx: u64) -> f32 {
    let mut x = seed.wrapping_add(idx.wrapping_mul(0x9E37_79B9_7F4A_7C15));
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 31;
    let bits = (x >> 40) as u32;
    (bits as f32) * (1.0_f32 / 16_777_216.0_f32)
}

fn normalize_axis(axis: i32, rank: usize) -> usize {
    if rank == 0 {
        return 0;
    }
    if axis < 0 {
        rank.saturating_sub(usize::try_from(-axis).unwrap_or(1))
    } else {
        usize::try_from(axis).unwrap_or(0).min(rank - 1)
    }
}

fn axis_reduce_f32(x: &[f32], dims: &[usize], op: ReduceOp, axis: i32) -> anyhow::Result<Vec<f32>> {
    let ax = normalize_axis(axis, dims.len());
    let outer: usize = dims[..ax].iter().product::<usize>().max(1);
    let reduce_len = dims.get(ax).copied().unwrap_or(1).max(1);
    let inner: usize = dims[ax + 1..].iter().product::<usize>().max(1);
    ensure!(
        outer * reduce_len * inner == x.len(),
        "AxisReduce shape mismatch: {} vs {}",
        outer * reduce_len * inner,
        x.len()
    );
    let mut out = vec![0.0_f32; outer * inner];
    for o in 0..outer {
        for inn in 0..inner {
            let mut acc = match op {
                ReduceOp::Sum | ReduceOp::Mean => 0.0_f32,
                ReduceOp::Max | ReduceOp::ArgMax => f32::NEG_INFINITY,
                ReduceOp::Min => f32::INFINITY,
            };
            let mut best_idx = 0usize;
            for r in 0..reduce_len {
                let v = x[(o * reduce_len + r) * inner + inn];
                match op {
                    ReduceOp::Sum | ReduceOp::Mean => acc += v,
                    ReduceOp::Max => acc = acc.max(v),
                    ReduceOp::Min => acc = acc.min(v),
                    ReduceOp::ArgMax => {
                        if v > acc {
                            acc = v;
                            best_idx = r;
                        }
                    }
                }
            }
            out[o * inner + inn] = match op {
                ReduceOp::Mean => acc / (reduce_len as f32),
                ReduceOp::ArgMax => best_idx as f32,
                _ => acc,
            };
        }
    }
    Ok(out)
}

fn axis_reduce_bwd_f32(
    dy: &[f32],
    x: &[f32],
    y: &[f32],
    dims: &[usize],
    op: ReduceOp,
    axis: i32,
    reduce_len: usize,
) -> anyhow::Result<Vec<f32>> {
    let ax = normalize_axis(axis, dims.len());
    let outer: usize = dims[..ax].iter().product::<usize>().max(1);
    let rlen = dims.get(ax).copied().unwrap_or(reduce_len).max(1);
    let inner: usize = dims[ax + 1..].iter().product::<usize>().max(1);
    ensure!(
        outer * rlen * inner == x.len(),
        "AxisReduceBwd input shape mismatch"
    );
    let mut dx = vec![0.0_f32; x.len()];
    let inv = 1.0 / (rlen as f32);
    for o in 0..outer {
        for inn in 0..inner {
            let g = dy[o * inner + inn];
            let target_y = y[o * inner + inn];
            match op {
                ReduceOp::Sum => {
                    for r in 0..rlen {
                        dx[(o * rlen + r) * inner + inn] = g;
                    }
                }
                ReduceOp::Mean => {
                    for r in 0..rlen {
                        dx[(o * rlen + r) * inner + inn] = g * inv;
                    }
                }
                ReduceOp::Max | ReduceOp::Min => {
                    let mut count = 0usize;
                    for r in 0..rlen {
                        if (x[(o * rlen + r) * inner + inn] - target_y).abs() <= 1e-7 {
                            count += 1;
                        }
                    }
                    let share = if count > 0 { g / (count as f32) } else { 0.0 };
                    for r in 0..rlen {
                        if (x[(o * rlen + r) * inner + inn] - target_y).abs() <= 1e-7 {
                            dx[(o * rlen + r) * inner + inn] = share;
                        }
                    }
                }
                ReduceOp::ArgMax => {}
            }
        }
    }
    Ok(dx)
}

fn transpose_nd(
    x: &[f32],
    shape: &[usize],
    axis0: usize,
    axis1: usize,
) -> anyhow::Result<Vec<f32>> {
    let rank = shape.len();
    ensure!(axis0 < rank && axis1 < rank, "Transpose dims out of bounds");
    if axis0 == axis1 {
        return Ok(x.to_vec());
    }
    let mut out_dims = shape.to_vec();
    out_dims.swap(axis0, axis1);
    let mut in_strides = vec![1usize; rank];
    let mut out_strides = vec![1usize; rank];
    for i in (0..rank.saturating_sub(1)).rev() {
        in_strides[i] = in_strides[i + 1] * shape[i + 1];
        out_strides[i] = out_strides[i + 1] * out_dims[i + 1];
    }
    let mut out = vec![0.0_f32; x.len()];
    let mut coord = vec![0usize; rank];
    for (flat, &val) in x.iter().enumerate() {
        let mut rem = flat;
        for d in 0..rank {
            coord[d] = rem / in_strides[d];
            rem %= in_strides[d];
        }
        coord.swap(axis0, axis1);
        let dst: usize = coord.iter().zip(&out_strides).map(|(&c, &s)| c * s).sum();
        out[dst] = val;
    }
    Ok(out)
}

fn slice_nd(
    x: &[f32],
    dims: &[usize],
    axis: usize,
    start: usize,
    len: usize,
) -> anyhow::Result<Vec<f32>> {
    ensure!(axis < dims.len(), "Slice axis out of bounds");
    ensure!(start + len <= dims[axis], "Slice range exceeds axis dim");
    let outer: usize = dims[..axis].iter().product::<usize>().max(1);
    let ax_dim = dims[axis];
    let inner: usize = dims[axis + 1..].iter().product::<usize>().max(1);
    let mut out = Vec::with_capacity(outer * len * inner);
    for o in 0..outer {
        let base = (o * ax_dim + start) * inner;
        out.extend_from_slice(&x[base..base + len * inner]);
    }
    Ok(out)
}

fn concat_nd(parts: &[Vec<f32>], shapes: &[Vec<usize>], axis: usize) -> anyhow::Result<Vec<f32>> {
    ensure!(!parts.is_empty(), "Concat requires >= 1 input");
    let rank = shapes[0].len();
    ensure!(axis < rank, "Concat axis out of bounds");
    let outer: usize = shapes[0][..axis].iter().product::<usize>().max(1);
    let inner: usize = shapes[0][axis + 1..].iter().product::<usize>().max(1);
    let total_ax: usize = shapes.iter().map(|s| s[axis]).sum();
    let mut out = Vec::with_capacity(outer * total_ax * inner);
    for o in 0..outer {
        for (p, s) in parts.iter().zip(shapes) {
            let chunk = s[axis] * inner;
            let off = o * chunk;
            out.extend_from_slice(&p[off..off + chunk]);
        }
    }
    Ok(out)
}

#[expect(
    clippy::too_many_arguments,
    reason = "varlen packed SDPA reference mirrors canonical FlashAttention varlen signature"
)]
fn sdpa_varlen_f32(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    cu_seqlens: &[u32],
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    causal: bool,
    sliding_window: Option<usize>,
) -> anyhow::Result<Vec<f32>> {
    ensure!(cu_seqlens.len() >= 2, "cu_seqlens must have >= 2 entries");
    let total_tokens = cu_seqlens[cu_seqlens.len() - 1] as usize;
    let q_stride = num_q_heads * head_dim;
    let kv_stride = num_kv_heads * head_dim;
    let mut out = vec![0.0_f32; total_tokens * q_stride];
    for b in 0..cu_seqlens.len() - 1 {
        let s0 = cu_seqlens[b] as usize;
        let s1 = cu_seqlens[b + 1] as usize;
        if s1 <= s0 {
            continue;
        }
        let slen = s1 - s0;
        let sub = sdpa_f32(
            &q[s0 * q_stride..s1 * q_stride],
            &k[s0 * kv_stride..s1 * kv_stride],
            &v[s0 * kv_stride..s1 * kv_stride],
            1,
            slen,
            num_q_heads,
            num_kv_heads,
            head_dim,
            causal,
            sliding_window,
        )?;
        out[s0 * q_stride..s1 * q_stride].copy_from_slice(&sub);
    }
    Ok(out)
}

#[expect(
    clippy::too_many_arguments,
    clippy::similar_names,
    reason = "varlen packed SDPA backward reference mirrors canonical FlashAttention varlen signature"
)]
fn sdpa_varlen_bwd_f32(
    d_out: &[f32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    out: &[f32],
    cu_seqlens: &[u32],
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    causal: bool,
    sliding_window: Option<usize>,
) -> anyhow::Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
    ensure!(cu_seqlens.len() >= 2, "cu_seqlens must have >= 2 entries");
    let total_tokens = cu_seqlens[cu_seqlens.len() - 1] as usize;
    let q_stride = num_q_heads * head_dim;
    let kv_stride = num_kv_heads * head_dim;
    let mut dq = vec![0.0_f32; total_tokens * q_stride];
    let mut dk = vec![0.0_f32; total_tokens * kv_stride];
    let mut dv = vec![0.0_f32; total_tokens * kv_stride];
    for b in 0..cu_seqlens.len() - 1 {
        let s0 = cu_seqlens[b] as usize;
        let s1 = cu_seqlens[b + 1] as usize;
        if s1 <= s0 {
            continue;
        }
        let slen = s1 - s0;
        let (sub_dq, sub_dk, sub_dv) = sdpa_bwd_f32(
            &d_out[s0 * q_stride..s1 * q_stride],
            &q[s0 * q_stride..s1 * q_stride],
            &k[s0 * kv_stride..s1 * kv_stride],
            &v[s0 * kv_stride..s1 * kv_stride],
            &out[s0 * q_stride..s1 * q_stride],
            1,
            slen,
            num_q_heads,
            num_kv_heads,
            head_dim,
            causal,
            sliding_window,
        )?;
        dq[s0 * q_stride..s1 * q_stride].copy_from_slice(&sub_dq);
        dk[s0 * kv_stride..s1 * kv_stride].copy_from_slice(&sub_dk);
        dv[s0 * kv_stride..s1 * kv_stride].copy_from_slice(&sub_dv);
    }
    Ok((dq, dk, dv))
}
