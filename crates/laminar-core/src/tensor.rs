//! High-level ergonomic symbolic `Graph` and `Tensor` API for Laminar.
//!
//! Provides a lightweight, PyTorch/MLX-style tracing front-end directly over [`ModelGraph`]:
//!
//! ```no_run
//! use laminar_core::{TargetSpec, graph::{DType, Dim}, nn, tensor::Graph};
//!
//! let g = Graph::new("mlp_block");
//! let x = g.input("x", [Dim::BatchSeq, Dim::Const(128)], DType::Bf16);
//! let norm = nn::RmsNorm::new(&g, "norm", 128, 1e-6, false, DType::Bf16);
//! let mlp = nn::SwiGluMlp::new(&g, "mlp", 128, 256, DType::Int4);
//! let y = x.clone() + mlp.forward(&norm.forward(&x));
//! g.output("out", &y);
//!
//! let _plan = g.compile(&TargetSpec::detect_local()).unwrap();
//! ```

use std::{
    cell::RefCell,
    collections::{BTreeMap, HashMap},
    ops::{Add, Mul},
    path::Path,
    rc::Rc,
};

use anyhow::{Context as _, ensure};
use serde::{Deserialize, Serialize};

use crate::{
    ModelConfig, TargetSpec,
    graph::{
        BufferKind, CheckpointSpan, CompileModelOptions, CompiledModelPlan, CustomAttr, DType, Dim,
        DistributedConfig, DistributedGraphReport, ExecTarget, GraphBackend as _, GraphInputs,
        GraphOutputs, MemoryTier, ModelGraph, OpKind, PointwiseOp, ReduceOp, ReferenceCpuBackend,
        Shape, TensorId, TrainConfig, TrainingGraphResult, apply_distributed_pass,
        build_training_graph, compile_model_graph, plan_memory,
    },
};

#[derive(Debug)]
struct GraphInner {
    graph: ModelGraph,
    checkpoint_spans: Vec<CheckpointSpan>,
    next_id: usize,
}

impl GraphInner {
    fn fresh_name(&mut self, prefix: &str, stem: &str) -> String {
        let idx = self.next_id;
        self.next_id += 1;
        if prefix.is_empty() {
            format!("{stem}_{idx}")
        } else {
            format!("{prefix}.{stem}_{idx}")
        }
    }

    fn scoped_name(prefix: &str, name: &str) -> String {
        if prefix.is_empty() {
            name.to_owned()
        } else {
            format!("{prefix}.{name}")
        }
    }
}

/// High-level symbolic computation graph builder.
///
/// Cloning a [`Graph`] is O(1) and shares the same underlying IR builder (scoped via
/// `Rc<RefCell<...>>`), so [`Tensor`] values can be combined naturally with `+`, `*`, and
/// chained methods without borrow-checker friction. Call [`Self::build`] to obtain an
/// immutable, `Send + Sync` [`ModelGraph`].
#[derive(Debug, Clone)]
pub struct Graph {
    inner: Rc<RefCell<GraphInner>>,
    prefix: String,
    layer: Option<usize>,
}

/// Numerical gradient verification report produced by [`Graph::check_gradients_cpu`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GradCheckReport {
    /// Maximum absolute error between autodiff and central finite differences across all parameters.
    pub max_abs_err: f64,
    /// Maximum relative error across all checked parameter elements.
    pub max_rel_err: f64,
    /// Per-parameter `(max_abs_err, max_rel_err)` breakdown.
    pub per_param: BTreeMap<String, (f64, f64)>,
    /// Total scalar parameter elements verified.
    pub checked_elems: usize,
    /// Whether all parameters passed `(rtol, atol)`.
    pub passed: bool,
}

/// End-to-end compiled training bundle produced by [`Graph::compile_train`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompiledTrainingPlan {
    /// Lowered forward + backward + optimizer graph, memory plan, and parameter mappings.
    pub training: TrainingGraphResult,
    /// Compiled multi-backend execution plan, kernels, manifest, and weight layout.
    pub compiled: CompiledModelPlan,
}

impl Graph {
    /// Creates a new empty high-level [`Graph`].
    #[must_use]
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            inner: Rc::new(RefCell::new(GraphInner {
                graph: ModelGraph::new(name),
                checkpoint_spans: Vec::new(),
                next_id: 0,
            })),
            prefix: String::new(),
            layer: None,
        }
    }

    /// Creates a named child scope sharing the same underlying graph (prefixes parameter & node names).
    #[must_use]
    pub fn scope(&self, name: impl AsRef<str>) -> Self {
        let seg = name.as_ref();
        let prefix = if self.prefix.is_empty() {
            seg.to_owned()
        } else if seg.is_empty() {
            self.prefix.clone()
        } else {
            format!("{}.{seg}", self.prefix)
        };
        Self {
            inner: Rc::clone(&self.inner),
            prefix,
            layer: self.layer,
        }
    }

    /// Creates a scoped view tagged with physical decoder `layer_idx` (enables per-layer checkpointing).
    #[must_use]
    pub fn layer_scope(&self, layer_idx: usize, name: impl AsRef<str>) -> Self {
        let mut scoped = self.scope(name);
        scoped.layer = Some(layer_idx);
        scoped
    }

    /// Wraps a forward subgraph closure in an explicit activation checkpoint span.
    ///
    /// When compiled with [`crate::graph::CheckpointPolicy::Explicit`] or
    /// [`crate::graph::CheckpointPolicy::AutoVram`], activations inside this span are discarded
    /// after forward and rematerialized on demand during backward.
    pub fn checkpoint<T>(&self, label: impl Into<String>, f: impl FnOnce(&Self) -> T) -> T {
        let start_node = self.inner.borrow().graph.nodes.len();
        let out = f(self);
        let end_node = self.inner.borrow().graph.nodes.len();
        if end_node > start_node {
            self.inner
                .borrow_mut()
                .checkpoint_spans
                .push(CheckpointSpan {
                    label: label.into(),
                    start_node,
                    end_node,
                });
        }
        out
    }

    /// Declares a graph input tensor (e.g. token IDs, hidden states, training targets).
    #[must_use]
    pub fn input(&self, name: impl AsRef<str>, shape: impl Into<Vec<Dim>>, dtype: DType) -> Tensor {
        let mut st = self.inner.borrow_mut();
        let full = GraphInner::scoped_name(&self.prefix, name.as_ref());
        let id = st.graph.add_input(full, dtype, Shape(shape.into()));
        Tensor {
            graph: self.clone(),
            id,
        }
    }

    /// Declares a frozen parameter weight (`requires_grad = false` by default).
    ///
    /// Chain `.trainable()` to mark it trainable for autodiff, or `.hf_key(...)` to bind an
    /// explicit Hugging Face safetensors key.
    #[must_use]
    pub fn param(&self, name: impl AsRef<str>, shape: impl Into<Vec<Dim>>, dtype: DType) -> Tensor {
        let mut st = self.inner.borrow_mut();
        let full = GraphInner::scoped_name(&self.prefix, name.as_ref());
        let id = st
            .graph
            .add_weight(full.clone(), dtype, Shape(shape.into()), Some(full));
        Tensor {
            graph: self.clone(),
            id,
        }
    }

    /// Declares a trainable parameter weight (`requires_grad = true`).
    #[must_use]
    pub fn trainable_param(
        &self,
        name: impl AsRef<str>,
        shape: impl Into<Vec<Dim>>,
        dtype: DType,
    ) -> Tensor {
        self.param(name, shape, dtype).trainable()
    }

    /// Declares a persistent KV cache tensor.
    #[must_use]
    pub fn kv_cache(
        &self,
        name: impl AsRef<str>,
        shape: impl Into<Vec<Dim>>,
        dtype: DType,
    ) -> Tensor {
        let mut st = self.inner.borrow_mut();
        let full = GraphInner::scoped_name(&self.prefix, name.as_ref());
        let id = st.graph.add_kv_cache(full, dtype, Shape(shape.into()));
        Tensor {
            graph: self.clone(),
            id,
        }
    }

    /// Declares a persistent recurrent or convolution state tensor.
    #[must_use]
    pub fn state(&self, name: impl AsRef<str>, shape: impl Into<Vec<Dim>>, dtype: DType) -> Tensor {
        let mut st = self.inner.borrow_mut();
        let full = GraphInner::scoped_name(&self.prefix, name.as_ref());
        let id = st.graph.add_state(full, dtype, Shape(shape.into()));
        Tensor {
            graph: self.clone(),
            id,
        }
    }

    /// Marks `tensor` as a named graph output.
    pub fn output(&self, _name: impl AsRef<str>, tensor: &Tensor) {
        self.inner.borrow_mut().graph.mark_output(tensor.id);
    }

    /// Returns all checkpoint spans registered via [`Self::checkpoint`].
    #[must_use]
    pub fn checkpoint_spans(&self) -> Vec<CheckpointSpan> {
        self.inner.borrow().checkpoint_spans.clone()
    }

    /// Freezes and clones the underlying immutable [`ModelGraph`], validating SSA invariants.
    pub fn build(&self) -> anyhow::Result<ModelGraph> {
        let g = self.inner.borrow().graph.clone();
        g.validate()?;
        Ok(g)
    }

    /// Builds a [`Graph`] directly from a Hugging Face `config.json` path (returning `(graph, output_tensor)`).
    pub fn from_hf_config(
        config_path: impl AsRef<Path>,
        weight_dtype: DType,
        act_dtype: DType,
    ) -> anyhow::Result<(Self, Tensor, Tensor)> {
        let cfg = ModelConfig::load(config_path.as_ref())?;
        Self::from_model_config(&cfg, weight_dtype, act_dtype)
    }

    /// Builds a canonical transformer [`Graph`] from a [`ModelConfig`] using `nn::TransformerBlock`,
    /// returning `(graph, token_ids_input, logits_output)`.
    #[expect(
        clippy::too_many_lines,
        reason = "unpacks ModelConfig variants into a canonical TransformerBlock graph"
    )]
    pub fn from_model_config(
        cfg: &ModelConfig,
        weight_dtype: DType,
        act_dtype: DType,
    ) -> anyhow::Result<(Self, Tensor, Tensor)> {
        let (
            name,
            hidden,
            layers,
            vocab,
            n_heads,
            n_kv,
            head_dim,
            inter,
            eps,
            rope_theta,
            one_plus,
        ) = match cfg {
            ModelConfig::Transformer(_arch, t) => {
                let n_kv = t.num_key_value_heads.unwrap_or(t.num_attention_heads);
                let hd = t.head_dim.unwrap_or(t.hidden_size / t.num_attention_heads);
                let inter = t.intermediate_size.unwrap_or(t.hidden_size * 4);
                let one_plus = t.model_type.to_ascii_lowercase().contains("gemma");
                (
                    t.model_type.clone(),
                    t.hidden_size,
                    t.num_hidden_layers,
                    t.vocab_size,
                    t.num_attention_heads,
                    n_kv,
                    hd,
                    inter,
                    t.rms_norm_eps,
                    t.rope_theta,
                    one_plus,
                )
            }
            ModelConfig::Qwen4Moe(q) => {
                let inter = q
                    .moe_intermediate_size
                    .max(q.shared_expert_intermediate_size);
                (
                    "qwen4_moe".to_owned(),
                    q.hidden_size,
                    q.num_hidden_layers,
                    q.vocab_size,
                    q.num_attention_heads,
                    q.num_key_value_heads,
                    q.head_dim,
                    inter,
                    q.rms_norm_eps,
                    q.rope_parameters.rope_theta,
                    true,
                )
            }
            ModelConfig::Inkling2(t) => {
                let n_kv = t.num_key_value_heads;
                let hd = t.head_dim;
                let inter = t.intermediate_size;
                (
                    "inkling2".to_owned(),
                    t.hidden_size,
                    t.num_hidden_layers,
                    t.vocab_size,
                    t.num_attention_heads,
                    n_kv,
                    hd,
                    inter,
                    t.rms_norm_eps,
                    1_000_000.0,
                    true,
                )
            }
            ModelConfig::Other(o) => {
                let hidden = o.hidden_size.unwrap_or(2048);
                let n_heads = o.num_attention_heads.unwrap_or(16);
                let n_kv = o.num_key_value_heads.unwrap_or(n_heads);
                let hd = o.head_dim.unwrap_or(hidden / n_heads.max(1));
                (
                    o.model_type.clone().unwrap_or_else(|| "generic".to_owned()),
                    hidden,
                    o.num_hidden_layers.unwrap_or(16),
                    o.vocab_size.unwrap_or(32_000),
                    n_heads,
                    n_kv,
                    hd,
                    o.intermediate_size.unwrap_or(hidden * 4),
                    1e-6_f32,
                    1_000_000.0,
                    false,
                )
            }
        };

        let g = Self::new(name);
        let tokens = g.input("input_ids", [Dim::BatchSeq], DType::U32);
        let embed_w = g
            .param(
                "model.embed_tokens.weight",
                [Dim::Const(vocab), Dim::Const(hidden)],
                act_dtype,
            )
            .hf_key("model.embed_tokens.weight");
        let mut h = tokens.embed(&embed_w, vocab, hidden);

        for l in 0..layers {
            let scope = g.layer_scope(l, format!("model.layers.{l}"));
            let block = crate::nn::TransformerBlock::new(
                &scope,
                &crate::nn::TransformerBlockConfig {
                    hidden_size: hidden,
                    intermediate_size: inter,
                    num_q_heads: n_heads,
                    num_kv_heads: n_kv,
                    head_dim,
                    rms_norm_eps: eps,
                    one_plus_weight: one_plus,
                    rope_theta,
                    weight_dtype,
                    act_dtype,
                    lora: None,
                },
            );
            h = block.forward(&h);
        }

        let final_norm =
            crate::nn::RmsNorm::new(&g, "model.norm", hidden, eps, one_plus, act_dtype);
        let h_norm = final_norm.forward(&h);
        let lm_w = g
            .param(
                "lm_head.weight",
                [Dim::Const(vocab), Dim::Const(hidden)],
                weight_dtype,
            )
            .hf_key("lm_head.weight");
        let logits = h_norm.lm_head(&lm_w, vocab);
        g.output("logits", &logits);

        Ok((g, tokens, logits))
    }

    /// Compiles this forward graph for `target` with default options.
    pub fn compile(&self, target: &TargetSpec) -> anyhow::Result<CompiledModelPlan> {
        self.compile_with(target, CompileModelOptions::default())
    }

    /// Compiles this forward graph for `target` with explicit [`CompileModelOptions`].
    pub fn compile_with(
        &self,
        target: &TargetSpec,
        opts: CompileModelOptions,
    ) -> anyhow::Result<CompiledModelPlan> {
        let model_graph = self.build()?;
        compile_model_graph(&model_graph, target, opts)
    }

    /// Compiles this forward graph for `target` and exports all deduplicated, fused,
    /// target-tuned kernels as canonically formatted `.lam` source.
    pub fn to_lam(&self, target: &TargetSpec) -> anyhow::Result<String> {
        Ok(self.compile(target)?.to_lam())
    }

    /// Compiles this forward graph with explicit [`CompileModelOptions`] and exports all
    /// deduplicated, target-tuned kernels as canonically formatted `.lam` source.
    pub fn to_lam_with(
        &self,
        target: &TargetSpec,
        opts: CompileModelOptions,
    ) -> anyhow::Result<String> {
        Ok(self.compile_with(target, opts)?.to_lam())
    }

    /// Lowers this forward graph + `loss` into a complete training graph (autodiff + checkpointing
    /// + optimizer) and returns the [`TrainingGraphResult`].
    pub fn build_training(
        &self,
        loss: &Tensor,
        cfg: &TrainConfig,
        target: Option<&TargetSpec>,
    ) -> anyhow::Result<TrainingGraphResult> {
        let forward = self.build()?;
        let mut effective = cfg.clone();
        if effective.checkpoint_spans.is_empty() {
            effective.checkpoint_spans = self.checkpoint_spans();
        }
        build_training_graph(&forward, loss.id, &effective, target)
    }

    /// Compiles a complete forward + backward + optimizer training plan for `target`.
    pub fn compile_train(
        &self,
        loss: &Tensor,
        cfg: &TrainConfig,
        target: &TargetSpec,
    ) -> anyhow::Result<CompiledTrainingPlan> {
        let training = self.build_training(loss, cfg, Some(target))?;
        let opts = CompileModelOptions {
            batch: cfg.batch,
            seq_len: cfg.seq_len,
            ..CompileModelOptions::default()
        };
        let compiled = compile_model_graph(&training.graph, target, opts)?;
        Ok(CompiledTrainingPlan { training, compiled })
    }

    /// Executes this graph on the pure-Rust `f32` reference CPU interpreter ([`ReferenceCpuBackend`]).
    ///
    /// Automatically promotes non-`F32` floating tensors (such as `Bf16`, `F16`, `Int4`, `Nvfp4`)
    /// to `F32` inside a temporary evaluation clone so high-level quantized/BF16 graphs can be
    /// numerically inspected on CPU with zero setup.
    pub fn eval_cpu(&self, inputs: &GraphInputs) -> anyhow::Result<GraphOutputs> {
        let mut g = self.build()?;
        promote_floats_to_f32(&mut g);
        let plan = plan_memory(&g, inputs.batch, inputs.seq_len, 0)?;
        let mut backend = ReferenceCpuBackend::new();
        backend.execute(&g, &plan, inputs)
    }

    /// Verifies reverse-mode autodiff gradients against central finite differences
    /// `(L(w + eps) - L(w - eps)) / (2 * eps)` on every trainable parameter using `ReferenceCpuBackend`.
    pub fn check_gradients_cpu(
        &self,
        loss: &Tensor,
        inputs: &GraphInputs,
        eps: f32,
        rtol: f64,
        atol: f64,
    ) -> anyhow::Result<GradCheckReport> {
        ensure!(eps > 0.0, "finite-difference eps must be > 0");
        let train_cfg = TrainConfig::grads_only().shape(inputs.batch, inputs.seq_len);
        let mut train_res = self.build_training(loss, &train_cfg, None)?;
        promote_floats_to_f32(&mut train_res.graph);
        let train_plan = plan_memory(&train_res.graph, inputs.batch, inputs.seq_len, 0)?;
        let mut backend = ReferenceCpuBackend::new();
        let analytic_out = backend.execute(&train_res.graph, &train_plan, inputs)?;

        let mut fwd_eval = self.build()?;
        fwd_eval.mark_output(loss.id);
        promote_floats_to_f32(&mut fwd_eval);
        let fwd_plan = plan_memory(&fwd_eval, inputs.batch, inputs.seq_len, 0)?;

        let mut max_abs_err = 0.0_f64;
        let mut max_rel_err = 0.0_f64;
        let mut checked_elems = 0usize;
        let mut per_param = BTreeMap::new();
        let mut passed = true;

        for (key, &grad_id) in &train_res.param_grads {
            let analytic = analytic_out
                .tensors
                .get(&grad_id)
                .with_context(|| format!("missing analytic gradient output for {key:?}"))?
                .as_f32()?;
            let base_w = inputs
                .weights
                .get(key)
                .with_context(|| format!("missing weight {key:?} in GraphInputs"))?;
            ensure!(
                analytic.len() == base_w.len(),
                "gradient len {} != weight len {} for {key:?}",
                analytic.len(),
                base_w.len()
            );

            let mut p_abs = 0.0_f64;
            let mut p_rel = 0.0_f64;
            let mut perturbed = inputs.clone();
            for i in 0..base_w.len() {
                let w_mut = perturbed
                    .weights
                    .get_mut(key)
                    .expect("weight key present in clone");
                w_mut[i] = base_w[i] + eps;
                let l_plus = backend
                    .execute(&fwd_eval, &fwd_plan, &perturbed)?
                    .tensors
                    .get(&loss.id)
                    .context("missing loss output")?
                    .as_f32()?[0];

                let w_mut = perturbed
                    .weights
                    .get_mut(key)
                    .expect("weight key present in clone");
                w_mut[i] = base_w[i] - eps;
                let l_minus = backend
                    .execute(&fwd_eval, &fwd_plan, &perturbed)?
                    .tensors
                    .get(&loss.id)
                    .context("missing loss output")?
                    .as_f32()?[0];

                let w_mut = perturbed
                    .weights
                    .get_mut(key)
                    .expect("weight key present in clone");
                w_mut[i] = base_w[i];

                let numeric = f64::from(l_plus - l_minus) / (2.0 * f64::from(eps));
                let a = f64::from(analytic[i]);
                let abs_err = (a - numeric).abs();
                let denom = numeric.abs().max(a.abs()).max(1e-8);
                let rel_err = abs_err / denom;
                p_abs = p_abs.max(abs_err);
                p_rel = p_rel.max(rel_err);
                if abs_err > atol + rtol * numeric.abs().max(a.abs()) {
                    passed = false;
                }
                checked_elems += 1;
            }
            max_abs_err = max_abs_err.max(p_abs);
            max_rel_err = max_rel_err.max(p_rel);
            per_param.insert(key.clone(), (p_abs, p_rel));
        }

        Ok(GradCheckReport {
            max_abs_err,
            max_rel_err,
            per_param,
            checked_elems,
            passed,
        })
    }

    fn emit_op(
        &self,
        op: OpKind,
        inputs: Vec<TensorId>,
        out_specs: Vec<(&str, DType, Shape)>,
        label_stem: &str,
    ) -> Vec<Tensor> {
        let mut st = self.inner.borrow_mut();
        let label = st.fresh_name(&self.prefix, label_stem);
        let mut out_ids = Vec::with_capacity(out_specs.len());
        for (stem, dtype, shape) in out_specs {
            let tname = st.fresh_name(&self.prefix, stem);
            let tid = st.graph.add_activation(tname, dtype, shape);
            out_ids.push(tid);
        }
        st.graph
            .add_node(op, inputs, out_ids.clone(), self.layer, label);
        drop(st);
        out_ids
            .into_iter()
            .map(|id| Tensor {
                graph: self.clone(),
                id,
            })
            .collect()
    }
}

/// Promotes all non-integer dtypes to `DType::F32` for exact CPU reference evaluation.
pub(crate) fn promote_floats_to_f32(graph: &mut ModelGraph) {
    for desc in &mut graph.tensors {
        if !matches!(
            desc.dtype,
            DType::U8 | DType::U16 | DType::U32 | DType::I32 | DType::I64 | DType::U64
        ) {
            desc.dtype = DType::F32;
        }
    }
}

/// Symbolic tensor handle inside a [`Graph`].
#[derive(Debug, Clone)]
pub struct Tensor {
    graph: Graph,
    id: TensorId,
}

impl Tensor {
    /// Underlying [`TensorId`] inside the [`ModelGraph`].
    #[must_use]
    pub const fn id(&self) -> TensorId {
        self.id
    }

    /// Owning [`Graph`] handle.
    #[must_use]
    pub fn graph(&self) -> &Graph {
        &self.graph
    }

    /// Symbolic shape of this tensor.
    #[must_use]
    pub fn shape(&self) -> Shape {
        self.graph
            .inner
            .borrow()
            .graph
            .tensor(self.id)
            .shape
            .clone()
    }

    /// Storage dtype of this tensor.
    #[must_use]
    pub fn dtype(&self) -> DType {
        self.graph.inner.borrow().graph.tensor(self.id).dtype
    }

    /// Buffer kind of this tensor.
    #[must_use]
    pub fn kind(&self) -> BufferKind {
        self.graph.inner.borrow().graph.tensor(self.id).kind
    }

    /// Whether reverse-mode autodiff differentiates wrt this tensor.
    #[must_use]
    pub fn requires_grad(&self) -> bool {
        self.graph
            .inner
            .borrow()
            .graph
            .tensor(self.id)
            .requires_grad
    }

    /// Marks this tensor as requiring gradients (chainable).
    #[must_use]
    pub fn trainable(self) -> Self {
        self.graph
            .inner
            .borrow_mut()
            .graph
            .set_requires_grad(self.id, true);
        self
    }

    /// Marks this tensor as frozen (`requires_grad = false`, chainable).
    #[must_use]
    pub fn frozen(self) -> Self {
        self.graph
            .inner
            .borrow_mut()
            .graph
            .set_requires_grad(self.id, false);
        self
    }

    /// Binds an explicit Hugging Face safetensors weight key to this parameter tensor.
    #[must_use]
    pub fn hf_key(self, key: impl Into<String>) -> Self {
        self.graph.inner.borrow_mut().graph.tensors[self.id.index()].weight_key = Some(key.into());
        self
    }

    /// Sets the physical [`MemoryTier`] placement of this tensor.
    #[must_use]
    pub fn tier(self, placement: MemoryTier) -> Self {
        self.graph
            .inner
            .borrow_mut()
            .graph
            .set_tensor_placement(self.id, placement);
        self
    }

    /// Token embedding lookup `embed_weight[self]`.
    #[must_use]
    pub fn embed(&self, weight: &Self, vocab_size: usize, hidden_size: usize) -> Self {
        let mut out_dims = self.shape().0;
        out_dims.push(Dim::Const(hidden_size));
        self.graph.emit_op(
            OpKind::Embed {
                vocab_size,
                hidden_size,
            },
            vec![self.id, weight.id],
            vec![("embed", weight.dtype(), Shape(out_dims))],
            "embed",
        )[0]
        .clone()
    }

    /// Standard RMSNorm `x / rms(x) * weight`.
    #[must_use]
    pub fn rms_norm(&self, weight: &Self, eps: f32) -> Self {
        self.rms_norm_ex(weight, eps, false)
    }

    /// Qwen/Gemma `(1 + weight)` RMSNorm `x / rms(x) * (1 + weight)`.
    #[must_use]
    pub fn rms_norm_one_plus(&self, weight: &Self, eps: f32) -> Self {
        self.rms_norm_ex(weight, eps, true)
    }

    /// RMSNorm with explicit `one_plus_weight` control.
    #[must_use]
    pub fn rms_norm_ex(&self, weight: &Self, eps: f32, one_plus_weight: bool) -> Self {
        self.graph.emit_op(
            OpKind::RmsNorm {
                eps,
                one_plus_weight,
            },
            vec![self.id, weight.id],
            vec![("norm", self.dtype(), self.shape())],
            "rms_norm",
        )[0]
        .clone()
    }

    /// Dense linear projection `self @ weight^T` (`weight` shape `[out_features, in_features]`).
    #[must_use]
    pub fn linear(&self, weight: &Self) -> Self {
        let w_shape = weight.shape();
        let (out_features, in_features) = match w_shape.0.as_slice() {
            [Dim::Const(o), Dim::Const(i)] => (*o, *i),
            _ => panic!("linear weight must have static 2D shape [out, in], got {w_shape}"),
        };
        let mut out_dims = self.shape().0;
        if let Some(last) = out_dims.last_mut() {
            *last = Dim::Const(out_features);
        }
        self.graph.emit_op(
            OpKind::Linear {
                in_features,
                out_features,
                weight_dtype: weight.dtype(),
                has_bias: false,
            },
            vec![self.id, weight.id],
            vec![("linear", self.dtype(), Shape(out_dims))],
            "linear",
        )[0]
        .clone()
    }

    /// Dense linear projection with additive bias `self @ weight^T + bias`.
    #[must_use]
    pub fn linear_bias(&self, weight: &Self, bias: &Self) -> Self {
        let w_shape = weight.shape();
        let (out_features, in_features) = match w_shape.0.as_slice() {
            [Dim::Const(o), Dim::Const(i)] => (*o, *i),
            _ => panic!("linear weight must have static 2D shape [out, in], got {w_shape}"),
        };
        let mut out_dims = self.shape().0;
        if let Some(last) = out_dims.last_mut() {
            *last = Dim::Const(out_features);
        }
        self.graph.emit_op(
            OpKind::Linear {
                in_features,
                out_features,
                weight_dtype: weight.dtype(),
                has_bias: true,
            },
            vec![self.id, weight.id, bias.id],
            vec![("linear", self.dtype(), Shape(out_dims))],
            "linear",
        )[0]
        .clone()
    }

    /// Elementwise SwiGLU gate `silu(self) * up`.
    #[must_use]
    pub fn silu_mul(&self, up: &Self) -> Self {
        self.graph.emit_op(
            OpKind::SiluMul,
            vec![self.id, up.id],
            vec![("silu_mul", self.dtype(), self.shape())],
            "silu_mul",
        )[0]
        .clone()
    }

    /// Elementwise GELU activation.
    #[must_use]
    pub fn gelu(&self) -> Self {
        self.graph.emit_op(
            OpKind::Gelu,
            vec![self.id],
            vec![("gelu", self.dtype(), self.shape())],
            "gelu",
        )[0]
        .clone()
    }

    /// Elementwise constant scaling `self * factor`.
    #[must_use]
    pub fn scale(&self, factor: f32) -> Self {
        self.graph.emit_op(
            OpKind::Scale { factor },
            vec![self.id],
            vec![("scale", self.dtype(), self.shape())],
            "scale",
        )[0]
        .clone()
    }

    /// Rotary positional embedding applied to `(self = q, k)`.
    #[must_use]
    pub fn rope(
        &self,
        k: &Self,
        head_dim: usize,
        rope_theta: f64,
        partial_rotary_dim: Option<usize>,
    ) -> (Self, Self) {
        let outs = self.graph.emit_op(
            OpKind::Rope {
                head_dim,
                rope_theta,
                partial_rotary_dim,
                mrope: false,
            },
            vec![self.id, k.id],
            vec![
                ("q_rot", self.dtype(), self.shape()),
                ("k_rot", k.dtype(), k.shape()),
            ],
            "rope",
        );
        (outs[0].clone(), outs[1].clone())
    }

    /// Grouped-query scaled dot-product attention over `(self = q, k, v)`.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors canonical OpKind::Sdpa attributes cleanly"
    )]
    #[must_use]
    pub fn sdpa(
        &self,
        k: &Self,
        v: &Self,
        num_q_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        causal: bool,
        sliding_window: Option<usize>,
        kv_cache: Option<&Self>,
    ) -> Self {
        let mut inputs = vec![self.id, k.id, v.id];
        let kv_dtype = if let Some(cache) = kv_cache {
            inputs.push(cache.id);
            cache.dtype()
        } else {
            k.dtype()
        };
        self.graph.emit_op(
            OpKind::Sdpa {
                num_q_heads,
                num_kv_heads,
                head_dim,
                causal,
                sliding_window,
                kv_dtype,
                varlen: false,
            },
            inputs,
            vec![("attn_out", self.dtype(), self.shape())],
            "sdpa",
        )[0]
        .clone()
    }

    /// Output vocabulary projection `self @ lm_head_weight^T`.
    #[must_use]
    pub fn lm_head(&self, weight: &Self, vocab_size: usize) -> Self {
        let hidden_size = match self.shape().0.last() {
            Some(Dim::Const(h)) => *h,
            _ => match weight.shape().0.as_slice() {
                [Dim::Const(_), Dim::Const(h)] => *h,
                _ => panic!("lm_head requires static hidden_size dimension"),
            },
        };
        let mut out_dims = self.shape().0;
        if let Some(last) = out_dims.last_mut() {
            *last = Dim::Const(vocab_size);
        }
        self.graph.emit_op(
            OpKind::LmHead {
                vocab_size,
                hidden_size,
                weight_dtype: weight.dtype(),
            },
            vec![self.id, weight.id],
            vec![("logits", DType::F32, Shape(out_dims))],
            "lm_head",
        )[0]
        .clone()
    }

    /// Cast or block-quantize activations to `dst_dtype`.
    #[must_use]
    pub fn cast(&self, dst_dtype: DType) -> Self {
        self.graph.emit_op(
            OpKind::CastQuant { dst_dtype },
            vec![self.id],
            vec![("cast", dst_dtype, self.shape())],
            "cast",
        )[0]
        .clone()
    }

    /// Fused online log-sum-exp cross-entropy loss against integer `targets`.
    #[must_use]
    pub fn cross_entropy(
        &self,
        targets: &Self,
        vocab_size: usize,
        ignore_index: Option<u32>,
    ) -> Self {
        self.graph.emit_op(
            OpKind::CrossEntropyLoss {
                vocab_size,
                ignore_index,
            },
            vec![self.id, targets.id],
            vec![("loss", DType::F32, Shape(vec![Dim::Const(1)]))],
            "cross_entropy",
        )[0]
        .clone()
    }

    /// Mean-squared error loss `mean((self - target)^2)` returning scalar `[1]`.
    #[must_use]
    pub fn mse_loss(&self, target: &Self) -> Self {
        self.graph.emit_op(
            OpKind::MseLoss,
            vec![self.id, target.id],
            vec![("mse_loss", DType::F32, Shape(vec![Dim::Const(1)]))],
            "mse_loss",
        )[0]
        .clone()
    }

    /// Standard LayerNorm `(x - mean) * rsqrt(var + eps) * weight (+ bias)`.
    #[must_use]
    pub fn layer_norm(&self, weight: &Self, bias: Option<&Self>, eps: f32) -> Self {
        let mut ins = vec![self.id, weight.id];
        if let Some(b) = bias {
            ins.push(b.id);
        }
        self.graph.emit_op(
            OpKind::LayerNorm {
                eps,
                has_bias: bias.is_some(),
            },
            ins,
            vec![("ln", self.dtype(), self.shape())],
            "layer_norm",
        )[0]
        .clone()
    }

    /// Numerically stable softmax along `axis` (default `-1`).
    #[must_use]
    pub fn softmax(&self, axis: i32) -> Self {
        self.graph.emit_op(
            OpKind::Softmax { axis },
            vec![self.id],
            vec![("softmax", self.dtype(), self.shape())],
            "softmax",
        )[0]
        .clone()
    }

    /// Deterministic Philox-seeded dropout for activation-checkpoint-safe training.
    #[must_use]
    pub fn dropout(&self, p: f32, seed: u64) -> Self {
        self.graph.emit_op(
            OpKind::Dropout { p, seed },
            vec![self.id],
            vec![("dropout", self.dtype(), self.shape())],
            "dropout",
        )[0]
        .clone()
    }

    /// Generic unary elementwise operation.
    #[must_use]
    pub fn unary(&self, op: PointwiseOp) -> Self {
        self.graph.emit_op(
            OpKind::Unary { op },
            vec![self.id],
            vec![(op.label(), self.dtype(), self.shape())],
            op.label(),
        )[0]
        .clone()
    }

    /// Generic binary elementwise operation.
    #[must_use]
    pub fn binary(&self, rhs: &Self, op: PointwiseOp) -> Self {
        self.graph.emit_op(
            OpKind::Binary { op },
            vec![self.id, rhs.id],
            vec![(op.label(), self.dtype(), self.shape())],
            op.label(),
        )[0]
        .clone()
    }

    /// Ternary select `self != 0 ? a : b`.
    #[must_use]
    pub fn where_select(&self, a: &Self, b: &Self) -> Self {
        self.graph.emit_op(
            OpKind::Where,
            vec![self.id, a.id, b.id],
            vec![("where", a.dtype(), a.shape())],
            "where",
        )[0]
        .clone()
    }

    /// General axis reduction (`Sum`, `Mean`, `Max`, `Min`).
    #[must_use]
    pub fn reduce(&self, op: ReduceOp, axis: i32, keep_dim: bool) -> Self {
        let mut dims = self.shape().0;
        let rank = dims.len();
        let ax = if axis < 0 {
            rank.saturating_sub(usize::try_from(-axis).unwrap_or(1))
        } else {
            usize::try_from(axis)
                .unwrap_or(0)
                .min(rank.saturating_sub(1))
        };
        if keep_dim {
            if let Some(d) = dims.get_mut(ax) {
                *d = Dim::Const(1);
            }
        } else if ax < dims.len() {
            dims.remove(ax);
            if dims.is_empty() {
                dims.push(Dim::Const(1));
            }
        }
        self.graph.emit_op(
            OpKind::AxisReduce { op, axis, keep_dim },
            vec![self.id],
            vec![(op.label(), self.dtype(), Shape(dims))],
            op.label(),
        )[0]
        .clone()
    }

    /// Batched matrix multiplication `op(self) @ op(rhs)`.
    #[must_use]
    pub fn bmm(&self, rhs: &Self, trans_a: bool, trans_b: bool) -> Self {
        let a_dims = self.shape().0;
        let b_dims = rhs.shape().0;
        let mut out_dims = a_dims[..a_dims.len().saturating_sub(2)].to_vec();
        let m = if trans_a {
            a_dims[a_dims.len() - 1].clone()
        } else {
            a_dims[a_dims.len() - 2].clone()
        };
        let n = if trans_b {
            b_dims[b_dims.len() - 2].clone()
        } else {
            b_dims[b_dims.len() - 1].clone()
        };
        out_dims.push(m);
        out_dims.push(n);
        self.graph.emit_op(
            OpKind::Bmm { trans_a, trans_b },
            vec![self.id, rhs.id],
            vec![("bmm", self.dtype(), Shape(out_dims))],
            "bmm",
        )[0]
        .clone()
    }

    /// Logical reshape preserving element count.
    #[must_use]
    pub fn reshape(&self, target_shape: impl Into<Vec<Dim>>) -> Self {
        let shape = Shape(target_shape.into());
        self.graph.emit_op(
            OpKind::Reshape {
                target_shape: shape.clone(),
            },
            vec![self.id],
            vec![("reshape", self.dtype(), shape)],
            "reshape",
        )[0]
        .clone()
    }

    /// Swaps `axis0` and `axis1`.
    #[must_use]
    pub fn transpose(&self, axis0: usize, axis1: usize) -> Self {
        let mut shape_dims = self.shape().0;
        if axis0 < shape_dims.len() && axis1 < shape_dims.len() {
            shape_dims.swap(axis0, axis1);
        }
        self.graph.emit_op(
            OpKind::Transpose {
                dim0: axis0,
                dim1: axis1,
            },
            vec![self.id],
            vec![("transpose", self.dtype(), Shape(shape_dims))],
            "transpose",
        )[0]
        .clone()
    }

    /// Packed variable-length FlashAttention-2 indexed by `cu_seqlens` (`U32 [B + 1]`).
    #[must_use]
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors canonical varlen FlashAttention signature"
    )]
    pub fn sdpa_varlen(
        &self,
        k: &Self,
        v: &Self,
        cu_seqlens: &Self,
        num_q_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        causal: bool,
        sliding_window: Option<usize>,
    ) -> Self {
        self.graph.emit_op(
            OpKind::Sdpa {
                num_q_heads,
                num_kv_heads,
                head_dim,
                causal,
                sliding_window,
                kv_dtype: k.dtype(),
                varlen: true,
            },
            vec![self.id, k.id, v.id, k.id, cu_seqlens.id],
            vec![("attn_varlen", self.dtype(), self.shape())],
            "sdpa_varlen",
        )[0]
        .clone()
    }

    /// User-registered custom op with typed attributes and optional reverse-mode `vjp_op`.
    #[must_use]
    pub fn custom_op(
        graph: &Graph,
        name: impl Into<String>,
        inputs: &[&Self],
        outputs: Vec<(&str, DType, Shape)>,
        attrs: BTreeMap<String, CustomAttr>,
        vjp_op: Option<String>,
    ) -> Vec<Self> {
        let op_name = name.into();
        let in_ids: Vec<TensorId> = inputs.iter().map(|t| t.id).collect();
        graph.emit_op(
            OpKind::Custom {
                name: op_name.clone(),
                attrs,
                vjp_op,
            },
            in_ids,
            outputs,
            &op_name,
        )
    }

    /// Collective `AllReduce` across `world_size` ranks.
    #[must_use]
    pub fn all_reduce(&self, world_size: usize) -> Self {
        self.graph.emit_op(
            OpKind::AllReduce { world_size },
            vec![self.id],
            vec![("allreduce", self.dtype(), self.shape())],
            "all_reduce",
        )[0]
        .clone()
    }

    /// Applies an SPMD distributed sharding pass to this graph's immutable snapshot.
    pub fn apply_distributed(
        graph: &Graph,
        cfg: &DistributedConfig,
    ) -> anyhow::Result<DistributedGraphReport> {
        apply_distributed_pass(&graph.build()?, cfg)
    }

    /// Mixture-of-Experts top-k router returning `(expert_indices, expert_weights)`.
    #[must_use]
    pub fn moe_route(
        &self,
        router_weight: &Self,
        num_experts: usize,
        top_k: usize,
        norm_topk_prob: bool,
    ) -> (Self, Self) {
        let outs = self.graph.emit_op(
            OpKind::MoeRoute {
                num_experts,
                top_k,
                norm_topk_prob,
            },
            vec![self.id, router_weight.id],
            vec![
                (
                    "moe_indices",
                    DType::U32,
                    Shape(vec![Dim::BatchSeq, Dim::Const(top_k)]),
                ),
                (
                    "moe_weights",
                    DType::F32,
                    Shape(vec![Dim::BatchSeq, Dim::Const(top_k)]),
                ),
            ],
            "moe_route",
        );
        (outs[0].clone(), outs[1].clone())
    }

    /// Mixture-of-Experts routed SwiGLU FFN.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors OpKind::MoeExpertFfn attributes cleanly"
    )]
    #[must_use]
    pub fn moe_ffn(
        &self,
        indices: &Self,
        weights: &Self,
        experts_weight: &Self,
        num_experts: usize,
        top_k: usize,
        hidden_size: usize,
        intermediate_size: usize,
    ) -> Self {
        self.graph.emit_op(
            OpKind::MoeExpertFfn {
                num_experts,
                top_k,
                hidden_size,
                intermediate_size,
                weight_dtype: experts_weight.dtype(),
                target: ExecTarget::Auto,
            },
            vec![self.id, indices.id, weights.id, experts_weight.id],
            vec![("moe_out", self.dtype(), self.shape())],
            "moe_ffn",
        )[0]
        .clone()
    }

    /// Elementwise addition `self + rhs`.
    #[must_use]
    pub fn add_tensor(&self, rhs: &Self) -> Self {
        self.graph.emit_op(
            OpKind::Add,
            vec![self.id, rhs.id],
            vec![("add", self.dtype(), self.shape())],
            "add",
        )[0]
        .clone()
    }

    /// Elementwise multiplication `self * rhs`.
    #[must_use]
    pub fn mul_tensor(&self, rhs: &Self) -> Self {
        self.graph.emit_op(
            OpKind::Mul,
            vec![self.id, rhs.id],
            vec![("mul", self.dtype(), self.shape())],
            "mul",
        )[0]
        .clone()
    }
}

impl Add for Tensor {
    type Output = Self;

    fn add(self, rhs: Self) -> Self::Output {
        self.add_tensor(&rhs)
    }
}

impl Add<&Tensor> for &Tensor {
    type Output = Tensor;

    fn add(self, rhs: &Tensor) -> Self::Output {
        self.add_tensor(rhs)
    }
}

impl Add<&Tensor> for Tensor {
    type Output = Self;

    fn add(self, rhs: &Self) -> Self::Output {
        self.add_tensor(rhs)
    }
}

impl Mul for Tensor {
    type Output = Self;

    fn mul(self, rhs: Self) -> Self::Output {
        self.mul_tensor(&rhs)
    }
}

impl Mul<&Tensor> for &Tensor {
    type Output = Tensor;

    fn mul(self, rhs: &Tensor) -> Self::Output {
        self.mul_tensor(rhs)
    }
}

impl Mul<&Tensor> for Tensor {
    type Output = Self;

    fn mul(self, rhs: &Self) -> Self::Output {
        self.mul_tensor(rhs)
    }
}

/// Convenience builder for [`GraphInputs`] keyed by [`Tensor`] handles and weight names.
#[derive(Debug, Clone)]
pub struct CpuInputsBuilder {
    inner: GraphInputs,
}

impl CpuInputsBuilder {
    /// Creates an empty input bundle for concrete `(batch, seq_len)`.
    #[must_use]
    pub fn new(batch: usize, seq_len: usize) -> Self {
        Self {
            inner: GraphInputs {
                batch,
                seq_len,
                tensors: HashMap::new(),
                weights: HashMap::new(),
                optimizer_states: HashMap::new(),
            },
        }
    }

    /// Binds an `f32` input tensor payload.
    #[must_use]
    pub fn f32(mut self, tensor: &Tensor, data: Vec<f32>) -> Self {
        self.inner
            .tensors
            .insert(tensor.id(), crate::graph::TensorData::F32(data));
        self
    }

    /// Binds a `u32` input tensor payload (token IDs / targets).
    #[must_use]
    pub fn u32(mut self, tensor: &Tensor, data: Vec<u32>) -> Self {
        self.inner
            .tensors
            .insert(tensor.id(), crate::graph::TensorData::U32(data));
        self
    }

    /// Binds a parameter weight payload by [`Tensor`] handle (uses `weight_key` or `name`).
    #[must_use]
    pub fn weight(mut self, param: &Tensor, data: Vec<f32>) -> Self {
        let key = {
            let st = param.graph.inner.borrow();
            let desc = st.graph.tensor(param.id());
            desc.weight_key.clone().unwrap_or_else(|| desc.name.clone())
        };
        self.inner.weights.insert(key, data);
        self
    }

    /// Binds a parameter weight payload directly by string key.
    #[must_use]
    pub fn weight_key(mut self, key: impl Into<String>, data: Vec<f32>) -> Self {
        self.inner.weights.insert(key.into(), data);
        self
    }

    /// Builds the final [`GraphInputs`].
    #[must_use]
    pub fn build(self) -> GraphInputs {
        self.inner
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        graph::{CheckpointPolicy, OffloadPolicy, TrainConfig},
        nn::{LoraConfig, RmsNorm, SwiGluMlp, TransformerBlock, TransformerBlockConfig},
    };

    fn det_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut s = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        (0..len)
            .map(|_| {
                s = s
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let u = ((s >> 40) as f32) / ((1u32 << 24) as f32);
                (u * 2.0 - 1.0) * scale
            })
            .collect()
    }

    #[test]
    fn high_level_inference_graph_fuses_and_compiles_for_all_targets() {
        let g = Graph::new("tiny_qwen_block");
        let x = g.input("x", [Dim::BatchSeq, Dim::Const(64)], DType::Bf16);
        let scope = g.layer_scope(0, "model.layers.0");
        let block = TransformerBlock::new(
            &scope,
            &TransformerBlockConfig {
                hidden_size: 64,
                intermediate_size: 128,
                num_q_heads: 4,
                num_kv_heads: 2,
                head_dim: 16,
                rms_norm_eps: 1e-6,
                one_plus_weight: true,
                rope_theta: 10_000.0,
                weight_dtype: DType::Int4,
                act_dtype: DType::Bf16,
                lora: None,
            },
        );
        let y = block.forward(&x);
        g.output("out", &y);

        for preset in ["metal-m5-max", "rtx5090", "intel-iris-xe", "cpu-neon"] {
            let target = TargetSpec::from_preset(preset).expect("preset");
            let plan = g.compile(&target).expect("compile inference graph");
            assert!(
                plan.rewrite_summary.vertical_fusions > 0
                    || plan.rewrite_summary.horizontal_packings > 0,
                "expected automatic fusions on {preset}"
            );
            assert!(plan.unique_kernels >= 4);
        }
    }

    #[test]
    fn full_transformer_block_autodiff_matches_finite_differences() {
        let g = Graph::new("tiny_train_transformer");
        let hidden = 8usize;
        let inter = 16usize;
        let vocab = 12usize;
        let batch = 1usize;
        let seq = 3usize;

        let tokens = g.input("tokens", [Dim::BatchSeq], DType::U32);
        let targets = g.input("targets", [Dim::BatchSeq], DType::U32);
        let embed_w = g.trainable_param(
            "embed.weight",
            [Dim::Const(vocab), Dim::Const(hidden)],
            DType::F32,
        );
        let h0 = tokens.embed(&embed_w, vocab, hidden);

        let scope = g.layer_scope(0, "layers.0");
        let block = TransformerBlock::new(
            &scope,
            &TransformerBlockConfig {
                hidden_size: hidden,
                intermediate_size: inter,
                num_q_heads: 2,
                num_kv_heads: 1,
                head_dim: 4,
                rms_norm_eps: 1e-5,
                one_plus_weight: false,
                rope_theta: 10_000.0,
                weight_dtype: DType::F32,
                act_dtype: DType::F32,
                lora: None,
            },
        )
        .trainable();
        let h1 = block.forward(&h0);
        let norm = RmsNorm::new(&g, "final_norm", hidden, 1e-5, false, DType::F32).trainable();
        let h2 = norm.forward(&h1);
        let lm_w = g.trainable_param(
            "lm_head.weight",
            [Dim::Const(vocab), Dim::Const(hidden)],
            DType::F32,
        );
        let logits = h2.lm_head(&lm_w, vocab);
        let loss = logits.cross_entropy(&targets, vocab, None);
        g.output("loss", &loss);

        let mut builder = CpuInputsBuilder::new(batch, seq)
            .u32(&tokens, vec![1, 4, 7])
            .u32(&targets, vec![2, 5, 0]);
        let mg = g.build().expect("valid forward graph");
        for (i, desc) in mg.tensors.iter().enumerate() {
            if desc.kind == BufferKind::Weight {
                let key = desc.weight_key.clone().unwrap_or_else(|| desc.name.clone());
                let elems = desc.shape.numel(1, 1);
                builder = builder.weight_key(key, det_vec(elems, (i as u64) + 17, 0.25));
            }
        }
        let inputs = builder.build();

        let report = g
            .check_gradients_cpu(&loss, &inputs, 1e-3, 3e-2, 2e-3)
            .expect("gradcheck should succeed");
        assert!(
            report.passed,
            "finite-difference gradcheck failed: max_abs={} max_rel={} per_param={:?}",
            report.max_abs_err, report.max_rel_err, report.per_param
        );
        assert!(report.checked_elems > 300);
    }

    #[test]
    fn qlora_skips_frozen_base_grads_and_checkpointing_reduces_saved_acts() {
        let g = Graph::new("qlora_ckpt_demo");
        let x = g.input("x", [Dim::BatchSeq, Dim::Const(16)], DType::Bf16);
        let targets = g.input("targets", [Dim::BatchSeq], DType::U32);
        let lora = LoraConfig::rank(4)
            .alpha(8.0)
            .adapter_dtype(DType::Bf16)
            .targets(["gate_proj", "up_proj"]);

        let mut h = x;
        for l in 0..3 {
            let scope = g.layer_scope(l, format!("layers.{l}"));
            let norm = RmsNorm::new(&scope, "norm", 16, 1e-6, true, DType::Bf16);
            let mlp = SwiGluMlp::with_lora(&scope, "mlp", 16, 32, DType::Int4, Some(&lora));
            h = g.checkpoint(format!("layer_{l}"), |_| {
                h.clone() + mlp.forward(&norm.forward(&h))
            });
        }
        let lm_w = g.param(
            "lm_head.weight",
            [Dim::Const(8), Dim::Const(16)],
            DType::Int4,
        );
        let logits = h.lm_head(&lm_w, 8);
        let loss = logits.cross_entropy(&targets, 8, None);
        g.output("loss", &loss);

        let target = TargetSpec::from_preset("metal-m5-max").expect("m5");
        let no_ckpt = g
            .build_training(&loss, &TrainConfig::adamw(1e-3).shape(2, 8), Some(&target))
            .expect("build training without checkpointing");
        let with_ckpt = g
            .build_training(
                &loss,
                &TrainConfig::adamw(1e-3)
                    .checkpointing(CheckpointPolicy::Explicit)
                    .optimizer_offload(OffloadPolicy::HostPinned)
                    .shape(2, 8),
                Some(&target),
            )
            .expect("build training with checkpointing");

        // Only 3 layers * 2 LoRA projections * (A + B) = 12 trainable tensors; all base weights frozen!
        assert_eq!(no_ckpt.trainable_param_count, 12);
        assert!(no_ckpt.frozen_param_count >= 12);
        assert_eq!(with_ckpt.recomputed_spans.len(), 3);
        assert_eq!(with_ckpt.optimizer_state_tier, MemoryTier::HostPinned);
        assert!(with_ckpt.memory_plan.host_pinned_bytes > 0);
        assert_eq!(with_ckpt.memory_plan.optimizer_state_bytes, 0);
        assert!(
            with_ckpt.memory_plan.saved_activation_bytes
                <= no_ckpt.memory_plan.saved_activation_bytes
        );

        // Compile full training plan across Metal, CUDA, Vulkan, and CPU SIMD.
        for preset in ["metal-m5-max", "rtx5090", "intel-iris-xe", "cpu-neon"] {
            let t = TargetSpec::from_preset(preset).expect("preset");
            let plan = g
                .compile_train(
                    &loss,
                    &TrainConfig::adamw(1e-3)
                        .grad_clip(1.0)
                        .checkpointing(CheckpointPolicy::EveryLayer)
                        .shape(2, 8),
                    &t,
                )
                .expect("compile_train succeeds");
            assert!(
                plan.compiled.unique_kernels >= 5,
                "expected compiled training kernels on {preset}, got {}",
                plan.compiled.unique_kernels
            );
        }
    }

    #[test]
    fn adamw_training_loop_decreases_loss_on_cpu() {
        let g = Graph::new("adamw_loop");
        let x = g.input("x", [Dim::BatchSeq, Dim::Const(8)], DType::F32);
        let targets = g.input("targets", [Dim::BatchSeq], DType::U32);
        let norm = RmsNorm::new(&g, "norm", 8, 1e-5, false, DType::F32).trainable();
        let mlp = SwiGluMlp::new(&g, "mlp", 8, 16, DType::F32).trainable();
        let h = x.clone() + mlp.forward(&norm.forward(&x));
        let lm_w = g.trainable_param("lm.weight", [Dim::Const(6), Dim::Const(8)], DType::F32);
        let logits = h.lm_head(&lm_w, 6);
        let loss = logits.cross_entropy(&targets, 6, None);
        g.output("loss", &loss);

        let fwd = g.build().expect("valid graph");
        let mut weights: HashMap<String, Vec<f32>> = HashMap::new();
        for (i, desc) in fwd.tensors.iter().enumerate() {
            if desc.kind == BufferKind::Weight {
                let key = desc.weight_key.clone().unwrap_or_else(|| desc.name.clone());
                weights.insert(key, det_vec(desc.shape.numel(1, 1), (i as u64) + 101, 0.3));
            }
        }
        let mut opt_states: HashMap<String, Vec<f32>> = HashMap::new();
        let mut backend = ReferenceCpuBackend::new();
        let mut losses = Vec::new();

        for step in 1..=8u32 {
            let cfg = TrainConfig::adamw(0.05)
                .weight_decay(0.0)
                .step(step)
                .shape(1, 4);
            let mut tr = g.build_training(&loss, &cfg, None).expect("training graph");
            promote_floats_to_f32(&mut tr.graph);
            let plan = plan_memory(&tr.graph, 1, 4, 0).expect("memory plan");
            let mut tensors = HashMap::new();
            tensors.insert(x.id(), crate::graph::TensorData::F32(det_vec(32, 7, 1.0)));
            tensors.insert(
                targets.id(),
                crate::graph::TensorData::U32(vec![0, 2, 4, 1]),
            );
            let inputs = GraphInputs {
                batch: 1,
                seq_len: 4,
                tensors,
                weights: weights.clone(),
                optimizer_states: opt_states.clone(),
            };
            let out = backend.execute(&tr.graph, &plan, &inputs).expect("step");
            let loss_val = out.tensors[&tr.loss_tensor].as_f32().expect("f32")[0];
            losses.push(loss_val);
            for (k, &pid) in &tr.updated_params {
                weights.insert(k.clone(), out.tensors[&pid].as_f32().expect("f32").to_vec());
            }
            for state_ids in tr.optimizer_states.values() {
                for &sid in state_ids {
                    if let Some(val) = out.tensors.get(&sid) {
                        opt_states.insert(
                            tr.graph.tensor(sid).name.clone(),
                            val.as_f32().expect("f32").to_vec(),
                        );
                    }
                }
            }
        }

        assert!(
            losses.last().expect("last") < &(losses[0] * 0.5),
            "expected AdamW to sharply decrease loss, got {losses:?}"
        );
    }

    #[test]
    fn target_detect_local_and_auto_parse_work() {
        let report = TargetSpec::detect_local_report();
        report.target.validate().expect("detected target validates");
        let parsed: TargetSpec = "auto".parse().expect("auto target parses");
        assert_eq!(parsed.id, report.target.id);
    }
}
