//! End-to-end GPT-2 example using Laminar's Tier-1 Rust `Graph` / `Tensor` / `nn` API.
//!
//! Demonstrates:
//! 1. Defining a clean GPT-2 decoder stack (`Embed -> L × [Norm -> Causal MHA -> GELU MLP] -> Norm -> LM Head`).
//! 2. Compiling **GPT-2 Base (124M)** for inference (`auto` local hardware detection + automatic fusions)
//!    and **QLoRA training** (`AdamW`, `EveryLayer` activation checkpointing, frozen 4-bit base weights).
//! 3. Running live finite-difference gradient verification (`check_gradients_cpu`) and a real
//!    15-step AdamW next-token training loop on a micro-GPT-2 built from the exact same function.
//!
//! Run with:
//! ```sh
//! cargo run --release --example gpt2 -p laminar-core
//! ```

use std::collections::HashMap;

use laminar_core::{
    CpuInputsBuilder, Graph, TargetSpec, Tensor,
    graph::{
        BufferKind, CheckpointPolicy, DType, Dim, GraphBackend as _, GraphInputs, OffloadPolicy,
        ReferenceCpuBackend, TensorData, TrainConfig, plan_memory,
    },
    nn::{GqaAttention, LoraConfig, MaybeLoraLinear, RmsNorm},
};

/// Architectural configuration for a GPT-2 style decoder-only transformer.
#[derive(Debug, Clone)]
struct Gpt2Config {
    name: &'static str,
    vocab_size: usize,
    hidden_size: usize,
    num_layers: usize,
    num_heads: usize,
    ffn_size: usize,
    weight_dtype: DType,
    act_dtype: DType,
    trainable: bool,
    lora: Option<LoraConfig>,
}

impl Gpt2Config {
    /// Standard GPT-2 Base (124M parameters: 12L, d=768, 12H, ffn=3072, vocab=50257).
    fn base_124m(weight_dtype: DType, lora: Option<LoraConfig>) -> Self {
        Self {
            name: "gpt2_base_124m",
            vocab_size: 50_257,
            hidden_size: 768,
            num_layers: 12,
            num_heads: 12,
            ffn_size: 3072,
            weight_dtype,
            act_dtype: DType::Bf16,
            trainable: lora.is_none(),
            lora,
        }
    }

    /// Tiny 2-layer GPT-2 for fast live CPU gradcheck & next-token training demo.
    fn micro() -> Self {
        Self {
            name: "gpt2_micro",
            vocab_size: 16,
            hidden_size: 16,
            num_layers: 2,
            num_heads: 2,
            ffn_size: 32,
            weight_dtype: DType::F32,
            act_dtype: DType::F32,
            trainable: true,
            lora: None,
        }
    }
}

/// GPT-2 GELU MLP (`c_proj(gelu(c_fc(x)))`).
struct Gpt2Mlp {
    c_fc: MaybeLoraLinear,
    c_proj: MaybeLoraLinear,
}

impl Gpt2Mlp {
    fn new(g: &Graph, cfg: &Gpt2Config) -> Self {
        let s = g.scope("mlp");
        let mut c_fc = MaybeLoraLinear::new(
            &s,
            "c_fc",
            cfg.hidden_size,
            cfg.ffn_size,
            cfg.weight_dtype,
            cfg.lora.as_ref(),
        );
        let mut c_proj = MaybeLoraLinear::new(
            &s,
            "c_proj",
            cfg.ffn_size,
            cfg.hidden_size,
            cfg.weight_dtype,
            cfg.lora.as_ref(),
        );
        if cfg.trainable {
            c_fc = c_fc.trainable_if_dense();
            c_proj = c_proj.trainable_if_dense();
        }
        Self { c_fc, c_proj }
    }

    fn forward(&self, x: &Tensor) -> Tensor {
        self.c_proj.forward(&self.c_fc.forward(x).gelu())
    }
}

/// Builds a complete GPT-2 forward graph returning `(graph, token_ids, targets, logits, loss)`.
fn build_gpt2(cfg: &Gpt2Config) -> (Graph, Tensor, Tensor, Tensor, Tensor) {
    let g = Graph::new(cfg.name);
    let tokens = g.input("input_ids", [Dim::BatchSeq], DType::U32);
    let targets = g.input("targets", [Dim::BatchSeq], DType::U32);

    let mut embed_w = g
        .param(
            "transformer.wte.weight",
            [Dim::Const(cfg.vocab_size), Dim::Const(cfg.hidden_size)],
            cfg.act_dtype,
        )
        .hf_key("transformer.wte.weight");
    if cfg.trainable {
        embed_w = embed_w.trainable();
    }

    let mut h = tokens.embed(&embed_w, cfg.vocab_size, cfg.hidden_size);
    let head_dim = cfg.hidden_size / cfg.num_heads;

    for l in 0..cfg.num_layers {
        let layer = g.layer_scope(l, format!("transformer.h.{l}"));
        let mut ln_1 = RmsNorm::new(&layer, "ln_1", cfg.hidden_size, 1e-5, false, cfg.act_dtype);
        let mut attn = GqaAttention::new(
            &layer,
            "attn",
            cfg.hidden_size,
            cfg.num_heads,
            cfg.num_heads,
            head_dim,
            10_000.0,
            cfg.weight_dtype,
            cfg.lora.as_ref(),
        );
        let mut ln_2 = RmsNorm::new(&layer, "ln_2", cfg.hidden_size, 1e-5, false, cfg.act_dtype);
        let mlp = Gpt2Mlp::new(&layer, cfg);
        if cfg.trainable {
            ln_1 = ln_1.trainable();
            attn = attn.trainable();
            ln_2 = ln_2.trainable();
        }

        h = g.checkpoint(format!("block_{l}"), |_| {
            let h_attn = h.clone() + attn.forward(&ln_1.forward(&h));
            h_attn.clone() + mlp.forward(&ln_2.forward(&h_attn))
        });
    }

    let mut ln_f = RmsNorm::new(
        &g,
        "transformer.ln_f",
        cfg.hidden_size,
        1e-5,
        false,
        cfg.act_dtype,
    );
    let mut lm_head_w = g
        .param(
            "lm_head.weight",
            [Dim::Const(cfg.vocab_size), Dim::Const(cfg.hidden_size)],
            cfg.weight_dtype,
        )
        .hf_key("lm_head.weight");
    if cfg.trainable {
        ln_f = ln_f.trainable();
        lm_head_w = lm_head_w.trainable();
    }

    let logits = ln_f.forward(&h).lm_head(&lm_head_w, cfg.vocab_size);
    let loss = logits.cross_entropy(&targets, cfg.vocab_size, None);
    g.output("logits", &logits);
    g.output("loss", &loss);
    (g, tokens, targets, logits, loss)
}

fn deterministic_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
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

#[expect(
    clippy::too_many_lines,
    reason = "Self-contained 3-part GPT-2 example: inference plan, QLoRA training plan, and live training loop."
)]
fn main() -> anyhow::Result<()> {
    let report = TargetSpec::detect_local_report();
    let target = &report.target;
    println!(
        "=== Laminar GPT-2 Example (Rust Tier-1 API) ===\n\
         Detected host: {} -> target={} [{}] ({:.1} GiB usable VRAM)\n",
        report.device_name, target.id, target.arch, target.usable_vram_gib
    );

    // -------------------------------------------------------------------------
    // 1. Compile GPT-2 Base (124M) for inference on detected local hardware
    // -------------------------------------------------------------------------
    let inf_cfg = Gpt2Config::base_124m(DType::Int4, None);
    let (inf_g, _, _, _, _) = build_gpt2(&inf_cfg);
    let inf_plan = inf_g.compile(target)?;
    println!("--- [1] GPT-2 Base (124M) Inference Plan ---");
    print!("{}", inf_plan.formatted_summary());

    // -------------------------------------------------------------------------
    // 2. Compile GPT-2 Base (124M) QLoRA training (4-bit frozen base + BF16 LoRA)
    // -------------------------------------------------------------------------
    let lora = LoraConfig::rank(16)
        .alpha(32.0)
        .adapter_dtype(DType::Bf16)
        .targets(["q_proj", "v_proj", "c_fc", "c_proj"]);
    let qlora_cfg = Gpt2Config::base_124m(DType::Int4, Some(lora));
    let (qlora_g, _, _, _, qlora_loss) = build_gpt2(&qlora_cfg);
    let train_cfg = TrainConfig::adamw(2e-4)
        .weight_decay(0.01)
        .grad_clip(1.0)
        .checkpointing(CheckpointPolicy::Explicit)
        .optimizer_offload(OffloadPolicy::Auto)
        .shape(4, 256);
    let train_plan = qlora_g.compile_train(&qlora_loss, &train_cfg, target)?;
    let tr = &train_plan.training;
    println!(
        "\n--- [2] GPT-2 Base (124M) QLoRA Training Plan (B=4, S=256) ---\n\
         trainable params : {} tensors ({:.2}M elems) | frozen base: {} tensors ({:.2}M elems)\n\
         checkpointed     : {} blocks rematerialized | optimizer tier: {}\n\
         unique kernels   : {} compiled kernels covering {} steps\n{}",
        tr.trainable_param_count,
        tr.trainable_param_elems as f64 / 1e6,
        tr.frozen_param_count,
        tr.frozen_param_elems as f64 / 1e6,
        tr.recomputed_spans.len(),
        tr.optimizer_state_tier,
        train_plan.compiled.unique_kernels,
        train_plan.compiled.steps.len(),
        tr.memory_plan.format_summary()
    );

    // -------------------------------------------------------------------------
    // 3. Live Micro-GPT-2 finite-difference gradcheck + 15-step AdamW training
    // -------------------------------------------------------------------------
    println!("--- [3] Live Micro-GPT-2 Gradcheck & 15-Step AdamW Training ---");
    let micro_cfg = Gpt2Config::micro();
    let (g, tokens, targets, logits, loss) = build_gpt2(&micro_cfg);
    let fwd = g.build()?;

    let seq_in: Vec<u32> = vec![1, 2, 3, 4, 5, 6];
    let seq_tgt: Vec<u32> = vec![2, 3, 4, 5, 6, 7];

    let mut weights: HashMap<String, Vec<f32>> = HashMap::new();
    let mut builder = CpuInputsBuilder::new(1, seq_in.len())
        .u32(&tokens, seq_in.clone())
        .u32(&targets, seq_tgt.clone());
    for (i, desc) in fwd.tensors.iter().enumerate() {
        if desc.kind == BufferKind::Weight {
            let key = desc.weight_key.clone().unwrap_or_else(|| desc.name.clone());
            let w = deterministic_vec(desc.shape.numel(1, 1), (i as u64) + 73, 0.25);
            builder = builder.weight_key(key.clone(), w.clone());
            weights.insert(key, w);
        }
    }
    let check_inputs = builder.build();

    let gc = g.check_gradients_cpu(&loss, &check_inputs, 1e-3, 3e-2, 2e-3)?;
    println!(
        "Gradcheck ({} param elems): max_abs={:.2e}, max_rel={:.2e} -> {}",
        gc.checked_elems,
        gc.max_abs_err,
        gc.max_rel_err,
        if gc.passed { "PASS" } else { "FAIL" }
    );
    anyhow::ensure!(gc.passed, "micro-GPT-2 gradcheck failed");

    let mut opt_states: HashMap<String, Vec<f32>> = HashMap::new();
    let mut backend = ReferenceCpuBackend::new();
    for step in 1..=15u32 {
        let cfg = TrainConfig::adamw(0.05)
            .weight_decay(0.0)
            .step(step)
            .shape(1, seq_in.len());
        let tr = g.build_training(&loss, &cfg, None)?;
        let plan = plan_memory(&tr.graph, 1, seq_in.len(), 0)?;
        let mut tensors = HashMap::new();
        tensors.insert(tokens.id(), TensorData::U32(seq_in.clone()));
        tensors.insert(targets.id(), TensorData::U32(seq_tgt.clone()));
        let out = backend.execute(
            &tr.graph,
            &plan,
            &GraphInputs {
                batch: 1,
                seq_len: seq_in.len(),
                tensors,
                weights: weights.clone(),
                optimizer_states: opt_states.clone(),
            },
        )?;
        let cur_loss = out.tensors[&tr.loss_tensor].as_f32()?[0];
        if step == 1 || step == 5 || step == 10 || step == 15 {
            println!("  step {step:>2}/15 | cross_entropy_loss = {cur_loss:.4}");
        }
        for (k, &pid) in &tr.updated_params {
            weights.insert(k.clone(), out.tensors[&pid].as_f32()?.to_vec());
        }
        for state_ids in tr.optimizer_states.values() {
            for &sid in state_ids {
                if let Some(val) = out.tensors.get(&sid) {
                    opt_states.insert(tr.graph.tensor(sid).name.clone(), val.as_f32()?.to_vec());
                }
            }
        }
    }

    // Verify trained next-token greedy predictions on the sequence.
    let mut eval_tensors = HashMap::new();
    eval_tensors.insert(tokens.id(), TensorData::U32(seq_in.clone()));
    eval_tensors.insert(targets.id(), TensorData::U32(seq_tgt.clone()));
    let final_out = g.eval_cpu(&GraphInputs {
        batch: 1,
        seq_len: seq_in.len(),
        tensors: eval_tensors,
        weights,
        optimizer_states: HashMap::new(),
    })?;
    let final_logits = final_out.tensors[&logits.id()].as_f32()?;
    let preds: Vec<u32> = (0..seq_in.len())
        .map(|r| {
            let row = &final_logits[r * micro_cfg.vocab_size..(r + 1) * micro_cfg.vocab_size];
            let best = row
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.total_cmp(b))
                .map_or(0, |(idx, _)| idx);
            u32::try_from(best).unwrap_or(0)
        })
        .collect();
    println!("  target next tokens    : {seq_tgt:?}");
    println!("  predicted next tokens : {preds:?}");
    anyhow::ensure!(
        preds == seq_tgt,
        "expected micro-GPT-2 to memorize sequence"
    );
    println!("All GPT-2 inference, QLoRA training, gradcheck, and convergence checks PASSED!");
    Ok(())
}
