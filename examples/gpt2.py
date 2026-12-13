#!/usr/bin/env python3
"""End-to-end GPT-2 example using Laminar's Tier-1 Python SDK.

Mirrors ``crates/laminar-core/examples/gpt2.rs`` 1-to-1:
  1. Compiles GPT-2 Base (124M: 12L, d=768, 12H, ffn=3072, vocab=50257) for
     inference on auto-detected local hardware (automatic Q+K+V horizontal
     packing and vertical fusions).
  2. Compiles GPT-2 Base (124M) for QLoRA training (frozen 4-bit base + BF16
     LoRA adapters, explicit block checkpointing, AdamW + auto offload).
  3. Runs live CPU evaluation and central finite-difference gradient checking
     on a 2-layer micro-GPT-2 built from the exact same ``build_gpt2`` function.

Run with:
    PYTHONPATH=python python3 examples/gpt2.py
"""

from __future__ import annotations

import dataclasses
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

import laminar
from laminar import DType, Dim, Graph, Tensor, TrainConfig, nn


@dataclasses.dataclass
class Gpt2Config:
    name: str
    vocab_size: int
    hidden_size: int
    num_layers: int
    num_heads: int
    ffn_size: int
    weight_dtype: str = DType.INT4
    act_dtype: str = DType.BF16
    trainable: bool = False
    lora: nn.LoraConfig | None = None

    @classmethod
    def base_124m(
        cls, *, weight_dtype: str = DType.INT4, lora: nn.LoraConfig | None = None
    ) -> "Gpt2Config":
        return cls(
            name="gpt2_base_124m",
            vocab_size=50_257,
            hidden_size=768,
            num_layers=12,
            num_heads=12,
            ffn_size=3072,
            weight_dtype=weight_dtype,
            act_dtype=DType.BF16,
            trainable=lora is None,
            lora=lora,
        )

    @classmethod
    def micro(cls) -> "Gpt2Config":
        return cls(
            name="gpt2_micro",
            vocab_size=16,
            hidden_size=16,
            num_layers=2,
            num_heads=2,
            ffn_size=32,
            weight_dtype=DType.F32,
            act_dtype=DType.F32,
            trainable=True,
            lora=None,
        )


class Gpt2Mlp:
    """GPT-2 GELU MLP: ``c_proj(gelu(c_fc(x)))``."""

    def __init__(self, g: Graph, cfg: Gpt2Config) -> None:
        with g.scope("mlp"):
            self.c_fc = (
                nn.LoRALinear(
                    g, "c_fc", cfg.hidden_size, cfg.ffn_size, base_dtype=cfg.weight_dtype, lora=cfg.lora
                )
                if cfg.lora and cfg.lora.matches("c_fc")
                else nn.Linear(
                    g, "c_fc", cfg.hidden_size, cfg.ffn_size, weight_dtype=cfg.weight_dtype, trainable=cfg.trainable
                )
            )
            self.c_proj = (
                nn.LoRALinear(
                    g, "c_proj", cfg.ffn_size, cfg.hidden_size, base_dtype=cfg.weight_dtype, lora=cfg.lora
                )
                if cfg.lora and cfg.lora.matches("c_proj")
                else nn.Linear(
                    g, "c_proj", cfg.ffn_size, cfg.hidden_size, weight_dtype=cfg.weight_dtype, trainable=cfg.trainable
                )
            )

    def __call__(self, x: Tensor) -> Tensor:
        return self.c_proj(self.c_fc(x).gelu())


def build_gpt2(cfg: Gpt2Config) -> tuple[Graph, Tensor, Tensor, Tensor, Tensor]:
    g = Graph(cfg.name)
    tokens = g.input("input_ids", [Dim.BATCH_SEQ], DType.U32)
    targets = g.input("targets", [Dim.BATCH_SEQ], DType.U32)

    embed_w = g.param(
        "transformer.wte.weight",
        [cfg.vocab_size, cfg.hidden_size],
        cfg.act_dtype,
        trainable=cfg.trainable,
        hf_key="transformer.wte.weight",
    )
    h = tokens.embed(embed_w, cfg.vocab_size, cfg.hidden_size)
    head_dim = cfg.hidden_size // cfg.num_heads

    for layer_idx in range(cfg.num_layers):
        with g.layer_scope(layer_idx, f"transformer.h.{layer_idx}"):
            ln_1 = nn.RmsNorm(
                g, "ln_1", cfg.hidden_size, eps=1e-5, dtype=cfg.act_dtype, trainable=cfg.trainable
            )
            attn = nn.GqaAttention(
                g,
                "attn",
                cfg.hidden_size,
                cfg.num_heads,
                cfg.num_heads,
                head_dim,
                rope_theta=10_000.0,
                weight_dtype=cfg.weight_dtype,
                lora=cfg.lora,
                trainable=cfg.trainable,
            )
            ln_2 = nn.RmsNorm(
                g, "ln_2", cfg.hidden_size, eps=1e-5, dtype=cfg.act_dtype, trainable=cfg.trainable
            )
            mlp = Gpt2Mlp(g, cfg)
            with g.checkpoint(f"block_{layer_idx}"):
                h_attn = h + attn(ln_1(h))
                h = h_attn + mlp(ln_2(h_attn))

    ln_f = nn.RmsNorm(
        g, "transformer.ln_f", cfg.hidden_size, eps=1e-5, dtype=cfg.act_dtype, trainable=cfg.trainable
    )
    lm_head_w = g.param(
        "lm_head.weight",
        [cfg.vocab_size, cfg.hidden_size],
        cfg.weight_dtype,
        trainable=cfg.trainable,
        hf_key="lm_head.weight",
    )
    logits = ln_f(h).lm_head(lm_head_w, cfg.vocab_size)
    loss = logits.cross_entropy(targets, cfg.vocab_size)
    g.output(logits)
    g.output(loss)
    return g, tokens, targets, logits, loss


def _det_vec(n: int, seed: int, scale: float = 0.25) -> list[float]:
    s = (seed + 0x9E3779B97F4A7C15) & ((1 << 64) - 1)
    out: list[float] = []
    for _ in range(n):
        s = (s * 6364136223846793005 + 1442695040888963407) & ((1 << 64) - 1)
        u = ((s >> 40) & 0xFFFFFF) / float(1 << 24)
        out.append((u * 2.0 - 1.0) * scale)
    return out


def main() -> None:
    doc = laminar.doctor()
    t = doc["target"]
    print(
        f"=== Laminar GPT-2 Example (Python Tier-1 SDK) ===\n"
        f"Detected host: {doc['device_name']} -> target={t['id']} [{t['arch']}] "
        f"({t['usable_vram_gib']:.1f} GiB usable VRAM)\n"
    )

    # 1. GPT-2 Base (124M) inference compilation
    inf_g, *_ = build_gpt2(Gpt2Config.base_124m(weight_dtype=DType.INT4))
    with tempfile.TemporaryDirectory(prefix="laminar_gpt2_inf_") as tmp:
        inf_plan = inf_g.compile(target="auto", out_dir=tmp)
        rew = inf_plan.raw["rewrite_summary"]
        w_gib = inf_plan.weight_layout["total_weight_bytes"] / (1024.0**3)
        print(
            f"--- [1] GPT-2 Base (124M) Inference Plan ---\n"
            f"  rewrites : {rew['original_nodes']} -> {rew['rewritten_nodes']} nodes "
            f"(vertical={rew['vertical_fusions']}, horizontal={rew['horizontal_packings']})\n"
            f"  kernels  : {inf_plan.unique_kernels} unique kernels covering {len(inf_plan.steps)} steps\n"
            f"  weights  : {len(inf_plan.weight_layout['entries'])} rules ({w_gib:.3f} GiB)\n"
            f"  emitted  : manifest.json + model_dispatch.rs + {inf_plan.unique_kernels} backend kernel sources\n"
        )

    # 2. GPT-2 Base (124M) QLoRA training compilation
    lora = nn.LoraConfig.with_rank(
        16, alpha=32.0, adapter_dtype=DType.BF16, targets=("q_proj", "v_proj", "c_fc", "c_proj")
    )
    qlora_g, _, _, _, qlora_loss = build_gpt2(Gpt2Config.base_124m(weight_dtype=DType.INT4, lora=lora))
    with tempfile.TemporaryDirectory(prefix="laminar_gpt2_qlora_") as tmp:
        tp = qlora_g.compile_train(
            qlora_loss,
            TrainConfig.adamw(
                2e-4,
                weight_decay=0.01,
                grad_clip=1.0,
                checkpointing="explicit",
                offload="auto",
                batch=4,
                seq_len=256,
            ),
            target="auto",
            out_dir=tmp,
        )
        tr = tp.training
        mp = tr["memory_plan"]
        mib = 1024.0**2
        gib = 1024.0**3
        print(
            f"--- [2] GPT-2 Base (124M) QLoRA Training Plan (B=4, S=256) ---\n"
            f"  trainable params : {tr['trainable_param_count']} tensors ({tr['trainable_param_elems'] / 1e6:.2f}M elems)\n"
            f"  frozen base      : {tr['frozen_param_count']} tensors ({tr['frozen_param_elems'] / 1e6:.2f}M elems)\n"
            f"  checkpointed     : {len(tp.recomputed_spans)} blocks rematerialized | opt_tier={tp.optimizer_state_tier}\n"
            f"  memory plan      : arena={mp['arena_bytes'] / mib:.1f} MiB | saved_acts={mp['saved_activation_bytes'] / mib:.1f} MiB "
            f"| opt_states={mp['optimizer_state_bytes'] / mib:.1f} MiB | weights={mp['weight_bytes'] / gib:.3f} GiB\n"
            f"  unique kernels   : {tp.compiled.unique_kernels} compiled kernels covering {len(tp.compiled.steps)} steps\n"
        )

    # 3. Live Micro-GPT-2 CPU evaluation & central finite-difference gradcheck
    print("--- [3] Live Micro-GPT-2 Eval & Finite-Difference Gradcheck ---")
    micro_g, tokens, targets, logits, loss = build_gpt2(Gpt2Config.micro())
    weights: dict[str, list[float]] = {}
    for i, desc in enumerate(micro_g.to_model_graph_dict()["tensors"]):
        if desc["kind"] == "Weight":
            elems = 1
            for d in desc["shape"]:
                elems *= int(d["Const"])
            weights[desc.get("weight_key") or desc["name"]] = _det_vec(elems, i + 73, 0.25)

    seq_in = [1, 2, 3, 4, 5, 6]
    seq_tgt = [2, 3, 4, 5, 6, 7]
    out = micro_g.eval_cpu(
        batch=1, seq_len=len(seq_in), inputs={tokens: seq_in, targets: seq_tgt}, weights=weights
    )
    print(f"  initial cross_entropy_loss : {out[loss.id][0]:.4f}")
    gc = micro_g.check_gradients_cpu(
        loss,
        batch=1,
        seq_len=len(seq_in),
        inputs={tokens: seq_in, targets: seq_tgt},
        weights=weights,
        eps=1e-3,
    )
    print(
        f"  gradcheck ({gc.checked_elems} param elems): "
        f"max_abs={gc.max_abs_err:.2e}, max_rel={gc.max_rel_err:.2e} -> "
        f"{'PASS' if gc.passed else 'FAIL'}"
    )
    if not gc.passed:
        raise SystemExit(1)
    print("All Python GPT-2 inference, QLoRA training, and gradcheck steps PASSED!")


if __name__ == "__main__":
    main()
