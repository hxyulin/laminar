"""Tier-1 Python SDK unit tests for ``laminar`` (Graph, Tensor, nn, QLoRA, autodiff, gradcheck)."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

import laminar
from laminar import DType, Dim, Graph, TrainConfig, nn


def _det_vec(n: int, seed: int, scale: float = 0.25) -> list[float]:
    s = (seed + 0x9E3779B97F4A7C15) & ((1 << 64) - 1)
    out: list[float] = []
    for _ in range(n):
        s = (s * 6364136223846793005 + 1442695040888963407) & ((1 << 64) - 1)
        u = ((s >> 40) & 0xFFFFFF) / float(1 << 24)
        out.append((u * 2.0 - 1.0) * scale)
    return out


class TestLaminarPythonSdk(unittest.TestCase):
    def test_doctor_detects_local_target(self) -> None:
        info = laminar.doctor()
        self.assertIn("target", info)
        self.assertIn("device_name", info)
        self.assertGreater(info["target"]["vram_gib"], 0.0)

    def test_inference_graph_compiles_with_automatic_fusions(self) -> None:
        g = Graph("py_qwen_block")
        x = g.input("x", [Dim.BATCH_SEQ, 64], DType.BF16)
        with g.layer_scope(0, "model.layers.0"):
            block = nn.TransformerBlock(
                g,
                nn.TransformerBlockConfig(
                    hidden_size=64,
                    intermediate_size=128,
                    num_q_heads=4,
                    num_kv_heads=2,
                    head_dim=16,
                    one_plus_weight=True,
                    weight_dtype=DType.INT4,
                    act_dtype=DType.BF16,
                ),
            )
            y = block(x)
        g.output(y)

        with tempfile.TemporaryDirectory(prefix="laminar_py_inf_") as tmp:
            plan = g.compile(target="auto", out_dir=tmp)
            self.assertGreaterEqual(plan.unique_kernels, 4)
            self.assertTrue((Path(tmp) / "manifest.json").is_file())
            self.assertTrue((Path(tmp) / "model_dispatch.rs").is_file())

    def test_qlora_training_checkpointing_and_offload(self) -> None:
        g = Graph("py_qlora_train")
        x = g.input("x", [Dim.BATCH_SEQ, 32], DType.BF16)
        targets = g.input("targets", [Dim.BATCH_SEQ], DType.U32)
        lora = nn.LoraConfig.with_rank(4, alpha=8.0, targets=("gate_proj", "up_proj"))

        h = x
        for layer in range(2):
            with g.layer_scope(layer, f"layers.{layer}"):
                norm = nn.RmsNorm(g, "norm", 32, one_plus_weight=True, dtype=DType.BF16)
                mlp = nn.SwiGluMlp(g, "mlp", 32, 64, weight_dtype=DType.INT4, lora=lora)
                with g.checkpoint(f"layer_{layer}"):
                    h = h + mlp(norm(h))

        lm_w = g.param("lm_head.weight", [8, 32], DType.INT4)
        loss = h.lm_head(lm_w, 8).cross_entropy(targets, 8)
        g.output(loss)

        with tempfile.TemporaryDirectory(prefix="laminar_py_train_") as tmp:
            tp = g.compile_train(
                loss,
                TrainConfig.adamw(
                    1e-3,
                    grad_clip=1.0,
                    checkpointing="explicit",
                    offload="host-pinned",
                    batch=2,
                    seq_len=8,
                ),
                target="auto",
                out_dir=tmp,
            )
            # 2 layers * 2 LoRA projections * (A, B) = 8 trainable adapter matrices
            self.assertEqual(tp.trainable_param_count, 8)
            self.assertGreaterEqual(tp.frozen_param_count, 8)
            self.assertEqual(tp.recomputed_spans, ["layer_1", "layer_0"])
            self.assertEqual(tp.optimizer_state_tier, "host-pinned")
            self.assertGreaterEqual(tp.compiled.unique_kernels, 5)
            self.assertTrue((Path(tmp) / "training_plan.json").is_file())
            self.assertTrue((Path(tmp) / "manifest.json").is_file())

    def test_cpu_eval_and_finite_difference_gradcheck(self) -> None:
        g = Graph("py_gradcheck")
        hidden, inter, vocab = 8, 16, 10
        tokens = g.input("tokens", [Dim.BATCH_SEQ], DType.U32)
        targets = g.input("targets", [Dim.BATCH_SEQ], DType.U32)
        embed_w = g.trainable_param("embed.weight", [vocab, hidden], DType.F32)
        h = tokens.embed(embed_w, vocab, hidden)

        with g.layer_scope(0, "layers.0"):
            block = nn.TransformerBlock(
                g,
                nn.TransformerBlockConfig(
                    hidden_size=hidden,
                    intermediate_size=inter,
                    num_q_heads=2,
                    num_kv_heads=1,
                    head_dim=4,
                    weight_dtype=DType.F32,
                    act_dtype=DType.F32,
                    trainable=True,
                ),
            )
            h = block(h)

        norm = nn.RmsNorm(g, "final_norm", hidden, dtype=DType.F32, trainable=True)
        lm_w = g.trainable_param("lm_head.weight", [vocab, hidden], DType.F32)
        loss = norm(h).lm_head(lm_w, vocab).cross_entropy(targets, vocab)
        g.output(loss)

        weights: dict[str, list[float]] = {}
        for i, desc in enumerate(g.to_model_graph_dict()["tensors"]):
            if desc["kind"] == "Weight":
                elems = 1
                for dim in desc["shape"]:
                    elems *= int(dim["Const"])
                key = desc.get("weight_key") or desc["name"]
                weights[key] = _det_vec(elems, i + 41, 0.25)

        out = g.eval_cpu(
            batch=1,
            seq_len=3,
            inputs={tokens: [1, 3, 5], targets: [2, 4, 0]},
            weights=weights,
        )
        self.assertIn(loss.id, out)
        self.assertTrue(math.isfinite(out[loss.id][0]))

        gc = g.check_gradients_cpu(
            loss,
            batch=1,
            seq_len=3,
            inputs={tokens: [1, 3, 5], targets: [2, 4, 0]},
            weights=weights,
            eps=1e-3,
        )
        self.assertTrue(
            gc.passed,
            f"Python SDK gradcheck failed: max_abs={gc.max_abs_err} max_rel={gc.max_rel_err}",
        )
        self.assertGreater(gc.checked_elems, 250)

    def test_inprocess_runtime_safetensors_and_custom_op(self) -> None:
        caps = laminar.capabilities()
        self.assertIn("version", caps)
        self.assertIn("metal_available", caps)

        g = laminar.Graph("inprocess_general")
        x = g.input("x", [laminar.Dim.BATCH_SEQ, laminar.Dim.const(4)], laminar.DType.F32)
        target = g.input("target", [laminar.Dim.BATCH_SEQ, laminar.Dim.const(4)], laminar.DType.F32)
        ln_w = g.trainable_param("ln.weight", [laminar.Dim.const(4)], laminar.DType.F32)
        ln_b = g.trainable_param("ln.bias", [laminar.Dim.const(4)], laminar.DType.F32)
        y = x.layer_norm(ln_w, ln_b, eps=1e-5).unary("silu").softmax(-1)
        loss = y.mse_loss(target)
        g.output(loss)

        out = g.eval_inprocess(
            batch=1,
            seq_len=2,
            inputs={x: [0.5, -0.25, 1.0, 0.1, -0.4, 0.8, 0.2, -0.9], target: [0.25] * 8},
            weights={ln_w: [1.0] * 4, ln_b: [0.0] * 4},
        )
        self.assertIn(loss.id, out)
        self.assertTrue(math.isfinite(out[loss.id][0]))

        # Safetensors checkpoint round-trip (F32 + BF16 + metadata)
        with tempfile.TemporaryDirectory(prefix="laminar_st_") as tmp:
            ckpt = Path(tmp) / "step_10.safetensors"
            laminar.save_safetensors(
                ckpt,
                {"w": [[1.0, -2.5], [0.5, 3.25]], "w_bf16": [1.0, -2.5, 0.5, 3.25]},
                metadata={"step": "10", "optimizer": "adamw"},
                dtypes={"w": "F32", "w_bf16": "BF16"},
            )
            tensors, meta = laminar.load_safetensors(ckpt)
            self.assertEqual(meta["step"], "10")
            self.assertEqual(tensors["w"]["shape"], [2, 2])
            self.assertAlmostEqual(tensors["w"]["data"][1], -2.5, places=5)
            self.assertAlmostEqual(tensors["w_bf16"]["data"][3], 3.25, places=2)

        # @laminar.custom_op registration
        @laminar.custom_op("py_custom_act", vjp_op="py_custom_act_bwd")
        def _my_act(vals):
            return vals

        self.assertIn("py_custom_act", laminar.list_custom_ops())
        reg = laminar.get_custom_op("py_custom_act")
        self.assertIsNotNone(reg)
        self.assertEqual(reg.vjp_op, "py_custom_act_bwd")


if __name__ == "__main__":
    unittest.main()
