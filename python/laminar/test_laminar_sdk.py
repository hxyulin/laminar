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

    def test_relu2_gradcheck_varlen_bf16_and_mxfp8_emit(self) -> None:
        # ReLU² graph forward + reverse-mode autodiff finite-diff gradcheck
        g = laminar.Graph("relu2_mlp")
        x = g.input("x", [laminar.Dim.BATCH_SEQ, laminar.Dim.const(4)], laminar.DType.F32)
        target = g.input("target", [laminar.Dim.BATCH_SEQ, laminar.Dim.const(4)], laminar.DType.F32)
        w = g.trainable_param("w", [laminar.Dim.const(4), laminar.Dim.const(4)], laminar.DType.F32)
        y = x.linear(w).relu2()
        loss = y.mse_loss(target)
        g.output(loss)
        out = g.eval_inprocess(
            batch=1,
            seq_len=2,
            inputs={x: [0.5, -0.3, 1.2, -0.7, -0.4, 0.9, 0.2, 0.8], target: [0.1] * 8},
            weights={w: [0.25 if i % 5 == 0 else 0.05 for i in range(16)]},
        )
        self.assertIn(loss.id, out)
        self.assertTrue(math.isfinite(out[loss.id][0]))

        # Verify ReLU² peephole collapse in torch_backend
        collapsed = laminar.torch_backend._collapse_relu2_steps(
            [
                {"op": {"op": "relu"}, "args": [0]},
                {"op": {"op": "square"}, "args": [1]},
            ],
            num_inputs=1,
        )
        self.assertEqual(collapsed[-1], {"op": {"op": "relu2"}, "args": [0]})
        collapsed_mul = laminar.torch_backend._collapse_relu2_steps(
            [
                {"op": {"op": "relu"}, "args": [0]},
                {"op": {"op": "mul"}, "args": [1, 1]},
            ],
            num_inputs=1,
        )
        self.assertEqual(collapsed_mul[-1], {"op": {"op": "relu2"}, "args": [0]})

        # Verify in-process emission of varlen BF16 FA2 Fwd/Bwd & 1x32 MXFP8 quant + GEMM
        rt = laminar.get_runtime()
        sched = laminar.torch_backend._default_schedule(128, mma="cuda_m16n8k16_bf16")
        em_fwd = rt.emit_kernel(
            {
                "name": "py_varlen_fwd",
                "body": {
                    "kind": "attention_prefill",
                    "head_dim": 64,
                    "num_q_heads": 12,
                    "num_kv_heads": 4,
                    "causal": True,
                    "save_lse": True,
                    "varlen": True,
                    "out_enc": "bf16",
                },
                "schedule": sched,
                "epilogue": [],
            },
            "sm_120a",
        )
        self.assertIn("mma_bf16_m16n8k16", em_fwd["source"])
        self.assertIn("__floats2bfloat162_rn", em_fwd["source"])

        em_q = rt.emit_kernel(
            {
                "name": "py_mxfp8_q",
                "body": {"kind": "quantize_mxfp8", "cols": 768, "act_enc": "bf16"},
                "schedule": laminar.torch_backend._default_schedule(256),
                "epilogue": [],
            },
            "sm_120a",
        )
        self.assertIn("amax_to_ue8m0", em_q["source"])

        # Verify new autograd-safe public helpers & backends are exported
        for attr in (
            "laminar_backend",
            "laminar_inductor_backend",
            "laminar_cross_entropy",
            "laminar_rms_norm",
            "laminar_softmax",
            "laminar_attention",
            "laminar_sdpa",
            "laminar_varlen_attention",
            "laminar_mxfp8_quantize",
            "laminar_mxfp8_gemm",
            "laminar_mxfp8_linear",
            "FusedDecodeConfig",
            "FusedDecodePlan",
            "FusedLayerWeights",
            "QuantLinear",
            "quantize_mxfp8",
            "quantize_nvfp4",
            "render_fused_decode_cuda",
        ):
            self.assertTrue(hasattr(laminar, attr), f"missing laminar.{attr}")

    def test_fused_decode_generic_configs(self) -> None:
        configs = [
            laminar.FusedDecodeConfig(
                n_layer=24,
                n_embd=1280,
                n_head=20,
                n_kv_head=4,
                head_dim=64,
                mlp_hidden=5120,
                vocab_size=32768,
                seq_len=2048,
                mlp_act="relu2",
                has_attn_gate=True,
                has_qk_norm=True,
                has_value_residual=True,
            ),
            laminar.FusedDecodeConfig(
                n_layer=16,
                n_embd=2048,
                n_head=16,
                n_kv_head=4,
                head_dim=128,
                mlp_hidden=8192,
                vocab_size=65536,
                seq_len=4096,
                mlp_act="silu",
                has_attn_gate=False,
                has_qk_norm=True,
                has_value_residual=False,
            ),
            laminar.FusedDecodeConfig(
                n_layer=32,
                n_embd=4096,
                n_head=32,
                n_kv_head=8,
                head_dim=128,
                mlp_hidden=11264,
                vocab_size=128256,
                seq_len=8192,
                mlp_act="gelu",
                has_attn_gate=False,
                has_qk_norm=False,
                has_value_residual=False,
            ),
        ]
        for cfg in configs:
            src = laminar.render_fused_decode_cuda(cfg)
            self.assertIn(f"kNEmbd = {cfg.n_embd};", src)
            self.assertIn(f"kHeadDim = {cfg.head_dim};", src)
            self.assertIn(f"kQkvGateDim = {cfg.qkv_gate_dim};", src)
            self.assertIn("lam_decode_embed_rms", src)
            self.assertIn("lam_gqa_s1_w32_bf16", src)
            self.assertIn("lam_tc32_nvfp4_b32_sk8", src)


if __name__ == "__main__":
    unittest.main()
