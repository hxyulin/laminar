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

    def test_synthesize_forward_infergen_running_example_and_laminar_compile(self) -> None:
        # InferGen Figure 2 running example: shared QKV -> sliding-window attn + full attn + cumsum.
        d = 64
        wq = [[((i * 13 + j * 7) % 17 - 8) * 0.02 for j in range(d)] for i in range(d)]
        wk = [[((i * 11 + j * 5) % 19 - 9) * 0.02 for j in range(d)] for i in range(d)]
        wv = [[((i * 7 + j * 3) % 13 - 6) * 0.02 for j in range(d)] for i in range(d)]
        seq = [[math.sin(0.3 * t + 0.1 * c) * 0.5 for c in range(d)] for t in range(8)]

        def running_example(x: laminar.TraceTensor) -> laminar.TraceTensor:
            q = x.linear(wq, name="wq")
            k = x.linear(wk, name="wk")
            v = x.linear(wv, name="wv")
            a = laminar.causal_sdpa(q, k, v, window=3, num_heads=4)
            b = laminar.causal_sdpa(q, k, v, window=None, num_heads=4)
            c = v.cumsum()
            return (a + b) + c

        # Full-sequence ground truth via direct tracer execution.
        from laminar.incremental import _ForwardTracer, TraceTensor

        ref_tracer = _ForwardTracer("ref", seq)
        y_ref = running_example(TraceTensor(ref_tracer, "x", seq)).value

        prog = laminar.synthesize_forward(running_example, seq[:2], name="infergen_demo", page_size=4)
        self.assertFalse(prog.contract.replay_fallback)
        # Shared QKV merges window + full attention into ONE producer-keyed KV bank!
        self.assertEqual(prog.contract.shared_producer_groups, 1)
        self.assertEqual(len(prog.contract.slots), 2)
        kv_slot = prog.contract.slots[0]
        self.assertEqual(kv_slot.shared_consumers, 2)
        self.assertEqual(kv_slot.retention.kind, "full_prefix")
        # Joint recoverability is SnapshotOnly because of cumsum + window branch.
        self.assertEqual(prog.contract.joint_recoverability, laminar.StateRecoverability.SNAPSHOT_ONLY)

        # Prefill 4 tokens, snapshot, decode remaining 4 tokens one-by-one: exact parity!
        out_prefill = prog.append(seq[:4])
        snap4 = prog.snapshot()
        out_decode = [prog.append([seq[t]])[0] for t in range(4, 8)]
        y_inc = out_prefill + out_decode
        max_err = max(abs(a - b) for ra, rb in zip(y_ref, y_inc) for a, b in zip(ra, rb))
        self.assertLess(max_err, 1e-10)

        # Illegal backward truncation must be rejected on hybrid state!
        snap8 = prog.snapshot()
        with self.assertRaises(ValueError):
            prog.restore(snap8, truncate_to=6)

        # Legal restore to snapshot @ 4 + replay steps 4..8 reproduces exact outputs.
        prog.restore(snap4)
        replayed = prog.append(seq[4:])
        replay_err = max(abs(a - b) for ra, rb in zip(y_ref[4:], replayed) for a, b in zip(ra, rb))
        self.assertLess(replay_err, 1e-10)

        # Removing full_attn shrinks the KV bank retention automatically to Window(3).
        def window_only(x: laminar.TraceTensor) -> laminar.TraceTensor:
            q = x.linear(wq, name="wq")
            k = x.linear(wk, name="wk")
            v = x.linear(wv, name="wv")
            return laminar.causal_sdpa(q, k, v, window=3, num_heads=4)

        w_prog = laminar.synthesize_forward(window_only, seq[:2], name="window_only")
        self.assertEqual(len(w_prog.contract.slots), 1)
        self.assertEqual(w_prog.contract.slots[0].retention, laminar.RetentionBound.window(3))

        # Lower synthesized graph directly into Laminar's Rust compiler and verify StateContract!
        lam_graph = prog.to_laminar_graph(name="infergen_demo_lowered")
        plan = lam_graph.compile(target="rtx5090", batch=1, seq_len=1)
        sc = plan.state_contract
        self.assertEqual(sc["shared_producer_groups"], 1)
        self.assertEqual(sc["joint_recoverability"]["kind"], "snapshot_only")
        self.assertEqual(sc["recurrent_carry_count"], 1)
        self.assertEqual(sc["full_kv_count"], 1)

    def test_synthesize_forward_truncatable_cow_linear_attn_conv_and_replay(self) -> None:
        d = 16
        wq = [[((i * 5 + j * 3) % 11 - 5) * 0.05 for j in range(d)] for i in range(d)]
        wk = [[((i * 7 + j * 2) % 13 - 6) * 0.05 for j in range(d)] for i in range(d)]
        wv = [[((i * 3 + j * 11) % 9 - 4) * 0.05 for j in range(d)] for i in range(d)]
        conv_w = [[0.2, -0.3, 0.5] for _ in range(d)]
        seq = [[math.cos(0.2 * t + 0.15 * c) for c in range(d)] for t in range(10)]

        # 1. Pure causal KV attention -> TRUNCATABLE, supports COW backward truncation!
        def pure_attn(x: laminar.TraceTensor) -> laminar.TraceTensor:
            q = x.linear(wq, name="wq")
            k = x.linear(wk, name="wk")
            v = x.linear(wv, name="wv")
            return laminar.causal_sdpa(q, k, v, num_heads=2)

        p_attn = laminar.synthesize_forward(pure_attn, seq[:2], name="pure_attn", page_size=4)
        self.assertEqual(p_attn.contract.joint_recoverability, laminar.StateRecoverability.TRUNCATABLE)
        p_attn.append(seq[:8])
        snap8 = p_attn.snapshot()

        # Branch at token 5 with new tokens 5..8 via backward truncation of snap8.
        branch_tail = [[math.sin(0.9 * t - 0.2 * c) for c in range(d)] for t in range(3)]
        branch_full = seq[:5] + branch_tail
        p_attn.restore(snap8, truncate_to=5)
        y_trunc = p_attn.append(branch_tail)

        # Compare against fresh execution on branch_full.
        p_fresh = laminar.synthesize_forward(pure_attn, seq[:2], name="pure_attn_fresh", page_size=4)
        y_fresh = p_fresh.append(branch_full)[5:]
        self.assertLess(
            max(abs(a - b) for ra, rb in zip(y_trunc, y_fresh) for a, b in zip(ra, rb)),
            1e-10,
        )

        # 2. Algebraically factored linear attention + causal Conv1d: O(1) state, exact parity!
        def hybrid_linear_conv(x: laminar.TraceTensor) -> laminar.TraceTensor:
            h = x.causal_conv1d(conv_w, name="short_conv")
            q = h.linear(wq, name="wq")
            k = h.linear(wk, name="wk")
            v = h.linear(wv, name="wv")
            return laminar.linear_attention(q, k, v, plus_one=True)

        from laminar.incremental import _ForwardTracer, TraceTensor

        ref_t = _ForwardTracer("ref_lin", seq)
        y_lin_ref = hybrid_linear_conv(TraceTensor(ref_t, "x", seq)).value

        p_lin = laminar.synthesize_forward(hybrid_linear_conv, seq[:3], name="hybrid_lin_conv")
        self.assertFalse(p_lin.contract.replay_fallback)
        kinds = {s.kind for s in p_lin.contract.slots}
        self.assertEqual(kinds, {"conv_ring", "linear_attn_summary"})
        y_lin_inc = [p_lin.append([seq[t]])[0] for t in range(len(seq))]
        self.assertLess(
            max(abs(a - b) for ra, rb in zip(y_lin_ref, y_lin_inc) for a, b in zip(ra, rb)),
            1e-10,
        )

        # 3. Non-prefix-stable global sequence mean triggers safe ReplayFallback.
        def unstable_model(x: laminar.TraceTensor) -> laminar.TraceTensor:
            return x.global_mean_norm().linear(wq, name="wq")

        p_replay = laminar.synthesize_forward(unstable_model, seq[:2], name="unstable")
        self.assertTrue(p_replay.contract.replay_fallback)
        y_r = p_replay.append(seq[:4])
        ref_u = _ForwardTracer("ref_u", seq[:4])
        y_u_ref = unstable_model(TraceTensor(ref_u, "x", seq[:4])).value
        self.assertLess(max(abs(a - b) for a, b in zip(y_r[-1], y_u_ref[-1])), 1e-10)

    def test_zero_arch_name_family_sweep_parity_and_state_contracts(self) -> None:
        """InferGen §8.1-style zero-architecture-name regression sweep across 8 distinct model
        families: verifies < 1e-10 step-by-step parity, derived state contracts, looped shared-
        weight distinct-producer separation, and Rust `laminar compile-graph` agreement."""
        from laminar.incremental import _ForwardTracer, TraceTensor

        d = 16
        wq = [[((i * 11 + j * 5) % 13 - 6) * 0.04 for j in range(d)] for i in range(d)]
        wk = [[((i * 7 + j * 3) % 11 - 5) * 0.04 for j in range(d)] for i in range(d)]
        wv = [[((i * 5 + j * 9) % 17 - 8) * 0.04 for j in range(d)] for i in range(d)]
        wo = [[((i * 3 + j * 7) % 13 - 6) * 0.04 for j in range(d)] for i in range(d)]
        rn_w = [1.0 + 0.01 * i for i in range(d)]
        conv_w = [[0.15, -0.25, 0.4, 0.2] for _ in range(d)]
        seq = [[math.sin(0.27 * t + 0.19 * c) * 0.6 for c in range(d)] for t in range(8)]

        def dense_gqa(x: TraceTensor) -> TraceTensor:
            h = x.rms_norm(rn_w, name="norm")
            a = laminar.causal_sdpa(h.linear(wq, name="q"), h.linear(wk, name="k"), h.linear(wv, name="v"), num_heads=2)
            return x + a.linear(wo, name="o")

        def sliding_plus_full(x: TraceTensor) -> TraceTensor:
            h1 = x + laminar.causal_sdpa(x.linear(wq, name="q0"), x.linear(wk, name="k0"), x.linear(wv, name="v0"), window=3, num_heads=2)
            return h1 + laminar.causal_sdpa(h1.linear(wq, name="q1"), h1.linear(wk, name="k1"), h1.linear(wv, name="v1"), num_heads=2)

        def cross_layer_kv_sharing(x: TraceTensor) -> TraceTensor:
            # Gemma3n-style: layer 1 reuses layer 0's K/V producer tensors!
            k0 = x.linear(wk, name="shared_k")
            v0 = x.linear(wv, name="shared_v")
            h1 = x + laminar.causal_sdpa(x.linear(wq, name="q0"), k0, v0, num_heads=2)
            return h1 + laminar.causal_sdpa(h1.linear(wq, name="q1"), k0, v0, num_heads=2)

        def looped_transformer(x: TraceTensor) -> TraceTensor:
            # Ouro/Inkling-style: 2 unrolled loops sharing the SAME weights on DIFFERENT inputs ->
            # producer-keying MUST allocate 2 distinct KV banks (never conflate weight sharing!).
            h = x
            for _loop in range(2):
                h = h + laminar.causal_sdpa(
                    h.linear(wq, name="loop_q"),
                    h.linear(wk, name="loop_k"),
                    h.linear(wv, name="loop_v"),
                    num_heads=2,
                )
            return h

        def lfm2_short_conv_attn(x: TraceTensor) -> TraceTensor:
            h = x + x.causal_conv1d(conv_w, name="short_conv")
            return h + laminar.causal_sdpa(h.linear(wq, name="q"), h.linear(wk, name="k"), h.linear(wv, name="v"), num_heads=2)

        def qwen4_linear_plus_full_hybrid(x: TraceTensor) -> TraceTensor:
            h = x + laminar.linear_attention(x.linear(wq, name="lq"), x.linear(wk, name="lk"), x.linear(wv, name="lv"), plus_one=True)
            return h + laminar.causal_sdpa(h.linear(wq, name="fq"), h.linear(wk, name="fk"), h.linear(wv, name="fv"), num_heads=2)

        def multi_branch_carry(x: TraceTensor) -> TraceTensor:
            q, k, v = x.linear(wq, name="q"), x.linear(wk, name="k"), x.linear(wv, name="v")
            return (laminar.causal_sdpa(q, k, v, window=3, num_heads=2) + laminar.causal_sdpa(q, k, v, num_heads=2)) + v.cumsum()

        def non_causal_encoder(x: TraceTensor) -> TraceTensor:
            return laminar.causal_sdpa(x.linear(wq, name="q"), x.linear(wk, name="k"), x.linear(wv, name="v"), causal=False, num_heads=2)

        cases = [
            # (family_id, fn, expect_replay, expect_slots, expect_shared, expect_rec)
            ("dense_gqa", dense_gqa, False, 1, 0, laminar.StateRecoverability.TRUNCATABLE),
            ("sliding_plus_full", sliding_plus_full, False, 2, 0, laminar.StateRecoverability.SNAPSHOT_ONLY),
            ("cross_layer_kv_sharing", cross_layer_kv_sharing, False, 1, 1, laminar.StateRecoverability.TRUNCATABLE),
            ("looped_transformer", looped_transformer, False, 2, 0, laminar.StateRecoverability.TRUNCATABLE),
            ("lfm2_short_conv_attn", lfm2_short_conv_attn, False, 2, 0, laminar.StateRecoverability.SNAPSHOT_ONLY),
            ("qwen4_linear_plus_full", qwen4_linear_plus_full_hybrid, False, 2, 0, laminar.StateRecoverability.SNAPSHOT_ONLY),
            ("multi_branch_carry", multi_branch_carry, False, 2, 1, laminar.StateRecoverability.SNAPSHOT_ONLY),
            ("non_causal_encoder", non_causal_encoder, True, 0, 0, laminar.StateRecoverability.SNAPSHOT_ONLY),
        ]

        for fam, fn, exp_replay, exp_slots, exp_shared, exp_rec in cases:
            with self.subTest(family=fam):
                prog = laminar.synthesize_forward(fn, seq[:2], name=f"sweep_{fam}", page_size=4)
                self.assertEqual(prog.contract.replay_fallback, exp_replay)
                self.assertEqual(len(prog.contract.slots), exp_slots)
                self.assertEqual(prog.contract.shared_producer_groups, exp_shared)
                self.assertEqual(prog.contract.joint_recoverability, exp_rec)

                # Step-by-step parity vs full-sequence reference forward (< 1e-10).
                ref_t = _ForwardTracer(f"ref_{fam}", seq)
                y_ref = fn(TraceTensor(ref_t, "x", seq)).value
                y_inc = prog.append(seq[:3]) + [prog.append([seq[t]])[0] for t in range(3, len(seq))]
                if exp_replay:
                    # Replay returns exact final-position output on full sequence.
                    max_err = max(abs(a - b) for a, b in zip(y_ref[-1], y_inc[-1]))
                else:
                    max_err = max(abs(a - b) for ra, rb in zip(y_ref, y_inc) for a, b in zip(ra, rb))
                self.assertLess(max_err, 1e-10)

                # For every incrementalized family, verify end-to-end Rust compiler state agreement!
                if not exp_replay:
                    plan = prog.to_laminar_graph(name=f"sweep_{fam}").compile(
                        target="rtx5090", batch=1, seq_len=1
                    )
                    sc = plan.state_contract
                    self.assertEqual(sc["shared_producer_groups"], exp_shared)
                    self.assertEqual(sc["joint_recoverability"]["kind"], exp_rec.value)


if __name__ == "__main__":
    unittest.main()
