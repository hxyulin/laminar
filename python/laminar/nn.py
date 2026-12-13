"""Composable high-level neural network blocks for Laminar's Tier-1 Python SDK."""

from __future__ import annotations

import dataclasses
from typing import Sequence

from .graph import DType, Dim, Graph, Tensor


@dataclasses.dataclass
class LoraConfig:
    """Configuration for LoRA / QLoRA low-rank adapter injection."""

    rank: int = 16
    alpha: float = 32.0
    adapter_dtype: str = DType.BF16
    target_modules: tuple[str, ...] = ()

    @classmethod
    def with_rank(
        cls,
        rank: int,
        *,
        alpha: float | None = None,
        adapter_dtype: str = DType.BF16,
        targets: Sequence[str] = (),
    ) -> "LoraConfig":
        return cls(
            rank=max(1, int(rank)),
            alpha=float(alpha if alpha is not None else 2 * max(1, int(rank))),
            adapter_dtype=adapter_dtype,
            target_modules=tuple(targets),
        )

    def matches(self, name: str) -> bool:
        if not self.target_modules:
            return True
        return any(name == t or name.endswith(t) for t in self.target_modules)

    @property
    def scale(self) -> float:
        return self.alpha / float(max(1, self.rank))


class RmsNorm:
    """RMSNorm module (standard or Qwen/Gemma ``(1 + w)`` offset)."""

    def __init__(
        self,
        graph: Graph,
        name: str,
        hidden_size: int,
        *,
        eps: float = 1e-6,
        one_plus_weight: bool = False,
        dtype: str = DType.BF16,
        trainable: bool = False,
    ) -> None:
        with graph.scope(name):
            self.weight = graph.param("weight", [Dim.const(hidden_size)], dtype, trainable=trainable)
        self.eps = eps
        self.one_plus_weight = one_plus_weight

    def trainable(self) -> "RmsNorm":
        self.weight.trainable()
        return self

    def __call__(self, x: Tensor) -> Tensor:
        return x.rms_norm(self.weight, self.eps, one_plus_weight=self.one_plus_weight)


class Linear:
    """Dense linear projection ``x @ W^T``."""

    def __init__(
        self,
        graph: Graph,
        name: str,
        in_features: int,
        out_features: int,
        *,
        weight_dtype: str = DType.BF16,
        trainable: bool = False,
    ) -> None:
        with graph.scope(name):
            self.weight = graph.param(
                "weight",
                [Dim.const(out_features), Dim.const(in_features)],
                weight_dtype,
                trainable=trainable,
            )

    def trainable(self) -> "Linear":
        self.weight.trainable()
        return self

    def __call__(self, x: Tensor) -> Tensor:
        return x.linear(self.weight)


class LoRALinear:
    """Frozen (possibly quantized) base linear projection + trainable LoRA ``A``/``B`` adapters."""

    def __init__(
        self,
        graph: Graph,
        name: str,
        in_features: int,
        out_features: int,
        *,
        base_dtype: str = DType.INT4,
        lora: LoraConfig,
    ) -> None:
        with graph.scope(name):
            self.base = graph.param(
                "weight",
                [Dim.const(out_features), Dim.const(in_features)],
                base_dtype,
                trainable=False,
            )
            self.lora_a = graph.trainable_param(
                "lora_a.weight",
                [Dim.const(lora.rank), Dim.const(in_features)],
                lora.adapter_dtype,
            )
            self.lora_b = graph.trainable_param(
                "lora_b.weight",
                [Dim.const(out_features), Dim.const(lora.rank)],
                lora.adapter_dtype,
            )
        self.scale = lora.scale

    def __call__(self, x: Tensor) -> Tensor:
        return x.linear(self.base) + x.linear(self.lora_a).linear(self.lora_b).scale(self.scale)


def _maybe_lora(
    graph: Graph,
    name: str,
    in_features: int,
    out_features: int,
    weight_dtype: str,
    lora: LoraConfig | None,
    trainable: bool,
) -> Linear | LoRALinear:
    if lora is not None and lora.matches(name):
        return LoRALinear(
            graph, name, in_features, out_features, base_dtype=weight_dtype, lora=lora
        )
    return Linear(
        graph, name, in_features, out_features, weight_dtype=weight_dtype, trainable=trainable
    )


class SwiGluMlp:
    """SwiGLU MLP ``down_proj(silu(gate_proj(x)) * up_proj(x))``."""

    def __init__(
        self,
        graph: Graph,
        name: str,
        hidden_size: int,
        intermediate_size: int,
        *,
        weight_dtype: str = DType.BF16,
        lora: LoraConfig | None = None,
        trainable: bool = False,
    ) -> None:
        with graph.scope(name):
            self.gate_proj = _maybe_lora(
                graph, "gate_proj", hidden_size, intermediate_size, weight_dtype, lora, trainable
            )
            self.up_proj = _maybe_lora(
                graph, "up_proj", hidden_size, intermediate_size, weight_dtype, lora, trainable
            )
            self.down_proj = _maybe_lora(
                graph, "down_proj", intermediate_size, hidden_size, weight_dtype, lora, trainable
            )

    def __call__(self, x: Tensor) -> Tensor:
        return self.down_proj(self.gate_proj(x).silu_mul(self.up_proj(x)))


class GqaAttention:
    """Grouped-query causal self-attention with RoPE."""

    def __init__(
        self,
        graph: Graph,
        name: str,
        hidden_size: int,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
        *,
        rope_theta: float = 1_000_000.0,
        weight_dtype: str = DType.BF16,
        lora: LoraConfig | None = None,
        trainable: bool = False,
        causal: bool = True,
        sliding_window: int | None = None,
    ) -> None:
        q_dim = num_q_heads * head_dim
        kv_dim = num_kv_heads * head_dim
        with graph.scope(name):
            self.q_proj = _maybe_lora(
                graph, "q_proj", hidden_size, q_dim, weight_dtype, lora, trainable
            )
            self.k_proj = _maybe_lora(
                graph, "k_proj", hidden_size, kv_dim, weight_dtype, lora, trainable
            )
            self.v_proj = _maybe_lora(
                graph, "v_proj", hidden_size, kv_dim, weight_dtype, lora, trainable
            )
            self.o_proj = _maybe_lora(
                graph, "o_proj", q_dim, hidden_size, weight_dtype, lora, trainable
            )
        self.num_q_heads = num_q_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.rope_theta = rope_theta
        self.causal = causal
        self.sliding_window = sliding_window

    def __call__(self, x: Tensor) -> Tensor:
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        q_rot, k_rot = q.rope(k, head_dim=self.head_dim, rope_theta=self.rope_theta)
        attn = q_rot.sdpa(
            k_rot,
            v,
            num_q_heads=self.num_q_heads,
            num_kv_heads=self.num_kv_heads,
            head_dim=self.head_dim,
            causal=self.causal,
            sliding_window=self.sliding_window,
        )
        return self.o_proj(attn)


@dataclasses.dataclass
class TransformerBlockConfig:
    hidden_size: int
    intermediate_size: int
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    rms_norm_eps: float = 1e-6
    one_plus_weight: bool = False
    rope_theta: float = 1_000_000.0
    weight_dtype: str = DType.BF16
    act_dtype: str = DType.BF16
    lora: LoraConfig | None = None
    trainable: bool = False


class TransformerBlock:
    """Pre-norm Transformer decoder block (RmsNorm -> GQA -> Add -> RmsNorm -> SwiGLU -> Add)."""

    def __init__(self, graph: Graph, cfg: TransformerBlockConfig) -> None:
        self.input_layernorm = RmsNorm(
            graph,
            "input_layernorm",
            cfg.hidden_size,
            eps=cfg.rms_norm_eps,
            one_plus_weight=cfg.one_plus_weight,
            dtype=cfg.act_dtype,
            trainable=cfg.trainable,
        )
        self.self_attn = GqaAttention(
            graph,
            "self_attn",
            cfg.hidden_size,
            cfg.num_q_heads,
            cfg.num_kv_heads,
            cfg.head_dim,
            rope_theta=cfg.rope_theta,
            weight_dtype=cfg.weight_dtype,
            lora=cfg.lora,
            trainable=cfg.trainable,
        )
        self.post_attention_layernorm = RmsNorm(
            graph,
            "post_attention_layernorm",
            cfg.hidden_size,
            eps=cfg.rms_norm_eps,
            one_plus_weight=cfg.one_plus_weight,
            dtype=cfg.act_dtype,
            trainable=cfg.trainable,
        )
        self.mlp = SwiGluMlp(
            graph,
            "mlp",
            cfg.hidden_size,
            cfg.intermediate_size,
            weight_dtype=cfg.weight_dtype,
            lora=cfg.lora,
            trainable=cfg.trainable,
        )

    def __call__(self, x: Tensor) -> Tensor:
        h = x + self.self_attn(self.input_layernorm(x))
        return h + self.mlp(self.post_attention_layernorm(h))
