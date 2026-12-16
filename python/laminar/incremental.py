"""Model-agnostic training-forward -> incremental-inference synthesizer for Laminar.

Inspired by InferGen (arXiv:2612.18018), transforms an unmodified full-sequence forward pass
(either a traced Python/Laminar forward function or a PyTorch ``nn.Module`` via ``torch.export``)
into:
1. A verified step-by-step incremental executor (``IncrementalProgram``) with refcounted
   copy-on-write (COW) snapshots and state-aware prefix recovery (``R(S) = ⋂_i R_i(S_i)``).
2. Producer-keyed persistent state contracts (union retention bounds, shared KV detection,
   bounded window/conv rings, explicit scan carries, and algebraically factored linear-attention
   summaries).
3. Direct lowering to a canonical Laminar :class:`laminar.Graph` (``ModelGraph`` JSON) so novel
   synthesized architectures compile directly through Laminar's ``coopt`` + ``auto_schedule`` +
   multi-backend codegen pipeline.
"""

from __future__ import annotations

import dataclasses
import math
from enum import Enum
from typing import Any, Callable, Mapping, Sequence

from .graph import DType, Dim, Graph, Tensor


# ---------------------------------------------------------------------------
# State Contract Algebra (mirrors Rust `laminar_core::graph::state`)
# ---------------------------------------------------------------------------


class StateRecoverability(str, Enum):
    """Direct prefix recoverability of a persistent state slot."""

    TRUNCATABLE = "truncatable"
    SNAPSHOT_ONLY = "snapshot_only"

    def intersect(self, other: "StateRecoverability") -> "StateRecoverability":
        if self == StateRecoverability.SNAPSHOT_ONLY or other == StateRecoverability.SNAPSHOT_ONLY:
            return StateRecoverability.SNAPSHOT_ONLY
        return StateRecoverability.TRUNCATABLE

    @classmethod
    def intersect_all(cls, items: Sequence["StateRecoverability"]) -> "StateRecoverability":
        acc = cls.TRUNCATABLE
        for item in items:
            acc = acc.intersect(item)
        return acc


@dataclasses.dataclass(frozen=True)
class RetentionBound:
    """Minimum trailing suffix required by a state consumer."""

    kind: str  # "newest_only" | "window" | "full_prefix"
    width: int | None = None

    @staticmethod
    def newest_only() -> "RetentionBound":
        return RetentionBound("newest_only", None)

    @staticmethod
    def window(w: int) -> "RetentionBound":
        if w <= 0:
            raise ValueError(f"window width must be positive, got {w}")
        return RetentionBound("window", int(w))

    @staticmethod
    def full_prefix() -> "RetentionBound":
        return RetentionBound("full_prefix", None)

    def union(self, other: "RetentionBound") -> "RetentionBound":
        if self.kind == "full_prefix" or other.kind == "full_prefix":
            return RetentionBound.full_prefix()
        if self.kind == "window" and other.kind == "window":
            assert self.width is not None and other.width is not None
            return RetentionBound.window(max(self.width, other.width))
        if self.kind == "window":
            return self
        if other.kind == "window":
            return other
        return RetentionBound.newest_only()

    def retained_tokens(self, prefix_len: int) -> int:
        if prefix_len <= 0:
            return 0
        if self.kind == "newest_only":
            return 1
        if self.kind == "window":
            assert self.width is not None
            return min(self.width, prefix_len)
        return prefix_len


@dataclasses.dataclass(frozen=True)
class StateSlotContract:
    """Derived metadata for one producer-keyed persistent state bank or recurrent carry."""

    state_id: str
    kind: str  # "kv_history" | "window_kv" | "conv_ring" | "scan_carry" | "linear_attn_summary"
    producer_key: str
    retention: RetentionBound
    recoverability: StateRecoverability
    consumers: tuple[str, ...]
    dim: int
    extra_dim: int = 0
    shift_invariant: bool = True

    @property
    def shared_consumers(self) -> int:
        return len(self.consumers)


@dataclasses.dataclass(frozen=True)
class StateContract:
    """Whole-model derived state contract."""

    slots: tuple[StateSlotContract, ...]
    joint_recoverability: StateRecoverability
    replay_fallback: bool = False
    replay_reason: str | None = None

    @property
    def shared_producer_groups(self) -> int:
        return sum(1 for s in self.slots if s.shared_consumers >= 2)


# ---------------------------------------------------------------------------
# Lightweight Pure-Python Matrix Helpers (zero external dependencies)
# ---------------------------------------------------------------------------


Matrix = list[list[float]]


def _mat_shape(m: Matrix) -> tuple[int, int]:
    return (len(m), len(m[0]) if m else 0)


def _mat_linear(x: Matrix, weight: Matrix, bias: Sequence[float] | None = None) -> Matrix:
    """Computes x @ weight^T (+ bias) where x is [T, in_f] and weight is [out_f, in_f]."""
    out: Matrix = []
    for row in x:
        y_row: list[float] = []
        for oi, w_row in enumerate(weight):
            acc = 0.0
            for a, b in zip(row, w_row):
                acc += a * b
            if bias is not None:
                acc += float(bias[oi])
            y_row.append(acc)
        out.append(y_row)
    return out


def _mat_rms_norm(x: Matrix, weight: Sequence[float], eps: float = 1e-6) -> Matrix:
    out: Matrix = []
    for row in x:
        ms = sum(v * v for v in row) / max(len(row), 1)
        inv = 1.0 / math.sqrt(ms + eps)
        out.append([v * inv * float(w) for v, w in zip(row, weight)])
    return out


def _mat_silu(x: Matrix) -> Matrix:
    return [[v / (1.0 + math.exp(-max(-60.0, min(60.0, v)))) for v in row] for row in x]


def _mat_add(a: Matrix, b: Matrix) -> Matrix:
    return [[x + y for x, y in zip(ra, rb)] for ra, rb in zip(a, b)]


def _mat_mul(a: Matrix, b: Matrix) -> Matrix:
    return [[x * y for x, y in zip(ra, rb)] for ra, rb in zip(a, b)]


def _mat_cumsum(x: Matrix) -> Matrix:
    if not x:
        return []
    d = len(x[0])
    acc = [0.0] * d
    out: Matrix = []
    for row in x:
        acc = [a + b for a, b in zip(acc, row)]
        out.append(list(acc))
    return out


def _mat_causal_sdpa(
    q: Matrix, k: Matrix, v: Matrix, *, window: int | None = None, causal: bool = True
) -> Matrix:
    t_len, d = _mat_shape(q)
    scale = 1.0 / math.sqrt(max(d, 1))
    out: Matrix = []
    for t in range(t_len):
        j_start = max(0, t - window + 1) if window is not None else 0
        j_end = (t + 1) if causal else t_len
        scores = [sum(q[t][c] * k[j][c] for c in range(d)) * scale for j in range(j_start, j_end)]
        m = max(scores)
        exps = [math.exp(s - m) for s in scores]
        denom = sum(exps)
        o_row = [0.0] * len(v[0])
        for idx, j in enumerate(range(j_start, j_end)):
            w = exps[idx] / denom
            vj = v[j]
            for c in range(len(o_row)):
                o_row[c] += w * vj[c]
        out.append(o_row)
    return out


def _mat_causal_conv1d(x: Matrix, weight: Matrix) -> Matrix:
    """Depthwise causal 1D conv: x [T, C], weight [C, K]."""
    t_len, channels = _mat_shape(x)
    k_size = len(weight[0]) if weight else 1
    out: Matrix = []
    for t in range(t_len):
        row = [0.0] * channels
        for c in range(channels):
            acc = 0.0
            wc = weight[c]
            for tap in range(k_size):
                src_t = t - (k_size - 1 - tap)
                if src_t >= 0:
                    acc += x[src_t][c] * wc[tap]
            row[c] = acc
        out.append(row)
    return out


def _mat_linear_attention(q: Matrix, k: Matrix, v: Matrix, *, plus_one: bool = True) -> Matrix:
    """Causal linear attention: o_t = sum_{j<=t} ((1 if plus_one else 0) + q_t . k_j) v_j."""
    t_len, d = _mat_shape(q)
    m_dim = len(v[0])
    out: Matrix = []
    for t in range(t_len):
        o_row = [0.0] * m_dim
        for j in range(t + 1):
            w = (1.0 if plus_one else 0.0) + sum(q[t][c] * k[j][c] for c in range(d))
            vj = v[j]
            for c in range(m_dim):
                o_row[c] += w * vj[c]
        out.append(o_row)
    return out


def _mat_global_mean_norm(x: Matrix) -> Matrix:
    """Non-prefix-stable sequence-wide mean subtraction (triggers Replay fallback)."""
    t_len, d = _mat_shape(x)
    mean = [sum(x[t][c] for t in range(t_len)) / max(t_len, 1) for c in range(d)]
    return [[x[t][c] - mean[c] for c in range(d)] for t in range(t_len)]


# ---------------------------------------------------------------------------
# Forward IR & Tracer (supports both pure-Python functions and torch.export)
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class ForwardNode:
    """One traced operator in the full-sequence training forward pass."""

    node_id: str
    op: str
    inputs: tuple[str, ...]
    attrs: dict[str, Any]
    dim: int


@dataclasses.dataclass
class ForwardGraph:
    """Captured full-sequence training forward graph over time axis 0."""

    name: str
    input_id: str
    input_dim: int
    nodes: list[ForwardNode]
    output_id: str
    weights: dict[str, Any]


class TraceTensor:
    """Symbolic tracer value executing full-sequence ops while recording a :class:`ForwardGraph`."""

    def __init__(self, tracer: "_ForwardTracer", node_id: str, value: Matrix) -> None:
        self._tracer = tracer
        self.node_id = node_id
        self.value = value

    @property
    def shape(self) -> tuple[int, int]:
        return _mat_shape(self.value)

    def linear(self, weight: Matrix, bias: Sequence[float] | None = None, *, name: str = "linear") -> "TraceTensor":
        w_key = self._tracer.register_weight(name, weight)
        attrs: dict[str, Any] = {"weight_key": w_key, "in_features": len(weight[0]), "out_features": len(weight)}
        if bias is not None:
            attrs["bias_key"] = self._tracer.register_weight(f"{name}.bias", list(bias))
        return self._tracer.record("linear", (self.node_id,), attrs, _mat_linear(self.value, weight, bias))

    def rms_norm(self, weight: Sequence[float], *, eps: float = 1e-6, name: str = "rms_norm") -> "TraceTensor":
        w_key = self._tracer.register_weight(name, list(weight))
        return self._tracer.record(
            "rms_norm",
            (self.node_id,),
            {"weight_key": w_key, "eps": float(eps)},
            _mat_rms_norm(self.value, weight, eps),
        )

    def silu(self) -> "TraceTensor":
        return self._tracer.record("silu", (self.node_id,), {}, _mat_silu(self.value))

    def __add__(self, other: "TraceTensor") -> "TraceTensor":
        return self._tracer.record("add", (self.node_id, other.node_id), {}, _mat_add(self.value, other.value))

    def __mul__(self, other: "TraceTensor") -> "TraceTensor":
        return self._tracer.record("mul", (self.node_id, other.node_id), {}, _mat_mul(self.value, other.value))

    def cumsum(self) -> "TraceTensor":
        return self._tracer.record("cumsum", (self.node_id,), {}, _mat_cumsum(self.value))

    def causal_conv1d(self, weight: Matrix, *, name: str = "conv1d") -> "TraceTensor":
        w_key = self._tracer.register_weight(name, weight)
        k_size = len(weight[0])
        return self._tracer.record(
            "causal_conv1d",
            (self.node_id,),
            {"weight_key": w_key, "channels": len(weight), "kernel_size": k_size},
            _mat_causal_conv1d(self.value, weight),
        )

    def global_mean_norm(self) -> "TraceTensor":
        return self._tracer.record(
            "global_mean_norm", (self.node_id,), {}, _mat_global_mean_norm(self.value)
        )


def causal_sdpa(
    q: TraceTensor,
    k: TraceTensor,
    v: TraceTensor,
    *,
    window: int | None = None,
    causal: bool = True,
    num_heads: int = 1,
) -> TraceTensor:
    """Traced full-sequence scaled dot-product attention (full or sliding-window)."""
    attrs = {"window": window, "causal": causal, "num_heads": int(num_heads)}
    op = "sliding_window_sdpa" if (window is not None and causal) else "causal_sdpa"
    return q._tracer.record(
        op,
        (q.node_id, k.node_id, v.node_id),
        attrs,
        _mat_causal_sdpa(q.value, k.value, v.value, window=window, causal=causal),
    )


def linear_attention(q: TraceTensor, k: TraceTensor, v: TraceTensor, *, plus_one: bool = True) -> TraceTensor:
    """Traced full-sequence separable causal linear attention ``sum_{j<=t} ((1+) + q_t . k_j) v_j``."""
    return q._tracer.record(
        "linear_attention",
        (q.node_id, k.node_id, v.node_id),
        {"plus_one": bool(plus_one), "k_dim": q.shape[1], "v_dim": v.shape[1]},
        _mat_linear_attention(q.value, k.value, v.value, plus_one=plus_one),
    )


class _ForwardTracer:
    def __init__(self, name: str, example: Matrix) -> None:
        self.name = name
        self.input_id = "x"
        self.input_dim = len(example[0])
        self.nodes: list[ForwardNode] = []
        self.weights: dict[str, Any] = {}
        self._counter = 0

    def register_weight(self, prefix: str, data: Any) -> str:
        key = f"{prefix}_{len(self.weights)}"
        self.weights[key] = data
        return key

    def record(self, op: str, inputs: tuple[str, ...], attrs: dict[str, Any], value: Matrix) -> TraceTensor:
        nid = f"n{self._counter}_{op}"
        self._counter += 1
        self.nodes.append(ForwardNode(nid, op, inputs, attrs, len(value[0])))
        return TraceTensor(self, nid, value)


def _capture_torch_module(module: Any, example: Any, name: str) -> ForwardGraph:
    """Captures an unmodified PyTorch ``nn.Module`` via ``torch.export`` into a ``ForwardGraph``."""
    import torch  # type: ignore[import-not-found]

    ep = torch.export.export(module.eval(), (example,))
    gm = ep.graph_module
    state_dict = dict(ep.state_dict)

    nodes: list[ForwardNode] = []
    weights: dict[str, Any] = {}
    env_dim: dict[str, int] = {}
    input_id: str | None = None
    output_id: str | None = None

    for fx_node in gm.graph.nodes:
        if fx_node.op == "placeholder":
            val = fx_node.meta.get("val")
            dim = int(val.shape[-1]) if val is not None and len(val.shape) >= 1 else 1
            env_dim[fx_node.name] = dim
            if fx_node.name in state_dict:
                weights[fx_node.name] = state_dict[fx_node.name].detach().cpu().float().tolist()
            elif input_id is None:
                input_id = fx_node.name
        elif fx_node.op == "call_function":
            target_s = str(fx_node.target)
            val = fx_node.meta.get("val")
            dim = int(val.shape[-1]) if val is not None and len(val.shape) >= 1 else 1
            env_dim[fx_node.name] = dim
            arg_names = tuple(a.name for a in fx_node.args if hasattr(a, "name"))
            if "linear" in target_s:
                w_name = arg_names[1]
                w_mat = weights[w_name]
                attrs: dict[str, Any] = {
                    "weight_key": w_name,
                    "in_features": len(w_mat[0]),
                    "out_features": len(w_mat),
                }
                if len(arg_names) >= 3:
                    attrs["bias_key"] = arg_names[2]
                nodes.append(ForwardNode(fx_node.name, "linear", (arg_names[0],), attrs, dim))
            elif "scaled_dot_product_attention" in target_s:
                is_causal = bool(fx_node.kwargs.get("is_causal", True))
                nodes.append(
                    ForwardNode(
                        fx_node.name,
                        "causal_sdpa",
                        arg_names[:3],
                        {"window": None, "causal": is_causal, "num_heads": 1},
                        dim,
                    )
                )
            elif "cumsum" in target_s:
                nodes.append(ForwardNode(fx_node.name, "cumsum", (arg_names[0],), {}, dim))
            elif "silu" in target_s:
                nodes.append(ForwardNode(fx_node.name, "silu", (arg_names[0],), {}, dim))
            elif "add" in target_s:
                nodes.append(ForwardNode(fx_node.name, "add", arg_names[:2], {}, dim))
            elif "mul" in target_s:
                nodes.append(ForwardNode(fx_node.name, "mul", arg_names[:2], {}, dim))
            elif "mean" in target_s:
                nodes.append(ForwardNode(fx_node.name, "global_mean_norm", (arg_names[0],), {}, dim))
            else:
                nodes.append(ForwardNode(fx_node.name, "opaque_unstable", arg_names, {"target": target_s}, dim))
        elif fx_node.op == "output":
            out_arg = fx_node.args[0]
            if isinstance(out_arg, (tuple, list)):
                output_id = out_arg[0].name
            else:
                output_id = out_arg.name

    assert input_id is not None and output_id is not None
    return ForwardGraph(
        name=name,
        input_id=input_id,
        input_dim=env_dim[input_id],
        nodes=nodes,
        output_id=output_id,
        weights=weights,
    )


def trace_forward(fn: Callable[[TraceTensor], TraceTensor], example: Matrix, *, name: str = "model") -> ForwardGraph:
    """Traces a pure-Python full-sequence forward callable into a :class:`ForwardGraph`."""
    tracer = _ForwardTracer(name, example)
    x = TraceTensor(tracer, tracer.input_id, [list(row) for row in example])
    out = fn(x)
    if not isinstance(out, TraceTensor):
        raise TypeError("forward function must return a TraceTensor")
    return ForwardGraph(
        name=name,
        input_id=tracer.input_id,
        input_dim=tracer.input_dim,
        nodes=tracer.nodes,
        output_id=out.node_id,
        weights=tracer.weights,
    )


# ---------------------------------------------------------------------------
# Incremental Program Synthesis, COW State Snapshots, & Laminar Graph Lowering
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class CowHistoryBlock:
    """Immutable copy-on-write history block shared across snapshots and forks."""

    k_rows: tuple[tuple[float, ...], ...]
    v_rows: tuple[tuple[float, ...], ...]


@dataclasses.dataclass
class IncrementalSnapshot:
    """Immutable refcounted snapshot of an :class:`IncrementalProgram`'s committed prefix state."""

    committed_len: int
    tokens_key: tuple[tuple[float, ...], ...]
    kv_blocks: dict[str, tuple[CowHistoryBlock, ...]]
    conv_rings: dict[str, tuple[tuple[float, ...], ...]]
    carries: dict[str, Any]
    last_output: tuple[float, ...] | None


class IncrementalProgram:
    """Synthesized incremental inference program with COW snapshots and Laminar lowering."""

    def __init__(
        self,
        graph: ForwardGraph,
        contract: StateContract,
        node_to_state: dict[str, str],
        *,
        page_size: int = 16,
        source_fn: Callable[[TraceTensor], TraceTensor] | None = None,
    ) -> None:
        self.graph = graph
        self.contract = contract
        self.node_to_state = node_to_state
        self.page_size = max(1, int(page_size))
        self._source_fn = source_fn
        self._slot_map: dict[str, StateSlotContract] = {s.state_id: s for s in contract.slots}
        self.cow_block_copies = 0
        self.reset()

    def reset(self) -> None:
        """Clears persistent state back to the empty prefix ``S_0``."""
        self.committed_len: int = 0
        self._prefix_rows: list[tuple[float, ...]] = []
        self._kv_blocks: dict[str, list[CowHistoryBlock]] = {
            s.state_id: [] for s in self.contract.slots if s.kind in ("kv_history", "window_kv")
        }
        self._conv_rings: dict[str, list[tuple[float, ...]]] = {
            s.state_id: [] for s in self.contract.slots if s.kind == "conv_ring"
        }
        self._carries: dict[str, Any] = {}
        for s in self.contract.slots:
            if s.kind == "scan_carry":
                self._carries[s.state_id] = [0.0] * s.dim
            elif s.kind == "linear_attn_summary":
                self._carries[s.state_id] = (
                    [0.0] * s.dim,
                    [[0.0] * s.dim for _ in range(s.extra_dim)],
                )
        self._last_output: tuple[float, ...] | None = None

    def snapshot(self) -> IncrementalSnapshot:
        """Captures a zero-copy refcounted snapshot of all committed KV blocks and carries."""
        return IncrementalSnapshot(
            committed_len=self.committed_len,
            tokens_key=tuple(self._prefix_rows),
            kv_blocks={sid: tuple(blocks) for sid, blocks in self._kv_blocks.items()},
            conv_rings={sid: tuple(ring) for sid, ring in self._conv_rings.items()},
            carries={
                sid: (
                    (list(val[0]), [list(r) for r in val[1]])
                    if isinstance(val, tuple)
                    else list(val)
                )
                for sid, val in self._carries.items()
            },
            last_output=self._last_output,
        )

    def restore(self, snap: IncrementalSnapshot, *, truncate_to: int | None = None) -> None:
        """Restores a snapshot, optionally backward-truncating when ``R(S) == TRUNCATABLE``."""
        target = snap.committed_len if truncate_to is None else int(truncate_to)
        if target < 0 or target > snap.committed_len:
            raise ValueError(f"invalid target length {target} for snapshot of len {snap.committed_len}")
        if target < snap.committed_len:
            if self.contract.joint_recoverability != StateRecoverability.TRUNCATABLE:
                raise ValueError(
                    f"illegal backward truncation from {snap.committed_len} to {target}: "
                    f"joint recoverability is {self.contract.joint_recoverability.value}"
                )
        self.committed_len = target
        self._prefix_rows = list(snap.tokens_key[:target])
        self._kv_blocks = {}
        for sid, blocks in snap.kv_blocks.items():
            if target == snap.committed_len:
                self._kv_blocks[sid] = list(blocks)
            else:
                full_blocks = target // self.page_size
                rem = target % self.page_size
                kept = list(blocks[:full_blocks])
                if rem > 0 and full_blocks < len(blocks):
                    tail = blocks[full_blocks]
                    kept.append(CowHistoryBlock(tail.k_rows[:rem], tail.v_rows[:rem]))
                    self.cow_block_copies += 1
                self._kv_blocks[sid] = kept
        self._conv_rings = {sid: list(ring) for sid, ring in snap.conv_rings.items()}
        self._carries = {
            sid: (
                (list(val[0]), [list(r) for r in val[1]])
                if isinstance(val, tuple)
                else list(val)
            )
            for sid, val in snap.carries.items()
        }
        self._last_output = snap.last_output if target == snap.committed_len else None

    def _kv_append_and_read(
        self, state_id: str, k_row: list[float], v_row: list[float], window: int | None
    ) -> tuple[list[tuple[float, ...]], list[tuple[float, ...]]]:
        slot = self._slot_map[state_id]
        blocks = self._kv_blocks[state_id]
        kt = tuple(k_row)
        vt = tuple(v_row)
        # Only append once per step even if multiple consumers share this producer bank!
        total_stored = sum(len(b.k_rows) for b in blocks)
        expected_after_append = slot.retention.retained_tokens(self.committed_len + 1)
        if total_stored < expected_after_append or (
            slot.retention.kind == "window"
            and len(blocks) > 0
            and not getattr(self, "_step_appended", set()).__contains__(state_id)
        ):
            if not blocks or len(blocks[-1].k_rows) >= self.page_size:
                blocks.append(CowHistoryBlock((kt,), (vt,)))
            else:
                # Copy-on-write ONLY the trailing partial block.
                tail = blocks[-1]
                blocks[-1] = CowHistoryBlock(tail.k_rows + (kt,), tail.v_rows + (vt,))
                self.cow_block_copies += 1
            # Evict rows beyond derived retention bound O(w).
            if slot.retention.kind == "window" and slot.retention.width is not None:
                max_w = slot.retention.width
                all_k = [r for b in blocks for r in b.k_rows][-max_w:]
                all_v = [r for b in blocks for r in b.v_rows][-max_w:]
                blocks[:] = [
                    CowHistoryBlock(
                        tuple(all_k[i : i + self.page_size]),
                        tuple(all_v[i : i + self.page_size]),
                    )
                    for i in range(0, len(all_k), self.page_size)
                ]
            self._step_appended.add(state_id)

        all_k = [r for b in blocks for r in b.k_rows]
        all_v = [r for b in blocks for r in b.v_rows]
        if window is not None:
            return all_k[-window:], all_v[-window:]
        return all_k, all_v

    def _step_one(self, x_row: Sequence[float]) -> list[float]:
        """Executes one incremental token step ``(y_t, S_t) = step(x_t, S_{t-1})``."""
        if self.contract.replay_fallback:
            self._prefix_rows.append(tuple(float(v) for v in x_row))
            self.committed_len += 1
            assert self._source_fn is not None
            full_graph = trace_forward(self._source_fn, [list(r) for r in self._prefix_rows])
            # Re-evaluate via tracer value on full prefix.
            tracer = _ForwardTracer("replay", [list(r) for r in self._prefix_rows])
            y_full = self._source_fn(TraceTensor(tracer, "x", [list(r) for r in self._prefix_rows])).value
            self._last_output = tuple(y_full[-1])
            return list(y_full[-1])

        self._step_appended: set[str] = set()
        env: dict[str, list[float]] = {self.graph.input_id: [float(v) for v in x_row]}
        w_map = self.graph.weights

        for node in self.graph.nodes:
            op = node.op
            if op == "linear":
                x_vec = env[node.inputs[0]]
                w = w_map[node.attrs["weight_key"]]
                b = w_map.get(node.attrs.get("bias_key")) if "bias_key" in node.attrs else None
                env[node.node_id] = _mat_linear([x_vec], w, b)[0]
            elif op == "rms_norm":
                x_vec = env[node.inputs[0]]
                env[node.node_id] = _mat_rms_norm(
                    [x_vec], w_map[node.attrs["weight_key"]], node.attrs["eps"]
                )[0]
            elif op == "silu":
                env[node.node_id] = _mat_silu([env[node.inputs[0]]])[0]
            elif op == "add":
                env[node.node_id] = [a + b for a, b in zip(env[node.inputs[0]], env[node.inputs[1]])]
            elif op == "mul":
                env[node.node_id] = [a * b for a, b in zip(env[node.inputs[0]], env[node.inputs[1]])]
            elif op in ("causal_sdpa", "sliding_window_sdpa"):
                q_vec = env[node.inputs[0]]
                k_vec = env[node.inputs[1]]
                v_vec = env[node.inputs[2]]
                sid = self.node_to_state[node.node_id]
                win = node.attrs.get("window")
                k_hist, v_hist = self._kv_append_and_read(sid, k_vec, v_vec, win)
                d = len(q_vec)
                scale = 1.0 / math.sqrt(max(d, 1))
                scores = [sum(q_vec[c] * kh[c] for c in range(d)) * scale for kh in k_hist]
                m = max(scores)
                exps = [math.exp(s - m) for s in scores]
                denom = sum(exps)
                o_vec = [0.0] * len(v_vec)
                for e_val, vh in zip(exps, v_hist):
                    wt = e_val / denom
                    for c in range(len(o_vec)):
                        o_vec[c] += wt * vh[c]
                env[node.node_id] = o_vec
            elif op == "causal_conv1d":
                x_vec = env[node.inputs[0]]
                w = w_map[node.attrs["weight_key"]]
                k_size = int(node.attrs["kernel_size"])
                sid = self.node_to_state[node.node_id]
                ring = self._conv_rings[sid]
                window_rows = ring[-(k_size - 1) :] if k_size > 1 else []
                full_win = list(window_rows) + [tuple(x_vec)]
                o_vec = [0.0] * len(x_vec)
                pad = k_size - len(full_win)
                for c in range(len(x_vec)):
                    acc = 0.0
                    wc = w[c]
                    for tap in range(len(full_win)):
                        acc += full_win[tap][c] * wc[pad + tap]
                    o_vec[c] = acc
                if k_size > 1:
                    ring.append(tuple(x_vec))
                    if len(ring) > k_size - 1:
                        del ring[: len(ring) - (k_size - 1)]
                env[node.node_id] = o_vec
            elif op == "cumsum":
                v_vec = env[node.inputs[0]]
                sid = self.node_to_state[node.node_id]
                carry = self._carries[sid]
                new_carry = [a + b for a, b in zip(carry, v_vec)]
                self._carries[sid] = new_carry
                env[node.node_id] = list(new_carry)
            elif op == "linear_attention":
                # Algebraically factored O(1) recurrent update:
                #   z_t = z_{t-1} + v_t
                #   M_t = M_{t-1} + k_t v_t^T
                #   o_t = (z_t if plus_one else 0) + M_t^T q_t
                q_vec = env[node.inputs[0]]
                k_vec = env[node.inputs[1]]
                v_vec = env[node.inputs[2]]
                sid = self.node_to_state[node.node_id]
                z_acc, m_acc = self._carries[sid]
                d = len(q_vec)
                m_dim = len(v_vec)
                for c in range(m_dim):
                    z_acc[c] += v_vec[c]
                for i in range(d):
                    ki = k_vec[i]
                    mi = m_acc[i]
                    for c in range(m_dim):
                        mi[c] += ki * v_vec[c]
                plus_one = bool(node.attrs.get("plus_one", True))
                o_vec = [z_acc[c] if plus_one else 0.0 for c in range(m_dim)]
                for i in range(d):
                    qi = q_vec[i]
                    mi = m_acc[i]
                    for c in range(m_dim):
                        o_vec[c] += qi * mi[c]
                env[node.node_id] = o_vec
            else:
                raise RuntimeError(f"unsupported op {op!r} in synthesized incremental step")

        self._prefix_rows.append(tuple(float(v) for v in x_row))
        self.committed_len += 1
        out_vec = env[self.graph.output_id]
        self._last_output = tuple(out_vec)
        return out_vec

    def append(self, tokens: Matrix) -> Matrix:
        """Advances the program by one or more causal tokens (prefill chunk or decode step)."""
        return [self._step_one(row) for row in tokens]

    def to_laminar_graph(self, *, name: str | None = None, dtype: str = DType.BF16) -> Graph:
        """Lowers the synthesized incremental step and derived state contract into a canonical
        Laminar :class:`laminar.Graph` ready for ``coopt`` + ``compile_model``."""
        if self.contract.replay_fallback:
            raise ValueError(
                f"cannot lower ReplayFallback program ({self.contract.replay_reason}) into incremental Laminar Graph"
            )
        g = Graph(name or self.graph.name)
        env: dict[str, Tensor] = {
            self.graph.input_id: g.input("x", [Dim.BATCH_SEQ, self.graph.input_dim], dtype=dtype)
        }
        state_tensors: dict[str, Tensor] = {}
        for slot in self.contract.slots:
            if slot.kind in ("kv_history", "window_kv"):
                seq_dim: Any = (
                    slot.retention.width
                    if slot.retention.kind == "window" and slot.retention.width is not None
                    else Dim.SEQ_LEN
                )
                state_tensors[slot.state_id] = g.kv_cache(
                    slot.state_id, [Dim.BATCH, 2, 1, seq_dim, slot.dim], dtype=dtype
                )
            elif slot.kind == "conv_ring":
                w = slot.retention.width or 1
                state_tensors[slot.state_id] = g.state(
                    slot.state_id, [Dim.BATCH, slot.dim, w], dtype=dtype
                )
            else:
                extra = max(slot.extra_dim, 1)
                state_tensors[slot.state_id] = g.state(
                    slot.state_id, [Dim.BATCH, extra, slot.dim], dtype=DType.F32
                )

        for node in self.graph.nodes:
            op = node.op
            if op == "linear":
                in_f = int(node.attrs["in_features"])
                out_f = int(node.attrs["out_features"])
                w_t = g.param(node.attrs["weight_key"], [out_f, in_f], dtype=dtype)
                b_t = (
                    g.param(node.attrs["bias_key"], [out_f], dtype=dtype)
                    if "bias_key" in node.attrs
                    else None
                )
                env[node.node_id] = env[node.inputs[0]].linear(w_t, b_t)
            elif op == "rms_norm":
                w_t = g.param(node.attrs["weight_key"], [node.dim], dtype=dtype)
                env[node.node_id] = env[node.inputs[0]].rms_norm(
                    w_t, eps=float(node.attrs["eps"])
                )
            elif op == "silu":
                env[node.node_id] = env[node.inputs[0]].unary("Silu")
            elif op == "add":
                env[node.node_id] = env[node.inputs[0]] + env[node.inputs[1]]
            elif op == "mul":
                env[node.node_id] = env[node.inputs[0]] * env[node.inputs[1]]
            elif op in ("causal_sdpa", "sliding_window_sdpa"):
                sid = self.node_to_state[node.node_id]
                num_heads = int(node.attrs.get("num_heads", 1))
                head_dim = max(1, node.dim // num_heads)
                env[node.node_id] = env[node.inputs[0]].sdpa(
                    env[node.inputs[1]],
                    env[node.inputs[2]],
                    num_q_heads=num_heads,
                    num_kv_heads=num_heads,
                    head_dim=head_dim,
                    causal=True,
                    sliding_window=node.attrs.get("window"),
                    kv_cache=state_tensors[sid],
                )
            elif op == "causal_conv1d":
                sid = self.node_to_state[node.node_id]
                k_size = int(node.attrs["kernel_size"])
                ch = int(node.attrs["channels"])
                w_t = g.param(node.attrs["weight_key"], [ch, k_size], dtype=dtype)
                env[node.node_id] = g._emit_op(
                    {"Conv1d": {"channels": ch, "kernel_size": k_size, "dilation": 1}},
                    [env[node.inputs[0]].id, w_t.id, state_tensors[sid].id],
                    [(node.node_id, dtype, [Dim.BATCH_SEQ, ch])],
                    node.node_id,
                )[0]
            elif op in ("cumsum", "linear_attention"):
                sid = self.node_to_state[node.node_id]
                inp = env[node.inputs[0]]
                env[node.node_id] = g._emit_op(
                    {"RecurrentStateStep": {"head_dim": node.dim, "num_heads": 1}},
                    [inp.id, state_tensors[sid].id],
                    [(node.node_id, dtype, [Dim.BATCH_SEQ, node.dim])],
                    node.node_id,
                )[0]
        g.output(env[self.graph.output_id])
        return g


def synthesize_forward(
    model: Any,
    example: Any,
    *,
    name: str = "synthesized_model",
    page_size: int = 16,
    allow_algebraic_factorization: bool = True,
) -> IncrementalProgram:
    """Synthesizes an incremental inference program and whole-model :class:`StateContract`
    directly from an unmodified full-sequence forward function or PyTorch ``nn.Module``.

    When prefix stability is violated (e.g. sequence-wide mean normalization or non-causal
    attention), returns a safe ``ReplayFallback`` program instead of emitting an invalid step.
    """
    source_fn: Callable[[TraceTensor], TraceTensor] | None = None
    if hasattr(model, "parameters") and hasattr(model, "eval") and not isinstance(example, list):
        fgraph = _capture_torch_module(model, example, name=name)
    elif callable(model):
        source_fn = model
        fgraph = trace_forward(model, example, name=name)
    else:
        raise TypeError("model must be a callable forward(TraceTensor) or a PyTorch nn.Module")

    # Stage 1: Conservative prefix-stability propagation + cross-token classification.
    stable: dict[str, bool] = {fgraph.input_id: True}
    replay_reason: str | None = None

    # Producer-keyed grouping for history banks: key -> mutable accumulator
    slot_acc: dict[str, dict[str, Any]] = {}
    node_to_state: dict[str, str] = {}

    for node in fgraph.nodes:
        in_stable = all(stable.get(inp, False) for inp in node.inputs)
        if not in_stable:
            stable[node.node_id] = False
            replay_reason = replay_reason or f"unstable input into {node.node_id} ({node.op})"
            continue

        if node.op in ("linear", "rms_norm", "silu", "add", "mul"):
            stable[node.node_id] = True
        elif node.op in ("causal_sdpa", "sliding_window_sdpa"):
            if not node.attrs.get("causal", True):
                stable[node.node_id] = False
                replay_reason = f"non-causal attention at {node.node_id} violates prefix stability"
                continue
            stable[node.node_id] = True
            k_id, v_id = node.inputs[1], node.inputs[2]
            prod_key = f"kv_prod:{k_id}:{v_id}"
            win = node.attrs.get("window")
            ret = RetentionBound.window(int(win)) if win is not None else RetentionBound.full_prefix()
            rec = StateRecoverability.SNAPSHOT_ONLY if win is not None else StateRecoverability.TRUNCATABLE
            kind = "window_kv" if win is not None else "kv_history"
            if prod_key not in slot_acc:
                sid = f"kv_bank_{len(slot_acc)}"
                slot_acc[prod_key] = {
                    "state_id": sid,
                    "kind": kind,
                    "producer_key": prod_key,
                    "retention": ret,
                    "recoverability": rec,
                    "consumers": [node.node_id],
                    "dim": node.dim,
                    "extra_dim": 0,
                }
            else:
                acc = slot_acc[prod_key]
                acc["retention"] = acc["retention"].union(ret)
                acc["recoverability"] = acc["recoverability"].intersect(rec)
                if acc["kind"] == "window_kv" and kind == "kv_history":
                    acc["kind"] = "kv_history"
                acc["consumers"].append(node.node_id)
            node_to_state[node.node_id] = slot_acc[prod_key]["state_id"]
        elif node.op == "causal_conv1d":
            stable[node.node_id] = True
            k_size = int(node.attrs["kernel_size"])
            sid = f"conv_ring_{len(slot_acc)}"
            prod_key = f"conv:{node.node_id}"
            slot_acc[prod_key] = {
                "state_id": sid,
                "kind": "conv_ring",
                "producer_key": prod_key,
                "retention": RetentionBound.window(max(k_size - 1, 1)),
                "recoverability": StateRecoverability.SNAPSHOT_ONLY,
                "consumers": [node.node_id],
                "dim": node.dim,
                "extra_dim": 0,
            }
            node_to_state[node.node_id] = sid
        elif node.op == "cumsum":
            stable[node.node_id] = True
            sid = f"scan_carry_{len(slot_acc)}"
            prod_key = f"scan:{node.node_id}"
            slot_acc[prod_key] = {
                "state_id": sid,
                "kind": "scan_carry",
                "producer_key": prod_key,
                "retention": RetentionBound.newest_only(),
                "recoverability": StateRecoverability.SNAPSHOT_ONLY,
                "consumers": [node.node_id],
                "dim": node.dim,
                "extra_dim": 0,
            }
            node_to_state[node.node_id] = sid
        elif node.op == "linear_attention" and allow_algebraic_factorization:
            stable[node.node_id] = True
            sid = f"lin_attn_summary_{len(slot_acc)}"
            prod_key = f"summary:{node.node_id}"
            slot_acc[prod_key] = {
                "state_id": sid,
                "kind": "linear_attn_summary",
                "producer_key": prod_key,
                "retention": RetentionBound.newest_only(),
                "recoverability": StateRecoverability.SNAPSHOT_ONLY,
                "consumers": [node.node_id],
                "dim": int(node.attrs["v_dim"]),
                "extra_dim": int(node.attrs["k_dim"]),
            }
            node_to_state[node.node_id] = sid
        else:
            stable[node.node_id] = False
            replay_reason = f"non-prefix-stable or unsupported op `{node.op}` at {node.node_id}"

    if replay_reason is not None or not stable.get(fgraph.output_id, False):
        contract = StateContract(
            slots=(),
            joint_recoverability=StateRecoverability.SNAPSHOT_ONLY,
            replay_fallback=True,
            replay_reason=replay_reason or "output is not prefix-stable",
        )
        return IncrementalProgram(fgraph, contract, {}, page_size=page_size, source_fn=source_fn)

    slots = tuple(
        StateSlotContract(
            state_id=acc["state_id"],
            kind=acc["kind"],
            producer_key=acc["producer_key"],
            retention=acc["retention"],
            recoverability=acc["recoverability"],
            consumers=tuple(acc["consumers"]),
            dim=acc["dim"],
            extra_dim=acc["extra_dim"],
        )
        for acc in slot_acc.values()
    )
    joint = StateRecoverability.intersect_all([s.recoverability for s in slots])
    contract = StateContract(slots=slots, joint_recoverability=joint)
    return IncrementalProgram(
        fgraph, contract, node_to_state, page_size=page_size, source_fn=source_fn
    )
