"""High-level symbolic Graph and Tensor API for Laminar (Python Tier-1 SDK).

Produces canonical Rust ``ModelGraph`` JSON directly and drives the ``laminar``
compiler binary for inference compilation, reverse-mode autodiff training
compilation (with activation checkpointing & optimizer offload), pure-Rust CPU
evaluation, and central finite-difference gradient checking.
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence, Union


def find_laminar_bin(explicit: str | Path | None = None) -> Path:
    """Locate the ``laminar`` CLI binary (explicit arg, ``LAMINAR_BIN``, repo target, or PATH)."""
    if explicit is not None:
        p = Path(explicit)
        if p.is_file():
            return p
        raise FileNotFoundError(f"laminar binary not found at {p}")
    env_bin = os.environ.get("LAMINAR_BIN")
    if env_bin:
        p = Path(env_bin)
        if p.is_file():
            return p
    repo_root = Path(__file__).resolve().parents[2]
    for rel in ("target/release/laminar", "target/debug/laminar"):
        cand = repo_root / rel
        if cand.is_file():
            return cand
    which = shutil.which("laminar")
    if which:
        return Path(which)
    raise FileNotFoundError(
        "could not find `laminar` binary; build with `cargo build --release -p laminar-cli` "
        "or set LAMINAR_BIN"
    )


class DType:
    """Canonical Laminar ModelGraph element / block-quantized dtypes."""

    F32 = "F32"
    BF16 = "Bf16"
    F16 = "F16"
    FP8 = "Fp8E4m3"
    MXFP8 = "Mxfp8"
    NVFP4 = "Nvfp4"
    INT4 = "Int4"
    U32 = "U32"
    U64 = "U64"
    I32 = "I32"


class MemoryTier:
    """Physical memory placement tiers matching Rust ``MemoryTier``."""

    VRAM = "vram"
    HOST_PINNED = "host-pinned"
    HOST_MMAP = "host-mmap"
    NVME = "nvme"
    UNIFIED = "unified"


DimSpec = Union[int, str, dict[str, Any]]


class Dim:
    """Symbolic dimension constructors matching Rust ``graph::Dim`` serde representation."""

    BATCH = "Batch"
    SEQ_LEN = "SeqLen"
    BATCH_SEQ = "BatchSeq"

    @staticmethod
    def const(n: int) -> dict[str, int]:
        return {"Const": int(n)}

    @staticmethod
    def mul(dim: DimSpec, factor: int) -> dict[str, Any]:
        return {"Mul": [Dim.encode(dim), int(factor)]}

    @staticmethod
    def div_ceil(dim: DimSpec, divisor: int) -> dict[str, Any]:
        return {"DivCeil": [Dim.encode(dim), int(divisor)]}

    @staticmethod
    def encode(dim: DimSpec) -> Any:
        if isinstance(dim, int):
            return {"Const": dim}
        if isinstance(dim, str):
            if dim in ("Batch", "SeqLen", "BatchSeq"):
                return dim
            raise ValueError(f"unknown symbolic Dim {dim!r}")
        if isinstance(dim, dict):
            return dim
        raise TypeError(f"unsupported DimSpec {dim!r}")


def _to_flat_list(val: Any) -> list[Any]:
    if hasattr(val, "reshape") and hasattr(val, "tolist"):
        return list(val.reshape(-1).tolist())
    if isinstance(val, (list, tuple)):
        out: list[Any] = []
        for item in val:
            if isinstance(item, (list, tuple)):
                out.extend(_to_flat_list(item))
            else:
                out.append(item)
        return out
    return [val]


@dataclasses.dataclass
class TrainConfig:
    """High-level training configuration for ``Graph.compile_train``."""

    optimizer: str = "adamw"
    lr: float = 1e-4
    weight_decay: float = 0.01
    grad_clip: float | None = None
    checkpointing: str = "none"  # none | explicit | every-layer | auto-vram
    offload: str = "device-only"  # device-only | host-pinned | auto
    batch: int = 1
    seq_len: int = 128

    @classmethod
    def adamw(
        cls,
        lr: float = 1e-4,
        *,
        weight_decay: float = 0.01,
        grad_clip: float | None = None,
        checkpointing: str = "none",
        offload: str = "device-only",
        batch: int = 1,
        seq_len: int = 128,
    ) -> "TrainConfig":
        return cls(
            optimizer="adamw",
            lr=lr,
            weight_decay=weight_decay,
            grad_clip=grad_clip,
            checkpointing=checkpointing,
            offload=offload,
            batch=batch,
            seq_len=seq_len,
        )

    @classmethod
    def sgd(
        cls,
        lr: float = 1e-2,
        *,
        weight_decay: float = 0.0,
        grad_clip: float | None = None,
        checkpointing: str = "none",
        offload: str = "device-only",
        batch: int = 1,
        seq_len: int = 128,
    ) -> "TrainConfig":
        return cls(
            optimizer="sgd",
            lr=lr,
            weight_decay=weight_decay,
            grad_clip=grad_clip,
            checkpointing=checkpointing,
            offload=offload,
            batch=batch,
            seq_len=seq_len,
        )

    @classmethod
    def grads_only(cls, *, batch: int = 1, seq_len: int = 128) -> "TrainConfig":
        return cls(optimizer="none", batch=batch, seq_len=seq_len)


@dataclasses.dataclass
class CompiledPlan:
    """Parsed JSON output from ``laminar compile-graph`` / ``laminar compile-model``."""

    raw: dict[str, Any]
    out_dir: Path | None = None

    @property
    def model_name(self) -> str:
        return str(self.raw.get("model_name", ""))

    @property
    def target_id(self) -> str:
        return str(self.raw.get("target_id", ""))

    @property
    def target_arch(self) -> str:
        return str(self.raw.get("target_arch", ""))

    @property
    def unique_kernels(self) -> int:
        return int(self.raw.get("unique_kernels", 0))

    @property
    def steps(self) -> list[dict[str, Any]]:
        return list(self.raw.get("steps", []))

    @property
    def memory_plan(self) -> dict[str, Any]:
        return dict(self.raw.get("memory_plan", {}))

    @property
    def state_contract(self) -> dict[str, Any]:
        return dict(self.raw.get("state_contract", {}))

    @property
    def weight_layout(self) -> dict[str, Any]:
        return dict(self.raw.get("weight_layout", {}))


@dataclasses.dataclass
class CompiledTrainingPlan:
    """Parsed JSON output from ``Graph.compile_train``."""

    raw: dict[str, Any]
    out_dir: Path | None = None

    @property
    def training(self) -> dict[str, Any]:
        return dict(self.raw.get("training", {}))

    @property
    def compiled(self) -> CompiledPlan:
        return CompiledPlan(raw=dict(self.raw.get("compiled", {})), out_dir=self.out_dir)

    @property
    def trainable_param_count(self) -> int:
        return int(self.training.get("trainable_param_count", 0))

    @property
    def frozen_param_count(self) -> int:
        return int(self.training.get("frozen_param_count", 0))

    @property
    def recomputed_spans(self) -> list[str]:
        return list(self.training.get("recomputed_spans", []))

    @property
    def optimizer_state_tier(self) -> str:
        return str(self.training.get("optimizer_state_tier", "vram"))


@dataclasses.dataclass
class GradCheckReport:
    """Finite-difference vs reverse-mode autodiff verification report."""

    max_abs_err: float
    max_rel_err: float
    per_param: dict[str, tuple[float, float]]
    checked_elems: int
    passed: bool


def doctor(*, laminar_bin: str | Path | None = None) -> dict[str, Any]:
    """Probe the local host hardware and available toolchains via ``laminar doctor --json``."""
    exe = find_laminar_bin(laminar_bin)
    proc = subprocess.run(
        [str(exe), "doctor", "--json"],
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(proc.stdout)


def compile_model(
    model_or_config: str | Path,
    *,
    target: str = "auto",
    out_dir: str | Path | None = None,
    batch: int = 1,
    seq_len: int = 1,
    context: int = 4096,
    struct_name: str = "LaminarModel",
    laminar_bin: str | Path | None = None,
) -> CompiledPlan:
    """Compile a built-in preset or Hugging Face ``config.json`` via ``laminar compile-model``."""
    exe = find_laminar_bin(laminar_bin)
    cmd = [
        str(exe),
        "compile-model",
        str(model_or_config),
        "--target",
        target,
        "--batch",
        str(batch),
        "--seq-len",
        str(seq_len),
        "--context",
        str(context),
        "--struct",
        struct_name,
        "--json",
    ]
    out_path = Path(out_dir) if out_dir is not None else None
    if out_path is not None:
        cmd.extend(["--out-dir", str(out_path)])
    proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
    return CompiledPlan(raw=json.loads(proc.stdout), out_dir=out_path)


class Tensor:
    """Lightweight symbolic tensor handle inside a :class:`Graph`."""

    def __init__(self, graph: "Graph", tensor_id: int) -> None:
        self._graph = graph
        self.id = int(tensor_id)

    @property
    def desc(self) -> dict[str, Any]:
        return self._graph._tensors[self.id]

    @property
    def name(self) -> str:
        return str(self.desc["name"])

    @property
    def dtype(self) -> str:
        return str(self.desc["dtype"])

    @property
    def shape(self) -> list[Any]:
        return list(self.desc["shape"])

    @property
    def requires_grad(self) -> bool:
        return bool(self.desc.get("requires_grad", False))

    def trainable(self) -> "Tensor":
        self.desc["requires_grad"] = True
        return self

    def frozen(self) -> "Tensor":
        self.desc["requires_grad"] = False
        return self

    def hf_key(self, key: str) -> "Tensor":
        self.desc["weight_key"] = key
        return self

    def tier(self, placement: str) -> "Tensor":
        self.desc["placement"] = placement
        return self

    def __add__(self, other: "Tensor") -> "Tensor":
        return self._graph._emit_op(
            "Add",
            [self.id, other.id],
            [("add", self.dtype, self.shape)],
            "add",
        )[0]

    def __mul__(self, other: "Tensor") -> "Tensor":
        return self._graph._emit_op(
            "Mul",
            [self.id, other.id],
            [("mul", self.dtype, self.shape)],
            "mul",
        )[0]

    def scale(self, factor: float) -> "Tensor":
        return self._graph._emit_op(
            {"Scale": {"factor": float(factor)}},
            [self.id],
            [("scale", self.dtype, self.shape)],
            "scale",
        )[0]

    def embed(self, weight: "Tensor", vocab_size: int, hidden_size: int) -> "Tensor":
        out_shape = [*self.shape, Dim.const(hidden_size)]
        return self._graph._emit_op(
            {"Embed": {"vocab_size": int(vocab_size), "hidden_size": int(hidden_size)}},
            [self.id, weight.id],
            [("embed", weight.dtype, out_shape)],
            "embed",
        )[0]

    def rms_norm(self, weight: "Tensor", eps: float = 1e-6, *, one_plus_weight: bool = False) -> "Tensor":
        return self._graph._emit_op(
            {"RmsNorm": {"eps": float(eps), "one_plus_weight": bool(one_plus_weight)}},
            [self.id, weight.id],
            [("norm", self.dtype, self.shape)],
            "rms_norm",
        )[0]

    def linear(self, weight: "Tensor", bias: "Tensor | None" = None) -> "Tensor":
        w_shape = weight.shape
        if len(w_shape) != 2 or not (
            isinstance(w_shape[0], dict)
            and "Const" in w_shape[0]
            and isinstance(w_shape[1], dict)
            and "Const" in w_shape[1]
        ):
            raise ValueError(f"linear weight must have static 2D shape [out, in], got {w_shape}")
        out_features = int(w_shape[0]["Const"])
        in_features = int(w_shape[1]["Const"])
        out_shape = list(self.shape)
        out_shape[-1] = Dim.const(out_features)
        inputs = [self.id, weight.id] + ([bias.id] if bias is not None else [])
        return self._graph._emit_op(
            {
                "Linear": {
                    "in_features": in_features,
                    "out_features": out_features,
                    "weight_dtype": weight.dtype,
                    "has_bias": bias is not None,
                }
            },
            inputs,
            [("linear", self.dtype, out_shape)],
            "linear",
        )[0]

    def silu_mul(self, up: "Tensor") -> "Tensor":
        return self._graph._emit_op(
            "SiluMul",
            [self.id, up.id],
            [("silu_mul", self.dtype, self.shape)],
            "silu_mul",
        )[0]

    def gelu(self) -> "Tensor":
        return self._graph._emit_op(
            "Gelu",
            [self.id],
            [("gelu", self.dtype, self.shape)],
            "gelu",
        )[0]

    def rope(
        self,
        k: "Tensor",
        *,
        head_dim: int,
        rope_theta: float = 1_000_000.0,
        partial_rotary_dim: int | None = None,
    ) -> tuple["Tensor", "Tensor"]:
        outs = self._graph._emit_op(
            {
                "Rope": {
                    "head_dim": int(head_dim),
                    "rope_theta": float(rope_theta),
                    "partial_rotary_dim": partial_rotary_dim,
                    "mrope": False,
                }
            },
            [self.id, k.id],
            [("q_rot", self.dtype, self.shape), ("k_rot", k.dtype, k.shape)],
            "rope",
        )
        return outs[0], outs[1]

    def sdpa(
        self,
        k: "Tensor",
        v: "Tensor",
        *,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
        causal: bool = True,
        sliding_window: int | None = None,
        kv_cache: "Tensor | None" = None,
    ) -> "Tensor":
        inputs = [self.id, k.id, v.id]
        kv_dtype = k.dtype
        if kv_cache is not None:
            inputs.append(kv_cache.id)
            kv_dtype = kv_cache.dtype
        return self._graph._emit_op(
            {
                "Sdpa": {
                    "num_q_heads": int(num_q_heads),
                    "num_kv_heads": int(num_kv_heads),
                    "head_dim": int(head_dim),
                    "causal": bool(causal),
                    "sliding_window": sliding_window,
                    "kv_dtype": kv_dtype,
                }
            },
            inputs,
            [("attn_out", self.dtype, self.shape)],
            "sdpa",
        )[0]

    def lm_head(self, weight: "Tensor", vocab_size: int) -> "Tensor":
        last_dim = self.shape[-1]
        if isinstance(last_dim, dict) and "Const" in last_dim:
            hidden_size = int(last_dim["Const"])
        else:
            hidden_size = int(weight.shape[1]["Const"])
        out_shape = list(self.shape)
        out_shape[-1] = Dim.const(vocab_size)
        return self._graph._emit_op(
            {
                "LmHead": {
                    "vocab_size": int(vocab_size),
                    "hidden_size": hidden_size,
                    "weight_dtype": weight.dtype,
                }
            },
            [self.id, weight.id],
            [("logits", DType.F32, out_shape)],
            "lm_head",
        )[0]

    def cast(self, dst_dtype: str) -> "Tensor":
        return self._graph._emit_op(
            {"CastQuant": {"dst_dtype": dst_dtype}},
            [self.id],
            [("cast", dst_dtype, self.shape)],
            "cast",
        )[0]

    def cross_entropy(
        self,
        targets: "Tensor",
        vocab_size: int,
        *,
        ignore_index: int | None = None,
    ) -> "Tensor":
        return self._graph._emit_op(
            {
                "CrossEntropyLoss": {
                    "vocab_size": int(vocab_size),
                    "ignore_index": ignore_index,
                }
            },
            [self.id, targets.id],
            [("loss", DType.F32, [Dim.const(1)])],
            "cross_entropy",
        )[0]

    def mse_loss(self, target: "Tensor") -> "Tensor":
        return self._graph._emit_op(
            "MseLoss",
            [self.id, target.id],
            [("mse_loss", DType.F32, [Dim.const(1)])],
            "mse_loss",
        )[0]

    def layer_norm(
        self,
        weight: "Tensor",
        bias: "Tensor | None" = None,
        eps: float = 1e-5,
    ) -> "Tensor":
        inputs = [self.id, weight.id] + ([bias.id] if bias is not None else [])
        return self._graph._emit_op(
            {"LayerNorm": {"eps": float(eps), "has_bias": bias is not None}},
            inputs,
            [("ln", self.dtype, self.shape)],
            "layer_norm",
        )[0]

    def softmax(self, axis: int = -1) -> "Tensor":
        return self._graph._emit_op(
            {"Softmax": {"axis": int(axis)}},
            [self.id],
            [("softmax", self.dtype, self.shape)],
            "softmax",
        )[0]

    def dropout(self, p: float = 0.1, *, seed: int = 0) -> "Tensor":
        return self._graph._emit_op(
            {"Dropout": {"p": float(p), "seed": int(seed)}},
            [self.id],
            [("dropout", self.dtype, self.shape)],
            "dropout",
        )[0]

    def unary(self, op: str, arg: Any = None) -> "Tensor":
        payload: dict[str, Any] = {"op": op}
        if arg is not None:
            payload["arg"] = arg
        return self._graph._emit_op(
            {"Unary": {"op": payload}},
            [self.id],
            [(op, self.dtype, self.shape)],
            op,
        )[0]

    def relu2(self) -> "Tensor":
        """Squared ReLU activation ``max(x, 0)^2``."""
        return self.unary("relu2")

    def binary(self, rhs: "Tensor", op: str) -> "Tensor":
        return self._graph._emit_op(
            {"Binary": {"op": {"op": op}}},
            [self.id, rhs.id],
            [(op, self.dtype, self.shape)],
            op,
        )[0]

    def where(self, a: "Tensor", b: "Tensor") -> "Tensor":
        return self._graph._emit_op(
            "Where",
            [self.id, a.id, b.id],
            [("where", a.dtype, a.shape)],
            "where",
        )[0]

    def reduce(self, op: str = "mean", axis: int = -1, *, keep_dim: bool = False) -> "Tensor":
        dims = list(self.shape)
        ax = axis if axis >= 0 else max(0, len(dims) + axis)
        if keep_dim:
            if ax < len(dims):
                dims[ax] = Dim.const(1)
        elif ax < len(dims):
            dims.pop(ax)
            if not dims:
                dims = [Dim.const(1)]
        return self._graph._emit_op(
            {"AxisReduce": {"op": op, "axis": int(axis), "keep_dim": bool(keep_dim)}},
            [self.id],
            [(op, self.dtype, dims)],
            op,
        )[0]

    def sdpa_varlen(
        self,
        k: "Tensor",
        v: "Tensor",
        cu_seqlens: "Tensor",
        *,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
        causal: bool = True,
        sliding_window: int | None = None,
    ) -> "Tensor":
        return self._graph._emit_op(
            {
                "Sdpa": {
                    "num_q_heads": int(num_q_heads),
                    "num_kv_heads": int(num_kv_heads),
                    "head_dim": int(head_dim),
                    "causal": bool(causal),
                    "sliding_window": sliding_window,
                    "kv_dtype": k.dtype,
                    "varlen": True,
                }
            },
            [self.id, k.id, v.id, k.id, cu_seqlens.id],
            [("attn_varlen", self.dtype, self.shape)],
            "sdpa_varlen",
        )[0]

    def all_reduce(self, world_size: int) -> "Tensor":
        return self._graph._emit_op(
            {"AllReduce": {"world_size": int(world_size)}},
            [self.id],
            [("allreduce", self.dtype, self.shape)],
            "all_reduce",
        )[0]

    def moe_route(
        self,
        router_weight: "Tensor",
        *,
        num_experts: int,
        top_k: int,
        norm_topk_prob: bool = True,
    ) -> tuple["Tensor", "Tensor"]:
        outs = self._graph._emit_op(
            {
                "MoeRoute": {
                    "num_experts": int(num_experts),
                    "top_k": int(top_k),
                    "norm_topk_prob": bool(norm_topk_prob),
                }
            },
            [self.id, router_weight.id],
            [
                ("moe_indices", DType.U32, [Dim.BATCH_SEQ, Dim.const(top_k)]),
                ("moe_weights", DType.F32, [Dim.BATCH_SEQ, Dim.const(top_k)]),
            ],
            "moe_route",
        )
        return outs[0], outs[1]


class Graph:
    """High-level symbolic Laminar computation graph builder (Tier-1 Python SDK)."""

    def __init__(self, name: str = "laminar_graph") -> None:
        self.name = name
        self._tensors: list[dict[str, Any]] = []
        self._nodes: list[dict[str, Any]] = []
        self._inputs: list[int] = []
        self._outputs: list[int] = []
        self._checkpoint_spans: list[dict[str, Any]] = []
        self._scope_stack: list[str] = []
        self._layer_stack: list[int | None] = []
        self._next_id = 0

    @property
    def _prefix(self) -> str:
        return ".".join(s for s in self._scope_stack if s)

    @property
    def _current_layer(self) -> int | None:
        return self._layer_stack[-1] if self._layer_stack else None

    @contextlib.contextmanager
    def scope(self, name: str) -> Iterator["Graph"]:
        self._scope_stack.append(name)
        try:
            yield self
        finally:
            self._scope_stack.pop()

    @contextlib.contextmanager
    def layer_scope(self, layer_idx: int, name: str | None = None) -> Iterator["Graph"]:
        self._scope_stack.append(name if name is not None else f"layers.{layer_idx}")
        self._layer_stack.append(int(layer_idx))
        try:
            yield self
        finally:
            self._layer_stack.pop()
            self._scope_stack.pop()

    @contextlib.contextmanager
    def checkpoint(self, label: str) -> Iterator["Graph"]:
        start_node = len(self._nodes)
        try:
            yield self
        finally:
            end_node = len(self._nodes)
            if end_node > start_node:
                self._checkpoint_spans.append(
                    {"label": label, "start_node": start_node, "end_node": end_node}
                )

    def _scoped(self, name: str) -> str:
        p = self._prefix
        return f"{p}.{name}" if p else name

    def _fresh(self, stem: str) -> str:
        idx = self._next_id
        self._next_id += 1
        return self._scoped(f"{stem}_{idx}")

    def _add_tensor(
        self,
        name: str,
        dtype: str,
        shape: Sequence[DimSpec],
        kind: str,
        *,
        weight_key: str | None = None,
        requires_grad: bool = False,
        placement: str = MemoryTier.VRAM,
    ) -> Tensor:
        tid = len(self._tensors)
        self._tensors.append(
            {
                "id": tid,
                "name": name,
                "dtype": dtype,
                "shape": [Dim.encode(d) for d in shape],
                "kind": kind,
                "weight_key": weight_key,
                "align": 256,
                "placement": placement,
                "requires_grad": bool(requires_grad),
            }
        )
        return Tensor(self, tid)

    def input(self, name: str, shape: Sequence[DimSpec], dtype: str = DType.BF16) -> Tensor:
        t = self._add_tensor(self._scoped(name), dtype, shape, "Input")
        self._inputs.append(t.id)
        return t

    def param(
        self,
        name: str,
        shape: Sequence[DimSpec],
        dtype: str = DType.BF16,
        *,
        trainable: bool = False,
        hf_key: str | None = None,
    ) -> Tensor:
        full = self._scoped(name)
        return self._add_tensor(
            full,
            dtype,
            shape,
            "Weight",
            weight_key=hf_key if hf_key is not None else full,
            requires_grad=trainable,
        )

    def trainable_param(
        self,
        name: str,
        shape: Sequence[DimSpec],
        dtype: str = DType.BF16,
        *,
        hf_key: str | None = None,
    ) -> Tensor:
        return self.param(name, shape, dtype, trainable=True, hf_key=hf_key)

    def kv_cache(self, name: str, shape: Sequence[DimSpec], dtype: str = DType.FP8) -> Tensor:
        return self._add_tensor(self._scoped(name), dtype, shape, "KvCache")

    def state(self, name: str, shape: Sequence[DimSpec], dtype: str = DType.F32) -> Tensor:
        return self._add_tensor(self._scoped(name), dtype, shape, "RecurrentState")

    def output(self, tensor: Tensor) -> Tensor:
        if tensor.id not in self._outputs:
            self._outputs.append(tensor.id)
        return tensor

    def _emit_op(
        self,
        op: Any,
        inputs: list[int],
        out_specs: list[tuple[str, str, list[Any]]],
        label_stem: str,
    ) -> list[Tensor]:
        label = self._fresh(label_stem)
        out_tensors: list[Tensor] = []
        for stem, dtype, shape in out_specs:
            t = self._add_tensor(self._fresh(stem), dtype, shape, "Activation")
            out_tensors.append(t)
        nid = len(self._nodes)
        self._nodes.append(
            {
                "id": nid,
                "op": op,
                "inputs": inputs,
                "outputs": [t.id for t in out_tensors],
                "layer": self._current_layer,
                "label": label,
                "stream": 0,
            }
        )
        return out_tensors

    def to_model_graph_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "tensors": self._tensors,
            "nodes": self._nodes,
            "inputs": self._inputs,
            "outputs": self._outputs,
        }

    def to_json(self, *, indent: int = 2) -> str:
        return json.dumps(self.to_model_graph_dict(), indent=indent)

    def compile(
        self,
        target: str = "auto",
        *,
        out_dir: str | Path | None = None,
        batch: int = 1,
        seq_len: int = 1,
        struct_name: str = "LaminarModel",
        laminar_bin: str | Path | None = None,
    ) -> CompiledPlan:
        """Compile this forward graph into a target-tuned kernel bundle and execution plan."""
        exe = find_laminar_bin(laminar_bin)
        with tempfile.TemporaryDirectory(prefix="laminar_py_") as tmp:
            gpath = Path(tmp) / "graph.json"
            gpath.write_text(self.to_json(), encoding="utf-8")
            cmd = [
                str(exe),
                "compile-graph",
                str(gpath),
                "--target",
                target,
                "--batch",
                str(batch),
                "--seq-len",
                str(seq_len),
                "--struct",
                struct_name,
                "--json",
            ]
            out_path = Path(out_dir) if out_dir is not None else None
            if out_path is not None:
                cmd.extend(["--out-dir", str(out_path)])
            proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
            return CompiledPlan(raw=json.loads(proc.stdout), out_dir=out_path)

    def compile_train(
        self,
        loss: Tensor,
        config: TrainConfig | None = None,
        *,
        target: str = "auto",
        out_dir: str | Path | None = None,
        struct_name: str = "LaminarTrain",
        laminar_bin: str | Path | None = None,
    ) -> CompiledTrainingPlan:
        """Compile this graph + ``loss`` into a full forward+backward+optimizer training bundle."""
        cfg = config if config is not None else TrainConfig.adamw()
        exe = find_laminar_bin(laminar_bin)
        with tempfile.TemporaryDirectory(prefix="laminar_py_") as tmp:
            gpath = Path(tmp) / "graph.json"
            gpath.write_text(self.to_json(), encoding="utf-8")
            cmd = [
                str(exe),
                "compile-graph",
                str(gpath),
                "--target",
                target,
                "--batch",
                str(cfg.batch),
                "--seq-len",
                str(cfg.seq_len),
                "--struct",
                struct_name,
                "--train-loss",
                str(loss.id),
                "--optimizer",
                cfg.optimizer,
                "--lr",
                str(cfg.lr),
                "--weight-decay",
                str(cfg.weight_decay),
                "--checkpointing",
                cfg.checkpointing,
                "--offload",
                cfg.offload,
                "--json",
            ]
            if cfg.grad_clip is not None:
                cmd.extend(["--grad-clip", str(cfg.grad_clip)])
            if self._checkpoint_spans:
                spath = Path(tmp) / "spans.json"
                spath.write_text(json.dumps(self._checkpoint_spans), encoding="utf-8")
                cmd.extend(["--checkpoint-spans", str(spath)])
            out_path = Path(out_dir) if out_dir is not None else None
            if out_path is not None:
                cmd.extend(["--out-dir", str(out_path)])
            proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
            return CompiledTrainingPlan(raw=json.loads(proc.stdout), out_dir=out_path)

    def _run_eval(
        self,
        *,
        batch: int,
        seq_len: int,
        inputs: Mapping[Tensor, Any],
        weights: Mapping[Tensor | str, Any],
        check_grad_loss: Tensor | None = None,
        eps: float = 1e-3,
        laminar_bin: str | Path | None = None,
    ) -> dict[str, Any]:
        exe = find_laminar_bin(laminar_bin)
        f32_inputs: dict[str, list[float]] = {}
        u32_inputs: dict[str, list[int]] = {}
        for t, arr in inputs.items():
            flat = _to_flat_list(arr)
            if t.dtype == DType.U32:
                u32_inputs[str(t.id)] = [int(v) for v in flat]
            else:
                f32_inputs[str(t.id)] = [float(v) for v in flat]
        w_map: dict[str, list[float]] = {}
        for k, arr in weights.items():
            key = (k.desc.get("weight_key") or k.name) if isinstance(k, Tensor) else str(k)
            w_map[key] = [float(v) for v in _to_flat_list(arr)]

        payload = {
            "batch": int(batch),
            "seq_len": int(seq_len),
            "f32_inputs": f32_inputs,
            "u32_inputs": u32_inputs,
            "weights": w_map,
        }
        with tempfile.TemporaryDirectory(prefix="laminar_eval_") as tmp:
            gpath = Path(tmp) / "graph.json"
            ipath = Path(tmp) / "inputs.json"
            gpath.write_text(self.to_json(), encoding="utf-8")
            ipath.write_text(json.dumps(payload), encoding="utf-8")
            cmd = [str(exe), "eval-graph", str(gpath), "--inputs", str(ipath)]
            if check_grad_loss is not None:
                cmd.extend(["--check-grad-loss", str(check_grad_loss.id), "--eps", str(eps)])
            proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
            return json.loads(proc.stdout)

    def eval_cpu(
        self,
        *,
        batch: int,
        seq_len: int,
        inputs: Mapping[Tensor, Any],
        weights: Mapping[Tensor | str, Any],
        laminar_bin: str | Path | None = None,
    ) -> dict[int, list[float] | list[int]]:
        """Execute this graph on Laminar's pure-Rust f32 CPU reference interpreter."""
        res = self._run_eval(
            batch=batch,
            seq_len=seq_len,
            inputs=inputs,
            weights=weights,
            laminar_bin=laminar_bin,
        )
        out: dict[int, list[float] | list[int]] = {}
        for k, v in res.get("f32_outputs", {}).items():
            out[int(k)] = v
        for k, v in res.get("u32_outputs", {}).items():
            out[int(k)] = v
        return out

    def eval_inprocess(
        self,
        *,
        batch: int,
        seq_len: int,
        inputs: Mapping[Tensor, Any],
        weights: Mapping[Tensor | str, Any],
        optimizer_states: Mapping[str, Any] | None = None,
    ) -> dict[int, list[float] | list[int]]:
        """Execute this graph in-process via ``liblaminar_runtime`` (zero subprocess overhead)."""
        from .runtime import get_runtime

        inputs_f32: dict[str, list[float]] = {}
        inputs_u32: dict[str, list[int]] = {}
        for t, arr in inputs.items():
            flat = _to_flat_list(arr)
            if t.dtype == DType.U32:
                inputs_u32[str(t.id)] = [int(v) for v in flat]
            else:
                inputs_f32[str(t.id)] = [float(v) for v in flat]
        w_map: dict[str, list[float]] = {}
        for k, arr in weights.items():
            key = (k.desc.get("weight_key") or k.name) if isinstance(k, Tensor) else str(k)
            w_map[key] = [float(v) for v in _to_flat_list(arr)]
        opt_map = {
            str(k): [float(v) for v in _to_flat_list(arr)]
            for k, arr in (optimizer_states or {}).items()
        }
        res = get_runtime().eval_graph(
            {
                "graph": json.loads(self.to_json()),
                "batch": int(batch),
                "seq_len": int(seq_len),
                "inputs_f32": inputs_f32,
                "inputs_u32": inputs_u32,
                "weights": w_map,
                "optimizer_states": opt_map,
            }
        )
        out: dict[int, list[float] | list[int]] = {}
        for k, v in res.get("outputs_f32", {}).items():
            out[int(k)] = v
        for k, v in res.get("outputs_u32", {}).items():
            out[int(k)] = v
        return out

    def custom_op(
        self,
        name: str,
        inputs: Sequence[Tensor],
        outputs: Sequence[tuple[str, str, Sequence[DimSpec]]],
        *,
        attrs: Mapping[str, Any] | None = None,
        vjp_op: str | None = None,
    ) -> list[Tensor]:
        """Emit an extensible ``OpKind::Custom`` node with typed attributes and optional VJP."""
        enc_attrs: dict[str, Any] = {}
        for k, v in (attrs or {}).items():
            if isinstance(v, bool):
                enc_attrs[k] = {"type": "bool", "value": v}
            elif isinstance(v, int):
                enc_attrs[k] = {"type": "int", "value": v}
            elif isinstance(v, float):
                enc_attrs[k] = {"type": "float", "value": v}
            elif isinstance(v, str):
                enc_attrs[k] = {"type": "str", "value": v}
            elif isinstance(v, (list, tuple)) and all(isinstance(x, int) for x in v):
                enc_attrs[k] = {"type": "int_list", "value": list(v)}
            elif isinstance(v, (list, tuple)):
                enc_attrs[k] = {"type": "float_list", "value": [float(x) for x in v]}
        op_body: dict[str, Any] = {"name": name, "attrs": enc_attrs}
        if vjp_op is not None:
            op_body["vjp_op"] = vjp_op
        out_specs = [(n, dt, [Dim.encode(d) for d in sh]) for n, dt, sh in outputs]
        return self._emit_op({"Custom": op_body}, [t.id for t in inputs], out_specs, name)

    def check_gradients_cpu(
        self,
        loss: Tensor,
        *,
        batch: int,
        seq_len: int,
        inputs: Mapping[Tensor, Any],
        weights: Mapping[Tensor | str, Any],
        eps: float = 1e-3,
        laminar_bin: str | Path | None = None,
    ) -> GradCheckReport:
        """Verify reverse-mode autodiff gradients against central finite differences on CPU."""
        res = self._run_eval(
            batch=batch,
            seq_len=seq_len,
            inputs=inputs,
            weights=weights,
            check_grad_loss=loss,
            eps=eps,
            laminar_bin=laminar_bin,
        )
        gc = res["grad_check"]
        return GradCheckReport(
            max_abs_err=float(gc["max_abs_err"]),
            max_rel_err=float(gc["max_rel_err"]),
            per_param={k: (float(v[0]), float(v[1])) for k, v in gc["per_param"].items()},
            checked_elems=int(gc["checked_elems"]),
            passed=bool(gc["passed"]),
        )
