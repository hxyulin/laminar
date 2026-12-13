"""Autograd-safe ``torch.compile(model, backend="laminar")`` & ``backend="laminar-inductor"``
compiler bridge + first-class ``torch.library.custom_op`` GPU training kernels.

Lowers PyTorch FX graphs (forward AND backward via ``aot_autograd``) into cached Laminar
GPU kernels executing zero-copy directly on PyTorch's CUDA tensors and active CUDA stream:

- **Fused pointwise DAGs** (128-bit vectorized BF16/F32, including ``ReLU²``, ``SiLU``, ``GELU``)
- **2-pass online CrossEntropy** (fused forward loss + ``d_logits`` backward)
- **RMSNorm** (forward + persistent multi-row backward)
- **Softmax** (forward + backward, using per-node ``meta["val"]`` shape & dtype)
- **FlashAttention-2** (padded & varlen ``cu_seqlens`` Tensor Core ``m16n8k16`` Fwd + KV-Outer Bwd
  with direct ``BF16`` ``out``/``d_k``/``d_v`` stores)
- **1x32 OCP MXFP8** quantization + Blackwell ``sm_120a`` ``mxf8f6f4`` (and Ada ``sm_89`` fallback) GEMM
"""

from __future__ import annotations

import ctypes
import hashlib
import math
import operator
from typing import Any, Callable

from .runtime import CudaKernelRunner, get_runtime

_PW_MAP: dict[str, str] = {
    "add": "add",
    "sub": "sub",
    "mul": "mul",
    "truediv": "div",
    "div": "div",
    "neg": "neg",
    "abs": "abs",
    "exp": "exp",
    "log": "log",
    "sqrt": "sqrt",
    "rsqrt": "rsqrt",
    "sin": "sin",
    "cos": "cos",
    "tanh": "tanh",
    "sigmoid": "sigmoid",
    "relu": "relu",
    "relu2": "relu2",
    "silu": "silu",
    "gelu": "gelu",
    "square": "square",
    "reciprocal": "recip",
    "maximum": "max",
    "minimum": "min",
}


def _target_pw_name(target: Any) -> str | None:
    if target in (operator.add,):
        return "add"
    if target in (operator.sub,):
        return "sub"
    if target in (operator.mul,):
        return "mul"
    if target in (operator.truediv,):
        return "div"
    if target in (operator.neg,):
        return "neg"
    if target in (operator.pow,):
        return "pow"
    name = getattr(target, "__name__", None)
    if isinstance(name, str) and name in _PW_MAP:
        return _PW_MAP[name]
    s = str(target)
    if s.endswith(".pow.Tensor_Scalar") or s.endswith(".pow.Tensor_Tensor") or s.endswith(".pow"):
        return "pow"
    for k, v in _PW_MAP.items():
        if s.endswith(f".{k}") or s.endswith(f".{k}.default") or s.endswith(f".{k}.Tensor"):
            return v
    return None


def _torch_arch_name(torch_mod: Any) -> str:
    major, _minor = torch_mod.cuda.get_device_capability()
    return "sm_120a" if major >= 12 else "sm_89"


def _torch_enc_name(dtype: Any, torch_mod: Any) -> str | None:
    if dtype == torch_mod.float32:
        return "f32"
    if dtype == torch_mod.bfloat16:
        return "bf16"
    if dtype == torch_mod.float16:
        return "f16"
    return None


def _default_schedule(
    threads: int = 256,
    *,
    mma: str = "none",
    tile_m: int = 64,
    tile_n: int = 64,
    tile_k: int = 32,
    min_blocks: int = 2,
) -> dict[str, Any]:
    return {
        "block_threads": threads,
        "rows_per_warp": 1,
        "tile_m": tile_m,
        "tile_n": tile_n,
        "tile_k": tile_k,
        "split_k": 1,
        "stages": 1,
        "preload_stages": 0,
        "vec_bytes": 16,
        "unroll": 1,
        "load_policy": "cached_ca",
        "reduce_scope": "warp",
        "mma": mma,
        "pdl": {"enabled": False, "wait_after_preload": False, "trigger": "none"},
        "occupancy": {
            "min_blocks_per_sm": min_blocks,
            "max_registers": None,
            "max_dynamic_smem": 0,
            "max_spills": 0,
        },
    }


def _node_tensor_meta(node: Any) -> tuple[tuple[int, ...] | None, Any | None, bool]:
    """Return ``(shape, dtype, is_cuda)`` from ``node.meta['val']`` if available."""
    val = getattr(node, "meta", {}).get("val")
    if val is None:
        return (None, None, False)
    if isinstance(val, (tuple, list)):
        val = val[0] if val else None
    if val is None or not hasattr(val, "shape") or not hasattr(val, "dtype"):
        return (None, None, False)
    try:
        shape = tuple(int(d) for d in val.shape)
    except Exception:
        return (None, getattr(val, "dtype", None), bool(getattr(val, "is_cuda", False)))
    return (shape, val.dtype, bool(getattr(val, "is_cuda", False)))


class _KernelHub:
    """Process-wide compiled cubin cache shared by custom ops and FX graphs."""

    def __init__(self) -> None:
        self._runner: CudaKernelRunner | None = None
        self._cubins: dict[str, tuple[Any, str]] = {}
        self._funcs: dict[tuple[str, str], ctypes.c_void_p] = {}
        self._pw_specs: dict[str, tuple[ctypes.c_void_p, int, int]] = {}
        self.kernels_lowered: int = 0

    def runner(self) -> CudaKernelRunner:
        if self._runner is None:
            self._runner = CudaKernelRunner()
        return self._runner

    def compile_program(
        self,
        name: str,
        body: dict[str, Any],
        arch: str,
        *,
        threads: int = 256,
        mma: str = "none",
        tile_m: int = 64,
        tile_n: int = 64,
        tile_k: int = 32,
        min_blocks: int = 2,
        epilogue: list[Any] | None = None,
    ) -> tuple[Any, str]:
        key = f"{arch}:{name}"
        cached = self._cubins.get(key)
        if cached is not None:
            return cached
        rt = get_runtime()
        prog = {
            "name": name,
            "body": body,
            "schedule": _default_schedule(
                threads,
                mma=mma,
                tile_m=tile_m,
                tile_n=tile_n,
                tile_k=tile_k,
                min_blocks=min_blocks,
            ),
            "epilogue": epilogue or [],
            "tune_space": None,
            "description": f"laminar torch_backend lowered {name}",
        }
        emitted = rt.emit_kernel(prog, arch)
        cubin = rt.compile_cubin(emitted["source"], arch)
        entry = str(emitted["entry_symbol"])
        self._cubins[key] = (cubin, entry)
        self.kernels_lowered += 1
        return (cubin, entry)

    def get_func(
        self,
        name: str,
        body: dict[str, Any],
        arch: str,
        *,
        symbol_suffix: str = "",
        threads: int = 256,
        mma: str = "none",
        tile_m: int = 64,
        tile_n: int = 64,
        tile_k: int = 32,
        min_blocks: int = 2,
        epilogue: list[Any] | None = None,
    ) -> ctypes.c_void_p:
        cubin, entry = self.compile_program(
            name,
            body,
            arch,
            threads=threads,
            mma=mma,
            tile_m=tile_m,
            tile_n=tile_n,
            tile_k=tile_k,
            min_blocks=min_blocks,
            epilogue=epilogue,
        )
        sym = f"{entry}{symbol_suffix}"
        fkey = (str(cubin), sym)
        fn = self._funcs.get(fkey)
        if fn is None:
            fn = self.runner().load_cubin(cubin, sym)
            self._funcs[fkey] = fn
        return fn

    def register_fused_pw(
        self,
        key: str,
        fn: ctypes.c_void_p,
        num_inputs: int,
        block_threads: int = 256,
    ) -> None:
        self._pw_specs[key] = (fn, num_inputs, block_threads)

    def launch_fused_pw(self, key: str, tensors: list[Any]) -> Any:
        import torch

        fn, _num_inputs, block_threads = self._pw_specs[key]
        cont = [t.contiguous() for t in tensors]
        t0 = cont[0]
        out = torch.empty_like(t0)
        n = int(t0.numel())
        if n == 0:
            return out
        c_args: list[ctypes._SimpleCData] = [
            ctypes.c_uint64(int(t.data_ptr())) for t in cont
        ]
        c_args.append(ctypes.c_uint64(int(out.data_ptr())))
        c_args.append(ctypes.c_int32(n))
        blocks = min(max((n + block_threads - 1) // block_threads, 1), 4096)
        stream = int(torch.cuda.current_stream(t0.device).cuda_stream)
        self.runner().launch(
            fn,
            (blocks, 1, 1),
            (block_threads, 1, 1),
            c_args,
            stream=stream,
        )
        return out


_HUB = _KernelHub()
_TORCH_OPS_REGISTERED = False


def _ensure_torch_ops_registered() -> None:
    """Lazily register Laminar's autograd-safe ``torch.library.custom_op`` primitives."""
    global _TORCH_OPS_REGISTERED
    if _TORCH_OPS_REGISTERED:
        return
    import torch

    # ------------------------------------------------------------------
    # 1. Generic Fused Pointwise Executor (Inductor-safe opaque custom_op)
    # ------------------------------------------------------------------
    @torch.library.custom_op(
        "laminar::fused_pw_exec",
        mutates_args=(),
        schema="(str key, Tensor[] inputs) -> Tensor",
    )
    def _fused_pw_exec(key: str, inputs: list[torch.Tensor]) -> torch.Tensor:
        return _HUB.launch_fused_pw(key, inputs)

    @_fused_pw_exec.register_fake
    def _fused_pw_exec_fake(key: str, inputs: list[torch.Tensor]) -> torch.Tensor:
        return torch.empty_like(inputs[0])

    # ------------------------------------------------------------------
    # 2. Softmax Fwd + Bwd (with exact autograd)
    # ------------------------------------------------------------------
    @torch.library.custom_op(
        "laminar::softmax_fwd", mutates_args=(), schema="(Tensor x) -> Tensor"
    )
    def _softmax_fwd(x: torch.Tensor) -> torch.Tensor:
        xc = x.contiguous()
        out = torch.empty_like(xc)
        cols = int(xc.shape[-1])
        rows = int(xc.numel() // max(cols, 1))
        if rows == 0 or cols == 0:
            return out
        arch = _torch_arch_name(torch)
        enc = _torch_enc_name(xc.dtype, torch)
        if enc is None:
            return torch.softmax(xc, dim=-1)
        fn = _HUB.get_func(
            f"lam_softmax_fwd_{cols}_{enc}",
            {"kind": "softmax", "cols": cols, "act_enc": enc, "backward": False},
            arch,
        )
        stream = int(torch.cuda.current_stream(xc.device).cuda_stream)
        _HUB.runner().launch(
            fn,
            (rows, 1, 1),
            (256, 1, 1),
            [
                ctypes.c_uint64(int(xc.data_ptr())),
                ctypes.c_uint64(int(out.data_ptr())),
                ctypes.c_int32(rows),
                ctypes.c_int32(cols),
            ],
            stream=stream,
        )
        return out

    @_softmax_fwd.register_fake
    def _softmax_fwd_fake(x: torch.Tensor) -> torch.Tensor:
        return torch.empty_like(x)

    @torch.library.custom_op(
        "laminar::softmax_bwd",
        mutates_args=(),
        schema="(Tensor grad_out, Tensor y) -> Tensor",
    )
    def _softmax_bwd(grad_out: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        dy = grad_out.contiguous()
        yc = y.contiguous()
        dx = torch.empty_like(yc)
        cols = int(yc.shape[-1])
        rows = int(yc.numel() // max(cols, 1))
        if rows == 0 or cols == 0:
            return dx
        arch = _torch_arch_name(torch)
        enc = _torch_enc_name(yc.dtype, torch)
        if enc is None:
            return torch._softmax_backward_data(dy, yc, -1, yc.dtype)
        fn = _HUB.get_func(
            f"lam_softmax_bwd_{cols}_{enc}",
            {"kind": "softmax", "cols": cols, "act_enc": enc, "backward": True},
            arch,
        )
        stream = int(torch.cuda.current_stream(yc.device).cuda_stream)
        _HUB.runner().launch(
            fn,
            (rows, 1, 1),
            (256, 1, 1),
            [
                ctypes.c_uint64(int(dy.data_ptr())),
                ctypes.c_uint64(int(yc.data_ptr())),
                ctypes.c_uint64(int(dx.data_ptr())),
                ctypes.c_int32(rows),
                ctypes.c_int32(cols),
            ],
            stream=stream,
        )
        return dx

    @_softmax_bwd.register_fake
    def _softmax_bwd_fake(grad_out: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return torch.empty_like(y)

    def _softmax_setup(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
        ctx.save_for_backward(output)

    def _softmax_backward(ctx: Any, grad_out: torch.Tensor) -> torch.Tensor:
        (y,) = ctx.saved_tensors
        return torch.ops.laminar.softmax_bwd(grad_out, y)

    _softmax_fwd.register_autograd(_softmax_backward, setup_context=_softmax_setup)

    # ------------------------------------------------------------------
    # 3. 2-Pass Online CrossEntropy (fused Fwd + d_logits Bwd)
    # ------------------------------------------------------------------
    @torch.library.custom_op(
        "laminar::cross_entropy_fwd_bwd",
        mutates_args=(),
        schema="(Tensor logits, Tensor targets, int ignore_index) -> (Tensor, Tensor)",
    )
    def _ce_fwd_bwd(
        logits: torch.Tensor,
        targets: torch.Tensor,
        ignore_index: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        lc = logits.contiguous()
        tc = targets.to(dtype=torch.int32).contiguous()
        num_rows = int(lc.shape[0])
        vocab_size = int(lc.shape[1])
        loss_out = torch.empty((num_rows,), dtype=torch.float32, device=lc.device)
        d_logits = torch.empty_like(lc)
        if num_rows == 0 or vocab_size == 0:
            return loss_out, d_logits
        arch = _torch_arch_name(torch)
        enc = _torch_enc_name(lc.dtype, torch)
        if enc is None:
            raise RuntimeError(f"Unsupported CrossEntropy dtype: {lc.dtype}")
        fn = _HUB.get_func(
            f"lam_ce_bwd_{vocab_size}_{enc}",
            {
                "kind": "cross_entropy_loss",
                "vocab_size": vocab_size,
                "act_enc": enc,
                "backward": True,
            },
            arch,
        )
        stream = int(torch.cuda.current_stream(lc.device).cuda_stream)
        _HUB.runner().launch(
            fn,
            (num_rows, 1, 1),
            (256, 1, 1),
            [
                ctypes.c_uint64(int(lc.data_ptr())),
                ctypes.c_uint64(int(tc.data_ptr())),
                ctypes.c_uint64(int(loss_out.data_ptr())),
                ctypes.c_uint64(int(d_logits.data_ptr())),
                ctypes.c_int32(num_rows),
                ctypes.c_int32(vocab_size),
                ctypes.c_uint32(ignore_index & 0xFFFFFFFF),
                ctypes.c_float(1.0),
            ],
            stream=stream,
        )
        return loss_out, d_logits

    @_ce_fwd_bwd.register_fake
    def _ce_fwd_bwd_fake(
        logits: torch.Tensor,
        targets: torch.Tensor,
        ignore_index: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            torch.empty((logits.shape[0],), dtype=torch.float32, device=logits.device),
            torch.empty_like(logits),
        )

    def _ce_setup(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, Any]) -> None:
        _loss_out, d_logits = output
        ctx.save_for_backward(d_logits)

    def _ce_backward(
        ctx: Any,
        grad_loss: torch.Tensor,
        _grad_dlogits: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, None, None]:
        (d_logits,) = ctx.saved_tensors
        if grad_loss is None:
            return (None, None, None)
        return (d_logits * grad_loss.to(dtype=d_logits.dtype).unsqueeze(-1), None, None)

    _ce_fwd_bwd.register_autograd(_ce_backward, setup_context=_ce_setup)

    # ------------------------------------------------------------------
    # 4. RMSNorm Fwd + Bwd (BF16 CUDA, full autograd)
    # ------------------------------------------------------------------
    @torch.library.custom_op(
        "laminar::rms_norm_fwd",
        mutates_args=(),
        schema="(Tensor x, Tensor weight, float eps, bool one_plus_weight) -> Tensor",
    )
    def _rms_norm_fwd(
        x: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        one_plus_weight: bool,
    ) -> torch.Tensor:
        xc = x.contiguous()
        wc = weight.to(dtype=xc.dtype).contiguous()
        out = torch.empty_like(xc)
        hidden = int(xc.shape[-1])
        rows = int(xc.numel() // max(hidden, 1))
        if rows == 0 or hidden == 0:
            return out
        arch = _torch_arch_name(torch)
        eps_tag = hashlib.sha256(f"{eps:.8e}".encode()).hexdigest()[:6]
        fn = _HUB.get_func(
            f"lam_rmsnorm_{hidden}_{int(one_plus_weight)}_{eps_tag}",
            {
                "kind": "rms_norm",
                "hidden": hidden,
                "eps": float(eps),
                "one_plus_weight": bool(one_plus_weight),
                "residual_add": False,
            },
            arch,
        )
        stream = int(torch.cuda.current_stream(xc.device).cuda_stream)
        _HUB.runner().launch(
            fn,
            (rows, 1, 1),
            (256, 1, 1),
            [
                ctypes.c_uint64(int(xc.data_ptr())),
                ctypes.c_uint64(int(wc.data_ptr())),
                ctypes.c_uint64(int(out.data_ptr())),
                ctypes.c_int32(rows),
                ctypes.c_int32(hidden),
                ctypes.c_int32(0),
            ],
            stream=stream,
        )
        return out

    @_rms_norm_fwd.register_fake
    def _rms_norm_fwd_fake(
        x: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        one_plus_weight: bool,
    ) -> torch.Tensor:
        return torch.empty_like(x)

    @torch.library.custom_op(
        "laminar::rms_norm_bwd",
        mutates_args=(),
        schema="(Tensor grad_out, Tensor x, Tensor weight, float eps, bool one_plus_weight) -> (Tensor, Tensor)",
    )
    def _rms_norm_bwd(
        grad_out: torch.Tensor,
        x: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        one_plus_weight: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dy = grad_out.contiguous()
        xc = x.contiguous()
        wc = weight.to(dtype=xc.dtype).contiguous()
        hidden = int(xc.shape[-1])
        rows = int(xc.numel() // max(hidden, 1))
        dx = torch.empty_like(xc)
        dw_f32 = torch.zeros((hidden,), dtype=torch.float32, device=xc.device)
        if rows == 0 or hidden == 0:
            return dx, dw_f32.to(dtype=weight.dtype)
        arch = _torch_arch_name(torch)
        enc = _torch_enc_name(xc.dtype, torch) or "bf16"
        eps_tag = hashlib.sha256(f"{eps:.8e}".encode()).hexdigest()[:6]
        fn = _HUB.get_func(
            f"lam_rmsnorm_bwd_{hidden}_{int(one_plus_weight)}_{enc}_{eps_tag}",
            {
                "kind": "rms_norm_bwd",
                "hidden": hidden,
                "eps": float(eps),
                "one_plus_weight": bool(one_plus_weight),
                "act_enc": enc,
            },
            arch,
        )
        grid_x = min(rows, 128)
        stream = int(torch.cuda.current_stream(xc.device).cuda_stream)
        _HUB.runner().launch(
            fn,
            (grid_x, 1, 1),
            (256, 1, 1),
            [
                ctypes.c_uint64(int(dy.data_ptr())),
                ctypes.c_uint64(int(xc.data_ptr())),
                ctypes.c_uint64(int(wc.data_ptr())),
                ctypes.c_uint64(int(dx.data_ptr())),
                ctypes.c_uint64(int(dw_f32.data_ptr())),
                ctypes.c_int32(rows),
                ctypes.c_int32(hidden),
                ctypes.c_float(float(eps)),
            ],
            stream=stream,
        )
        return dx, dw_f32.to(dtype=weight.dtype)

    @_rms_norm_bwd.register_fake
    def _rms_norm_bwd_fake(
        grad_out: torch.Tensor,
        x: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        one_plus_weight: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.empty_like(x), torch.empty_like(weight)

    def _rms_norm_setup(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
        del output
        x, weight, eps, one_plus_weight = inputs
        ctx.save_for_backward(x, weight)
        ctx.eps = eps
        ctx.one_plus_weight = one_plus_weight

    def _rms_norm_backward(
        ctx: Any,
        grad_out: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, None, None]:
        x, weight = ctx.saved_tensors
        dx, dw = torch.ops.laminar.rms_norm_bwd(
            grad_out, x, weight, ctx.eps, ctx.one_plus_weight
        )
        return dx, dw, None, None

    _rms_norm_fwd.register_autograd(_rms_norm_backward, setup_context=_rms_norm_setup)

    # ------------------------------------------------------------------
    # 5. FlashAttention-2 Padded [B, S, H, D] Fwd + KV-Outer Bwd (direct BF16)
    # ------------------------------------------------------------------
    @torch.library.custom_op(
        "laminar::attention_fwd",
        mutates_args=(),
        schema="(Tensor q, Tensor k, Tensor v, bool causal, int sliding_window, bool out_bf16) -> (Tensor, Tensor)",
    )
    def _attn_fwd(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        causal: bool,
        sliding_window: int,
        out_bf16: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        qc = q.contiguous()
        kc = k.contiguous()
        vc = v.contiguous()
        b, seq_q, hq, d = [int(x) for x in qc.shape]
        seq_kv = int(kc.shape[1])
        hkv = int(kc.shape[2])
        out_dtype = torch.bfloat16 if out_bf16 else torch.float32
        out = torch.empty((b, seq_q, hq, d), dtype=out_dtype, device=qc.device)
        lse = torch.empty((b, hq, seq_q), dtype=torch.float32, device=qc.device)
        if b == 0 or seq_q == 0:
            return out, lse
        arch = _torch_arch_name(torch)
        sw_opt = sliding_window if sliding_window > 0 else None
        out_enc = "bf16" if out_bf16 else "f32"
        fn = _HUB.get_func(
            f"lam_fa2_fwd_{hq}q_{hkv}kv_d{d}_c{int(causal)}_sw{sliding_window}_{out_enc}",
            {
                "kind": "attention_prefill",
                "head_dim": d,
                "num_q_heads": hq,
                "num_kv_heads": hkv,
                "sliding_window": sw_opt,
                "logit_softcap": None,
                "causal": bool(causal),
                "save_lse": True,
                "varlen": False,
                "out_enc": out_enc,
            },
            arch,
            threads=128,
            mma="cuda_m16n8k16_bf16",
            min_blocks=2 if d == 64 else 1,
        )
        grid = (hq, (seq_q + 63) // 64, b)
        stream = int(torch.cuda.current_stream(qc.device).cuda_stream)
        _HUB.runner().launch(
            fn,
            grid,
            (128, 1, 1),
            [
                ctypes.c_uint64(int(qc.data_ptr())),
                ctypes.c_uint64(int(kc.data_ptr())),
                ctypes.c_uint64(int(vc.data_ptr())),
                ctypes.c_uint64(int(out.data_ptr())),
                ctypes.c_uint64(int(lse.data_ptr())),
                ctypes.c_int32(seq_q),
                ctypes.c_int32(seq_kv),
                ctypes.c_int32(0),
                ctypes.c_float(1.0 / math.sqrt(float(d))),
                ctypes.c_int32(0),
            ],
            stream=stream,
        )
        return out, lse

    @_attn_fwd.register_fake
    def _attn_fwd_fake(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        causal: bool,
        sliding_window: int,
        out_bf16: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, seq_q, hq, d = q.shape
        out_dtype = torch.bfloat16 if out_bf16 else torch.float32
        return (
            torch.empty((b, seq_q, hq, d), dtype=out_dtype, device=q.device),
            torch.empty((b, hq, seq_q), dtype=torch.float32, device=q.device),
        )

    @torch.library.custom_op(
        "laminar::attention_bwd",
        mutates_args=(),
        schema="(Tensor grad_out, Tensor q, Tensor k, Tensor v, Tensor fwd_out, Tensor lse, bool causal, int sliding_window, bool out_bf16) -> (Tensor, Tensor, Tensor)",
    )
    def _attn_bwd(
        grad_out: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        fwd_out: torch.Tensor,
        lse: torch.Tensor,
        causal: bool,
        sliding_window: int,
        out_bf16: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        do = grad_out.to(dtype=torch.bfloat16).contiguous()
        qc = q.contiguous()
        kc = k.contiguous()
        vc = v.contiguous()
        oc = fwd_out.to(dtype=torch.bfloat16).contiguous()
        lsec = lse.contiguous()
        b, seq_len, hq, d = [int(x) for x in qc.shape]
        hkv = int(kc.shape[2])
        kv_dtype = torch.bfloat16 if out_bf16 else torch.float32
        dq = torch.empty_like(qc)
        dk = torch.empty((b, seq_len, hkv, d), dtype=kv_dtype, device=qc.device)
        dv = torch.empty((b, seq_len, hkv, d), dtype=kv_dtype, device=qc.device)
        if b == 0 or seq_len == 0:
            return dq, dk, dv
        d_delta = torch.empty((b, hq, seq_len), dtype=torch.float32, device=qc.device)
        d_q_accum = torch.empty((b, hq, seq_len, d), dtype=torch.float32, device=qc.device)
        arch = _torch_arch_name(torch)
        sw_opt = sliding_window if sliding_window > 0 else None
        out_enc = "bf16" if out_bf16 else "f32"
        kname = f"lam_fa2_bwd_{hq}q_{hkv}kv_d{d}_c{int(causal)}_sw{sliding_window}_{out_enc}"
        body = {
            "kind": "attention_bwd",
            "head_dim": d,
            "num_q_heads": hq,
            "num_kv_heads": hkv,
            "causal": bool(causal),
            "sliding_window": sw_opt,
            "act_enc": "bf16",
            "use_lse": True,
            "varlen": False,
            "out_enc": out_enc,
        }
        fn_prep = _HUB.get_func(
            kname, body, arch, symbol_suffix="_prep", threads=256, mma="cuda_m16n8k16_bf16", min_blocks=1
        )
        fn_main = _HUB.get_func(
            kname, body, arch, symbol_suffix="", threads=256, mma="cuda_m16n8k16_bf16", min_blocks=1
        )
        fn_cast = _HUB.get_func(
            kname, body, arch, symbol_suffix="_dq_cast", threads=256, mma="cuda_m16n8k16_bf16", min_blocks=1
        )
        stream = int(torch.cuda.current_stream(qc.device).cuda_stream)
        runner = _HUB.runner()
        runner.launch(
            fn_prep,
            ((seq_len + 7) // 8, hq, b),
            (256, 1, 1),
            [
                ctypes.c_uint64(int(do.data_ptr())),
                ctypes.c_uint64(int(oc.data_ptr())),
                ctypes.c_uint64(int(d_delta.data_ptr())),
                ctypes.c_uint64(int(d_q_accum.data_ptr())),
                ctypes.c_int32(b),
                ctypes.c_int32(seq_len),
                ctypes.c_int32(hq),
                ctypes.c_int32(d),
            ],
            stream=stream,
        )
        smem_bwd = 73_728 if d == 128 else 0
        runner.launch(
            fn_main,
            (hkv, (seq_len + 63) // 64, b),
            (256, 1, 1),
            [
                ctypes.c_uint64(int(do.data_ptr())),
                ctypes.c_uint64(int(qc.data_ptr())),
                ctypes.c_uint64(int(kc.data_ptr())),
                ctypes.c_uint64(int(vc.data_ptr())),
                ctypes.c_uint64(int(lsec.data_ptr())),
                ctypes.c_uint64(int(d_delta.data_ptr())),
                ctypes.c_uint64(int(d_q_accum.data_ptr())),
                ctypes.c_uint64(int(dk.data_ptr())),
                ctypes.c_uint64(int(dv.data_ptr())),
                ctypes.c_int32(b),
                ctypes.c_int32(seq_len),
                ctypes.c_int32(hq),
                ctypes.c_int32(hkv),
                ctypes.c_int32(d),
                ctypes.c_int32(sliding_window),
            ],
            smem_bytes=smem_bwd,
            stream=stream,
        )
        runner.launch(
            fn_cast,
            ((seq_len + 7) // 8, hq, b),
            (256, 1, 1),
            [
                ctypes.c_uint64(int(d_q_accum.data_ptr())),
                ctypes.c_uint64(int(dq.data_ptr())),
                ctypes.c_int32(b),
                ctypes.c_int32(seq_len),
                ctypes.c_int32(hq),
                ctypes.c_int32(d),
            ],
            stream=stream,
        )
        return dq, dk, dv

    @_attn_bwd.register_fake
    def _attn_bwd_fake(
        grad_out: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        fwd_out: torch.Tensor,
        lse: torch.Tensor,
        causal: bool,
        sliding_window: int,
        out_bf16: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        kv_dtype = torch.bfloat16 if out_bf16 else torch.float32
        return (
            torch.empty_like(q),
            torch.empty(k.shape, dtype=kv_dtype, device=k.device),
            torch.empty(v.shape, dtype=kv_dtype, device=v.device),
        )

    def _attn_setup(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, Any]) -> None:
        q, k, v, causal, sliding_window, out_bf16 = inputs
        out, lse = output
        ctx.save_for_backward(q, k, v, out, lse)
        ctx.causal = causal
        ctx.sliding_window = sliding_window
        ctx.out_bf16 = out_bf16

    def _attn_backward(
        ctx: Any,
        grad_out: torch.Tensor,
        _grad_lse: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, None, None, None]:
        q, k, v, out, lse = ctx.saved_tensors
        dq, dk, dv = torch.ops.laminar.attention_bwd(
            grad_out, q, k, v, out, lse, ctx.causal, ctx.sliding_window, ctx.out_bf16
        )
        return (
            dq.to(dtype=q.dtype),
            dk.to(dtype=k.dtype),
            dv.to(dtype=v.dtype),
            None,
            None,
            None,
        )

    _attn_fwd.register_autograd(_attn_backward, setup_context=_attn_setup)

    # ------------------------------------------------------------------
    # 6. FlashAttention-2 Varlen [total_tokens, H, D] Fwd + KV-Outer Bwd
    # ------------------------------------------------------------------
    @torch.library.custom_op(
        "laminar::varlen_attention_fwd",
        mutates_args=(),
        schema="(Tensor q, Tensor k, Tensor v, Tensor cu_seqlens, int max_seqlen, bool causal, int sliding_window, bool out_bf16) -> (Tensor, Tensor)",
    )
    def _varlen_attn_fwd(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        causal: bool,
        sliding_window: int,
        out_bf16: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        qc = q.contiguous()
        kc = k.contiguous()
        vc = v.contiguous()
        cuc = cu_seqlens.to(dtype=torch.int32).contiguous()
        total_toks, hq, d = [int(x) for x in qc.shape]
        hkv = int(kc.shape[1])
        batch = int(cuc.numel()) - 1
        out_dtype = torch.bfloat16 if out_bf16 else torch.float32
        out = torch.empty((total_toks, hq, d), dtype=out_dtype, device=qc.device)
        lse = torch.empty((total_toks, hq), dtype=torch.float32, device=qc.device)
        if batch <= 0 or total_toks == 0 or max_seqlen <= 0:
            return out, lse
        arch = _torch_arch_name(torch)
        sw_opt = sliding_window if sliding_window > 0 else None
        out_enc = "bf16" if out_bf16 else "f32"
        fn = _HUB.get_func(
            f"lam_fa2_varlen_fwd_{hq}q_{hkv}kv_d{d}_c{int(causal)}_sw{sliding_window}_{out_enc}",
            {
                "kind": "attention_prefill",
                "head_dim": d,
                "num_q_heads": hq,
                "num_kv_heads": hkv,
                "sliding_window": sw_opt,
                "logit_softcap": None,
                "causal": bool(causal),
                "save_lse": True,
                "varlen": True,
                "out_enc": out_enc,
            },
            arch,
            threads=128,
            mma="cuda_m16n8k16_bf16",
            min_blocks=2 if d == 64 else 1,
        )
        grid = (hq, (max_seqlen + 63) // 64, batch)
        stream = int(torch.cuda.current_stream(qc.device).cuda_stream)
        _HUB.runner().launch(
            fn,
            grid,
            (128, 1, 1),
            [
                ctypes.c_uint64(int(qc.data_ptr())),
                ctypes.c_uint64(int(kc.data_ptr())),
                ctypes.c_uint64(int(vc.data_ptr())),
                ctypes.c_uint64(int(out.data_ptr())),
                ctypes.c_uint64(int(cuc.data_ptr())),
                ctypes.c_uint64(int(lse.data_ptr())),
                ctypes.c_int32(batch),
                ctypes.c_int32(max_seqlen),
                ctypes.c_int32(hq),
                ctypes.c_int32(hkv),
                ctypes.c_float(1.0 / math.sqrt(float(d))),
            ],
            stream=stream,
        )
        return out, lse

    @_varlen_attn_fwd.register_fake
    def _varlen_attn_fwd_fake(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        causal: bool,
        sliding_window: int,
        out_bf16: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        total_toks, hq, d = q.shape
        out_dtype = torch.bfloat16 if out_bf16 else torch.float32
        return (
            torch.empty((total_toks, hq, d), dtype=out_dtype, device=q.device),
            torch.empty((total_toks, hq), dtype=torch.float32, device=q.device),
        )

    @torch.library.custom_op(
        "laminar::varlen_attention_bwd",
        mutates_args=(),
        schema="(Tensor grad_out, Tensor q, Tensor k, Tensor v, Tensor fwd_out, Tensor cu_seqlens, Tensor lse, int max_seqlen, bool causal, int sliding_window, bool out_bf16) -> (Tensor, Tensor, Tensor)",
    )
    def _varlen_attn_bwd(
        grad_out: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        fwd_out: torch.Tensor,
        cu_seqlens: torch.Tensor,
        lse: torch.Tensor,
        max_seqlen: int,
        causal: bool,
        sliding_window: int,
        out_bf16: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        do = grad_out.to(dtype=torch.bfloat16).contiguous()
        qc = q.contiguous()
        kc = k.contiguous()
        vc = v.contiguous()
        oc = fwd_out.to(dtype=torch.bfloat16).contiguous()
        cuc = cu_seqlens.to(dtype=torch.int32).contiguous()
        lsec = lse.contiguous()
        total_toks, hq, d = [int(x) for x in qc.shape]
        hkv = int(kc.shape[1])
        batch = int(cuc.numel()) - 1
        kv_dtype = torch.bfloat16 if out_bf16 else torch.float32
        dq = torch.empty_like(qc)
        dk = torch.empty((total_toks, hkv, d), dtype=kv_dtype, device=qc.device)
        dv = torch.empty((total_toks, hkv, d), dtype=kv_dtype, device=qc.device)
        if batch <= 0 or total_toks == 0 or max_seqlen <= 0:
            return dq, dk, dv
        d_delta = torch.empty((total_toks, hq), dtype=torch.float32, device=qc.device)
        d_q_accum = torch.empty((total_toks, hq, d), dtype=torch.float32, device=qc.device)
        arch = _torch_arch_name(torch)
        sw_opt = sliding_window if sliding_window > 0 else None
        out_enc = "bf16" if out_bf16 else "f32"
        kname = f"lam_fa2_varlen_bwd_{hq}q_{hkv}kv_d{d}_c{int(causal)}_sw{sliding_window}_{out_enc}"
        body = {
            "kind": "attention_bwd",
            "head_dim": d,
            "num_q_heads": hq,
            "num_kv_heads": hkv,
            "causal": bool(causal),
            "sliding_window": sw_opt,
            "act_enc": "bf16",
            "use_lse": True,
            "varlen": True,
            "out_enc": out_enc,
        }
        fn_prep = _HUB.get_func(
            kname, body, arch, symbol_suffix="_prep", threads=256, mma="cuda_m16n8k16_bf16", min_blocks=1
        )
        fn_main = _HUB.get_func(
            kname, body, arch, symbol_suffix="", threads=256, mma="cuda_m16n8k16_bf16", min_blocks=1
        )
        fn_cast = _HUB.get_func(
            kname, body, arch, symbol_suffix="_dq_cast", threads=256, mma="cuda_m16n8k16_bf16", min_blocks=1
        )
        stream = int(torch.cuda.current_stream(qc.device).cuda_stream)
        runner = _HUB.runner()
        runner.launch(
            fn_prep,
            ((max_seqlen + 7) // 8, hq, batch),
            (256, 1, 1),
            [
                ctypes.c_uint64(int(do.data_ptr())),
                ctypes.c_uint64(int(oc.data_ptr())),
                ctypes.c_uint64(int(cuc.data_ptr())),
                ctypes.c_uint64(int(d_delta.data_ptr())),
                ctypes.c_uint64(int(d_q_accum.data_ptr())),
                ctypes.c_int32(batch),
                ctypes.c_int32(max_seqlen),
                ctypes.c_int32(hq),
                ctypes.c_int32(d),
            ],
            stream=stream,
        )
        smem_bwd = 73_728 if d == 128 else 0
        runner.launch(
            fn_main,
            (hkv, (max_seqlen + 63) // 64, batch),
            (256, 1, 1),
            [
                ctypes.c_uint64(int(do.data_ptr())),
                ctypes.c_uint64(int(qc.data_ptr())),
                ctypes.c_uint64(int(kc.data_ptr())),
                ctypes.c_uint64(int(vc.data_ptr())),
                ctypes.c_uint64(int(cuc.data_ptr())),
                ctypes.c_uint64(int(lsec.data_ptr())),
                ctypes.c_uint64(int(d_delta.data_ptr())),
                ctypes.c_uint64(int(d_q_accum.data_ptr())),
                ctypes.c_uint64(int(dk.data_ptr())),
                ctypes.c_uint64(int(dv.data_ptr())),
                ctypes.c_int32(batch),
                ctypes.c_int32(max_seqlen),
                ctypes.c_int32(hq),
                ctypes.c_int32(hkv),
                ctypes.c_int32(d),
                ctypes.c_int32(sliding_window),
            ],
            smem_bytes=smem_bwd,
            stream=stream,
        )
        runner.launch(
            fn_cast,
            ((max_seqlen + 7) // 8, hq, batch),
            (256, 1, 1),
            [
                ctypes.c_uint64(int(d_q_accum.data_ptr())),
                ctypes.c_uint64(int(cuc.data_ptr())),
                ctypes.c_uint64(int(dq.data_ptr())),
                ctypes.c_int32(batch),
                ctypes.c_int32(max_seqlen),
                ctypes.c_int32(hq),
                ctypes.c_int32(d),
            ],
            stream=stream,
        )
        return dq, dk, dv

    @_varlen_attn_bwd.register_fake
    def _varlen_attn_bwd_fake(
        grad_out: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        fwd_out: torch.Tensor,
        cu_seqlens: torch.Tensor,
        lse: torch.Tensor,
        max_seqlen: int,
        causal: bool,
        sliding_window: int,
        out_bf16: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        kv_dtype = torch.bfloat16 if out_bf16 else torch.float32
        return (
            torch.empty_like(q),
            torch.empty(k.shape, dtype=kv_dtype, device=k.device),
            torch.empty(v.shape, dtype=kv_dtype, device=v.device),
        )

    def _varlen_attn_setup(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, Any]) -> None:
        q, k, v, cu_seqlens, max_seqlen, causal, sliding_window, out_bf16 = inputs
        out, lse = output
        ctx.save_for_backward(q, k, v, out, cu_seqlens, lse)
        ctx.max_seqlen = max_seqlen
        ctx.causal = causal
        ctx.sliding_window = sliding_window
        ctx.out_bf16 = out_bf16

    def _varlen_attn_backward(
        ctx: Any,
        grad_out: torch.Tensor,
        _grad_lse: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, None, None, None, None, None]:
        q, k, v, out, cu_seqlens, lse = ctx.saved_tensors
        dq, dk, dv = torch.ops.laminar.varlen_attention_bwd(
            grad_out,
            q,
            k,
            v,
            out,
            cu_seqlens,
            lse,
            ctx.max_seqlen,
            ctx.causal,
            ctx.sliding_window,
            ctx.out_bf16,
        )
        return (
            dq.to(dtype=q.dtype),
            dk.to(dtype=k.dtype),
            dv.to(dtype=v.dtype),
            None,
            None,
            None,
            None,
            None,
        )

    _varlen_attn_fwd.register_autograd(_varlen_attn_backward, setup_context=_varlen_attn_setup)

    # ------------------------------------------------------------------
    # 7. 1x32 OCP MXFP8 Quantize + Block-Scaled GEMM
    # ------------------------------------------------------------------
    @torch.library.custom_op(
        "laminar::mxfp8_quantize_1x32",
        mutates_args=(),
        schema="(Tensor x) -> (Tensor, Tensor)",
    )
    def _mxfp8_quantize(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        xc = x.contiguous()
        cols = int(xc.shape[-1])
        if cols % 32 != 0:
            raise ValueError(f"MXFP8 1x32 quantization requires cols % 32 == 0, got {cols}")
        rows = int(xc.numel() // cols)
        out_q = torch.empty(xc.shape, dtype=torch.uint8, device=xc.device)
        out_sc = torch.empty((*xc.shape[:-1], cols // 32), dtype=torch.uint8, device=xc.device)
        if rows == 0:
            return out_q, out_sc
        arch = _torch_arch_name(torch)
        enc = _torch_enc_name(xc.dtype, torch) or "bf16"
        fn = _HUB.get_func(
            f"lam_quant_mxfp8_{cols}_{enc}",
            {"kind": "quantize_mxfp8", "cols": cols, "act_enc": enc},
            arch,
        )
        total_blocks = (rows * cols) // 32
        grid_x = (total_blocks + 7) // 8
        stream = int(torch.cuda.current_stream(xc.device).cuda_stream)
        _HUB.runner().launch(
            fn,
            (grid_x, 1, 1),
            (256, 1, 1),
            [
                ctypes.c_uint64(int(xc.data_ptr())),
                ctypes.c_uint64(int(out_q.data_ptr())),
                ctypes.c_uint64(int(out_sc.data_ptr())),
                ctypes.c_int32(rows),
                ctypes.c_int32(cols),
            ],
            stream=stream,
        )
        return out_q, out_sc

    @_mxfp8_quantize.register_fake
    def _mxfp8_quantize_fake(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        cols = x.shape[-1]
        return (
            torch.empty(x.shape, dtype=torch.uint8, device=x.device),
            torch.empty((*x.shape[:-1], cols // 32), dtype=torch.uint8, device=x.device),
        )

    @torch.library.custom_op(
        "laminar::mxfp8_gemm",
        mutates_args=(),
        schema="(Tensor a_q, Tensor a_scales, Tensor b_q, Tensor b_scales, bool out_bf16) -> Tensor",
    )
    def _mxfp8_gemm(
        a_q: torch.Tensor,
        a_scales: torch.Tensor,
        b_q: torch.Tensor,
        b_scales: torch.Tensor,
        out_bf16: bool,
    ) -> torch.Tensor:
        aq = a_q.contiguous()
        asc = a_scales.contiguous()
        bq = b_q.contiguous()
        bsc = b_scales.contiguous()
        m, k = int(aq.shape[0]), int(aq.shape[1])
        n = int(bq.shape[0])
        out_dtype = torch.bfloat16 if out_bf16 else torch.float32
        out = torch.empty((m, n), dtype=out_dtype, device=aq.device)
        if m == 0 or n == 0 or k == 0:
            return out
        arch = _torch_arch_name(torch)
        out_enc = "bf16" if out_bf16 else "f32"
        mma = "cuda_mxf8_sm120" if arch == "sm_120a" else "none"
        fn = _HUB.get_func(
            f"lam_mxfp8_gemm_{out_enc}",
            {
                "kind": "tiled_gemm",
                "m": max(m, 64),
                "n": max(n, 64),
                "k": max(k, 64),
                "weight_enc": "mxfp8",
                "act_enc": "mxfp8",
                "out_enc": out_enc,
                "trans_a": False,
                "trans_b": True,
                "accumulate": False,
            },
            arch,
            threads=128,
            mma=mma,
            tile_m=64,
            tile_n=64,
            tile_k=64,
        )
        grid = ((n + 63) // 64, (m + 63) // 64, 1)
        stream = int(torch.cuda.current_stream(aq.device).cuda_stream)
        _HUB.runner().launch(
            fn,
            grid,
            (128, 1, 1),
            [
                ctypes.c_uint64(int(aq.data_ptr())),
                ctypes.c_uint64(int(asc.data_ptr())),
                ctypes.c_uint64(int(bq.data_ptr())),
                ctypes.c_uint64(int(bsc.data_ptr())),
                ctypes.c_uint64(int(out.data_ptr())),
                ctypes.c_int32(m),
                ctypes.c_int32(n),
                ctypes.c_int32(k),
                ctypes.c_int32(0),
            ],
            stream=stream,
        )
        return out

    @_mxfp8_gemm.register_fake
    def _mxfp8_gemm_fake(
        a_q: torch.Tensor,
        a_scales: torch.Tensor,
        b_q: torch.Tensor,
        b_scales: torch.Tensor,
        out_bf16: bool,
    ) -> torch.Tensor:
        out_dtype = torch.bfloat16 if out_bf16 else torch.float32
        return torch.empty((a_q.shape[0], b_q.shape[0]), dtype=out_dtype, device=a_q.device)

    _TORCH_OPS_REGISTERED = True


# ---------------------------------------------------------------------------
# Public Autograd-Safe PyTorch Training Operators
# ---------------------------------------------------------------------------


def laminar_softmax(x: Any, dim: int = -1) -> Any:
    """Autograd-safe Laminar last-dim softmax (Fwd + Bwd GPU kernels)."""
    import torch

    _ensure_torch_ops_registered()
    ndim = x.ndim
    eff_dim = dim if dim >= 0 else ndim + dim
    if not x.is_cuda or eff_dim != ndim - 1:
        return torch.nn.functional.softmax(x, dim=dim)
    return torch.ops.laminar.softmax_fwd(x)


def laminar_cross_entropy(
    logits: Any,
    targets: Any,
    *,
    ignore_index: int = -100,
    reduction: str = "mean",
    inplace: bool = False,
) -> Any:
    """Autograd-safe 2-pass online Laminar cross-entropy (fused Fwd loss + ``d_logits`` Bwd).

    Set ``inplace=True`` to overwrite ``logits`` in-place with ``d_logits`` (avoiding the
    ``[N, V]`` gradient tensor allocation when ``logits`` is not reused after the loss).
    """
    import torch

    _ensure_torch_ops_registered()
    if not logits.is_cuda or _torch_enc_name(logits.dtype, torch) is None:
        return torch.nn.functional.cross_entropy(
            logits, targets, ignore_index=ignore_index, reduction=reduction
        )
    if inplace:
        class _InplaceCeFn(torch.autograd.Function):
            @staticmethod
            def forward(
                ctx: Any,
                inp_logits: torch.Tensor,
                inp_targets: torch.Tensor,
            ) -> torch.Tensor:
                lc = inp_logits.contiguous()
                tc = inp_targets.to(dtype=torch.int32).contiguous()
                flat_l = lc.reshape(-1, lc.shape[-1])
                flat_t = tc.reshape(-1)
                num_rows = int(flat_l.shape[0])
                vocab_size = int(flat_l.shape[1])
                loss_out = torch.empty((num_rows,), dtype=torch.float32, device=lc.device)
                k_scale = (
                    1.0 / float(num_rows)
                    if (reduction == "mean" and num_rows > 0)
                    else 1.0
                )
                if num_rows > 0 and vocab_size > 0:
                    arch = _torch_arch_name(torch)
                    enc = _torch_enc_name(lc.dtype, torch) or "bf16"
                    fn = _HUB.get_func(
                        f"lam_ce_bwd_{vocab_size}_{enc}",
                        {
                            "kind": "cross_entropy_loss",
                            "vocab_size": vocab_size,
                            "act_enc": enc,
                            "backward": True,
                        },
                        arch,
                    )
                    stream = int(torch.cuda.current_stream(lc.device).cuda_stream)
                    ptr = int(flat_l.data_ptr())
                    _HUB.runner().launch(
                        fn,
                        (num_rows, 1, 1),
                        (256, 1, 1),
                        [
                            ctypes.c_uint64(ptr),
                            ctypes.c_uint64(int(flat_t.data_ptr())),
                            ctypes.c_uint64(int(loss_out.data_ptr())),
                            ctypes.c_uint64(ptr),
                            ctypes.c_int32(num_rows),
                            ctypes.c_int32(vocab_size),
                            ctypes.c_uint32(ignore_index & 0xFFFFFFFF),
                            ctypes.c_float(k_scale),
                        ],
                        stream=stream,
                    )
                if reduction == "none":
                    ctx.save_for_backward(lc)
                    return loss_out.reshape(inp_targets.shape)
                if reduction == "sum":
                    ctx.save_for_backward(lc)
                    ctx.corr = None
                    return loss_out.sum()
                valid = (flat_t != ignore_index).to(dtype=torch.float32).sum().clamp_min(1.0)
                ctx.save_for_backward(lc)
                ctx.corr = float(num_rows) / valid
                return loss_out.sum() / valid

            @staticmethod
            def backward(
                ctx: Any,
                grad_out: torch.Tensor,
            ) -> tuple[torch.Tensor, None]:
                (d_logits,) = ctx.saved_tensors
                if reduction == "none":
                    d_logits.mul_(grad_out.to(dtype=d_logits.dtype).unsqueeze(-1))
                else:
                    scale_t = grad_out.float() if ctx.corr is None else (grad_out.float() * ctx.corr)
                    scale_val = float(scale_t.item())
                    if scale_val != 1.0:
                        d_logits.mul_(scale_val)
                return d_logits, None

        return _InplaceCeFn.apply(logits, targets)

    orig_shape = targets.shape
    flat_logits = logits.reshape(-1, logits.shape[-1])
    flat_targets = targets.reshape(-1)
    loss_per_row, _d_logits = torch.ops.laminar.cross_entropy_fwd_bwd(
        flat_logits, flat_targets, int(ignore_index)
    )
    if reduction == "none":
        return loss_per_row.reshape(orig_shape)
    if reduction == "sum":
        return loss_per_row.sum()
    valid = (flat_targets != ignore_index).to(dtype=torch.float32).sum().clamp_min(1.0)
    return loss_per_row.sum() / valid


def laminar_rms_norm(
    x: Any,
    weight: Any,
    *,
    eps: float = 1e-6,
    one_plus_weight: bool = False,
) -> Any:
    """Autograd-safe Laminar BF16 RMSNorm (Fwd + persistent multi-row Bwd)."""
    import torch

    _ensure_torch_ops_registered()
    if not x.is_cuda or x.dtype != torch.bfloat16:
        inv_rms = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + eps)
        w = (1.0 + weight.float()) if one_plus_weight else weight.float()
        return (x.float() * inv_rms * w).to(dtype=x.dtype)
    return torch.ops.laminar.rms_norm_fwd(x, weight, float(eps), bool(one_plus_weight))


def laminar_attention(
    q: Any,
    k: Any,
    v: Any,
    *,
    causal: bool = True,
    sliding_window: int = 0,
    out_bf16: bool = True,
) -> Any:
    """Autograd-safe FlashAttention-2 ``[B, S, H, D]`` BF16 Tensor Core Fwd + KV-Outer Bwd."""
    import torch

    _ensure_torch_ops_registered()
    out, _lse = torch.ops.laminar.attention_fwd(
        q, k, v, bool(causal), int(sliding_window), bool(out_bf16)
    )
    return out


def laminar_sdpa(
    q: Any,
    k: Any,
    v: Any,
    *,
    is_causal: bool = True,
    sliding_window: int = 0,
    out_bf16: bool = True,
) -> Any:
    """Autograd-safe FlashAttention-2 in PyTorch SDPA ``[B, H, S, D]`` layout."""
    out = laminar_attention(
        q.transpose(1, 2),
        k.transpose(1, 2),
        v.transpose(1, 2),
        causal=is_causal,
        sliding_window=sliding_window,
        out_bf16=out_bf16,
    )
    return out.transpose(1, 2)


def laminar_varlen_attention(
    q: Any,
    k: Any,
    v: Any,
    cu_seqlens: Any,
    max_seqlen: int,
    *,
    causal: bool = True,
    sliding_window: int = 0,
    out_bf16: bool = True,
) -> Any:
    """Autograd-safe packed varlen FlashAttention-2 ``[total_tokens, H, D]`` BF16 Tensor Core Fwd + KV-Outer Bwd."""
    import torch

    _ensure_torch_ops_registered()
    out, _lse = torch.ops.laminar.varlen_attention_fwd(
        q,
        k,
        v,
        cu_seqlens,
        int(max_seqlen),
        bool(causal),
        int(sliding_window),
        bool(out_bf16),
    )
    return out


def laminar_mxfp8_quantize(x: Any) -> tuple[Any, Any]:
    """1x32 OCP MXFP8 quantizer returning ``(payload_e4m3_u8, scales_ue8m0_u8)``."""
    import torch

    _ensure_torch_ops_registered()
    return torch.ops.laminar.mxfp8_quantize_1x32(x)


def laminar_mxfp8_gemm(
    a_q: Any,
    a_scales: Any,
    b_q: Any,
    b_scales: Any,
    *,
    out_bf16: bool = True,
) -> Any:
    """1x32 OCP MXFP8 block-scaled GEMM ``A @ B^T`` (Blackwell ``mxf8f6f4`` / Ada FP8 TC fallback)."""
    import torch

    _ensure_torch_ops_registered()
    return torch.ops.laminar.mxfp8_gemm(a_q, a_scales, b_q, b_scales, bool(out_bf16))


def laminar_mxfp8_linear(x: Any, weight: Any, bias: Any = None) -> Any:
    """Autograd-safe linear projection using 1x32 MXFP8 quantization + Blackwell ``mxf8f6f4`` GEMM."""
    import torch

    _ensure_torch_ops_registered()

    class _Mxfp8LinearFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, inp: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            ctx.save_for_backward(inp, w)
            orig_shape = inp.shape
            inp2d = inp.reshape(-1, orig_shape[-1])
            aq, asc = torch.ops.laminar.mxfp8_quantize_1x32(inp2d)
            bq, bsc = torch.ops.laminar.mxfp8_quantize_1x32(w)
            out2d = torch.ops.laminar.mxfp8_gemm(
                aq, asc, bq, bsc, inp.dtype == torch.bfloat16
            )
            return out2d.reshape(*orig_shape[:-1], w.shape[0]).to(dtype=inp.dtype)

        @staticmethod
        def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            inp, w = ctx.saved_tensors
            go2d = grad_out.reshape(-1, grad_out.shape[-1])
            inp2d = inp.reshape(-1, inp.shape[-1])
            dx = (go2d @ w).reshape(inp.shape)
            dw = go2d.transpose(0, 1) @ inp2d
            return dx, dw

    out = _Mxfp8LinearFn.apply(x, weight)
    if bias is not None:
        out = out + bias
    return out


# ---------------------------------------------------------------------------
# FX Graph Lowering Passes + Autograd-Safe torch.compile Compiler
# ---------------------------------------------------------------------------


def _build_pw_step(
    node: Any,
    node_to_val: dict[Any, int],
    torch_mod: Any,
) -> dict[str, Any] | None:
    """Translate a single FX pointwise node into a Laminar ``PointwiseStep`` dict, or ``None``."""
    op_name = _target_pw_name(node.target)
    if op_name is None or node.kwargs:
        return None
    args = node.args
    # Handle x ** 2 / pow(x, 2) -> square
    if op_name == "pow" and len(args) == 2:
        if isinstance(args[0], torch_mod.fx.Node) and isinstance(args[1], (int, float)):
            if float(args[1]) == 2.0:
                return {"op": {"op": "square"}, "args": [node_to_val[args[0]]]}
            return None
        if all(isinstance(a, torch_mod.fx.Node) for a in args):
            return {"op": {"op": "pow"}, "args": [node_to_val[args[0]], node_to_val[args[1]]]}
        return None
    # Handle scalar mul / add / sub / div
    if op_name in ("mul", "add", "sub", "div") and len(args) == 2:
        a0, a1 = args
        if isinstance(a0, torch_mod.fx.Node) and isinstance(a1, (int, float)):
            c = float(a1)
            if op_name == "mul":
                return {"op": {"op": "scale", "arg": c}, "args": [node_to_val[a0]]}
            if op_name == "div" and c != 0.0:
                return {"op": {"op": "scale", "arg": 1.0 / c}, "args": [node_to_val[a0]]}
            if op_name == "add":
                return {"op": {"op": "add_scalar", "arg": c}, "args": [node_to_val[a0]]}
            if op_name == "sub":
                return {"op": {"op": "add_scalar", "arg": -c}, "args": [node_to_val[a0]]}
        if isinstance(a1, torch_mod.fx.Node) and isinstance(a0, (int, float)):
            c = float(a0)
            if op_name == "mul":
                return {"op": {"op": "scale", "arg": c}, "args": [node_to_val[a1]]}
            if op_name == "add":
                return {"op": {"op": "add_scalar", "arg": c}, "args": [node_to_val[a1]]}
    if not all(isinstance(a, torch_mod.fx.Node) for a in args):
        return None
    return {"op": {"op": op_name}, "args": [node_to_val[a] for a in args]}


def _is_fusable_pw_node(node: Any, torch_mod: Any) -> bool:
    if node.op not in ("call_function", "call_method") or node.kwargs:
        return False
    op_name = _target_pw_name(node.target)
    if op_name is None:
        return False
    args = node.args
    if op_name == "pow" and len(args) == 2:
        if isinstance(args[0], torch_mod.fx.Node) and isinstance(args[1], (int, float)):
            return float(args[1]) == 2.0
        return all(isinstance(a, torch_mod.fx.Node) for a in args)
    if op_name in ("mul", "add", "sub", "div") and len(args) == 2:
        a0, a1 = args
        if isinstance(a0, torch_mod.fx.Node) and isinstance(a1, (int, float)):
            return not (op_name == "div" and float(a1) == 0.0)
        if isinstance(a1, torch_mod.fx.Node) and isinstance(a0, (int, float)):
            return op_name in ("mul", "add")
    return len(args) >= 1 and all(isinstance(a, torch_mod.fx.Node) for a in args)


def _collapse_relu2_steps(steps: list[dict[str, Any]], num_inputs: int) -> list[dict[str, Any]]:
    """Peephole-collapse ``relu(x)`` followed by ``square(r)`` or ``mul(r, r)`` into ``relu2(x)``."""
    out = [dict(s) for s in steps]
    for i in range(1, len(out)):
        prev_vid = num_inputs + i - 1
        prev_op = out[i - 1]["op"].get("op")
        cur_op = out[i]["op"].get("op")
        cur_args = out[i]["args"]
        if prev_op == "relu" and (
            (cur_op == "square" and cur_args == [prev_vid])
            or (cur_op == "mul" and cur_args == [prev_vid, prev_vid])
        ):
            out[i] = {"op": {"op": "relu2"}, "args": list(out[i - 1]["args"])}
    return out


class LaminarTorchCompiler:
    """Autograd-safe FX graph optimizer and ``torch.compile`` backend powered by ``laminar-runtime``.

    Wraps inner forward and backward FX lowering in ``aot_autograd`` so ``loss.backward()``
    works end-to-end across all Laminar GPU kernels, with optional Inductor passthrough
    (``inductor_fallback=True`` / ``backend="laminar-inductor"``).
    """

    def __init__(self, *, inductor_fallback: bool = False) -> None:
        self.inductor_fallback = bool(inductor_fallback)
        self.stats: dict[str, int] = {
            "graphs_compiled": 0,
            "fw_graphs_compiled": 0,
            "bw_graphs_compiled": 0,
            "fused_pointwise_chains": 0,
            "training_ops_lowered": 0,
            "laminar_kernels_lowered": 0,
        }

    def _sync_kernel_count(self) -> None:
        self.stats["laminar_kernels_lowered"] = _HUB.kernels_lowered

    def _rewrite_high_level_ops(self, gm: Any, example_inputs: list[Any]) -> bool:
        """Pre-AOT pass replacing high-level PyTorch training ops with autograd-safe Laminar ops."""
        import torch
        import torch.nn.functional as F

        _ensure_torch_ops_registered()
        graph = gm.graph
        changed = False

        for node in list(graph.nodes):
            if node.op != "call_function":
                continue

            # 1. F.cross_entropy -> laminar_cross_entropy
            if node.target is F.cross_entropy:
                weight = node.kwargs.get("weight", node.args[2] if len(node.args) > 2 else None)
                label_smoothing = node.kwargs.get("label_smoothing", 0.0)
                reduction = node.kwargs.get("reduction", "mean")
                ignore_index = node.kwargs.get("ignore_index", -100)
                if (
                    weight is None
                    and float(label_smoothing) == 0.0
                    and reduction in ("mean", "sum", "none")
                    and len(node.args) >= 2
                ):
                    _sh, dt, is_cuda = _node_tensor_meta(node.args[0])
                    if (is_cuda or any(isinstance(x, torch.Tensor) and x.is_cuda for x in example_inputs)) and (
                        dt is None or _torch_enc_name(dt, torch) is not None
                    ):
                        with graph.inserting_after(node):
                            new_node = graph.call_function(
                                laminar_cross_entropy,
                                (node.args[0], node.args[1]),
                                {"ignore_index": int(ignore_index), "reduction": str(reduction)},
                            )
                        node.replace_all_uses_with(new_node)
                        graph.erase_node(node)
                        self.stats["training_ops_lowered"] += 1
                        changed = True
                        continue

            # 2. F.rms_norm -> laminar_rms_norm (BF16 CUDA)
            rms_norm_fn = getattr(F, "rms_norm", None)
            if rms_norm_fn is not None and node.target is rms_norm_fn:
                weight = node.kwargs.get("weight", node.args[2] if len(node.args) > 2 else None)
                eps = node.kwargs.get("eps", node.args[3] if len(node.args) > 3 else None)
                norm_shape = node.args[1] if len(node.args) > 1 else node.kwargs.get("normalized_shape")
                sh, dt, is_cuda = _node_tensor_meta(node.args[0])
                if (
                    weight is not None
                    and is_cuda
                    and dt == torch.bfloat16
                    and isinstance(norm_shape, (tuple, list))
                    and len(norm_shape) == 1
                    and (sh is None or int(norm_shape[0]) == sh[-1])
                ):
                    eff_eps = float(eps) if eps is not None else 1e-6
                    with graph.inserting_after(node):
                        new_node = graph.call_function(
                            laminar_rms_norm,
                            (node.args[0], weight),
                            {"eps": eff_eps, "one_plus_weight": False},
                        )
                    node.replace_all_uses_with(new_node)
                    graph.erase_node(node)
                    self.stats["training_ops_lowered"] += 1
                    changed = True
                    continue

            # 3. F.scaled_dot_product_attention -> laminar_sdpa (BF16 D=64/128, no mask/dropout)
            sdpa_fn = getattr(F, "scaled_dot_product_attention", None)
            if sdpa_fn is not None and node.target is sdpa_fn and len(node.args) >= 3:
                attn_mask = node.kwargs.get("attn_mask", node.args[3] if len(node.args) > 3 else None)
                dropout_p = node.kwargs.get("dropout_p", node.args[4] if len(node.args) > 4 else 0.0)
                is_causal = node.kwargs.get("is_causal", node.args[5] if len(node.args) > 5 else False)
                scale = node.kwargs.get("scale", None)
                q_sh, q_dt, q_cuda = _node_tensor_meta(node.args[0])
                k_sh, _, _ = _node_tensor_meta(node.args[1])
                if (
                    attn_mask is None
                    and float(dropout_p) == 0.0
                    and scale is None
                    and q_cuda
                    and q_dt == torch.bfloat16
                    and q_sh is not None
                    and k_sh is not None
                    and len(q_sh) == 4
                    and q_sh[-1] in (64, 128)
                    and q_sh[2] == k_sh[2]
                ):
                    with graph.inserting_after(node):
                        new_node = graph.call_function(
                            laminar_sdpa,
                            (node.args[0], node.args[1], node.args[2]),
                            {"is_causal": bool(is_causal), "out_bf16": True},
                        )
                    node.replace_all_uses_with(new_node)
                    graph.erase_node(node)
                    self.stats["training_ops_lowered"] += 1
                    changed = True
                    continue

            # 4. F.softmax (last dim, using node's own shape!) -> laminar_softmax
            if node.target is F.softmax:
                dim = node.kwargs.get("dim", node.args[1] if len(node.args) > 1 else -1)
                dtype_kw = node.kwargs.get("dtype", None)
                x_sh, x_dt, x_cuda = _node_tensor_meta(node.args[0])
                is_last_dim = (dim == -1) or (x_sh is not None and isinstance(dim, int) and dim == len(x_sh) - 1)
                if dtype_kw is None and is_last_dim and x_cuda and (x_dt is None or _torch_enc_name(x_dt, torch) is not None):
                    with graph.inserting_after(node):
                        new_node = graph.call_function(laminar_softmax, (node.args[0],), {"dim": -1})
                    node.replace_all_uses_with(new_node)
                    graph.erase_node(node)
                    self.stats["training_ops_lowered"] += 1
                    changed = True
                    continue

        if changed:
            graph.lint()
            gm.recompile()
        return changed

    def _compile_aot_sub_graph(
        self,
        gm: Any,
        example_inputs: list[Any],
        *,
        is_backward: bool,
    ) -> Any:
        """Lower an AOTAutograd forward or backward FX graph into Laminar GPU kernels."""
        import torch

        _ensure_torch_ops_registered()
        if is_backward:
            self.stats["bw_graphs_compiled"] += 1
        else:
            self.stats["fw_graphs_compiled"] += 1

        cuda_inputs = [
            x for x in example_inputs if isinstance(x, torch.Tensor) and x.is_cuda
        ]
        if not cuda_inputs:
            return gm.forward

        arch = _torch_arch_name(torch)
        graph = gm.graph
        nodes = list(graph.nodes)
        fused_any = False

        # Pass 1: Fuse maximal linear chains of >= 2 pointwise ops (including ReLU² & scalar ops)
        # where every tensor in the chain shares the same CUDA shape and dtype (no silent broadcast).
        idx = 0
        while idx < len(nodes):
            start = nodes[idx]
            if not _is_fusable_pw_node(start, torch) or len(start.users) != 1:
                idx += 1
                continue
            s_sh, s_dt, s_cuda = _node_tensor_meta(start)
            s_enc = _torch_enc_name(s_dt, torch) if s_dt is not None else None
            if not s_cuda or s_sh is None or s_enc is None:
                idx += 1
                continue
            chain = [start]
            cur = start
            while len(cur.users) == 1:
                nxt = next(iter(cur.users))
                if not _is_fusable_pw_node(nxt, torch):
                    break
                n_sh, n_dt, n_cuda = _node_tensor_meta(nxt)
                if not n_cuda or n_sh != s_sh or n_dt != s_dt:
                    break
                chain.append(nxt)
                cur = nxt

            if len(chain) >= 2:
                ext_inputs: list[Any] = []
                node_to_val: dict[Any, int] = {}
                inputs_compatible = True
                for n in chain:
                    for a in n.args:
                        if isinstance(a, torch.fx.Node) and a not in chain:
                            a_sh, a_dt, a_cuda = _node_tensor_meta(a)
                            if not a_cuda or a_sh != s_sh or a_dt != s_dt:
                                inputs_compatible = False
                                break
                            if a not in node_to_val:
                                node_to_val[a] = len(ext_inputs)
                                ext_inputs.append(a)
                    if not inputs_compatible:
                        break
                if inputs_compatible and ext_inputs:
                    num_in = len(ext_inputs)
                    steps: list[dict[str, Any]] = []
                    valid_steps = True
                    for si, n in enumerate(chain):
                        step = _build_pw_step(n, node_to_val, torch)
                        if step is None:
                            valid_steps = False
                            break
                        steps.append(step)
                        node_to_val[n] = num_in + si
                    if valid_steps:
                        steps = _collapse_relu2_steps(steps, num_in)
                        sig = hashlib.sha256(
                            f"{num_in}:{steps}:{s_enc}".encode("utf-8")
                        ).hexdigest()[:10]
                        kname = f"lam_fx_pw_{sig}"
                        try:
                            fn = _HUB.get_func(
                                kname,
                                {
                                    "kind": "fused_elementwise",
                                    "num_inputs": num_in,
                                    "steps": steps,
                                    "output_steps": [len(steps) - 1],
                                    "act_enc": s_enc,
                                },
                                arch,
                            )
                            _HUB.register_fused_pw(kname, fn, num_in)
                            last_node = chain[-1]
                            with graph.inserting_after(last_node):
                                fused_node = graph.call_function(
                                    torch.ops.laminar.fused_pw_exec,
                                    (kname, list(ext_inputs)),
                                )
                            if "val" in last_node.meta:
                                fused_node.meta["val"] = last_node.meta["val"]
                            last_node.replace_all_uses_with(fused_node)
                            for dead in reversed(chain):
                                graph.erase_node(dead)
                            self.stats["fused_pointwise_chains"] += 1
                            fused_any = True
                        except Exception:
                            pass
                    idx += len(chain)
                    continue
            idx += 1

        # Pass 2: Replace aten._softmax / aten._softmax_backward_data on the last dim,
        # reading the actual softmax operand's shape from node.args[0].meta["val"]!
        for node in list(graph.nodes):
            if node.op != "call_function":
                continue
            t_str = str(node.target)
            if t_str.endswith("._softmax.default") or node.target is torch.ops.aten._softmax.default:
                if len(node.args) >= 3:
                    x_arg, dim, half_to_float = node.args[0], node.args[1], node.args[2]
                    x_sh, x_dt, x_cuda = _node_tensor_meta(x_arg)
                    if (
                        not half_to_float
                        and x_cuda
                        and x_sh is not None
                        and _torch_enc_name(x_dt, torch) is not None
                        and isinstance(dim, int)
                        and (dim == -1 or dim == len(x_sh) - 1)
                    ):
                        with graph.inserting_after(node):
                            new_node = graph.call_function(
                                torch.ops.laminar.softmax_fwd, (x_arg,)
                            )
                        if "val" in node.meta:
                            new_node.meta["val"] = node.meta["val"]
                        node.replace_all_uses_with(new_node)
                        graph.erase_node(node)
                        self.stats["training_ops_lowered"] += 1
                        fused_any = True
            elif (
                t_str.endswith("._softmax_backward_data.default")
                or node.target is torch.ops.aten._softmax_backward_data.default
            ):
                if len(node.args) >= 4:
                    dy_arg, y_arg, dim, in_dtype = (
                        node.args[0],
                        node.args[1],
                        node.args[2],
                        node.args[3],
                    )
                    y_sh, y_dt, y_cuda = _node_tensor_meta(y_arg)
                    if (
                        y_cuda
                        and y_sh is not None
                        and y_dt == in_dtype
                        and _torch_enc_name(y_dt, torch) is not None
                        and isinstance(dim, int)
                        and (dim == -1 or dim == len(y_sh) - 1)
                    ):
                        with graph.inserting_after(node):
                            new_node = graph.call_function(
                                torch.ops.laminar.softmax_bwd, (dy_arg, y_arg)
                            )
                        if "val" in node.meta:
                            new_node.meta["val"] = node.meta["val"]
                        node.replace_all_uses_with(new_node)
                        graph.erase_node(node)
                        self.stats["training_ops_lowered"] += 1
                        fused_any = True

        if fused_any:
            graph.lint()
            gm.recompile()
        self._sync_kernel_count()

        try:
            from functorch.compile import make_boxed_func

            return make_boxed_func(gm.forward)
        except Exception:
            return gm.forward

    def __call__(self, gm: Any, example_inputs: list[Any]) -> Any:
        """Autograd-safe ``torch.compile`` backend entry point."""
        import torch

        self.stats["graphs_compiled"] += 1
        cuda_inputs = [
            x for x in example_inputs if isinstance(x, torch.Tensor) and x.is_cuda
        ]
        if not cuda_inputs:
            return gm.forward

        # Rewrite high-level training ops (CrossEntropy, RMSNorm, SDPA, Softmax) before AOT decomposition.
        self._rewrite_high_level_ops(gm, example_inputs)

        # For `backend="laminar-inductor"`, hand off directly to `torch._inductor.compile_fx`
        # after our custom-op rewrite so Inductor owns AOTAutograd decompositions without
        # colliding with nested `aot_autograd` + `compile_fx_inner`.
        if self.inductor_fallback:
            from torch._inductor.compile_fx import compile_fx

            compiled = compile_fx(gm, example_inputs)
            self._sync_kernel_count()
            return compiled

        # Wrap forward + backward graph compilers in PyTorch's AOTAutograd so loss.backward()
        # preserves full autograd gradients while fusing both forward and backward graphs.
        from torch._dynamo.backends.common import aot_autograd

        def _fw(sub_gm: Any, sub_inputs: list[Any]) -> Any:
            return self._compile_aot_sub_graph(sub_gm, sub_inputs, is_backward=False)

        def _bw(sub_gm: Any, sub_inputs: list[Any]) -> Any:
            return self._compile_aot_sub_graph(sub_gm, sub_inputs, is_backward=True)

        compiled = aot_autograd(fw_compiler=_fw, bw_compiler=_bw)(gm, example_inputs)
        self._sync_kernel_count()
        return compiled


_GLOBAL_COMPILER = LaminarTorchCompiler(inductor_fallback=False)
_GLOBAL_INDUCTOR_COMPILER = LaminarTorchCompiler(inductor_fallback=True)


def laminar_backend(gm: Any, example_inputs: list[Any]) -> Any:
    """Autograd-safe ``torch.compile(model, backend=laminar_backend)`` entry point."""
    return _GLOBAL_COMPILER(gm, example_inputs)


def laminar_inductor_backend(gm: Any, example_inputs: list[Any]) -> Any:
    """Hybrid ``torch.compile(model, backend=laminar_inductor_backend)`` with Inductor passthrough."""
    return _GLOBAL_INDUCTOR_COMPILER(gm, example_inputs)


def register_torch_backend(
    name: str = "laminar",
    *,
    register_inductor_hybrid: bool = True,
) -> LaminarTorchCompiler:
    """Register ``backend="laminar"`` (and ``"laminar-inductor"``) in ``torch._dynamo``."""
    try:
        import torch._dynamo as dynamo

        existing = set(dynamo.list_backends(exclude_tags=()))
        if name not in existing:
            dynamo.register_backend(compiler_fn=_GLOBAL_COMPILER, name=name)
        if register_inductor_hybrid and "laminar-inductor" not in existing:
            dynamo.register_backend(
                compiler_fn=_GLOBAL_INDUCTOR_COMPILER, name="laminar-inductor"
            )
    except Exception:
        pass
    return _GLOBAL_COMPILER
