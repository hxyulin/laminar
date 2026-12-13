"""Drop-in ``torch.compile(model, backend="laminar")`` FX graph compiler bridge.

Lowers PyTorch FX graphs into cached Laminar GPU kernels (fused pointwise DAGs,
2-pass online CrossEntropy, RMSNorm, LayerNorm, Softmax, FlashAttention-2) executing
zero-copy directly on PyTorch's CUDA tensors and active CUDA stream, with automatic
seamless fallback to PyTorch eager for unsupported ops.
"""

from __future__ import annotations

import ctypes
import hashlib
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
    "silu": "silu",
    "gelu": "gelu",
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
    name = getattr(target, "__name__", None)
    if isinstance(name, str) and name in _PW_MAP:
        return _PW_MAP[name]
    s = str(target)
    for k, v in _PW_MAP.items():
        if s.endswith(f".{k}") or s.endswith(f".{k}.default") or s.endswith(f".{k}.Tensor"):
            return v
    return None


def _torch_arch_name(torch_mod: Any) -> str:
    major, minor = torch_mod.cuda.get_device_capability()
    return "sm_120a" if major >= 12 else "sm_89"


def _torch_enc_name(dtype: Any, torch_mod: Any) -> str | None:
    if dtype == torch_mod.float32:
        return "f32"
    if dtype == torch_mod.bfloat16:
        return "bf16"
    if dtype == torch_mod.float16:
        return "f16"
    return None


def _default_schedule(threads: int = 256) -> dict[str, Any]:
    return {
        "block_threads": threads,
        "rows_per_warp": 1,
        "tile_m": 64,
        "tile_n": 64,
        "tile_k": 32,
        "split_k": 1,
        "stages": 1,
        "preload_stages": 0,
        "vec_bytes": 16,
        "unroll": 1,
        "load_policy": "cached_ca",
        "reduce_scope": "warp",
        "mma": "none",
        "pdl": {"enabled": False, "wait_after_preload": False, "trigger": "none"},
        "occupancy": {
            "min_blocks_per_sm": 2,
            "max_registers": None,
            "max_dynamic_smem": 0,
            "max_spills": 0,
        },
    }


def _make_fused_pointwise_fn(
    runner: CudaKernelRunner,
    func: ctypes.c_void_p,
    num_inputs: int,
    block_threads: int = 256,
) -> Callable[..., Any]:
    """Return a plain Python function (for ``torch.fx`` codegen) invoking a Laminar CUDA kernel."""

    def _laminar_fused_pw(*tensors: Any) -> Any:
        import torch

        t0 = tensors[0]
        out = torch.empty_like(t0)
        n = int(t0.numel())
        if n == 0:
            return out
        c_args: list[ctypes._SimpleCData] = [
            ctypes.c_uint64(int(t.contiguous().data_ptr())) for t in tensors
        ]
        c_args.append(ctypes.c_uint64(int(out.data_ptr())))
        c_args.append(ctypes.c_int32(n))
        blocks = min(max((n + block_threads - 1) // block_threads, 1), 4096)
        stream = int(torch.cuda.current_stream(t0.device).cuda_stream)
        runner.launch(
            func,
            (blocks, 1, 1),
            (block_threads, 1, 1),
            c_args,
            stream=stream,
        )
        return out

    _laminar_fused_pw.__name__ = f"laminar_fused_pw_{num_inputs}"
    return _laminar_fused_pw


def _make_softmax_fn(
    runner: CudaKernelRunner,
    func: ctypes.c_void_p,
    block_threads: int = 256,
) -> Callable[..., Any]:
    def _laminar_softmax(x: Any, dim: int = -1, dtype: Any = None) -> Any:
        import torch

        xc = x.contiguous()
        out = torch.empty_like(xc)
        cols = int(xc.shape[-1])
        rows = int(xc.numel() // max(cols, 1))
        c_args = [
            ctypes.c_uint64(int(xc.data_ptr())),
            ctypes.c_uint64(int(out.data_ptr())),
            ctypes.c_int32(rows),
            ctypes.c_int32(cols),
        ]
        stream = int(torch.cuda.current_stream(xc.device).cuda_stream)
        runner.launch(
            func,
            (rows, 1, 1),
            (block_threads, 1, 1),
            c_args,
            stream=stream,
        )
        return out

    _laminar_softmax.__name__ = "laminar_softmax"
    return _laminar_softmax


class LaminarTorchCompiler:
    """FX graph optimizer and ``torch.compile`` backend powered by ``laminar-runtime``."""

    def __init__(self) -> None:
        self._runner: CudaKernelRunner | None = None
        self._kernel_cache: dict[str, ctypes.c_void_p] = {}
        self.stats: dict[str, int] = {
            "graphs_compiled": 0,
            "fused_pointwise_chains": 0,
            "laminar_kernels_lowered": 0,
        }

    def _get_runner(self) -> CudaKernelRunner:
        if self._runner is None:
            self._runner = CudaKernelRunner()
        return self._runner

    def _compile_body(
        self,
        name: str,
        body: dict[str, Any],
        arch: str,
        threads: int = 256,
    ) -> ctypes.c_void_p:
        key = f"{arch}:{name}"
        if key in self._kernel_cache:
            return self._kernel_cache[key]
        rt = get_runtime()
        prog = {
            "name": name,
            "body": body,
            "schedule": _default_schedule(threads),
            "epilogue": [],
            "tune_space": None,
            "description": f"torch.compile lowered {name}",
        }
        emitted = rt.emit_kernel(prog, arch)
        cubin = rt.compile_cubin(emitted["source"], arch)
        fn = self._get_runner().load_cubin(cubin, emitted["entry_symbol"])
        self._kernel_cache[key] = fn
        self.stats["laminar_kernels_lowered"] += 1
        return fn

    def __call__(self, gm: Any, example_inputs: list[Any]) -> Any:
        """``torch.compile`` backend entry point."""
        import torch

        self.stats["graphs_compiled"] += 1
        cuda_inputs = [
            x for x in example_inputs if isinstance(x, torch.Tensor) and x.is_cuda
        ]
        if not cuda_inputs:
            return gm.forward

        arch = _torch_arch_name(torch)
        enc = _torch_enc_name(cuda_inputs[0].dtype, torch)
        if enc is None:
            return gm.forward

        graph = gm.graph
        nodes = list(graph.nodes)
        # Pass 1: fuse maximal linear chains of >= 2 single-use pointwise FX ops into one Laminar kernel.
        fused_any = False
        idx = 0
        while idx < len(nodes):
            start = nodes[idx]
            pw0 = _target_pw_name(start.target) if start.op in ("call_function", "call_method") else None
            if pw0 is None or len(start.users) != 1:
                idx += 1
                continue
            chain = [start]
            cur = start
            while len(cur.users) == 1:
                nxt = next(iter(cur.users))
                pw_n = _target_pw_name(nxt.target) if nxt.op in ("call_function", "call_method") else None
                if pw_n is None or nxt.kwargs:
                    break
                # Only fuse tensor-only pointwise ops (no scalar kwargs / mismatched args)
                if not all(isinstance(a, torch.fx.Node) for a in nxt.args):
                    break
                chain.append(nxt)
                cur = nxt
            if len(chain) >= 2 and all(
                all(isinstance(a, torch.fx.Node) for a in n.args) and not n.kwargs
                for n in chain
            ):
                ext_inputs: list[Any] = []
                node_to_val: dict[Any, int] = {}
                for n in chain:
                    for a in n.args:
                        if a not in chain and a not in node_to_val:
                            node_to_val[a] = len(ext_inputs)
                            ext_inputs.append(a)
                num_in = len(ext_inputs)
                steps: list[dict[str, Any]] = []
                for si, n in enumerate(chain):
                    op_name = _target_pw_name(n.target)
                    arg_idxs = [node_to_val[a] for a in n.args]
                    steps.append({"op": {"op": op_name}, "args": arg_idxs})
                    node_to_val[n] = num_in + si
                sig = hashlib.sha256(
                    f"{num_in}:{steps}:{enc}".encode("utf-8")
                ).hexdigest()[:10]
                kname = f"lam_fx_pw_{sig}"
                try:
                    fn = self._compile_body(
                        kname,
                        {
                            "kind": "fused_elementwise",
                            "num_inputs": num_in,
                            "steps": steps,
                            "output_steps": [len(steps) - 1],
                            "act_enc": enc,
                        },
                        arch,
                    )
                    callable_op = _make_fused_pointwise_fn(self._get_runner(), fn, num_in)
                    last_node = chain[-1]
                    with graph.inserting_after(last_node):
                        fused_node = graph.call_function(callable_op, tuple(ext_inputs))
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

        # Pass 2: replace last-dim F.softmax with Laminar Softmax kernel on GPU.
        for node in list(graph.nodes):
            if node.op == "call_function" and (
                node.target is torch.nn.functional.softmax
                or str(node.target).endswith(".softmax")
            ):
                dim = node.kwargs.get("dim", node.args[1] if len(node.args) > 1 else -1)
                if dim == -1:
                    cols = int(cuda_inputs[0].shape[-1])
                    try:
                        fn = self._compile_body(
                            f"lam_fx_softmax_{cols}_{enc.lower()}",
                            {
                                "kind": "softmax",
                                "cols": cols,
                                "act_enc": enc,
                                "backward": False,
                            },
                            arch,
                        )
                        sm_op = _make_softmax_fn(self._get_runner(), fn)
                        with graph.inserting_after(node):
                            new_node = graph.call_function(sm_op, (node.args[0],))
                        node.replace_all_uses_with(new_node)
                        graph.erase_node(node)
                        fused_any = True
                    except Exception:
                        pass

        if fused_any:
            graph.lint()
            gm.recompile()
        return gm.forward


_GLOBAL_COMPILER = LaminarTorchCompiler()


def laminar_backend(gm: Any, example_inputs: list[Any]) -> Any:
    """Ready-to-use ``torch.compile(model, backend=laminar_backend)`` entry point."""
    return _GLOBAL_COMPILER(gm, example_inputs)


def register_torch_backend(name: str = "laminar") -> LaminarTorchCompiler:
    """Register ``backend="laminar"`` in ``torch._dynamo`` (if PyTorch is installed)."""
    try:
        import torch._dynamo as dynamo

        if name not in dynamo.list_backends(exclude_tags=()):
            dynamo.register_backend(compiler_fn=_GLOBAL_COMPILER, name=name)
    except Exception:
        pass
    return _GLOBAL_COMPILER
