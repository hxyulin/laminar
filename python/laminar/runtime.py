"""In-process ctypes binding to ``liblaminar_runtime`` + CUDA Driver API launcher +
``@custom_op`` extensibility registry.

Eliminates subprocess startup overhead for kernel emission, graph compilation, CPU
evaluation, persistent `.cubin` caching, and direct zero-copy GPU kernel launches on
raw CUDA device pointers (e.g. ``torch.Tensor.data_ptr()`` or DLPack buffers).
"""

from __future__ import annotations

import ctypes
import dataclasses
import json
import os
import sys
from pathlib import Path
from typing import Any, Callable, Mapping


def find_runtime_lib(explicit: str | Path | None = None) -> Path:
    """Locate ``liblaminar_runtime.{dylib,so}`` (explicit arg, env var, or repo target)."""
    if explicit is not None:
        p = Path(explicit)
        if p.is_file():
            return p
        raise FileNotFoundError(f"laminar_runtime library not found at {p}")
    env_lib = os.environ.get("LAMINAR_RUNTIME_LIB")
    if env_lib:
        p = Path(env_lib)
        if p.is_file():
            return p
    ext = "dylib" if sys.platform == "darwin" else "so"
    repo_root = Path(__file__).resolve().parents[2]
    for rel in (
        f"target/release/liblaminar_runtime.{ext}",
        f"target/debug/liblaminar_runtime.{ext}",
    ):
        cand = repo_root / rel
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        f"could not find liblaminar_runtime.{ext}; build with `cargo build --release -p laminar-runtime`"
    )


class _RuntimeLibrary:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.lib = ctypes.CDLL(str(path))

        self.lib.laminar_rt_free_string.argtypes = [ctypes.c_void_p]
        self.lib.laminar_rt_free_string.restype = None

        self.lib.laminar_rt_capabilities.argtypes = []
        self.lib.laminar_rt_capabilities.restype = ctypes.c_void_p

        self.lib.laminar_rt_emit_kernel_json.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
        self.lib.laminar_rt_emit_kernel_json.restype = ctypes.c_void_p

        self.lib.laminar_rt_eval_graph_json.argtypes = [ctypes.c_char_p]
        self.lib.laminar_rt_eval_graph_json.restype = ctypes.c_void_p

        self.lib.laminar_rt_compile_graph_json.argtypes = [ctypes.c_char_p]
        self.lib.laminar_rt_compile_graph_json.restype = ctypes.c_void_p

        self.lib.laminar_rt_cuda_compile_cubin.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
        self.lib.laminar_rt_cuda_compile_cubin.restype = ctypes.c_void_p

    def _take_json(self, ptr: int | None) -> dict[str, Any]:
        if not ptr:
            raise RuntimeError("laminar-runtime returned null pointer")
        try:
            raw = ctypes.cast(ptr, ctypes.c_char_p).value
            data = json.loads((raw or b"{}").decode("utf-8"))
        finally:
            self.lib.laminar_rt_free_string(ptr)
        if isinstance(data, dict) and "error" in data:
            raise RuntimeError(f"laminar-runtime error: {data['error']}")
        return data

    def capabilities(self) -> dict[str, Any]:
        return self._take_json(self.lib.laminar_rt_capabilities())

    def emit_kernel(self, program: Mapping[str, Any], arch: str) -> dict[str, Any]:
        p_bytes = json.dumps(program).encode("utf-8")
        a_bytes = arch.encode("utf-8")
        return self._take_json(self.lib.laminar_rt_emit_kernel_json(p_bytes, a_bytes))

    def eval_graph(self, req: Mapping[str, Any]) -> dict[str, Any]:
        return self._take_json(
            self.lib.laminar_rt_eval_graph_json(json.dumps(req).encode("utf-8"))
        )

    def compile_graph(self, req: Mapping[str, Any]) -> dict[str, Any]:
        return self._take_json(
            self.lib.laminar_rt_compile_graph_json(json.dumps(req).encode("utf-8"))
        )

    def compile_cubin(self, source: str, arch: str) -> Path:
        res = self._take_json(
            self.lib.laminar_rt_cuda_compile_cubin(
                source.encode("utf-8"), arch.encode("utf-8")
            )
        )
        return Path(res["cubin_path"])


_CACHED_RT: _RuntimeLibrary | None = None


def get_runtime(explicit: str | Path | None = None) -> _RuntimeLibrary:
    """Return the process-wide cached ``liblaminar_runtime`` handle."""
    global _CACHED_RT
    if explicit is not None:
        return _RuntimeLibrary(find_runtime_lib(explicit))
    if _CACHED_RT is None:
        _CACHED_RT = _RuntimeLibrary(find_runtime_lib())
    return _CACHED_RT


def capabilities() -> dict[str, Any]:
    """Query detected accelerator, NCCL, and kernel-cache capabilities in-process."""
    return get_runtime().capabilities()


class _CUlaunchAttribute(ctypes.Structure):
    _fields_ = [
        ("id", ctypes.c_uint32),
        ("pad", ctypes.c_uint32),
        ("value", ctypes.c_uint8 * 64),
    ]


class _CUlaunchConfig(ctypes.Structure):
    _fields_ = [
        ("gridDimX", ctypes.c_uint32),
        ("gridDimY", ctypes.c_uint32),
        ("gridDimZ", ctypes.c_uint32),
        ("blockDimX", ctypes.c_uint32),
        ("blockDimY", ctypes.c_uint32),
        ("blockDimZ", ctypes.c_uint32),
        ("sharedMemBytes", ctypes.c_uint32),
        ("hStream", ctypes.c_void_p),
        ("attrs", ctypes.POINTER(_CUlaunchAttribute)),
        ("numAttrs", ctypes.c_uint32),
    ]


_CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION = 4
_CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION = 6


class CudaKernelRunner:
    """Zero-copy CUDA Driver API launcher for cached Laminar ``.cubin`` kernels.

    Launches directly on raw ``CUdeviceptr`` pointers (such as ``torch.Tensor.data_ptr()``)
    and any active CUDA stream (such as ``torch.cuda.current_stream().cuda_stream``).
    """

    def __init__(self) -> None:
        self._cu = ctypes.CDLL("libcuda.so.1")
        self._cu.cuInit.argtypes = [ctypes.c_uint]
        self._cu.cuInit.restype = ctypes.c_int
        self._cu.cuModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
        self._cu.cuModuleLoadData.restype = ctypes.c_int
        self._cu.cuModuleGetFunction.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
            ctypes.c_char_p,
        ]
        self._cu.cuModuleGetFunction.restype = ctypes.c_int
        self._cu.cuFuncSetAttribute.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
        ]
        self._cu.cuFuncSetAttribute.restype = ctypes.c_int
        self._cu.cuLaunchKernel.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
        ]
        self._cu.cuLaunchKernel.restype = ctypes.c_int
        self._has_launch_ex = hasattr(self._cu, "cuLaunchKernelEx")
        if self._has_launch_ex:
            self._cu.cuLaunchKernelEx.argtypes = [
                ctypes.POINTER(_CUlaunchConfig),
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.c_void_p,
            ]
            self._cu.cuLaunchKernelEx.restype = ctypes.c_int
        self._modules: dict[str, ctypes.c_void_p] = {}
        self._funcs: dict[tuple[str, str], ctypes.c_void_p] = {}
        self._max_smem: dict[int, int] = {}

    def load_cubin(self, cubin_path: str | Path, symbol: str) -> ctypes.c_void_p:
        key = (str(cubin_path), symbol)
        if key in self._funcs:
            return self._funcs[key]
        mod = self._modules.get(str(cubin_path))
        if mod is None:
            data = Path(cubin_path).read_bytes()
            buf = ctypes.create_string_buffer(data, len(data))
            mod = ctypes.c_void_p()
            rc = self._cu.cuModuleLoadData(ctypes.byref(mod), ctypes.cast(buf, ctypes.c_void_p))
            if rc != 0:
                raise RuntimeError(f"cuModuleLoadData({cubin_path}) failed: CUresult={rc}")
            self._modules[str(cubin_path)] = mod
        fn = ctypes.c_void_p()
        rc = self._cu.cuModuleGetFunction(ctypes.byref(fn), mod, symbol.encode("utf-8"))
        if rc != 0:
            raise RuntimeError(f"cuModuleGetFunction({symbol}) failed: CUresult={rc}")
        self._funcs[key] = fn
        return fn

    def set_max_dynamic_smem(self, func: ctypes.c_void_p, smem_bytes: int) -> None:
        """Raise ``CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES`` for kernels needing >48 KiB SMEM."""
        key = int(func.value or 0)
        if smem_bytes <= self._max_smem.get(key, 49_152):
            return
        # CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8
        rc = self._cu.cuFuncSetAttribute(func, 8, int(smem_bytes))
        if rc != 0:
            raise RuntimeError(f"cuFuncSetAttribute(MAX_DYNAMIC_SMEM={smem_bytes}) failed: CUresult={rc}")
        self._max_smem[key] = int(smem_bytes)

    def launch(
        self,
        func: ctypes.c_void_p,
        grid: tuple[int, int, int],
        block: tuple[int, int, int],
        args: list[ctypes._SimpleCData],
        *,
        smem_bytes: int = 0,
        stream: int = 0,
        pdl: bool = False,
        cluster_dim: tuple[int, int, int] | None = None,
    ) -> None:
        if smem_bytes > 49_152:
            self.set_max_dynamic_smem(func, smem_bytes)
        arr = (ctypes.c_void_p * len(args))(*[ctypes.addressof(a) for a in args])
        if (pdl or cluster_dim is not None) and self._has_launch_ex:
            cfg = _CUlaunchConfig()
            cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = (
                int(grid[0]),
                int(grid[1]),
                int(grid[2]),
            )
            cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = (
                int(block[0]),
                int(block[1]),
                int(block[2]),
            )
            cfg.sharedMemBytes = int(smem_bytes)
            cfg.hStream = ctypes.c_void_p(int(stream))
            attrs: list[_CUlaunchAttribute] = []
            if pdl:
                attr = _CUlaunchAttribute()
                attr.id = _CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
                attr.value[0] = 1
                attrs.append(attr)
            if cluster_dim is not None:
                attr = _CUlaunchAttribute()
                attr.id = _CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
                c_dims = (ctypes.c_uint32 * 3)(
                    int(cluster_dim[0]), int(cluster_dim[1]), int(cluster_dim[2])
                )
                ctypes.memmove(attr.value, c_dims, 12)
                attrs.append(attr)
            attr_arr = (_CUlaunchAttribute * len(attrs))(*attrs)
            cfg.attrs = attr_arr
            cfg.numAttrs = len(attrs)
            rc = self._cu.cuLaunchKernelEx(ctypes.byref(cfg), func, arr, None)
            if rc != 0:
                raise RuntimeError(f"cuLaunchKernelEx failed: CUresult={rc}")
            return
        rc = self._cu.cuLaunchKernel(
            func,
            int(grid[0]),
            int(grid[1]),
            int(grid[2]),
            int(block[0]),
            int(block[1]),
            int(block[2]),
            int(smem_bytes),
            ctypes.c_void_p(int(stream)),
            arr,
            None,
        )
        if rc != 0:
            raise RuntimeError(f"cuLaunchKernel failed: CUresult={rc}")


@dataclasses.dataclass
class CustomOpRegistration:
    """Metadata for a user-registered ``@laminar.custom_op`` operator."""

    name: str
    fn: Callable[..., Any]
    vjp_op: str | None = None
    cuda_source: str | None = None
    metal_source: str | None = None


_CUSTOM_OPS: dict[str, CustomOpRegistration] = {}


def custom_op(
    name: str,
    *,
    vjp_op: str | None = None,
    cuda_source: str | None = None,
    metal_source: str | None = None,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Register a custom Laminar operator with optional reverse-mode VJP and backend source."""

    def _decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        _CUSTOM_OPS[name] = CustomOpRegistration(
            name=name,
            fn=fn,
            vjp_op=vjp_op,
            cuda_source=cuda_source,
            metal_source=metal_source,
        )
        return fn

    return _decorator


def get_custom_op(name: str) -> CustomOpRegistration | None:
    """Look up a previously registered ``@laminar.custom_op``."""
    return _CUSTOM_OPS.get(name)


def list_custom_ops() -> list[str]:
    """Return sorted names of all registered custom operators."""
    return sorted(_CUSTOM_OPS.keys())
