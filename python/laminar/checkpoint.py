"""Zero-dependency pure-Python `.safetensors` checkpoint reader and writer.

Supports standard Hugging Face Safetensors binary format for weights, gradients,
and optimizer states using only Python's standard library (`struct`, `json`), with
seamless acceptance of Python lists, ``array.array``, NumPy arrays, or PyTorch tensors.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any, Mapping

_DTYPE_TO_FMT = {
    "F32": ("f", 4),
    "U32": ("I", 4),
    "I32": ("i", 4),
    "U64": ("Q", 8),
    "BF16": ("H", 2),
    "F16": ("H", 2),
    "F8_E4M3": ("B", 1),
}


def _f32_to_bf16_u16(v: float) -> int:
    bits = struct.unpack("<I", struct.pack("<f", float(v)))[0]
    if (bits & 0x7FFF_FFFF) > 0x7F80_0000:
        return ((bits >> 16) | 0x0040) & 0xFFFF
    lsb = (bits >> 16) & 1
    return ((bits + 0x7FFF + lsb) >> 16) & 0xFFFF


def _bf16_u16_to_f32(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", (bits & 0xFFFF) << 16))[0]


def _flatten_and_shape(obj: Any) -> tuple[list[Any], list[int]]:
    if hasattr(obj, "detach") and hasattr(obj, "cpu"):
        t = obj.detach().cpu().contiguous()
        shape = [int(d) for d in t.shape]
        return list(t.reshape(-1).tolist()), shape
    if hasattr(obj, "shape") and hasattr(obj, "reshape") and hasattr(obj, "tolist"):
        shape = [int(d) for d in obj.shape]
        return list(obj.reshape(-1).tolist()), shape
    if isinstance(obj, (list, tuple)):
        if not obj:
            return [], [0]
        if isinstance(obj[0], (list, tuple)):
            flat: list[Any] = []
            sub_shape: list[int] | None = None
            for item in obj:
                sub_flat, s = _flatten_and_shape(item)
                if sub_shape is None:
                    sub_shape = s
                flat.extend(sub_flat)
            return flat, [len(obj), *(sub_shape or [])]
        return list(obj), [len(obj)]
    return [obj], [1]


def save_safetensors(
    path: str | Path,
    tensors: Mapping[str, Any],
    *,
    metadata: Mapping[str, str] | None = None,
    dtypes: Mapping[str, str] | None = None,
) -> Path:
    """Save named tensors and optional string metadata to a `.safetensors` file."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}

    chunks: list[bytes] = []
    offset = 0
    for name in sorted(tensors.keys()):
        raw_val = tensors[name]
        dtype = (dtypes or {}).get(name, "F32").upper()
        if dtype not in _DTYPE_TO_FMT:
            raise ValueError(f"unsupported safetensors dtype {dtype!r}")
        if isinstance(raw_val, dict) and "bytes" in raw_val and "shape" in raw_val:
            payload = bytes(raw_val["bytes"])
            shape = [int(d) for d in raw_val["shape"]]
            dtype = str(raw_val.get("dtype", dtype)).upper()
        else:
            flat, shape = _flatten_and_shape(raw_val)
            if dtype == "BF16":
                u16s = [_f32_to_bf16_u16(float(v)) for v in flat]
                payload = struct.pack(f"<{len(u16s)}H", *u16s) if u16s else b""
            else:
                fmt, _ = _DTYPE_TO_FMT[dtype]
                cast_vals = [float(v) if fmt == "f" else int(v) for v in flat]
                payload = struct.pack(f"<{len(cast_vals)}{fmt}", *cast_vals) if cast_vals else b""
        start = offset
        end = start + len(payload)
        offset = end
        header[name] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [start, end],
        }
        chunks.append(payload)

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with out_path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(header_bytes)))
        fh.write(header_bytes)
        for chunk in chunks:
            fh.write(chunk)
    return out_path


def load_safetensors(path: str | Path) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    """Load a `.safetensors` file, returning ``(tensors_dict, metadata_dict)``.

    Each tensor entry is ``{"dtype": str, "shape": list[int], "data": list[float|int]}``.
    """
    raw = Path(path).read_bytes()
    if len(raw) < 8:
        raise ValueError("safetensors file shorter than 8-byte header")
    header_len = struct.unpack("<Q", raw[:8])[0]
    header = json.loads(raw[8 : 8 + header_len].decode("utf-8"))
    payload = raw[8 + header_len :]
    metadata: dict[str, str] = {}
    tensors: dict[str, dict[str, Any]] = {}

    for key, info in header.items():
        if key == "__metadata__":
            metadata = {str(k): str(v) for k, v in info.items()}
            continue
        dtype = str(info["dtype"]).upper()
        shape = [int(d) for d in info["shape"]]
        start, end = int(info["data_offsets"][0]), int(info["data_offsets"][1])
        buf = payload[start:end]
        if dtype == "BF16":
            count = len(buf) // 2
            vals: list[Any] = [
                _bf16_u16_to_f32(u) for u in struct.unpack(f"<{count}H", buf)
            ] if count else []
        elif dtype in _DTYPE_TO_FMT:
            fmt, item_sz = _DTYPE_TO_FMT[dtype]
            count = len(buf) // item_sz
            vals = list(struct.unpack(f"<{count}{fmt}", buf)) if count else []
        else:
            vals = list(buf)
        tensors[key] = {"dtype": dtype, "shape": shape, "data": vals}

    return tensors, metadata
