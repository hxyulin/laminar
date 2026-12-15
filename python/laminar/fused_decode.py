"""Generic high-MBU Blackwell/Ada fused Transformer decode kernels for Laminar.

Provides a shape- and feature-parameterized, 100% CUDA-Graph-capturable, zero-spill
decode engine compiled and cached via ``laminar-runtime`` and launched through
``CudaKernelRunner`` with Blackwell Programmatic Dependent Launch (PDL) and L2
evict-first weight streaming:

- **Arbitrary Transformer dimensions**: ``n_embd`` (multiple of 256), ``mlp_hidden``
  (multiple of 256), ``n_layer``, ``n_head`` / ``n_kv_head`` (MHA or any GQA ratio),
  ``head_dim`` (64 or 128), ``vocab_size``, ``seq_len``, and ``rms_eps``.
- **Optional block features (compile-time specialized)**:
  - MLP activations: ``relu2``, ``silu``, ``gelu``, or ``none``
  - Per-head QK-RMSNorm after half-split GPT-NeoX RoPE (``has_qk_norm``)
  - Per-head ``2 * sigmoid`` attention output gate (``has_attn_gate``)
  - Layer-0 value-residual mixing before KV write (``has_value_residual``)
  - Per-layer residual branch scales (``alpha_attn``, ``alpha_mlp``) and
    next-layer ``x0`` skip interpolation (``lam_r_next * x + lam_0_next * x0``)
- **Weight precisions**:
  - ``bf16``: hoisted early-PDL GEMVs (``B=1``) + 2-stage double-buffered Split-K
    BF16 Tensor Core GEMM (``B>=2``)
  - ``mxfp8``: 1x32 OCP E4M3 + UE8M0 weight-only decode
  - ``nvfp4``: 1x16 E2M1 (Blackwell ``cvt.rn.f16x2.e2m1x2`` with ``sm_89`` fallback) +
    FP8 E4M3 + per-row F32 outer scale, with native FP16 Tensor Core MMA for ``B>=2``
- **Zero standalone RMSNorm launches**: striped cache-line-separated ``sum_sq``
  propagation with late parallel 8-lane ``inv_rms`` reduction inside every consumer GEMV
  and cached ``s_inv_rms[BM]`` in batched Tensor Core GEMMs.
"""

from __future__ import annotations

import ctypes
import math
import weakref
from dataclasses import dataclass
from typing import Any, Sequence

from .runtime import CudaKernelRunner, get_runtime

# 8 cache-line-separated L2 banks per (slot, b) -> zero atomicAdd contention
_SQ_STRIDE_F32 = 32  # 128 bytes between buckets
_SQ_BUCKETS = 8
_SQ_PER_ROW_F32 = _SQ_BUCKETS * _SQ_STRIDE_F32  # 256 floats = 1 KiB per (slot, b)

_MLP_ACT_IDS: dict[str, int] = {
    "none": 0,
    "relu2": 1,
    "silu": 2,
    "gelu": 3,
}


@dataclass(frozen=True)
class FusedDecodeConfig:
    """Architecture specification for compile-time-specialized Laminar fused decode."""

    n_layer: int
    n_embd: int
    n_head: int
    n_kv_head: int
    head_dim: int
    mlp_hidden: int
    vocab_size: int
    seq_len: int
    rms_eps: float = 1e-6
    mlp_act: str = "relu2"
    has_attn_gate: bool = False
    has_qk_norm: bool = False
    has_value_residual: bool = False
    logit_scale: float = 1.0

    def __post_init__(self) -> None:
        if self.n_layer <= 0:
            raise ValueError(f"n_layer must be > 0, got {self.n_layer}")
        if self.n_embd <= 0 or self.n_embd % 256 != 0:
            raise ValueError(f"n_embd must be a positive multiple of 256, got {self.n_embd}")
        if self.mlp_hidden <= 0 or self.mlp_hidden % 256 != 0:
            raise ValueError(f"mlp_hidden must be a positive multiple of 256, got {self.mlp_hidden}")
        if self.head_dim not in (64, 128):
            raise ValueError(f"head_dim must be 64 or 128, got {self.head_dim}")
        if self.n_head <= 0 or self.n_kv_head <= 0 or self.n_head % self.n_kv_head != 0:
            raise ValueError(
                f"n_head ({self.n_head}) must be a positive multiple of n_kv_head ({self.n_kv_head})"
            )
        if self.n_head * self.head_dim != self.n_embd:
            raise ValueError(
                f"n_head * head_dim ({self.n_head} * {self.head_dim}) must equal n_embd ({self.n_embd})"
            )
        if self.mlp_act not in _MLP_ACT_IDS:
            raise ValueError(f"Unsupported mlp_act {self.mlp_act!r}; expected one of {sorted(_MLP_ACT_IDS)}")

    @property
    def gqa_ratio(self) -> int:
        return self.n_head // self.n_kv_head

    @property
    def q_dim(self) -> int:
        return self.n_head * self.head_dim

    @property
    def kv_dim(self) -> int:
        return self.n_kv_head * self.head_dim

    @property
    def qkv_dim(self) -> int:
        return self.q_dim + 2 * self.kv_dim

    @property
    def qkv_gate_dim(self) -> int:
        return self.qkv_dim + (self.n_head if self.has_attn_gate else 0)

    @property
    def sq_slots(self) -> int:
        return 2 * self.n_layer + 1

    def kernel_signature(self) -> tuple[Any, ...]:
        """Cache key covering all compile-time kernel parameters."""
        return (
            self.n_layer,
            self.n_embd,
            self.n_head,
            self.n_kv_head,
            self.head_dim,
            self.mlp_hidden,
            self.rms_eps,
            self.mlp_act,
            self.has_attn_gate,
            self.has_qk_norm,
            self.has_value_residual,
        )


def _pick_wo_rows(n_embd: int, lanes_per_row: int, target_ctas: int, max_threads: int) -> int:
    """Pick rows/CTA for single-wave co-scheduled attention output projection."""
    row_align = max(1, 32 // lanes_per_row)  # keeps CTA threads a multiple of 32
    max_rows = max(row_align, max_threads // lanes_per_row)
    ideal = max(row_align, (n_embd + target_ctas - 1) // target_ctas)
    # Prefer an exact divisor of n_embd near ideal; otherwise round up to row_align
    candidates = [r for r in range(row_align, max_rows + 1, row_align) if n_embd % r == 0]
    if candidates:
        return min(candidates, key=lambda r: (abs(r - ideal), -r))
    rounded = ((ideal + row_align - 1) // row_align) * row_align
    return min(max_rows, rounded)


def _pick_split_k(n_out: int, k_in: int, gy: int) -> int:
    """Choose Split-K in {1, 2, 4, 8} balancing SM occupancy and 2-stage pipeline depth."""
    n_tiles = (n_out + 31) // 32
    k_tiles = max(1, k_in // 64)
    base_ctas = n_tiles * gy
    best = 1
    for sk in (1, 2, 4, 8):
        if sk > 1 and (k_tiles // sk) < 5:
            break
        best = sk
        if base_ctas * sk >= 220:
            break
    return best


def _derive_layout(cfg: FusedDecodeConfig) -> dict[str, int]:
    """Derive exact compile-time tile, thread, and preload constants from ``cfg``."""
    d = cfg.n_embd
    mlp = cfg.mlp_hidden
    d_u4 = d // 8
    embed_warps = min(d_u4 // 32, 8)
    embed_threads = embed_warps * 32

    d_bf16_steps = d_u4 // 32
    d_bf16_hoist = min(d_bf16_steps, 6)
    wo_rows_bf16 = _pick_wo_rows(d, 32, target_ctas=128, max_threads=512)
    wo_threads_bf16 = wo_rows_bf16 * 32

    mlp_u4 = mlp // 8
    mlp_bf16_threads = 128 if (mlp_u4 % 128 == 0) else (64 if (mlp_u4 % 64 == 0) else 32)
    mlp_bf16_warps = mlp_bf16_threads // 32
    mlp_bf16_steps = mlp_u4 // mlp_bf16_threads
    mlp_bf16_hoist = min(mlp_bf16_steps, 5)

    d_mx_u4 = d // 16
    d_mx_sc = d // 32
    d_mx_steps = d_mx_u4 // 16
    d_mx_hoist = min(d_mx_steps, 5)
    wo_rows_mx = _pick_wo_rows(d, 16, target_ctas=128, max_threads=256)
    wo_threads_mx = wo_rows_mx * 16

    mlp_mx_u4 = mlp // 16
    mlp_mx_sc = mlp // 32
    mlp_mx_tpr = 64 if (mlp_mx_u4 % 64 == 0) else (32 if (mlp_mx_u4 % 32 == 0) else 16)
    mlp_mx_rows = 128 // mlp_mx_tpr
    mlp_mx_steps = mlp_mx_u4 // mlp_mx_tpr
    mlp_mx_hoist = min(mlp_mx_steps, 5)

    d_nv_u4 = d // 32
    d_nv_steps = d_nv_u4 // 8
    d_nv_hoist = min(d_nv_steps, 5)
    wo_rows_nv = _pick_wo_rows(d, 8, target_ctas=80, max_threads=128)
    wo_threads_nv = wo_rows_nv * 8
    wo_warps_nv = wo_threads_nv // 32

    mlp_nv_u4 = mlp // 32
    mlp_nv_tpr = 32 if (mlp_nv_u4 % 32 == 0) else (16 if (mlp_nv_u4 % 16 == 0) else 8)
    mlp_nv_rows = 128 // mlp_nv_tpr
    mlp_nv_steps = mlp_nv_u4 // mlp_nv_tpr
    mlp_nv_hoist = min(mlp_nv_steps, 5)

    return {
        "d_u4": d_u4,
        "embed_warps": embed_warps,
        "embed_threads": embed_threads,
        "d_bf16_steps": d_bf16_steps,
        "d_bf16_hoist": d_bf16_hoist,
        "wo_rows_bf16": wo_rows_bf16,
        "wo_threads_bf16": wo_threads_bf16,
        "mlp_u4": mlp_u4,
        "mlp_bf16_threads": mlp_bf16_threads,
        "mlp_bf16_warps": mlp_bf16_warps,
        "mlp_bf16_steps": mlp_bf16_steps,
        "mlp_bf16_hoist": mlp_bf16_hoist,
        "d_mx_u4": d_mx_u4,
        "d_mx_sc": d_mx_sc,
        "d_mx_steps": d_mx_steps,
        "d_mx_hoist": d_mx_hoist,
        "wo_rows_mx": wo_rows_mx,
        "wo_threads_mx": wo_threads_mx,
        "mlp_mx_u4": mlp_mx_u4,
        "mlp_mx_sc": mlp_mx_sc,
        "mlp_mx_tpr": mlp_mx_tpr,
        "mlp_mx_rows": mlp_mx_rows,
        "mlp_mx_steps": mlp_mx_steps,
        "mlp_mx_hoist": mlp_mx_hoist,
        "d_nv_u4": d_nv_u4,
        "d_nv_steps": d_nv_steps,
        "d_nv_hoist": d_nv_hoist,
        "wo_rows_nv": wo_rows_nv,
        "wo_threads_nv": wo_threads_nv,
        "wo_warps_nv": wo_warps_nv,
        "mlp_nv_u4": mlp_nv_u4,
        "mlp_nv_tpr": mlp_nv_tpr,
        "mlp_nv_rows": mlp_nv_rows,
        "mlp_nv_steps": mlp_nv_steps,
        "mlp_nv_hoist": mlp_nv_hoist,
    }


# ---------------------------------------------------------------------------
# Generic CUDA C++ Kernel Suite Template
# PDL-audited: __restrict__ & __ldg ONLY on ReadOnlyWeight parameters whose
# names follow pdl_audit.py conventions: weight, scales, global_scale,
# k_static (cos_table), v_static (sin_table), gain (v_lam).
# ---------------------------------------------------------------------------

_FUSED_DECODE_CUDA_BODY = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
#define LAM_SM120 1
#else
#define LAM_SM120 0
#endif

static constexpr int kSqBuckets = 8;
static constexpr int kSqStride  = 32;  // 128B cache-line stride between buckets
static constexpr int kSqRowF32  = kSqBuckets * kSqStride; // 256 floats per (slot, b)
static constexpr float kInvD    = 1.0f / static_cast<float>(kNEmbd);
static constexpr float kInvHd   = 1.0f / static_cast<float>(kHeadDim);
static constexpr int kHalfHd    = kHeadDim / 2;

__device__ __forceinline__ uint64_t lam_evict_policy() {
#if LAM_SM120
    uint64_t policy;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
    return policy;
#else
    return 0ull;
#endif
}

__device__ __forceinline__ uint4 lam_ld_evict(const uint4* ptr, uint64_t policy) {
#if LAM_SM120
    uint4 v;
    asm volatile(
        "ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr), "l"(policy)
    );
    return v;
#else
    (void)policy;
    uint4 v;
    asm volatile(
        "ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr)
    );
    return v;
#endif
}

__device__ __forceinline__ uint2 lam_ld_evict_u2(const uint2* ptr, uint64_t policy) {
#if LAM_SM120
    uint2 v;
    asm volatile(
        "ld.global.L1::no_allocate.L2::cache_hint.v2.u32 {%0, %1}, [%2], %3;"
        : "=r"(v.x), "=r"(v.y)
        : "l"(ptr), "l"(policy)
    );
    return v;
#else
    (void)policy;
    uint2 v;
    asm volatile("ld.global.cs.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(ptr));
    return v;
#endif
}

__device__ __forceinline__ void lam_pdl_wait() {
#if LAM_SM120
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void lam_pdl_trigger() {
#if LAM_SM120
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

__device__ __forceinline__ float bf16_lo(uint32_t w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float bf16_hi(uint32_t w) { return __uint_as_float(w & 0xffff0000u); }

__device__ __forceinline__ uint32_t pack_bf16x2_fast(float a, float b) {
    uint32_t ua = __float_as_uint(a) + 0x7fffu;
    uint32_t ub = __float_as_uint(b) + 0x7fffu;
    return (ua >> 16) | (ub & 0xffff0000u);
}

__device__ __forceinline__ float apply_mlp_act(float x) {
    if constexpr (kMlpAct == 1) {
        x = fmaxf(x, 0.0f);
        return x * x;
    } else if constexpr (kMlpAct == 2) {
        return x / (1.0f + __expf(-x));
    } else if constexpr (kMlpAct == 3) {
        return 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    } else {
        return x;
    }
}

// Late parallel 8-lane striped sum_sq reduction (ONLY lanes 0..7, AFTER warp-reduce -> 0 stall on dot!)
__device__ __forceinline__ float load_inv_rms_late_par8(const float* sq_row, int lane_mod8, uint32_t mask8) {
    float v = sq_row[lane_mod8 * kSqStride];
    v += __shfl_xor_sync(mask8, v, 4);
    v += __shfl_xor_sync(mask8, v, 2);
    v += __shfl_xor_sync(mask8, v, 1);
    return rsqrtf(v * kInvD + kRmsEps);
}

__device__ __forceinline__ float dot8_bf16(uint4 wv, uint4 xv) {
    float a0 = bf16_lo(wv.x) * bf16_lo(xv.x);
    float a1 = bf16_hi(wv.x) * bf16_hi(xv.x);
    a0 = fmaf(bf16_lo(wv.y), bf16_lo(xv.y), a0);
    a1 = fmaf(bf16_hi(wv.y), bf16_hi(xv.y), a1);
    a0 = fmaf(bf16_lo(wv.z), bf16_lo(xv.z), a0);
    a1 = fmaf(bf16_hi(wv.z), bf16_hi(xv.z), a1);
    a0 = fmaf(bf16_lo(wv.w), bf16_lo(xv.w), a0);
    a1 = fmaf(bf16_hi(wv.w), bf16_hi(xv.w), a1);
    return a0 + a1;
}

__device__ __forceinline__ float2 e4m3x2_to_f2(uint32_t pair16) {
    uint32_t h2_bits;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2_bits) : "h"(static_cast<uint16_t>(pair16)));
    return __half22float2(*reinterpret_cast<const __half2*>(&h2_bits));
}

__device__ __forceinline__ float ue8m0_to_f32(uint8_t u) {
    return __uint_as_float(static_cast<uint32_t>(u) << 23);
}

__device__ __forceinline__ float dot16_e4m3_bf16(uint4 wv, uint8_t sb, uint4 x0, uint4 x1) {
    float2 p0 = e4m3x2_to_f2(wv.x & 0xffffu), p1 = e4m3x2_to_f2(wv.x >> 16);
    float2 p2 = e4m3x2_to_f2(wv.y & 0xffffu), p3 = e4m3x2_to_f2(wv.y >> 16);
    float2 p4 = e4m3x2_to_f2(wv.z & 0xffffu), p5 = e4m3x2_to_f2(wv.z >> 16);
    float2 p6 = e4m3x2_to_f2(wv.w & 0xffffu), p7 = e4m3x2_to_f2(wv.w >> 16);
    float d0 = fmaf(p0.x, bf16_lo(x0.x), p0.y * bf16_hi(x0.x));
    float d1 = fmaf(p1.x, bf16_lo(x0.y), p1.y * bf16_hi(x0.y));
    d0 = fmaf(p2.x, bf16_lo(x0.z), fmaf(p2.y, bf16_hi(x0.z), d0));
    d1 = fmaf(p3.x, bf16_lo(x0.w), fmaf(p3.y, bf16_hi(x0.w), d1));
    d0 = fmaf(p4.x, bf16_lo(x1.x), fmaf(p4.y, bf16_hi(x1.x), d0));
    d1 = fmaf(p5.x, bf16_lo(x1.y), fmaf(p5.y, bf16_hi(x1.y), d1));
    d0 = fmaf(p6.x, bf16_lo(x1.z), fmaf(p6.y, bf16_hi(x1.z), d0));
    d1 = fmaf(p7.x, bf16_lo(x1.w), fmaf(p7.y, bf16_hi(x1.w), d1));
    return ue8m0_to_f32(sb) * (d0 + d1);
}

__device__ __forceinline__ uint32_t e2m1x2_to_f16x2_sm89(uint32_t byte) {
    const uint32_t select = ((byte & 0x7u) << 4) | ((byte & 0x70u) << 8);
    uint32_t h;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(h) : "r"(0x3e3c3800u), "r"(0x46444240u), "r"(select));
    return h | ((byte & 0x8u) << 12) | ((byte & 0x80u) << 24);
}

__device__ __forceinline__ __half2 dot8_e2m1_h2(uint32_t packed8, __half2 h0, __half2 h1, __half2 h2, __half2 h3) {
    uint32_t a, b, c, d;
#if LAM_SM120
    asm("{ .reg .b8 b0, b1, b2, b3; mov.b32 {b0, b1, b2, b3}, %4; "
        "cvt.rn.f16x2.e2m1x2 %0, b0; cvt.rn.f16x2.e2m1x2 %1, b1; "
        "cvt.rn.f16x2.e2m1x2 %2, b2; cvt.rn.f16x2.e2m1x2 %3, b3; }"
        : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "r"(packed8));
#else
    a = e2m1x2_to_f16x2_sm89(packed8 & 0xffu);
    b = e2m1x2_to_f16x2_sm89((packed8 >> 8) & 0xffu);
    c = e2m1x2_to_f16x2_sm89((packed8 >> 16) & 0xffu);
    d = e2m1x2_to_f16x2_sm89((packed8 >> 24) & 0xffu);
#endif
    __half2 acc = __hmul2(*reinterpret_cast<const __half2*>(&a), h0);
    acc = __hfma2(*reinterpret_cast<const __half2*>(&b), h1, acc);
    acc = __hfma2(*reinterpret_cast<const __half2*>(&c), h2, acc);
    acc = __hfma2(*reinterpret_cast<const __half2*>(&d), h3, acc);
    return acc;
}

__device__ __forceinline__ float dot32_e2m1_h2_vals(
    uint4 wv, uint16_t sp, uint4 a0, uint4 a1, uint4 a2, uint4 a3
) {
    const __half2* h0 = reinterpret_cast<const __half2*>(&a0);
    const __half2* h1 = reinterpret_cast<const __half2*>(&a1);
    const __half2* h2 = reinterpret_cast<const __half2*>(&a2);
    const __half2* h3 = reinterpret_cast<const __half2*>(&a3);
    float2 scf = e4m3x2_to_f2(sp);
    __half2 g0 = __hadd2(dot8_e2m1_h2(wv.x, h0[0], h0[1], h0[2], h0[3]), dot8_e2m1_h2(wv.y, h1[0], h1[1], h1[2], h1[3]));
    __half2 g1 = __hadd2(dot8_e2m1_h2(wv.z, h2[0], h2[1], h2[2], h2[3]), dot8_e2m1_h2(wv.w, h3[0], h3[1], h3[2], h3[3]));
    return fmaf(scf.x, __low2float(g0) + __high2float(g0), scf.y * (__low2float(g1) + __high2float(g1)));
}

__device__ __forceinline__ float dot32_e2m1_h2(uint4 wv, uint16_t sp, const __half2* x_h2, int idx) {
    const uint4* x4 = reinterpret_cast<const uint4*>(x_h2 + idx * 16);
    return dot32_e2m1_h2_vals(wv, sp, x4[0], x4[1], x4[2], x4[3]);
}

// =========================================================================
// 0. Embed + x0 copy + striped sum_sq[0] init + zero sum_sq[1..kSqSlots-1]
// =========================================================================
extern "C" __global__ __launch_bounds__(kEmbedThreads, 4) void lam_decode_embed_rms(
    const uint4* __restrict__ weight, // wte: [V, kDU4] uint4
    const int64_t* tokens,            // [B]
    uint4* x_out,                     // [B, kDU4] uint4 (BF16)
    uint4* x0_out,                    // [B, kDU4] uint4 (BF16)
    __half2* x_h2_out,                // optional [B, kNEmbd/2] half2 (for NVFP4 B=1) or nullptr
    float* sum_sq_buf,                // [kSqSlots, B, kSqRowF32]
    int B,
    int pdl
) {
    if (pdl) lam_pdl_wait();
    if (pdl) lam_pdl_trigger();
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int64_t tok = tokens[b];

    float sq = 0.0f;
    #pragma unroll
    for (int i = tid; i < kDU4; i += kEmbedThreads) {
        uint4 xv = weight[(size_t)tok * kDU4 + i];
        x_out[(size_t)b * kDU4 + i] = xv;
        x0_out[(size_t)b * kDU4 + i] = xv;

        float f0 = bf16_lo(xv.x), f1 = bf16_hi(xv.x);
        float f2 = bf16_lo(xv.y), f3 = bf16_hi(xv.y);
        float f4 = bf16_lo(xv.z), f5 = bf16_hi(xv.z);
        float f6 = bf16_lo(xv.w), f7 = bf16_hi(xv.w);

        if (x_h2_out != nullptr) {
            __half2* dst = x_h2_out + (size_t)b * (kNEmbd / 2) + i * 4;
            dst[0] = __floats2half2_rn(f0, f1);
            dst[1] = __floats2half2_rn(f2, f3);
            dst[2] = __floats2half2_rn(f4, f5);
            dst[3] = __floats2half2_rn(f6, f7);
        }
        sq = fmaf(f0, f0, fmaf(f1, f1, fmaf(f2, f2, fmaf(f3, f3, sq))));
        sq = fmaf(f4, f4, fmaf(f5, f5, fmaf(f6, f6, fmaf(f7, f7, sq))));
    }

    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
    __shared__ float sw[kEmbedWarps];
    if ((tid & 31) == 0) sw[tid >> 5] = sq;

    for (int idx = tid; idx < kSqSlots * kSqBuckets; idx += kEmbedThreads) {
        int sl = idx / kSqBuckets;
        int bk = idx % kSqBuckets;
        sum_sq_buf[((size_t)sl * B + b) * kSqRowF32 + bk * kSqStride] = 0.0f;
    }
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < kEmbedWarps; ++w) tot += sw[w];
        sum_sq_buf[(size_t)b * kSqRowF32] = tot;
    }
}

// =========================================================================
// 1. B=1 BF16 Hoisted Early-PDL GEMVs + Late par8 inv_rms
// =========================================================================
template<int EARLY_TRIG, int APPLY_ACT, int R_CTA>
__device__ __forceinline__ void lam_bf16_d_rms_impl(
    const uint4* __restrict__ weight,
    const uint4* x,
    const float* sq_row,
    __nv_bfloat16* out,
    int M,
    float out_scale,
    int pdl
) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * R_CTA + warp;
    const bool live = row < M;
    const uint64_t pol = lam_evict_policy();
    const uint4* wr = weight + (size_t)(live ? row : 0) * kDU4;

    uint4 w_pre[kDBf16Hoist];
    #pragma unroll
    for (int s = 0; s < kDBf16Hoist; ++s) {
        w_pre[s] = live ? lam_ld_evict(wr + lane + s * 32, pol) : make_uint4(0, 0, 0, 0);
    }

    if (pdl) lam_pdl_wait();
    if constexpr (EARLY_TRIG) { if (pdl) lam_pdl_trigger(); }

    float acc = 0.0f;
    #pragma unroll
    for (int s = 0; s < kDBf16Hoist; ++s) {
        acc += dot8_bf16(w_pre[s], x[lane + s * 32]);
    }
    if constexpr (kDBf16Steps > kDBf16Hoist) {
        #pragma unroll 4
        for (int s = kDBf16Hoist; s < kDBf16Steps; ++s) {
            uint4 wv = live ? lam_ld_evict(wr + lane + s * 32, pol) : make_uint4(0, 0, 0, 0);
            acc += dot8_bf16(wv, x[lane + s * 32]);
        }
    }

    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
    if constexpr (!EARLY_TRIG) { if (pdl) lam_pdl_trigger(); }
    if (lane < 8) {
        float inv_rms = load_inv_rms_late_par8(sq_row, lane, 0x000000ffu);
        if (lane == 0 && live) {
            float val = acc * inv_rms * out_scale;
            if constexpr (APPLY_ACT) {
                val = apply_mlp_act(val);
            }
            out[row] = __float2bfloat16_rn(val);
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void lam_bf16_d_rms_plain(
    const uint4* __restrict__ weight, const uint4* x, const float* sq, __nv_bfloat16* out, int M, float sc, int pdl
) { lam_bf16_d_rms_impl<1, 0, 4>(weight, x, sq, out, M, sc, pdl); }

extern "C" __global__ __launch_bounds__(128, 4) void lam_bf16_d_rms_act(
    const uint4* __restrict__ weight, const uint4* x, const float* sq, __nv_bfloat16* out, int M, float sc, int pdl
) { lam_bf16_d_rms_impl<1, 1, 4>(weight, x, sq, out, M, sc, pdl); }

extern "C" __global__ __launch_bounds__(128, 4) void lam_bf16_d_rms_lmhead(
    const uint4* __restrict__ weight, const uint4* x, const float* sq, __nv_bfloat16* out, int M, float sc, int pdl
) { lam_bf16_d_rms_impl<0, 0, 4>(weight, x, sq, out, M, sc, pdl); }

// Single-wave co-scheduled attention output projection
extern "C" __global__ __launch_bounds__(kWoThreadsBf16, 2) void lam_bf16_d_res_rms(
    const uint4* __restrict__ weight,
    const uint4* y_in,
    __nv_bfloat16* x_inout,
    float* sq_next_row,
    int M,
    float alpha,
    int pdl
) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * kWoRowsBf16 + warp;
    const bool live = row < M;
    const uint64_t pol = lam_evict_policy();
    const uint4* wr = weight + (size_t)(live ? row : 0) * kDU4;

    uint4 w_pre[kDBf16Hoist];
    #pragma unroll
    for (int s = 0; s < kDBf16Hoist; ++s) {
        w_pre[s] = live ? lam_ld_evict(wr + lane + s * 32, pol) : make_uint4(0, 0, 0, 0);
    }

    if (pdl) lam_pdl_wait();
    if (pdl) lam_pdl_trigger();

    float acc = 0.0f;
    #pragma unroll
    for (int s = 0; s < kDBf16Hoist; ++s) {
        acc += dot8_bf16(w_pre[s], y_in[lane + s * 32]);
    }
    if constexpr (kDBf16Steps > kDBf16Hoist) {
        #pragma unroll 4
        for (int s = kDBf16Hoist; s < kDBf16Steps; ++s) {
            uint4 wv = live ? lam_ld_evict(wr + lane + s * 32, pol) : make_uint4(0, 0, 0, 0);
            acc += dot8_bf16(wv, y_in[lane + s * 32]);
        }
    }

    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
    __shared__ float s_sq[kWoRowsBf16];
    if (lane == 0) {
        if (live) {
            float val = fmaf(alpha, acc, __bfloat162float(x_inout[row]));
            __nv_bfloat16 vb = __float2bfloat16_rn(val);
            x_inout[row] = vb;
            float vr = __bfloat162float(vb);
            s_sq[warp] = vr * vr;
        } else {
            s_sq[warp] = 0.0f;
        }
    }
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int r = 0; r < kWoRowsBf16; ++r) tot += s_sq[r];
        int bk = static_cast<int>(blockIdx.x) & (kSqBuckets - 1);
        atomicAdd(&sq_next_row[bk * kSqStride], tot);
    }
}

// MLP down-projection + residual add + optional next-layer x0 skip + striped sum_sq
extern "C" __global__ __launch_bounds__(kMlpBf16Threads, 4) void lam_bf16_mlp_res_x0_rms(
    const uint4* __restrict__ weight,
    const uint4* h_in,
    __nv_bfloat16* x_inout,
    const __nv_bfloat16* x0,
    float* sq_next_row,
    int M,
    float alpha,
    float lam_r_next,
    float lam_0_next,
    int do_x0_next,
    int pdl
) {
    const int tid = threadIdx.x;
    const int row = blockIdx.x;
    const bool live = row < M;
    const uint64_t pol = lam_evict_policy();
    const uint4* wr = weight + (size_t)(live ? row : 0) * kMlpU4;

    uint4 w_pre[kMlpBf16Hoist];
    #pragma unroll
    for (int s = 0; s < kMlpBf16Hoist; ++s) {
        w_pre[s] = live ? lam_ld_evict(wr + tid + s * kMlpBf16Threads, pol) : make_uint4(0, 0, 0, 0);
    }

    if (pdl) lam_pdl_wait();
    if (pdl) lam_pdl_trigger();

    float acc = 0.0f;
    #pragma unroll
    for (int s = 0; s < kMlpBf16Hoist; ++s) {
        acc += dot8_bf16(w_pre[s], h_in[tid + s * kMlpBf16Threads]);
    }
    if constexpr (kMlpBf16Steps > kMlpBf16Hoist) {
        #pragma unroll 4
        for (int s = kMlpBf16Hoist; s < kMlpBf16Steps; ++s) {
            uint4 wv = live ? lam_ld_evict(wr + tid + s * kMlpBf16Threads, pol) : make_uint4(0, 0, 0, 0);
            acc += dot8_bf16(wv, h_in[tid + s * kMlpBf16Threads]);
        }
    }

    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
    __shared__ float sw[kMlpBf16Warps];
    if ((tid & 31) == 0) sw[tid >> 5] = acc;
    __syncthreads();
    if (tid == 0 && live) {
        float dot = 0.0f;
        #pragma unroll
        for (int w = 0; w < kMlpBf16Warps; ++w) dot += sw[w];
        float val = fmaf(alpha, dot, __bfloat162float(x_inout[row]));
        __nv_bfloat16 vb = __float2bfloat16_rn(val);
        if (do_x0_next) {
            float vx = fmaf(lam_r_next, __bfloat162float(vb), lam_0_next * __bfloat162float(x0[row]));
            vb = __float2bfloat16_rn(vx);
        }
        x_inout[row] = vb;
        float vr = __bfloat162float(vb);
        int bk = row & (kSqBuckets - 1);
        atomicAdd(&sq_next_row[bk * kSqStride], vr * vr);
    }
}

// =========================================================================
// 2. B=1 MXFP8 Hoisted Early-PDL GEMVs + Late par8 inv_rms
// =========================================================================
template<int EARLY_TRIG, int APPLY_ACT, int R_CTA>
__device__ __forceinline__ void lam_mxfp8_d_rms_impl(
    const uint4* __restrict__ weight,
    const uint8_t* __restrict__ scales,
    const uint4* x,
    const float* sq_row,
    __nv_bfloat16* out,
    int M,
    float out_scale,
    int pdl
) {
    const int tid = threadIdx.x;
    const int gid = tid >> 4;
    const int lane = tid & 15;
    const int row = blockIdx.x * R_CTA + gid;
    const bool live = row < M;
    const uint64_t pol = lam_evict_policy();
    const uint4* wr = weight + (size_t)(live ? row : 0) * kDMxU4;
    const uint8_t* sr = scales + (size_t)(live ? row : 0) * kDMxSc;

    uint4 w_pre[kDMxHoist];
    uint8_t s_pre[kDMxHoist];
    #pragma unroll
    for (int s = 0; s < kDMxHoist; ++s) {
        int idx = lane + s * 16;
        w_pre[s] = live ? lam_ld_evict(wr + idx, pol) : make_uint4(0, 0, 0, 0);
        s_pre[s] = live ? __ldg(sr + (idx >> 1)) : 127;
    }

    if (pdl) lam_pdl_wait();
    if constexpr (EARLY_TRIG) { if (pdl) lam_pdl_trigger(); }

    float acc = 0.0f;
    #pragma unroll
    for (int s = 0; s < kDMxHoist; ++s) {
        int idx = lane + s * 16;
        acc += dot16_e4m3_bf16(w_pre[s], s_pre[s], x[idx * 2], x[idx * 2 + 1]);
    }
    if constexpr (kDMxSteps > kDMxHoist) {
        #pragma unroll 4
        for (int s = kDMxHoist; s < kDMxSteps; ++s) {
            int idx = lane + s * 16;
            uint4 wv = live ? lam_ld_evict(wr + idx, pol) : make_uint4(0, 0, 0, 0);
            uint8_t sv = live ? __ldg(sr + (idx >> 1)) : 127;
            acc += dot16_e4m3_bf16(wv, sv, x[idx * 2], x[idx * 2 + 1]);
        }
    }

    #pragma unroll
    for (int off = 8; off >= 1; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
    if constexpr (!EARLY_TRIG) { if (pdl) lam_pdl_trigger(); }
    if (lane < 8) {
        uint32_t m8 = ((tid & 31) < 16) ? 0x000000ffu : 0x00ff0000u;
        float inv_rms = load_inv_rms_late_par8(sq_row, lane, m8);
        if (lane == 0 && live) {
            float val = acc * inv_rms * out_scale;
            if constexpr (APPLY_ACT) {
                val = apply_mlp_act(val);
            }
            out[row] = __float2bfloat16_rn(val);
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void lam_mxfp8_d_rms_plain(
    const uint4* __restrict__ weight, const uint8_t* __restrict__ scales, const uint4* x, const float* sq, __nv_bfloat16* out, int M, float osc, int pdl
) { lam_mxfp8_d_rms_impl<1, 0, 8>(weight, scales, x, sq, out, M, osc, pdl); }

extern "C" __global__ __launch_bounds__(128, 4) void lam_mxfp8_d_rms_act(
    const uint4* __restrict__ weight, const uint8_t* __restrict__ scales, const uint4* x, const float* sq, __nv_bfloat16* out, int M, float osc, int pdl
) { lam_mxfp8_d_rms_impl<1, 1, 8>(weight, scales, x, sq, out, M, osc, pdl); }

extern "C" __global__ __launch_bounds__(128, 4) void lam_mxfp8_d_rms_lmhead(
    const uint4* __restrict__ weight, const uint8_t* __restrict__ scales, const uint4* x, const float* sq, __nv_bfloat16* out, int M, float osc, int pdl
) { lam_mxfp8_d_rms_impl<0, 0, 8>(weight, scales, x, sq, out, M, osc, pdl); }

extern "C" __global__ __launch_bounds__(kWoThreadsMx, 4) void lam_mxfp8_d_res_rms(
    const uint4* __restrict__ weight,
    const uint8_t* __restrict__ scales,
    const uint4* y_in,
    __nv_bfloat16* x_inout,
    float* sq_next_row,
    int M,
    float alpha,
    int pdl
) {
    const int tid = threadIdx.x;
    const int gid = tid >> 4;
    const int lane = tid & 15;
    const int row = blockIdx.x * kWoRowsMx + gid;
    const bool live = row < M;
    const uint64_t pol = lam_evict_policy();
    const uint4* wr = weight + (size_t)(live ? row : 0) * kDMxU4;
    const uint8_t* sr = scales + (size_t)(live ? row : 0) * kDMxSc;

    uint4 w_pre[kDMxHoist];
    uint8_t s_pre[kDMxHoist];
    #pragma unroll
    for (int s = 0; s < kDMxHoist; ++s) {
        int idx = lane + s * 16;
        w_pre[s] = live ? lam_ld_evict(wr + idx, pol) : make_uint4(0, 0, 0, 0);
        s_pre[s] = live ? __ldg(sr + (idx >> 1)) : 127;
    }

    if (pdl) lam_pdl_wait();
    if (pdl) lam_pdl_trigger();

    float acc = 0.0f;
    #pragma unroll
    for (int s = 0; s < kDMxHoist; ++s) {
        int idx = lane + s * 16;
        acc += dot16_e4m3_bf16(w_pre[s], s_pre[s], y_in[idx * 2], y_in[idx * 2 + 1]);
    }
    if constexpr (kDMxSteps > kDMxHoist) {
        #pragma unroll 4
        for (int s = kDMxHoist; s < kDMxSteps; ++s) {
            int idx = lane + s * 16;
            uint4 wv = live ? lam_ld_evict(wr + idx, pol) : make_uint4(0, 0, 0, 0);
            uint8_t sv = live ? __ldg(sr + (idx >> 1)) : 127;
            acc += dot16_e4m3_bf16(wv, sv, y_in[idx * 2], y_in[idx * 2 + 1]);
        }
    }

    #pragma unroll
    for (int off = 8; off >= 1; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
    __shared__ float s_sq[kWoRowsMx];
    if (lane == 0) {
        if (live) {
            float val = fmaf(alpha, acc, __bfloat162float(x_inout[row]));
            __nv_bfloat16 vb = __float2bfloat16_rn(val);
            x_inout[row] = vb;
            float vr = __bfloat162float(vb);
            s_sq[gid] = vr * vr;
        } else {
            s_sq[gid] = 0.0f;
        }
    }
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int r = 0; r < kWoRowsMx; ++r) tot += s_sq[r];
        int bk = static_cast<int>(blockIdx.x) & (kSqBuckets - 1);
        atomicAdd(&sq_next_row[bk * kSqStride], tot);
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void lam_mxfp8_mlp_res_x0_rms(
    const uint4* __restrict__ weight,
    const uint8_t* __restrict__ scales,
    const uint4* h_in,
    __nv_bfloat16* x_inout,
    const __nv_bfloat16* x0,
    float* sq_next_row,
    int M,
    float alpha,
    float lam_r_next,
    float lam_0_next,
    int do_x0_next,
    int pdl
) {
    constexpr int kWpr = (kMlpMxTpr + 31) / 32;
    constexpr int kShflStart = (kMlpMxTpr >= 32) ? 16 : 8;
    const int tid = threadIdx.x;
    const int grp = tid / kMlpMxTpr;
    const int loc = tid % kMlpMxTpr;
    const int row = blockIdx.x * kMlpMxRows + grp;
    const bool live = row < M;
    const uint64_t pol = lam_evict_policy();
    const uint4* wr = weight + (size_t)(live ? row : 0) * kMlpMxU4;
    const uint8_t* sr = scales + (size_t)(live ? row : 0) * kMlpMxSc;

    uint4 w_pre[kMlpMxHoist];
    uint8_t s_pre[kMlpMxHoist];
    #pragma unroll
    for (int s = 0; s < kMlpMxHoist; ++s) {
        int idx = loc + s * kMlpMxTpr;
        w_pre[s] = live ? lam_ld_evict(wr + idx, pol) : make_uint4(0, 0, 0, 0);
        s_pre[s] = live ? __ldg(sr + (idx >> 1)) : 127;
    }

    if (pdl) lam_pdl_wait();
    if (pdl) lam_pdl_trigger();

    float acc = 0.0f;
    #pragma unroll
    for (int s = 0; s < kMlpMxHoist; ++s) {
        int idx = loc + s * kMlpMxTpr;
        acc += dot16_e4m3_bf16(w_pre[s], s_pre[s], h_in[idx * 2], h_in[idx * 2 + 1]);
    }
    if constexpr (kMlpMxSteps > kMlpMxHoist) {
        #pragma unroll 4
        for (int s = kMlpMxHoist; s < kMlpMxSteps; ++s) {
            int idx = loc + s * kMlpMxTpr;
            uint4 wv = live ? lam_ld_evict(wr + idx, pol) : make_uint4(0, 0, 0, 0);
            uint8_t sv = live ? __ldg(sr + (idx >> 1)) : 127;
            acc += dot16_e4m3_bf16(wv, sv, h_in[idx * 2], h_in[idx * 2 + 1]);
        }
    }

    #pragma unroll
    for (int off = kShflStart; off >= 1; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
    __shared__ float sw[kMlpMxRows][kWpr];
    if ((loc & ((kMlpMxTpr >= 32) ? 31 : 15)) == 0) sw[grp][loc >> 5] = acc;
    __syncthreads();
    if (tid == 0) {
        float tot_sq = 0.0f;
        #pragma unroll
        for (int g = 0; g < kMlpMxRows; ++g) {
            int r = blockIdx.x * kMlpMxRows + g;
            if (r < M) {
                float dot = 0.0f;
                #pragma unroll
                for (int wp = 0; wp < kWpr; ++wp) dot += sw[g][wp];
                float val = fmaf(alpha, dot, __bfloat162float(x_inout[r]));
                __nv_bfloat16 vb = __float2bfloat16_rn(val);
                if (do_x0_next) {
                    float vx = fmaf(lam_r_next, __bfloat162float(vb), lam_0_next * __bfloat162float(x0[r]));
                    vb = __float2bfloat16_rn(vx);
                }
                x_inout[r] = vb;
                float vr = __bfloat162float(vb);
                tot_sq += vr * vr;
            }
        }
        int bk = static_cast<int>(blockIdx.x) & (kSqBuckets - 1);
        atomicAdd(&sq_next_row[bk * kSqStride], tot_sq);
    }
}

// =========================================================================
// 3. B=1 NVFP4 Hoisted Multi-Warp Early-PDL GEMVs + Late par8 inv_rms
// =========================================================================
template<int EARLY_TRIG, int APPLY_ACT, int OUT_F16, int ROWS_PER_CTA>
__device__ __forceinline__ void lam_nvfp4_d_rms_impl(
    const uint4* __restrict__ weight,
    const uint16_t* __restrict__ scales,
    const float* __restrict__ global_scale,
    const __half2* x_h2,
    const float* sq_row,
    void* out_void,
    int M,
    float out_scale,
    int pdl
) {
    const int tid = threadIdx.x;
    const int gid = tid >> 3;
    const int lane = tid & 7;
    const int row = blockIdx.x * ROWS_PER_CTA + gid;
    const bool live = row < M;
    const uint64_t pol = lam_evict_policy();
    const uint4* wr = weight + (size_t)(live ? row : 0) * kDNvU4;
    const uint16_t* sr = scales + (size_t)(live ? row : 0) * kDNvU4;

    uint4 w_pre[kDNvHoist];
    uint16_t s_pre[kDNvHoist];
    #pragma unroll
    for (int s = 0; s < kDNvHoist; ++s) {
        int idx = lane + s * 8;
        w_pre[s] = live ? lam_ld_evict(wr + idx, pol) : make_uint4(0, 0, 0, 0);
        s_pre[s] = live ? __ldg(sr + idx) : 0;
    }
    float outer = live ? __ldg(global_scale + row) : 1.0f;

    if (pdl) lam_pdl_wait();
    if constexpr (EARLY_TRIG) { if (pdl) lam_pdl_trigger(); }

    float acc = 0.0f;
    #pragma unroll
    for (int s = 0; s < kDNvHoist; ++s) {
        acc += dot32_e2m1_h2(w_pre[s], s_pre[s], x_h2, lane + s * 8);
    }
    if constexpr (kDNvSteps > kDNvHoist) {
        #pragma unroll 4
        for (int s = kDNvHoist; s < kDNvSteps; ++s) {
            int idx = lane + s * 8;
            uint4 wv = live ? lam_ld_evict(wr + idx, pol) : make_uint4(0, 0, 0, 0);
            uint16_t sv = live ? __ldg(sr + idx) : 0;
            acc += dot32_e2m1_h2(wv, sv, x_h2, idx);
        }
    }

    #pragma unroll
    for (int off = 4; off >= 1; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
    if constexpr (!EARLY_TRIG) { if (pdl) lam_pdl_trigger(); }
    float inv_rms = load_inv_rms_late_par8(sq_row, lane, 0xffffffffu);
    if (lane == 0 && live) {
        float val = acc * outer * inv_rms * out_scale;
        if constexpr (APPLY_ACT) {
            val = apply_mlp_act(val);
        }
        if constexpr (OUT_F16) {
            val = fminf(fmaxf(val, -65504.0f), 65504.0f);
            reinterpret_cast<__half*>(out_void)[row] = __float2half_rn(val);
        } else {
            reinterpret_cast<__nv_bfloat16*>(out_void)[row] = __float2bfloat16_rn(val);
        }
    }
}

extern "C" __global__ __launch_bounds__(64, 6) void lam_nvfp4_d_rms_plain(
    const uint4* __restrict__ weight, const uint16_t* __restrict__ scales, const float* __restrict__ global_scale,
    const __half2* x_h2, const float* sq, __nv_bfloat16* out, int M, float osc, int pdl
) { lam_nvfp4_d_rms_impl<1, 0, 0, 8>(weight, scales, global_scale, x_h2, sq, out, M, osc, pdl); }

extern "C" __global__ __launch_bounds__(128, 4) void lam_nvfp4_d_rms_act_f16(
    const uint4* __restrict__ weight, const uint16_t* __restrict__ scales, const float* __restrict__ global_scale,
    const __half2* x_h2, const float* sq, __half* out, int M, float osc, int pdl
) { lam_nvfp4_d_rms_impl<1, 1, 1, 16>(weight, scales, global_scale, x_h2, sq, out, M, osc, pdl); }

extern "C" __global__ __launch_bounds__(128, 4) void lam_nvfp4_d_rms_lmhead(
    const uint4* __restrict__ weight, const uint16_t* __restrict__ scales, const float* __restrict__ global_scale,
    const __half2* x_h2, const float* sq, __nv_bfloat16* out, int M, float osc, int pdl
) { lam_nvfp4_d_rms_impl<0, 0, 0, 16>(weight, scales, global_scale, x_h2, sq, out, M, osc, pdl); }

extern "C" __global__ __launch_bounds__(kWoThreadsNv, 4) void lam_nvfp4_d_res_rms(
    const uint4* __restrict__ weight,
    const uint16_t* __restrict__ scales,
    const float* __restrict__ global_scale,
    const __half2* y_h2,
    __nv_bfloat16* x_bf16,
    __half* x_f16,
    float* sq_next_row,
    int M,
    float alpha,
    int pdl
) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int gid = tid >> 3;
    const int lane = tid & 7;
    const int row = blockIdx.x * kWoRowsNv + gid;
    const bool live = row < M;
    const uint64_t pol = lam_evict_policy();
    const uint4* wr = weight + (size_t)(live ? row : 0) * kDNvU4;
    const uint16_t* sr = scales + (size_t)(live ? row : 0) * kDNvU4;

    uint4 w_pre[kDNvHoist];
    uint16_t s_pre[kDNvHoist];
    #pragma unroll
    for (int s = 0; s < kDNvHoist; ++s) {
        int idx = lane + s * 8;
        w_pre[s] = live ? lam_ld_evict(wr + idx, pol) : make_uint4(0, 0, 0, 0);
        s_pre[s] = live ? __ldg(sr + idx) : 0;
    }
    float outer = live ? __ldg(global_scale + row) : 1.0f;

    if (pdl) lam_pdl_wait();
    if (pdl) lam_pdl_trigger();

    float acc = 0.0f;
    #pragma unroll
    for (int s = 0; s < kDNvHoist; ++s) {
        acc += dot32_e2m1_h2(w_pre[s], s_pre[s], y_h2, lane + s * 8);
    }
    if constexpr (kDNvSteps > kDNvHoist) {
        #pragma unroll 4
        for (int s = kDNvHoist; s < kDNvSteps; ++s) {
            int idx = lane + s * 8;
            uint4 wv = live ? lam_ld_evict(wr + idx, pol) : make_uint4(0, 0, 0, 0);
            uint16_t sv = live ? __ldg(sr + idx) : 0;
            acc += dot32_e2m1_h2(wv, sv, y_h2, idx);
        }
    }

    #pragma unroll
    for (int off = 4; off >= 1; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
    float sq_part = 0.0f;
    if (lane == 0 && live) {
        float val = fmaf(alpha * outer, acc, __bfloat162float(x_bf16[row]));
        __nv_bfloat16 vb = __float2bfloat16_rn(val);
        x_bf16[row] = vb;
        float vr = __bfloat162float(vb);
        x_f16[row] = __float2half_rn(vr);
        sq_part = vr * vr;
    }
    sq_part += __shfl_xor_sync(0xffffffffu, sq_part, 8);
    sq_part += __shfl_xor_sync(0xffffffffu, sq_part, 16);
    __shared__ float sw[kWoWarpsNv];
    if ((tid & 31) == 0) sw[warp] = sq_part;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < kWoWarpsNv; ++w) tot += sw[w];
        int bk = static_cast<int>(blockIdx.x) & (kSqBuckets - 1);
        atomicAdd(&sq_next_row[bk * kSqStride], tot);
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void lam_nvfp4_mlp_res_x0_rms(
    const uint4* __restrict__ weight,
    const uint16_t* __restrict__ scales,
    const float* __restrict__ global_scale,
    const __half2* h_h2,
    __nv_bfloat16* x_bf16,
    __half* x_f16,
    const __nv_bfloat16* x0,
    float* sq_next_row,
    int M,
    float alpha,
    float lam_r_next,
    float lam_0_next,
    int do_x0_next,
    int pdl
) {
    constexpr int kShflStart = kMlpNvTpr / 2;
    const int tid = threadIdx.x;
    const int grp = tid / kMlpNvTpr;
    const int loc = tid % kMlpNvTpr;
    const int row = blockIdx.x * kMlpNvRows + grp;
    const bool live = row < M;
    const uint64_t pol = lam_evict_policy();
    const uint4* wr = weight + (size_t)(live ? row : 0) * kMlpNvU4;
    const uint16_t* sr = scales + (size_t)(live ? row : 0) * kMlpNvU4;

    uint4 w_pre[kMlpNvHoist];
    uint16_t s_pre[kMlpNvHoist];
    #pragma unroll
    for (int s = 0; s < kMlpNvHoist; ++s) {
        int idx = loc + s * kMlpNvTpr;
        w_pre[s] = live ? lam_ld_evict(wr + idx, pol) : make_uint4(0, 0, 0, 0);
        s_pre[s] = live ? __ldg(sr + idx) : 0;
    }
    float outer = live ? __ldg(global_scale + row) : 1.0f;

    if (pdl) lam_pdl_wait();
    if (pdl) lam_pdl_trigger();

    float acc = 0.0f;
    #pragma unroll
    for (int s = 0; s < kMlpNvHoist; ++s) {
        acc += dot32_e2m1_h2(w_pre[s], s_pre[s], h_h2, loc + s * kMlpNvTpr);
    }
    if constexpr (kMlpNvSteps > kMlpNvHoist) {
        #pragma unroll 4
        for (int s = kMlpNvHoist; s < kMlpNvSteps; ++s) {
            int idx = loc + s * kMlpNvTpr;
            uint4 wv = live ? lam_ld_evict(wr + idx, pol) : make_uint4(0, 0, 0, 0);
            uint16_t sv = live ? __ldg(sr + idx) : 0;
            acc += dot32_e2m1_h2(wv, sv, h_h2, idx);
        }
    }

    #pragma unroll
    for (int off = kShflStart; off >= 1; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
    __shared__ float s_sq[kMlpNvRows];
    if (loc == 0) {
        if (live) {
            float val = fmaf(alpha * outer, acc, __bfloat162float(x_bf16[row]));
            __nv_bfloat16 vb = __float2bfloat16_rn(val);
            if (do_x0_next) {
                float vx = fmaf(lam_r_next, __bfloat162float(vb), lam_0_next * __bfloat162float(x0[row]));
                vb = __float2bfloat16_rn(vx);
            }
            x_bf16[row] = vb;
            float vr = __bfloat162float(vb);
            x_f16[row] = __float2half_rn(vr);
            s_sq[grp] = vr * vr;
        } else {
            s_sq[grp] = 0.0f;
        }
    }
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int r = 0; r < kMlpNvRows; ++r) tot += s_sq[r];
        int bk = static_cast<int>(blockIdx.x) & (kSqBuckets - 1);
        atomicAdd(&sq_next_row[bk * kSqStride], tot);
    }
}

// =========================================================================
// 4. Generic Early-PDL GQA/MHA Flash-Decode (head_dim = 64 or 128)
//    - Fused half-split GPT-NeoX RoPE + optional QK-RMSNorm + optional v0 mix
//      + in-place KV cache write + online softmax + optional 2*sigmoid AttnGate
// =========================================================================
__device__ __forceinline__ void apply_rope_opt_qknorm_hd64(float& lo, float& hi, float c, float s) {
    float r_lo = lo * c - hi * s;
    float r_hi = lo * s + hi * c;
    if constexpr (kHasQkNorm) {
        float sq = r_lo * r_lo + r_hi * r_hi;
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
        float inv_rms = rsqrtf(sq * kInvHd + kRmsEps);
        lo = __bfloat162float(__float2bfloat16_rn(r_lo * inv_rms));
        hi = __bfloat162float(__float2bfloat16_rn(r_hi * inv_rms));
    } else {
        lo = __bfloat162float(__float2bfloat16_rn(r_lo));
        hi = __bfloat162float(__float2bfloat16_rn(r_hi));
    }
}

__device__ __forceinline__ void apply_rope_opt_qknorm_hd128(
    float& lo0, float& hi0, float& lo1, float& hi1,
    float c0, float s0, float c1, float s1
) {
    float r_lo0 = lo0 * c0 - hi0 * s0;
    float r_hi0 = lo0 * s0 + hi0 * c0;
    float r_lo1 = lo1 * c1 - hi1 * s1;
    float r_hi1 = lo1 * s1 + hi1 * c1;
    if constexpr (kHasQkNorm) {
        float sq = r_lo0 * r_lo0 + r_hi0 * r_hi0 + r_lo1 * r_lo1 + r_hi1 * r_hi1;
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
        float inv_rms = rsqrtf(sq * kInvHd + kRmsEps);
        lo0 = __bfloat162float(__float2bfloat16_rn(r_lo0 * inv_rms));
        hi0 = __bfloat162float(__float2bfloat16_rn(r_hi0 * inv_rms));
        lo1 = __bfloat162float(__float2bfloat16_rn(r_lo1 * inv_rms));
        hi1 = __bfloat162float(__float2bfloat16_rn(r_hi1 * inv_rms));
    } else {
        lo0 = __bfloat162float(__float2bfloat16_rn(r_lo0));
        hi0 = __bfloat162float(__float2bfloat16_rn(r_hi0));
        lo1 = __bfloat162float(__float2bfloat16_rn(r_lo1));
        hi1 = __bfloat162float(__float2bfloat16_rn(r_hi1));
    }
}

__device__ __forceinline__ void gqa_prep_qkv_warp(
    int warp, int lane, int b, int qh, int kv_h, int pos, int seq_stride, int is_layer0,
    const __nv_bfloat16* row_qkv,
    const __nv_bfloat16* __restrict__ k_static,
    const __nv_bfloat16* __restrict__ v_static,
    __nv_bfloat16* k_cache,
    __nv_bfloat16* v_cache,
    __nv_bfloat16* v0_buf,
    const __nv_bfloat16* __restrict__ gain,
    float* s_q, float* s_k_cur, float* s_v_cur
) {
    if constexpr (kHeadDim == 64) {
        const float c = __bfloat162float(__ldg(k_static + (size_t)pos * 32 + lane));
        const float s = __bfloat162float(__ldg(v_static + (size_t)pos * 32 + lane));
        if (warp == 0) {
            const __nv_bfloat16* qp = row_qkv + qh * 64;
            float lo = __bfloat162float(qp[lane]);
            float hi = __bfloat162float(qp[lane + 32]);
            apply_rope_opt_qknorm_hd64(lo, hi, c, s);
            s_q[lane] = lo * kAttnScale;
            s_q[lane + 32] = hi * kAttnScale;
        } else {
            const __nv_bfloat16* kp = row_qkv + kQDim + kv_h * 64;
            const __nv_bfloat16* vp = row_qkv + kQDim + kKvDim + kv_h * 64;
            float klo = __bfloat162float(kp[lane]);
            float khi = __bfloat162float(kp[lane + 32]);
            apply_rope_opt_qknorm_hd64(klo, khi, c, s);
            s_k_cur[lane] = klo;
            s_k_cur[lane + 32] = khi;

            __nv_bfloat16 vblo = vp[lane], vbhi = vp[lane + 32];
            if constexpr (kHasValueResidual) {
                __nv_bfloat16* v0p = v0_buf + ((size_t)b * kNKvHead + kv_h) * 64;
                if (is_layer0) {
                    if (qh == kv_h * kGqaRatio) { v0p[lane] = vblo; v0p[lane + 32] = vbhi; }
                } else {
                    float lam = __bfloat162float(__ldg(gain + kv_h));
                    float oml = 1.0f - lam;
                    vblo = __float2bfloat16_rn(oml * __bfloat162float(vblo) + lam * __bfloat162float(v0p[lane]));
                    vbhi = __float2bfloat16_rn(oml * __bfloat162float(vbhi) + lam * __bfloat162float(v0p[lane + 32]));
                }
            }
            s_v_cur[lane] = __bfloat162float(vblo);
            s_v_cur[lane + 32] = __bfloat162float(vbhi);

            if (qh == kv_h * kGqaRatio) {
                size_t kv_off = (((size_t)b * kNKvHead + kv_h) * (size_t)seq_stride + (size_t)pos) * 64;
                k_cache[kv_off + lane] = __float2bfloat16_rn(klo);
                k_cache[kv_off + lane + 32] = __float2bfloat16_rn(khi);
                v_cache[kv_off + lane] = vblo;
                v_cache[kv_off + lane + 32] = vbhi;
            }
        }
    } else {
        const float c0 = __bfloat162float(__ldg(k_static + (size_t)pos * 64 + lane));
        const float s0 = __bfloat162float(__ldg(v_static + (size_t)pos * 64 + lane));
        const float c1 = __bfloat162float(__ldg(k_static + (size_t)pos * 64 + lane + 32));
        const float s1 = __bfloat162float(__ldg(v_static + (size_t)pos * 64 + lane + 32));
        if (warp == 0) {
            const __nv_bfloat16* qp = row_qkv + qh * 128;
            float lo0 = __bfloat162float(qp[lane]);
            float hi0 = __bfloat162float(qp[lane + 64]);
            float lo1 = __bfloat162float(qp[lane + 32]);
            float hi1 = __bfloat162float(qp[lane + 96]);
            apply_rope_opt_qknorm_hd128(lo0, hi0, lo1, hi1, c0, s0, c1, s1);
            s_q[lane] = lo0 * kAttnScale;
            s_q[lane + 64] = hi0 * kAttnScale;
            s_q[lane + 32] = lo1 * kAttnScale;
            s_q[lane + 96] = hi1 * kAttnScale;
        } else {
            const __nv_bfloat16* kp = row_qkv + kQDim + kv_h * 128;
            const __nv_bfloat16* vp = row_qkv + kQDim + kKvDim + kv_h * 128;
            float klo0 = __bfloat162float(kp[lane]);
            float khi0 = __bfloat162float(kp[lane + 64]);
            float klo1 = __bfloat162float(kp[lane + 32]);
            float khi1 = __bfloat162float(kp[lane + 96]);
            apply_rope_opt_qknorm_hd128(klo0, khi0, klo1, khi1, c0, s0, c1, s1);
            s_k_cur[lane] = klo0;      s_k_cur[lane + 64] = khi0;
            s_k_cur[lane + 32] = klo1; s_k_cur[lane + 96] = khi1;

            __nv_bfloat16 vblo0 = vp[lane], vbhi0 = vp[lane + 64];
            __nv_bfloat16 vblo1 = vp[lane + 32], vbhi1 = vp[lane + 96];
            if constexpr (kHasValueResidual) {
                __nv_bfloat16* v0p = v0_buf + ((size_t)b * kNKvHead + kv_h) * 128;
                if (is_layer0) {
                    if (qh == kv_h * kGqaRatio) {
                        v0p[lane] = vblo0;      v0p[lane + 64] = vbhi0;
                        v0p[lane + 32] = vblo1; v0p[lane + 96] = vbhi1;
                    }
                } else {
                    float lam = __bfloat162float(__ldg(gain + kv_h));
                    float oml = 1.0f - lam;
                    vblo0 = __float2bfloat16_rn(oml * __bfloat162float(vblo0) + lam * __bfloat162float(v0p[lane]));
                    vbhi0 = __float2bfloat16_rn(oml * __bfloat162float(vbhi0) + lam * __bfloat162float(v0p[lane + 64]));
                    vblo1 = __float2bfloat16_rn(oml * __bfloat162float(vblo1) + lam * __bfloat162float(v0p[lane + 32]));
                    vbhi1 = __float2bfloat16_rn(oml * __bfloat162float(vbhi1) + lam * __bfloat162float(v0p[lane + 96]));
                }
            }
            s_v_cur[lane] = __bfloat162float(vblo0);      s_v_cur[lane + 64] = __bfloat162float(vbhi0);
            s_v_cur[lane + 32] = __bfloat162float(vblo1); s_v_cur[lane + 96] = __bfloat162float(vbhi1);

            if (qh == kv_h * kGqaRatio) {
                size_t kv_off = (((size_t)b * kNKvHead + kv_h) * (size_t)seq_stride + (size_t)pos) * 128;
                k_cache[kv_off + lane] = __float2bfloat16_rn(klo0);
                k_cache[kv_off + lane + 64] = __float2bfloat16_rn(khi0);
                k_cache[kv_off + lane + 32] = __float2bfloat16_rn(klo1);
                k_cache[kv_off + lane + 96] = __float2bfloat16_rn(khi1);
                v_cache[kv_off + lane] = vblo0;      v_cache[kv_off + lane + 64] = vbhi0;
                v_cache[kv_off + lane + 32] = vblo1; v_cache[kv_off + lane + 96] = vbhi1;
            }
        }
    }
}

template<int SPLIT_KV, int NUM_WARPS, int OUT_F16, int EARLY_PDL>
__device__ __forceinline__ void lam_gqa_u2_impl(
    const __nv_bfloat16* qkv_gate,
    const __nv_bfloat16* __restrict__ k_static,
    const __nv_bfloat16* __restrict__ v_static,
    __nv_bfloat16* k_cache,
    __nv_bfloat16* v_cache,
    __nv_bfloat16* v0_buf,
    const __nv_bfloat16* __restrict__ gain,
    const int64_t* pos_ptr,
    float* partial_o,
    float* partial_ml,
    uint32_t* done_cnt,
    void* y_out_void,
    int seq_stride,
    int is_layer0,
    int pdl
) {
    if (pdl) lam_pdl_wait();
    if constexpr (EARLY_PDL) { if (pdl) lam_pdl_trigger(); }

    const int b = blockIdx.x;
    const int qh = blockIdx.y;
    const int split_id = (SPLIT_KV > 1) ? blockIdx.z : 0;
    const int kv_h = qh / kGqaRatio;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int pos = static_cast<int>(*pos_ptr);
    const __nv_bfloat16* row_qkv = qkv_gate + (size_t)b * kQkvGateDim;

    __shared__ float s_q[kHeadDim];
    __shared__ float s_k_cur[kHeadDim];
    __shared__ float s_v_cur[kHeadDim];

    if (warp == 0 || (split_id == 0 && warp == 1)) {
        gqa_prep_qkv_warp(
            warp, lane, b, qh, kv_h, pos, seq_stride, is_layer0,
            row_qkv, k_static, v_static, k_cache, v_cache, v0_buf, gain,
            s_q, s_k_cur, s_v_cur
        );
    }
    __syncthreads();

    const int half_id = lane >> 4;
    const int sub = lane & 15;
    const int hw = warp * 2 + half_id;
    const uint32_t hmask = (half_id == 0) ? 0x0000ffffu : 0xffff0000u;
    constexpr int NHW = NUM_WARPS * 2;
    constexpr int kSubElems = kHeadDim / 16; // 4 for hd=64, 8 for hd=128

    float qv[kSubElems], ov[kSubElems];
    #pragma unroll
    for (int e = 0; e < kSubElems; ++e) { qv[e] = s_q[sub * kSubElems + e]; ov[e] = 0.0f; }
    float m_w = -1e30f, l_w = 0.0f;

    const int i_begin = (SPLIT_KV > 1) ? ((pos * split_id) / SPLIT_KV) : 0;
    const int i_end   = (SPLIT_KV > 1) ? ((pos * (split_id + 1)) / SPLIT_KV) : pos;
    const size_t cache_base = ((size_t)b * kNKvHead + kv_h) * (size_t)seq_stride * kHeadDim;

    if constexpr (kHeadDim == 64) {
        const uint2* kc_u2 = reinterpret_cast<const uint2*>(k_cache + cache_base);
        const uint2* vc_u2 = reinterpret_cast<const uint2*>(v_cache + cache_base);
        #pragma unroll 4
        for (int t = i_begin + hw; t < i_end; t += NHW) {
            uint2 kp = kc_u2[(size_t)t * 16 + sub];
            uint2 vp = vc_u2[(size_t)t * 16 + sub];
            float qk = fmaf(qv[0], bf16_lo(kp.x), fmaf(qv[1], bf16_hi(kp.x), fmaf(qv[2], bf16_lo(kp.y), qv[3] * bf16_hi(kp.y))));
            #pragma unroll
            for (int off = 8; off >= 1; off >>= 1) qk += __shfl_xor_sync(hmask, qk, off);
            float m_new = fmaxf(m_w, qk);
            float alpha = __expf(m_w - m_new);
            float p = __expf(qk - m_new);
            m_w = m_new;
            l_w = l_w * alpha + p;
            ov[0] = fmaf(p, bf16_lo(vp.x), ov[0] * alpha);
            ov[1] = fmaf(p, bf16_hi(vp.x), ov[1] * alpha);
            ov[2] = fmaf(p, bf16_lo(vp.y), ov[2] * alpha);
            ov[3] = fmaf(p, bf16_hi(vp.y), ov[3] * alpha);
        }
    } else {
        const uint4* kc_u4 = reinterpret_cast<const uint4*>(k_cache + cache_base);
        const uint4* vc_u4 = reinterpret_cast<const uint4*>(v_cache + cache_base);
        #pragma unroll 4
        for (int t = i_begin + hw; t < i_end; t += NHW) {
            uint4 kp = kc_u4[(size_t)t * 16 + sub];
            uint4 vp = vc_u4[(size_t)t * 16 + sub];
            float qk = fmaf(qv[0], bf16_lo(kp.x), fmaf(qv[1], bf16_hi(kp.x), fmaf(qv[2], bf16_lo(kp.y), qv[3] * bf16_hi(kp.y))));
            qk = fmaf(qv[4], bf16_lo(kp.z), fmaf(qv[5], bf16_hi(kp.z), fmaf(qv[6], bf16_lo(kp.w), fmaf(qv[7], bf16_hi(kp.w), qk))));
            #pragma unroll
            for (int off = 8; off >= 1; off >>= 1) qk += __shfl_xor_sync(hmask, qk, off);
            float m_new = fmaxf(m_w, qk);
            float alpha = __expf(m_w - m_new);
            float p = __expf(qk - m_new);
            m_w = m_new;
            l_w = l_w * alpha + p;
            ov[0] = fmaf(p, bf16_lo(vp.x), ov[0] * alpha);
            ov[1] = fmaf(p, bf16_hi(vp.x), ov[1] * alpha);
            ov[2] = fmaf(p, bf16_lo(vp.y), ov[2] * alpha);
            ov[3] = fmaf(p, bf16_hi(vp.y), ov[3] * alpha);
            ov[4] = fmaf(p, bf16_lo(vp.z), ov[4] * alpha);
            ov[5] = fmaf(p, bf16_hi(vp.z), ov[5] * alpha);
            ov[6] = fmaf(p, bf16_lo(vp.w), ov[6] * alpha);
            ov[7] = fmaf(p, bf16_hi(vp.w), ov[7] * alpha);
        }
    }

    if (split_id == 0 && hw == 0) {
        float qk = 0.0f;
        #pragma unroll
        for (int e = 0; e < kSubElems; ++e) qk = fmaf(qv[e], s_k_cur[sub * kSubElems + e], qk);
        #pragma unroll
        for (int off = 8; off >= 1; off >>= 1) qk += __shfl_xor_sync(0x0000ffffu, qk, off);
        float m_new = fmaxf(m_w, qk);
        float alpha = __expf(m_w - m_new);
        float p = __expf(qk - m_new);
        m_w = m_new;
        l_w = l_w * alpha + p;
        #pragma unroll
        for (int e = 0; e < kSubElems; ++e) ov[e] = fmaf(p, s_v_cur[sub * kSubElems + e], ov[e] * alpha);
    }

    __shared__ float s_wm[NHW];
    __shared__ float s_wl[NHW];
    __shared__ float s_wo[NHW][kHeadDim];
    if (sub == 0) { s_wm[hw] = m_w; s_wl[hw] = l_w; }
    #pragma unroll
    for (int e = 0; e < kSubElems; ++e) s_wo[hw][sub * kSubElems + e] = ov[e];
    __syncthreads();

    if (warp == 0) {
        constexpr int kLaneElems = kHeadDim / 32; // 2 or 4
        float mg = -1e30f;
        #pragma unroll
        for (int w = 0; w < NHW; ++w) if (s_wl[w] > 0.0f) mg = fmaxf(mg, s_wm[w]);
        float lg = 0.0f;
        float rv[kLaneElems];
        #pragma unroll
        for (int e = 0; e < kLaneElems; ++e) rv[e] = 0.0f;
        #pragma unroll
        for (int w = 0; w < NHW; ++w) {
            if (s_wl[w] > 0.0f) {
                float sc = __expf(s_wm[w] - mg);
                lg += s_wl[w] * sc;
                #pragma unroll
                for (int e = 0; e < kLaneElems; ++e) rv[e] = fmaf(s_wo[w][lane * kLaneElems + e], sc, rv[e]);
            }
        }
        const size_t head_idx = (size_t)b * kNHead + qh;

        if constexpr (SPLIT_KV == 1) {
            if constexpr (!EARLY_PDL) { if (pdl) lam_pdl_trigger(); }
            float inv_l = (lg > 0.0f) ? (1.0f / lg) : 0.0f;
            float gate = 1.0f;
            if constexpr (kHasAttnGate) {
                gate = 2.0f / (1.0f + __expf(-__bfloat162float(row_qkv[kQkvDim + qh])));
            }
            float sc = inv_l * gate;
            size_t out_off = head_idx * kHeadDim;
            if constexpr (OUT_F16) {
                __half* yp = reinterpret_cast<__half*>(y_out_void) + out_off;
                #pragma unroll
                for (int e = 0; e < kLaneElems; ++e) yp[lane * kLaneElems + e] = __float2half_rn(rv[e] * sc);
            } else {
                __nv_bfloat16* yp = reinterpret_cast<__nv_bfloat16*>(y_out_void) + out_off;
                #pragma unroll
                for (int e = 0; e < kLaneElems; ++e) yp[lane * kLaneElems + e] = __float2bfloat16_rn(rv[e] * sc);
            }
        } else {
            size_t p_idx = head_idx * SPLIT_KV + split_id;
            float* op = partial_o + p_idx * kHeadDim;
            #pragma unroll
            for (int e = 0; e < kLaneElems; ++e) op[lane * kLaneElems + e] = rv[e];
            if (lane == 0) {
                partial_ml[p_idx * 2] = mg;
                partial_ml[p_idx * 2 + 1] = lg;
            }
            __syncwarp();
            asm volatile("fence.acq_rel.gpu;" ::: "memory");
            uint32_t is_last = 0u;
            if (lane == 0) {
                uint32_t old = atomicAdd(&done_cnt[head_idx], 1u);
                if (old == (uint32_t)(SPLIT_KV - 1)) {
                    atomicExch(&done_cnt[head_idx], 0u);
                    is_last = 1u;
                }
            }
            is_last = __shfl_sync(0xffffffffu, is_last, 0);
            if (is_last) {
                if constexpr (!EARLY_PDL) { if (pdl) lam_pdl_trigger(); }
                asm volatile("fence.acq_rel.gpu;" ::: "memory");
                const size_t base = head_idx * SPLIT_KV;
                float m_all = -1e30f;
                #pragma unroll
                for (int sp = 0; sp < SPLIT_KV; ++sp) {
                    if (partial_ml[(base + sp) * 2 + 1] > 0.0f) m_all = fmaxf(m_all, partial_ml[(base + sp) * 2]);
                }
                float l_all = 0.0f;
                float fo[kLaneElems];
                #pragma unroll
                for (int e = 0; e < kLaneElems; ++e) fo[e] = 0.0f;
                #pragma unroll
                for (int sp = 0; sp < SPLIT_KV; ++sp) {
                    float ls = partial_ml[(base + sp) * 2 + 1];
                    if (ls > 0.0f) {
                        float sc = __expf(partial_ml[(base + sp) * 2] - m_all);
                        l_all += ls * sc;
                        const float* pop = partial_o + (base + sp) * kHeadDim;
                        #pragma unroll
                        for (int e = 0; e < kLaneElems; ++e) fo[e] = fmaf(pop[lane * kLaneElems + e], sc, fo[e]);
                    }
                }
                float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
                float gate = 1.0f;
                if constexpr (kHasAttnGate) {
                    gate = 2.0f / (1.0f + __expf(-__bfloat162float(row_qkv[kQkvDim + qh])));
                }
                float sc = inv_l * gate;
                size_t out_off = head_idx * kHeadDim;
                if constexpr (OUT_F16) {
                    __half* yp = reinterpret_cast<__half*>(y_out_void) + out_off;
                    #pragma unroll
                    for (int e = 0; e < kLaneElems; ++e) yp[lane * kLaneElems + e] = __float2half_rn(fo[e] * sc);
                } else {
                    __nv_bfloat16* yp = reinterpret_cast<__nv_bfloat16*>(y_out_void) + out_off;
                    #pragma unroll
                    for (int e = 0; e < kLaneElems; ++e) yp[lane * kLaneElems + e] = __float2bfloat16_rn(fo[e] * sc);
                }
            }
        }
    }
}

// 32-warp (1024t) SPLIT_KV=1 Coalesced Early-PDL GQA for B=1 (0 fences/atomics)
template<int OUT_F16>
__device__ __forceinline__ void lam_gqa_s1_w32_impl(
    const __nv_bfloat16* qkv_gate,
    const __nv_bfloat16* __restrict__ k_static,
    const __nv_bfloat16* __restrict__ v_static,
    __nv_bfloat16* k_cache,
    __nv_bfloat16* v_cache,
    __nv_bfloat16* v0_buf,
    const __nv_bfloat16* __restrict__ gain,
    const int64_t* pos_ptr,
    void* y_out_void,
    int seq_stride,
    int is_layer0,
    int pdl
) {
    if (pdl) lam_pdl_wait();
    if (pdl) lam_pdl_trigger();

    const int b = blockIdx.x;
    const int qh = blockIdx.y;
    const int kv_h = qh / kGqaRatio;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int pos = static_cast<int>(*pos_ptr);
    const __nv_bfloat16* row_qkv = qkv_gate + (size_t)b * kQkvGateDim;

    __shared__ float s_q[kHeadDim];
    __shared__ float s_k_cur[kHeadDim];
    __shared__ float s_v_cur[kHeadDim];

    if (warp < 2) {
        gqa_prep_qkv_warp(
            warp, lane, b, qh, kv_h, pos, seq_stride, is_layer0,
            row_qkv, k_static, v_static, k_cache, v_cache, v0_buf, gain,
            s_q, s_k_cur, s_v_cur
        );
    }
    __syncthreads();

    constexpr int kLaneElems = kHeadDim / 32; // 2 for hd=64, 4 for hd=128
    float qv[kLaneElems], ov[kLaneElems];
    #pragma unroll
    for (int e = 0; e < kLaneElems; ++e) { qv[e] = s_q[lane * kLaneElems + e]; ov[e] = 0.0f; }
    float m_w = -1e30f, l_w = 0.0f;
    const size_t cache_base = ((size_t)b * kNKvHead + kv_h) * (size_t)seq_stride * kHeadDim;

    if constexpr (kHeadDim == 64) {
        const uint32_t* kc_u32 = reinterpret_cast<const uint32_t*>(k_cache + cache_base);
        const uint32_t* vc_u32 = reinterpret_cast<const uint32_t*>(v_cache + cache_base);
        int t = warp;
        for (; t + 96 < pos; t += 128) {
            size_t o_0 = (size_t)(t +  0) * 32 + lane;
            size_t o_1 = (size_t)(t + 32) * 32 + lane;
            size_t o_2 = (size_t)(t + 64) * 32 + lane;
            size_t o_3 = (size_t)(t + 96) * 32 + lane;
            uint32_t k0 = kc_u32[o_0], k1 = kc_u32[o_1], k2 = kc_u32[o_2], k3 = kc_u32[o_3];
            uint32_t v0 = vc_u32[o_0], v1 = vc_u32[o_1], v2 = vc_u32[o_2], v3 = vc_u32[o_3];
            float qk0 = fmaf(qv[0], bf16_lo(k0), qv[1] * bf16_hi(k0));
            float qk1 = fmaf(qv[0], bf16_lo(k1), qv[1] * bf16_hi(k1));
            float qk2 = fmaf(qv[0], bf16_lo(k2), qv[1] * bf16_hi(k2));
            float qk3 = fmaf(qv[0], bf16_lo(k3), qv[1] * bf16_hi(k3));
            #pragma unroll
            for (int off = 16; off >= 1; off >>= 1) {
                qk0 += __shfl_xor_sync(0xffffffffu, qk0, off);
                qk1 += __shfl_xor_sync(0xffffffffu, qk1, off);
                qk2 += __shfl_xor_sync(0xffffffffu, qk2, off);
                qk3 += __shfl_xor_sync(0xffffffffu, qk3, off);
            }
            float m_blk = fmaxf(fmaxf(qk0, qk1), fmaxf(qk2, qk3));
            float m_new = fmaxf(m_w, m_blk);
            float alpha = __expf(m_w - m_new);
            float p0 = __expf(qk0 - m_new), p1 = __expf(qk1 - m_new);
            float p2 = __expf(qk2 - m_new), p3 = __expf(qk3 - m_new);
            m_w = m_new;
            l_w = l_w * alpha + (p0 + p1 + p2 + p3);
            ov[0] = fmaf(p3, bf16_lo(v3), fmaf(p2, bf16_lo(v2), fmaf(p1, bf16_lo(v1), fmaf(p0, bf16_lo(v0), ov[0] * alpha))));
            ov[1] = fmaf(p3, bf16_hi(v3), fmaf(p2, bf16_hi(v2), fmaf(p1, bf16_hi(v1), fmaf(p0, bf16_hi(v0), ov[1] * alpha))));
        }
        for (; t < pos; t += 32) {
            uint32_t kp = kc_u32[(size_t)t * 32 + lane];
            uint32_t vp = vc_u32[(size_t)t * 32 + lane];
            float qk = fmaf(qv[0], bf16_lo(kp), qv[1] * bf16_hi(kp));
            #pragma unroll
            for (int off = 16; off >= 1; off >>= 1) qk += __shfl_xor_sync(0xffffffffu, qk, off);
            float m_new = fmaxf(m_w, qk);
            float alpha = __expf(m_w - m_new);
            float p = __expf(qk - m_new);
            m_w = m_new;
            l_w = l_w * alpha + p;
            ov[0] = fmaf(p, bf16_lo(vp), ov[0] * alpha);
            ov[1] = fmaf(p, bf16_hi(vp), ov[1] * alpha);
        }
    } else {
        const uint2* kc_u2 = reinterpret_cast<const uint2*>(k_cache + cache_base);
        const uint2* vc_u2 = reinterpret_cast<const uint2*>(v_cache + cache_base);
        for (int t = warp; t < pos; t += 32) {
            uint2 kp = kc_u2[(size_t)t * 32 + lane];
            uint2 vp = vc_u2[(size_t)t * 32 + lane];
            float qk = fmaf(qv[0], bf16_lo(kp.x), fmaf(qv[1], bf16_hi(kp.x), fmaf(qv[2], bf16_lo(kp.y), qv[3] * bf16_hi(kp.y))));
            #pragma unroll
            for (int off = 16; off >= 1; off >>= 1) qk += __shfl_xor_sync(0xffffffffu, qk, off);
            float m_new = fmaxf(m_w, qk);
            float alpha = __expf(m_w - m_new);
            float p = __expf(qk - m_new);
            m_w = m_new;
            l_w = l_w * alpha + p;
            ov[0] = fmaf(p, bf16_lo(vp.x), ov[0] * alpha);
            ov[1] = fmaf(p, bf16_hi(vp.x), ov[1] * alpha);
            ov[2] = fmaf(p, bf16_lo(vp.y), ov[2] * alpha);
            ov[3] = fmaf(p, bf16_hi(vp.y), ov[3] * alpha);
        }
    }
    if (warp == 0) {
        float qk = 0.0f;
        #pragma unroll
        for (int e = 0; e < kLaneElems; ++e) qk = fmaf(qv[e], s_k_cur[lane * kLaneElems + e], qk);
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) qk += __shfl_xor_sync(0xffffffffu, qk, off);
        float m_new = fmaxf(m_w, qk);
        float alpha = __expf(m_w - m_new);
        float p = __expf(qk - m_new);
        m_w = m_new;
        l_w = l_w * alpha + p;
        #pragma unroll
        for (int e = 0; e < kLaneElems; ++e) ov[e] = fmaf(p, s_v_cur[lane * kLaneElems + e], ov[e] * alpha);
    }

    __shared__ float s_wm[32];
    __shared__ float s_wl[32];
    __shared__ float s_wo[32][kHeadDim + 2];
    if (lane == 0) { s_wm[warp] = m_w; s_wl[warp] = l_w; }
    #pragma unroll
    for (int e = 0; e < kLaneElems; ++e) s_wo[warp][lane * kLaneElems + e] = ov[e];
    __syncthreads();

    if (warp == 0) {
        float mw = (s_wl[lane] > 0.0f) ? s_wm[lane] : -1e30f;
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) mw = fmaxf(mw, __shfl_xor_sync(0xffffffffu, mw, off));
        __shared__ float s_wsc[32];
        s_wsc[lane] = (s_wl[lane] > 0.0f) ? __expf(s_wm[lane] - mw) : 0.0f;
        __syncwarp();
        float lg = 0.0f;
        float rv[kLaneElems];
        #pragma unroll
        for (int e = 0; e < kLaneElems; ++e) rv[e] = 0.0f;
        #pragma unroll
        for (int w = 0; w < 32; ++w) {
            float sc = s_wsc[w];
            lg += s_wl[w] * sc;
            #pragma unroll
            for (int e = 0; e < kLaneElems; ++e) rv[e] = fmaf(s_wo[w][lane * kLaneElems + e], sc, rv[e]);
        }
        float inv_l = (lg > 0.0f) ? (1.0f / lg) : 0.0f;
        float gate = 1.0f;
        if constexpr (kHasAttnGate) {
            gate = 2.0f / (1.0f + __expf(-__bfloat162float(row_qkv[kQkvDim + qh])));
        }
        float sc = inv_l * gate;
        size_t out_off = ((size_t)b * kNHead + qh) * kHeadDim;
        if constexpr (OUT_F16) {
            __half* yp = reinterpret_cast<__half*>(y_out_void) + out_off;
            #pragma unroll
            for (int e = 0; e < kLaneElems; ++e) yp[lane * kLaneElems + e] = __float2half_rn(rv[e] * sc);
        } else {
            __nv_bfloat16* yp = reinterpret_cast<__nv_bfloat16*>(y_out_void) + out_off;
            #pragma unroll
            for (int e = 0; e < kLaneElems; ++e) yp[lane * kLaneElems + e] = __float2bfloat16_rn(rv[e] * sc);
        }
    }
}

extern "C" __global__ __launch_bounds__(1024, 1) void lam_gqa_s1_w32_bf16(
    const __nv_bfloat16* qg, const __nv_bfloat16* __restrict__ k_static, const __nv_bfloat16* __restrict__ v_static,
    __nv_bfloat16* kc, __nv_bfloat16* vc, __nv_bfloat16* v0, const __nv_bfloat16* __restrict__ gain,
    const int64_t* pos_ptr, __nv_bfloat16* yo, int seq_s, int l0, int pdl
) { lam_gqa_s1_w32_impl<0>(qg, k_static, v_static, kc, vc, v0, gain, pos_ptr, yo, seq_s, l0, pdl); }

extern "C" __global__ __launch_bounds__(1024, 1) void lam_gqa_s1_w32_f16(
    const __nv_bfloat16* qg, const __nv_bfloat16* __restrict__ k_static, const __nv_bfloat16* __restrict__ v_static,
    __nv_bfloat16* kc, __nv_bfloat16* vc, __nv_bfloat16* v0, const __nv_bfloat16* __restrict__ gain,
    const int64_t* pos_ptr, __half* yo, int seq_s, int l0, int pdl
) { lam_gqa_s1_w32_impl<1>(qg, k_static, v_static, kc, vc, v0, gain, pos_ptr, yo, seq_s, l0, pdl); }

#define DEF_GQA_U2(NAME, SP, NW, F16, EP, OUT_TY) \
extern "C" __global__ __launch_bounds__((NW)*32, 4) void NAME( \
    const __nv_bfloat16* qg, const __nv_bfloat16* __restrict__ k_static, const __nv_bfloat16* __restrict__ v_static, \
    __nv_bfloat16* kc, __nv_bfloat16* vc, __nv_bfloat16* v0, const __nv_bfloat16* __restrict__ gain, \
    const int64_t* pos_ptr, float* po, float* pml, uint32_t* dc, OUT_TY* yo, int seq_s, int l0, int pdl \
) { lam_gqa_u2_impl<SP, NW, F16, EP>(qg, k_static, v_static, kc, vc, v0, gain, pos_ptr, po, pml, dc, yo, seq_s, l0, pdl); }

DEF_GQA_U2(lam_gqa_s1_w8_u2_bf16, 1, 8, 0, 1, __nv_bfloat16)
DEF_GQA_U2(lam_gqa_s1_w8_u2_f16,  1, 8, 1, 1, __half)
DEF_GQA_U2(lam_gqa_s4_w4_u2_bf16, 4, 4, 0, 0, __nv_bfloat16)
DEF_GQA_U2(lam_gqa_s4_w4_u2_f16,  4, 4, 1, 0, __half)
DEF_GQA_U2(lam_gqa_s8_w4_u2_bf16, 8, 4, 0, 0, __nv_bfloat16)
DEF_GQA_U2(lam_gqa_s8_w4_u2_f16,  8, 4, 1, 0, __half)

// =========================================================================
// 5. Batched Decode (B=2..32+) 2-Stage Double-Buffered BN=32 Split-K TC GEMM
// =========================================================================
__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ void mma_m16n8k16_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

template<int BM_TILES, int W_MODE, int SPLIT_K>
__device__ __forceinline__ void lam_tc32_db_impl(
    const void* __restrict__ weight,
    const uint8_t* __restrict__ scales,
    const float* __restrict__ global_scale,
    const uint4* x,
    __nv_bfloat16* out_or_x,
    const __nv_bfloat16* x0,
    const float* sq_in_base,
    float* sq_next_base,
    float* partial_c,
    uint32_t* done_cnt,
    int B, int N, int K,
    int ep_mode,
    float alpha_or_scale,
    float lam_r_next,
    float lam_0_next,
    int pdl
) {
    constexpr int BM = BM_TILES * 16;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    const int n_base = blockIdx.x * 32;
    const int b_base = blockIdx.y * BM;
    const int sk_id  = (SPLIT_K > 1) ? blockIdx.z : 0;
    const int k_u4s  = K >> 3;
    const int n_k_tiles_total = k_u4s >> 3; // K / 64
    const int kt_begin = (n_k_tiles_total * sk_id) / SPLIT_K;
    const int kt_end   = (n_k_tiles_total * (sk_id + 1)) / SPLIT_K;
    const uint64_t pol = lam_evict_policy();

    __shared__ uint32_t s_w[2][32][36];
    __shared__ uint32_t s_x[2][BM][36];
    __shared__ float s_inv_rms[BM];

    const int r_loc = tid >> 3;
    const int c_loc = tid & 7;
    const int w_row0 = n_base + r_loc;
    const int w_row1 = n_base + r_loc + 16;
    const bool l0 = w_row0 < N, l1 = w_row1 < N;

    uint4 rw0 = make_uint4(0,0,0,0), rw1 = make_uint4(0,0,0,0);
    uint2 mx0 = make_uint2(0,0), mx1 = make_uint2(0,0);
    uint8_t sb0 = 127, sb1 = 127;
    uint32_t fp0 = 0, fp1 = 0;

    auto prefetch_w = [&](int kt) {
        int k0 = kt << 3;
        if constexpr (W_MODE == 0) {
            const uint4* wb = reinterpret_cast<const uint4*>(weight);
            rw0 = l0 ? lam_ld_evict(wb + (size_t)w_row0 * k_u4s + k0 + c_loc, pol) : make_uint4(0,0,0,0);
            rw1 = l1 ? lam_ld_evict(wb + (size_t)w_row1 * k_u4s + k0 + c_loc, pol) : make_uint4(0,0,0,0);
        } else if constexpr (W_MODE == 1) {
            const uint2* wu = reinterpret_cast<const uint2*>(weight);
            mx0 = l0 ? lam_ld_evict_u2(wu + (size_t)w_row0 * k_u4s + k0 + c_loc, pol) : make_uint2(0,0);
            mx1 = l1 ? lam_ld_evict_u2(wu + (size_t)w_row1 * k_u4s + k0 + c_loc, pol) : make_uint2(0,0);
            sb0 = l0 ? __ldg(scales + (size_t)w_row0 * (K >> 5) + ((k0 + c_loc) >> 2)) : 127;
            sb1 = l1 ? __ldg(scales + (size_t)w_row1 * (K >> 5) + ((k0 + c_loc) >> 2)) : 127;
        } else {
            const uint32_t* wu = reinterpret_cast<const uint32_t*>(weight);
            fp0 = l0 ? __ldg(wu + (size_t)w_row0 * k_u4s + k0 + c_loc) : 0u;
            fp1 = l1 ? __ldg(wu + (size_t)w_row1 * k_u4s + k0 + c_loc) : 0u;
            sb0 = l0 ? __ldg(scales + (size_t)w_row0 * (K >> 4) + ((k0 + c_loc) >> 1)) : 0;
            sb1 = l1 ? __ldg(scales + (size_t)w_row1 * (K >> 4) + ((k0 + c_loc) >> 1)) : 0;
        }
    };

    auto store_w_smem = [&](int stage) {
        if constexpr (W_MODE == 0) {
            s_w[stage][r_loc][c_loc*4+0] = rw0.x; s_w[stage][r_loc][c_loc*4+1] = rw0.y;
            s_w[stage][r_loc][c_loc*4+2] = rw0.z; s_w[stage][r_loc][c_loc*4+3] = rw0.w;
            s_w[stage][r_loc+16][c_loc*4+0] = rw1.x; s_w[stage][r_loc+16][c_loc*4+1] = rw1.y;
            s_w[stage][r_loc+16][c_loc*4+2] = rw1.z; s_w[stage][r_loc+16][c_loc*4+3] = rw1.w;
        } else if constexpr (W_MODE == 1) {
            auto deq_mx = [&](uint2 w8, uint8_t sb, int dst_r) {
                float sc = ue8m0_to_f32(sb);
                float2 p0 = e4m3x2_to_f2(w8.x & 0xffffu), p1 = e4m3x2_to_f2(w8.x >> 16);
                float2 p2 = e4m3x2_to_f2(w8.y & 0xffffu), p3 = e4m3x2_to_f2(w8.y >> 16);
                s_w[stage][dst_r][c_loc*4+0] = pack_bf16x2_fast(p0.x * sc, p0.y * sc);
                s_w[stage][dst_r][c_loc*4+1] = pack_bf16x2_fast(p1.x * sc, p1.y * sc);
                s_w[stage][dst_r][c_loc*4+2] = pack_bf16x2_fast(p2.x * sc, p2.y * sc);
                s_w[stage][dst_r][c_loc*4+3] = pack_bf16x2_fast(p3.x * sc, p3.y * sc);
            };
            deq_mx(mx0, sb0, r_loc);
            deq_mx(mx1, sb1, r_loc + 16);
        } else {
            auto deq_fp4 = [&](uint32_t w8, uint8_t sb, int dst_r) {
                uint32_t sc_h2_bits;
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(sc_h2_bits) : "h"(static_cast<uint16_t>(sb)));
                __half sc_h = __low2half(*reinterpret_cast<const __half2*>(&sc_h2_bits));
                __half2 sc_h2 = __half2half2(sc_h);
                uint32_t a, b, c, dd;
#if LAM_SM120
                asm("{ .reg .b8 b0, b1, b2, b3; mov.b32 {b0, b1, b2, b3}, %4; "
                    "cvt.rn.f16x2.e2m1x2 %0, b0; cvt.rn.f16x2.e2m1x2 %1, b1; "
                    "cvt.rn.f16x2.e2m1x2 %2, b2; cvt.rn.f16x2.e2m1x2 %3, b3; }"
                    : "=r"(a), "=r"(b), "=r"(c), "=r"(dd) : "r"(w8));
#else
                a = e2m1x2_to_f16x2_sm89(w8 & 0xffu);
                b = e2m1x2_to_f16x2_sm89((w8 >> 8) & 0xffu);
                c = e2m1x2_to_f16x2_sm89((w8 >> 16) & 0xffu);
                dd = e2m1x2_to_f16x2_sm89((w8 >> 24) & 0xffu);
#endif
                __half2 h0 = __hmul2(*reinterpret_cast<const __half2*>(&a), sc_h2);
                __half2 h1 = __hmul2(*reinterpret_cast<const __half2*>(&b), sc_h2);
                __half2 h2 = __hmul2(*reinterpret_cast<const __half2*>(&c), sc_h2);
                __half2 h3 = __hmul2(*reinterpret_cast<const __half2*>(&dd), sc_h2);
                s_w[stage][dst_r][c_loc*4+0] = *reinterpret_cast<const uint32_t*>(&h0);
                s_w[stage][dst_r][c_loc*4+1] = *reinterpret_cast<const uint32_t*>(&h1);
                s_w[stage][dst_r][c_loc*4+2] = *reinterpret_cast<const uint32_t*>(&h2);
                s_w[stage][dst_r][c_loc*4+3] = *reinterpret_cast<const uint32_t*>(&h3);
            };
            deq_fp4(fp0, sb0, r_loc);
            deq_fp4(fp1, sb1, r_loc + 16);
        }
    };

    auto store_x_smem = [&](int stage, const uint4 rx[BM_TILES]) {
        #pragma unroll
        for (int mt = 0; mt < BM_TILES; ++mt) {
            if constexpr (W_MODE == 2) {
                __half2 h0 = __floats2half2_rn(bf16_lo(rx[mt].x), bf16_hi(rx[mt].x));
                __half2 h1 = __floats2half2_rn(bf16_lo(rx[mt].y), bf16_hi(rx[mt].y));
                __half2 h2 = __floats2half2_rn(bf16_lo(rx[mt].z), bf16_hi(rx[mt].z));
                __half2 h3 = __floats2half2_rn(bf16_lo(rx[mt].w), bf16_hi(rx[mt].w));
                s_x[stage][mt*16+r_loc][c_loc*4+0] = *reinterpret_cast<const uint32_t*>(&h0);
                s_x[stage][mt*16+r_loc][c_loc*4+1] = *reinterpret_cast<const uint32_t*>(&h1);
                s_x[stage][mt*16+r_loc][c_loc*4+2] = *reinterpret_cast<const uint32_t*>(&h2);
                s_x[stage][mt*16+r_loc][c_loc*4+3] = *reinterpret_cast<const uint32_t*>(&h3);
            } else {
                s_x[stage][mt*16+r_loc][c_loc*4+0] = rx[mt].x;
                s_x[stage][mt*16+r_loc][c_loc*4+1] = rx[mt].y;
                s_x[stage][mt*16+r_loc][c_loc*4+2] = rx[mt].z;
                s_x[stage][mt*16+r_loc][c_loc*4+3] = rx[mt].w;
            }
        }
    };

    if (kt_begin < kt_end) prefetch_w(kt_begin);
    if (pdl) lam_pdl_wait();

    if (ep_mode <= 1) {
        #pragma unroll
        for (int mt = 0; mt < BM_TILES; ++mt) {
            int rm = mt * 16 + (tid >> 3);
            int bk = tid & 7;
            int gb = b_base + rm;
            float v = (gb < B) ? sq_in_base[(size_t)gb * kSqRowF32 + bk * kSqStride] : 0.0f;
            v += __shfl_xor_sync(0xffffffffu, v, 4);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            if (bk == 0) s_inv_rms[rm] = rsqrtf(v * kInvD + kRmsEps);
        }
    }

    uint4 rx[BM_TILES];
    if (kt_begin < kt_end) {
        int k0 = kt_begin << 3;
        #pragma unroll
        for (int mt = 0; mt < BM_TILES; ++mt) {
            int xr = b_base + mt * 16 + r_loc;
            rx[mt] = (xr < B) ? x[(size_t)xr * k_u4s + k0 + c_loc] : make_uint4(0,0,0,0);
        }
        store_w_smem(0);
        store_x_smem(0, rx);
    }
    __syncthreads();

    float d[BM_TILES][4];
    #pragma unroll
    for (int mt = 0; mt < BM_TILES; ++mt) d[mt][0] = d[mt][1] = d[mt][2] = d[mt][3] = 0.0f;

    const int wn = warp * 8 + gid;
    int stage = 0;
    for (int kt = kt_begin; kt < kt_end; ++kt) {
        const bool has_nxt = (kt + 1 < kt_end);
        if (has_nxt) {
            prefetch_w(kt + 1);
            int k0_nxt = (kt + 1) << 3;
            #pragma unroll
            for (int mt = 0; mt < BM_TILES; ++mt) {
                int xr = b_base + mt * 16 + r_loc;
                rx[mt] = (xr < B) ? x[(size_t)xr * k_u4s + k0_nxt + c_loc] : make_uint4(0,0,0,0);
            }
        }
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int ko = ks * 8;
            uint32_t b0 = s_w[stage][wn][ko + tig];
            uint32_t b1 = s_w[stage][wn][ko + tig + 4];
            #pragma unroll
            for (int mt = 0; mt < BM_TILES; ++mt) {
                int mr = mt * 16 + gid;
                uint32_t a0 = s_x[stage][mr][ko + tig];
                uint32_t a1 = s_x[stage][mr + 8][ko + tig];
                uint32_t a2 = s_x[stage][mr][ko + tig + 4];
                uint32_t a3 = s_x[stage][mr + 8][ko + tig + 4];
                if constexpr (W_MODE == 2) {
                    mma_m16n8k16_f16(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0, a1, a2, a3, b0, b1);
                } else {
                    mma_m16n8k16_bf16(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0, a1, a2, a3, b0, b1);
                }
            }
        }
        if (has_nxt) {
            stage ^= 1;
            store_w_smem(stage);
            store_x_smem(stage, rx);
            __syncthreads();
        }
    }

    const int col0 = n_base + warp * 8 + tig * 2;
    const int col1 = col0 + 1;
    float ow0 = 1.0f, ow1 = 1.0f;
    if constexpr (W_MODE == 2) {
        ow0 = (col0 < N) ? __ldg(global_scale + col0) : 1.0f;
        ow1 = (col1 < N) ? __ldg(global_scale + col1) : 1.0f;
    }

    if constexpr (SPLIT_K == 1) {
        if (pdl) lam_pdl_trigger();
        const int bk = static_cast<int>(blockIdx.x) & (kSqBuckets - 1);
        auto emit_pair = [&](int m_loc, float v0, float v1) {
            int gb = b_base + m_loc;
            float sq_v = 0.0f;
            if (gb < B) {
                if (ep_mode <= 1) {
                    float ir = s_inv_rms[m_loc];
                    auto w_el = [&](int col, float val, float ow) {
                        if (col < N) {
                            float x_v = val * ow * ir * alpha_or_scale;
                            if (ep_mode == 1) x_v = apply_mlp_act(x_v);
                            out_or_x[(size_t)gb * (size_t)N + col] = __float2bfloat16_rn(x_v);
                        }
                    };
                    w_el(col0, v0, ow0);
                    w_el(col1, v1, ow1);
                } else {
                    auto w_res = [&](int col, float val, float ow) -> float {
                        if (col >= N) return 0.0f;
                        size_t oi = (size_t)gb * (size_t)N + col;
                        float rv = fmaf(alpha_or_scale * ow, val, __bfloat162float(out_or_x[oi]));
                        __nv_bfloat16 vb = __float2bfloat16_rn(rv);
                        if (ep_mode == 3) {
                            float vx = fmaf(lam_r_next, __bfloat162float(vb), lam_0_next * __bfloat162float(x0[oi]));
                            vb = __float2bfloat16_rn(vx);
                        }
                        out_or_x[oi] = vb;
                        float vr = __bfloat162float(vb);
                        return vr * vr;
                    };
                    sq_v = w_res(col0, v0, ow0) + w_res(col1, v1, ow1);
                }
            }
            if (ep_mode >= 2) {
                sq_v += __shfl_xor_sync(0xffffffffu, sq_v, 2);
                sq_v += __shfl_xor_sync(0xffffffffu, sq_v, 1);
                if (tig == 0 && gb < B) {
                    atomicAdd(&sq_next_base[(size_t)gb * kSqRowF32 + bk * kSqStride], sq_v);
                }
            }
        };
        #pragma unroll
        for (int mt = 0; mt < BM_TILES; ++mt) {
            emit_pair(mt * 16 + gid, d[mt][0], d[mt][1]);
            emit_pair(mt * 16 + gid + 8, d[mt][2], d[mt][3]);
        }
    } else {
        const size_t tile_id = (size_t)blockIdx.y * (size_t)gridDim.x + (size_t)blockIdx.x;
        const size_t tile_elems = (size_t)BM * 32;
        float* pc = partial_c + (tile_id * SPLIT_K + sk_id) * tile_elems;
        #pragma unroll
        for (int mt = 0; mt < BM_TILES; ++mt) {
            int r0 = mt * 16 + gid, r1 = r0 + 8;
            int c0 = warp * 8 + tig * 2;
            pc[r0 * 32 + c0] = d[mt][0];
            pc[r0 * 32 + c0 + 1] = d[mt][1];
            pc[r1 * 32 + c0] = d[mt][2];
            pc[r1 * 32 + c0 + 1] = d[mt][3];
        }
        __syncthreads();
        __shared__ uint32_t s_last;
        if (tid == 0) {
            asm volatile("fence.acq_rel.gpu;" ::: "memory");
            uint32_t old = atomicAdd(&done_cnt[tile_id], 1u);
            if (old == (uint32_t)(SPLIT_K - 1)) {
                atomicExch(&done_cnt[tile_id], 0u);
                s_last = 1u;
            } else {
                s_last = 0u;
            }
        }
        __syncthreads();
        if (!s_last) return;
        if (pdl) lam_pdl_trigger();
        asm volatile("fence.acq_rel.gpu;" ::: "memory");

        const int bk = static_cast<int>(blockIdx.x) & (kSqBuckets - 1);
        const float* pc_base = partial_c + (tile_id * SPLIT_K) * tile_elems;
        for (int idx = tid; idx < BM * 32; idx += 128) {
            int m_loc = idx >> 5;
            int n_loc = idx & 31;
            int gb = b_base + m_loc;
            int gn = n_base + n_loc;
            float sq_v = 0.0f;
            if (gb < B && gn < N) {
                float sum = 0.0f;
                #pragma unroll
                for (int sp = 0; sp < SPLIT_K; ++sp) sum += pc_base[(size_t)sp * tile_elems + idx];
                float ow = (W_MODE == 2) ? __ldg(global_scale + gn) : 1.0f;
                size_t oi = (size_t)gb * (size_t)N + gn;
                if (ep_mode <= 1) {
                    float x_v = sum * ow * s_inv_rms[m_loc] * alpha_or_scale;
                    if (ep_mode == 1) x_v = apply_mlp_act(x_v);
                    out_or_x[oi] = __float2bfloat16_rn(x_v);
                } else {
                    float rv = fmaf(alpha_or_scale * ow, sum, __bfloat162float(out_or_x[oi]));
                    __nv_bfloat16 vb = __float2bfloat16_rn(rv);
                    if (ep_mode == 3) {
                        float vx = fmaf(lam_r_next, __bfloat162float(vb), lam_0_next * __bfloat162float(x0[oi]));
                        vb = __float2bfloat16_rn(vx);
                    }
                    out_or_x[oi] = vb;
                    float vr = __bfloat162float(vb);
                    sq_v = vr * vr;
                }
            }
            if (ep_mode >= 2) {
                #pragma unroll
                for (int off = 16; off >= 1; off >>= 1) sq_v += __shfl_xor_sync(0xffffffffu, sq_v, off);
                if (n_loc == 0 && gb < B) {
                    atomicAdd(&sq_next_base[(size_t)gb * kSqRowF32 + bk * kSqStride], sq_v);
                }
            }
        }
    }
}

#define DEF_TC32(NAME, BMT, WM, SK) \
extern "C" __global__ __launch_bounds__(128, 4) void NAME( \
    const void* __restrict__ weight, const uint8_t* __restrict__ scales, const float* __restrict__ global_scale, \
    const uint4* x, __nv_bfloat16* out_or_x, const __nv_bfloat16* x0, \
    const float* sq_in, float* sq_next, float* partial_c, uint32_t* done_cnt, \
    int B, int N, int K, int ep_mode, float alpha_sc, float lr, float l0, int pdl \
) { lam_tc32_db_impl<BMT, WM, SK>(weight, scales, global_scale, x, out_or_x, x0, sq_in, sq_next, partial_c, done_cnt, B, N, K, ep_mode, alpha_sc, lr, l0, pdl); }

DEF_TC32(lam_tc32_bf16_b16_sk1,  1, 0, 1)
DEF_TC32(lam_tc32_bf16_b16_sk2,  1, 0, 2)
DEF_TC32(lam_tc32_bf16_b16_sk4,  1, 0, 4)
DEF_TC32(lam_tc32_bf16_b16_sk8,  1, 0, 8)
DEF_TC32(lam_tc32_bf16_b32_sk1,  2, 0, 1)
DEF_TC32(lam_tc32_bf16_b32_sk2,  2, 0, 2)
DEF_TC32(lam_tc32_bf16_b32_sk4,  2, 0, 4)
DEF_TC32(lam_tc32_bf16_b32_sk8,  2, 0, 8)

DEF_TC32(lam_tc32_mxfp8_b16_sk1, 1, 1, 1)
DEF_TC32(lam_tc32_mxfp8_b16_sk2, 1, 1, 2)
DEF_TC32(lam_tc32_mxfp8_b16_sk4, 1, 1, 4)
DEF_TC32(lam_tc32_mxfp8_b16_sk8, 1, 1, 8)
DEF_TC32(lam_tc32_mxfp8_b32_sk1, 2, 1, 1)
DEF_TC32(lam_tc32_mxfp8_b32_sk2, 2, 1, 2)
DEF_TC32(lam_tc32_mxfp8_b32_sk4, 2, 1, 4)
DEF_TC32(lam_tc32_mxfp8_b32_sk8, 2, 1, 8)

DEF_TC32(lam_tc32_nvfp4_b16_sk1, 1, 2, 1)
DEF_TC32(lam_tc32_nvfp4_b16_sk2, 1, 2, 2)
DEF_TC32(lam_tc32_nvfp4_b16_sk4, 1, 2, 4)
DEF_TC32(lam_tc32_nvfp4_b16_sk8, 1, 2, 8)
DEF_TC32(lam_tc32_nvfp4_b32_sk1, 2, 2, 1)
DEF_TC32(lam_tc32_nvfp4_b32_sk2, 2, 2, 2)
DEF_TC32(lam_tc32_nvfp4_b32_sk4, 2, 2, 4)
DEF_TC32(lam_tc32_nvfp4_b32_sk8, 2, 2, 8)
"""


def render_fused_decode_cuda(cfg: FusedDecodeConfig) -> str:
    """Render compile-time-specialized CUDA C++ source for ``cfg``."""
    lay = _derive_layout(cfg)
    attn_scale = 1.0 / math.sqrt(float(cfg.head_dim))
    header = (
        f"static constexpr int kNLayer = {cfg.n_layer};\n"
        f"static constexpr int kNEmbd = {cfg.n_embd};\n"
        f"static constexpr int kNHead = {cfg.n_head};\n"
        f"static constexpr int kNKvHead = {cfg.n_kv_head};\n"
        f"static constexpr int kGqaRatio = {cfg.gqa_ratio};\n"
        f"static constexpr int kHeadDim = {cfg.head_dim};\n"
        f"static constexpr int kQDim = {cfg.q_dim};\n"
        f"static constexpr int kKvDim = {cfg.kv_dim};\n"
        f"static constexpr int kQkvDim = {cfg.qkv_dim};\n"
        f"static constexpr int kQkvGateDim = {cfg.qkv_gate_dim};\n"
        f"static constexpr int kSqSlots = {cfg.sq_slots};\n"
        f"static constexpr float kRmsEps = {cfg.rms_eps:.10g}f;\n"
        f"static constexpr float kAttnScale = {attn_scale:.10g}f;\n"
        f"static constexpr int kMlpAct = {_MLP_ACT_IDS[cfg.mlp_act]};\n"
        f"static constexpr bool kHasAttnGate = {'true' if cfg.has_attn_gate else 'false'};\n"
        f"static constexpr bool kHasQkNorm = {'true' if cfg.has_qk_norm else 'false'};\n"
        f"static constexpr bool kHasValueResidual = {'true' if cfg.has_value_residual else 'false'};\n"
        f"static constexpr int kDU4 = {lay['d_u4']};\n"
        f"static constexpr int kEmbedWarps = {lay['embed_warps']};\n"
        f"static constexpr int kEmbedThreads = {lay['embed_threads']};\n"
        f"static constexpr int kDBf16Steps = {lay['d_bf16_steps']};\n"
        f"static constexpr int kDBf16Hoist = {lay['d_bf16_hoist']};\n"
        f"static constexpr int kWoRowsBf16 = {lay['wo_rows_bf16']};\n"
        f"static constexpr int kWoThreadsBf16 = {lay['wo_threads_bf16']};\n"
        f"static constexpr int kMlpU4 = {lay['mlp_u4']};\n"
        f"static constexpr int kMlpBf16Threads = {lay['mlp_bf16_threads']};\n"
        f"static constexpr int kMlpBf16Warps = {lay['mlp_bf16_warps']};\n"
        f"static constexpr int kMlpBf16Steps = {lay['mlp_bf16_steps']};\n"
        f"static constexpr int kMlpBf16Hoist = {lay['mlp_bf16_hoist']};\n"
        f"static constexpr int kDMxU4 = {lay['d_mx_u4']};\n"
        f"static constexpr int kDMxSc = {lay['d_mx_sc']};\n"
        f"static constexpr int kDMxSteps = {lay['d_mx_steps']};\n"
        f"static constexpr int kDMxHoist = {lay['d_mx_hoist']};\n"
        f"static constexpr int kWoRowsMx = {lay['wo_rows_mx']};\n"
        f"static constexpr int kWoThreadsMx = {lay['wo_threads_mx']};\n"
        f"static constexpr int kMlpMxU4 = {lay['mlp_mx_u4']};\n"
        f"static constexpr int kMlpMxSc = {lay['mlp_mx_sc']};\n"
        f"static constexpr int kMlpMxTpr = {lay['mlp_mx_tpr']};\n"
        f"static constexpr int kMlpMxRows = {lay['mlp_mx_rows']};\n"
        f"static constexpr int kMlpMxSteps = {lay['mlp_mx_steps']};\n"
        f"static constexpr int kMlpMxHoist = {lay['mlp_mx_hoist']};\n"
        f"static constexpr int kDNvU4 = {lay['d_nv_u4']};\n"
        f"static constexpr int kDNvSteps = {lay['d_nv_steps']};\n"
        f"static constexpr int kDNvHoist = {lay['d_nv_hoist']};\n"
        f"static constexpr int kWoRowsNv = {lay['wo_rows_nv']};\n"
        f"static constexpr int kWoThreadsNv = {lay['wo_threads_nv']};\n"
        f"static constexpr int kWoWarpsNv = {lay['wo_warps_nv']};\n"
        f"static constexpr int kMlpNvU4 = {lay['mlp_nv_u4']};\n"
        f"static constexpr int kMlpNvTpr = {lay['mlp_nv_tpr']};\n"
        f"static constexpr int kMlpNvRows = {lay['mlp_nv_rows']};\n"
        f"static constexpr int kMlpNvSteps = {lay['mlp_nv_steps']};\n"
        f"static constexpr int kMlpNvHoist = {lay['mlp_nv_hoist']};\n"
    )
    return header + _FUSED_DECODE_CUDA_BODY


def _torch_arch(torch_mod: Any) -> str:
    major, _minor = torch_mod.cuda.get_device_capability()
    return "sm_120a" if major >= 12 else "sm_89"


class _FusedDecodeKernelCache:
    """Lazy compiler and handle cache keyed by ``(arch, cfg.kernel_signature())``."""

    def __init__(self) -> None:
        self._runner: CudaKernelRunner | None = None
        self._cubin_by_key: dict[tuple[str, tuple[Any, ...]], Any] = {}
        self._funcs: dict[tuple[str, tuple[Any, ...], str], ctypes.c_void_p] = {}

    def runner(self) -> CudaKernelRunner:
        if self._runner is None:
            self._runner = CudaKernelRunner()
        return self._runner

    def get(self, arch: str, cfg: FusedDecodeConfig, symbol: str) -> ctypes.c_void_p:
        sig = cfg.kernel_signature()
        fkey = (arch, sig, symbol)
        fn = self._funcs.get(fkey)
        if fn is not None:
            return fn
        ckey = (arch, sig)
        cubin = self._cubin_by_key.get(ckey)
        if cubin is None:
            rt = get_runtime()
            cubin = rt.compile_cubin(render_fused_decode_cuda(cfg), arch)
            self._cubin_by_key[ckey] = cubin
        fn = self.runner().load_cubin(cubin, symbol)
        self._funcs[fkey] = fn
        return fn


_KERNEL_CACHE = _FusedDecodeKernelCache()


# ---------------------------------------------------------------------------
# Weight Quantizers (1x32 OCP MXFP8 and 1x16 NVFP4 with per-row F32 outer)
# ---------------------------------------------------------------------------


def quantize_mxfp8(w_bf16: Any) -> tuple[Any, Any]:
    """Quantize a 2D BF16 weight matrix ``[M, K]`` (``K % 32 == 0``) to 1x32 OCP MXFP8.

    Returns ``(w_e4m3_u8 [M, K], scales_ue8m0_u8 [M, K // 32])``.
    """
    from .torch_backend import laminar_mxfp8_quantize

    return laminar_mxfp8_quantize(w_bf16.contiguous())


def quantize_nvfp4(w_bf16: Any) -> tuple[Any, Any, Any]:
    """Quantize a 2D BF16 weight matrix ``[M, K]`` (``K % 32 == 0``) to 1x16 NVFP4.

    Uses exact E2M1 levels ``{0, 0.5, 1, 1.5, 2, 3, 4, 6}``, FP8 E4M3 per-16 block
    scales, and per-row F32 outer scales ``outer[m] = row_amax[m] / (6.0 * 448.0)``
    so fused QKV/gate projections and outlier-heavy LM heads retain dynamic range.

    Returns ``(w_packed_u8 [M, K // 2], scales_e4m3_u8 [M, K // 16], outer_f32 [M])``.
    """
    import torch

    w = w_bf16.detach().float().contiguous()
    m, k = int(w.shape[0]), int(w.shape[1])
    if k % 32 != 0:
        raise ValueError(f"NVFP4 quantization requires K % 32 == 0, got {k}")

    row_amax = w.abs().amax(dim=-1)
    outer = torch.where(row_amax > 0.0, row_amax / (6.0 * 448.0), torch.ones_like(row_amax)).contiguous()
    w_blocks = w.view(m, k // 16, 16)
    blk_amax = w_blocks.abs().amax(dim=-1)
    raw_sc = (blk_amax / (6.0 * outer.unsqueeze(-1)).clamp_min(1e-30)).clamp(max=448.0)
    sc_fp8 = raw_sc.to(torch.float8_e4m3fn)
    sc_u8 = sc_fp8.view(torch.uint8).contiguous()
    sc_f32 = sc_fp8.float()

    denom = (sc_f32 * outer.unsqueeze(-1)).unsqueeze(-1)
    norm = torch.where(denom > 0.0, w_blocks / denom.clamp_min(1e-30), torch.zeros_like(w_blocks))
    sign = (norm < 0).to(torch.uint8) << 3
    a = norm.abs()

    code = torch.zeros_like(sign)
    code = torch.where(a >= 0.25, torch.full_like(code, 1), code)
    code = torch.where(a > 0.75, torch.full_like(code, 2), code)
    code = torch.where(a >= 1.25, torch.full_like(code, 3), code)
    code = torch.where(a > 1.75, torch.full_like(code, 4), code)
    code = torch.where(a >= 2.50, torch.full_like(code, 5), code)
    code = torch.where(a > 3.50, torch.full_like(code, 6), code)
    code = torch.where(a >= 5.00, torch.full_like(code, 7), code)
    nibbles = (sign | code).view(m, k // 2, 2)
    packed = (nibbles[..., 0] | (nibbles[..., 1] << 4)).contiguous()
    return packed, sc_u8, outer


# ---------------------------------------------------------------------------
# Pre-packed Layer & Generic Zero-Alloc CUDA-Graph-Capturable Decode Runner
# ---------------------------------------------------------------------------


@dataclass
class QuantLinear:
    """Single quantized (or BF16) weight matrix ready for Laminar fused decode."""

    w: Any
    scales: Any | None
    outer: Any | None  # (M,) float32 for NVFP4
    out_features: int
    in_features: int


@dataclass
class FusedDecodeLayer:
    """Pre-packed per-layer weights & optional residual hyperparameters."""

    qkv_gate: QuantLinear
    w_o: QuantLinear
    w_fc: QuantLinear
    w_mlp_proj: QuantLinear
    v_lam: Any | None = None  # (n_kv_head,) bf16
    alpha_attn: float = 1.0
    alpha_mlp: float = 1.0
    lam_r_next: float = 1.0
    lam_0_next: float = 0.0
    has_x0_next: bool = False


@dataclass
class FusedLayerWeights:
    """Raw BF16 per-layer tensors passed to ``FusedDecodePlan``."""

    w_qkv: Any
    w_o: Any
    w_fc: Any
    w_mlp_proj: Any
    w_gate: Any | None = None
    v_lam: Any | None = None
    alpha_attn: float = 1.0
    alpha_mlp: float = 1.0
    lam_r_next: float = 1.0
    lam_0_next: float = 0.0
    has_x0_next: bool = False


# Registry for torch.library.custom_op dispatch by integer plan_id (CUDA-Graph safe)
_PLAN_REGISTRY: dict[int, weakref.ref[FusedDecodePlan]] = {}
_NEXT_PLAN_ID = 1
_CUSTOM_OP_REGISTERED = False


def _ensure_custom_op_registered() -> None:
    global _CUSTOM_OP_REGISTERED
    if _CUSTOM_OP_REGISTERED:
        return
    import torch

    if not hasattr(torch, "library") or not hasattr(torch.library, "custom_op"):
        return

    @torch.library.custom_op(
        "laminar::fused_decode_step",
        mutates_args=("k_cache", "v_cache"),
        schema="(int plan_id, Tensor token, Tensor pos_idx, Tensor(a!) k_cache, Tensor(b!) v_cache) -> Tensor",
    )
    def _fused_decode_step_op(
        plan_id: Any,
        token: Any,
        pos_idx: Any,
        k_cache: Any,
        v_cache: Any,
    ) -> Any:
        ref = _PLAN_REGISTRY.get(int(plan_id))
        plan = ref() if ref is not None else None
        if plan is None:
            raise RuntimeError(f"Unknown or garbage-collected FusedDecodePlan id={plan_id}")
        return plan.decode_step(token, pos_idx, k_cache, v_cache)

    @_fused_decode_step_op.register_fake
    def _fused_decode_step_fake(
        plan_id: Any,
        token: Any,
        pos_idx: Any,
        k_cache: Any,
        v_cache: Any,
    ) -> Any:
        ref = _PLAN_REGISTRY.get(int(plan_id))
        plan = ref() if ref is not None else None
        vocab = plan.config.vocab_size if plan is not None else 32768
        return torch.empty((token.shape[0], vocab), dtype=torch.bfloat16, device=token.device)

    _CUSTOM_OP_REGISTERED = True


class FusedDecodePlan:
    """Generic zero-allocation, 100% CUDA-Graph-capturable Transformer decode engine."""

    def __init__(
        self,
        config: FusedDecodeConfig,
        *,
        wte: Any,
        cos_table: Any,
        sin_table: Any,
        layers: Sequence[FusedLayerWeights],
        lm_head_w: Any,
        quant: str = "bf16",
        use_pdl: bool | None = None,
        gqa_b1_splits: int = 1,
    ) -> None:
        global _NEXT_PLAN_ID
        import torch

        quant_norm = quant.strip().lower()
        if quant_norm not in ("bf16", "mxfp8", "nvfp4"):
            raise ValueError(f"Unsupported quant mode {quant!r}; expected 'bf16', 'mxfp8', or 'nvfp4'")
        if gqa_b1_splits not in (1, 4, 8):
            raise ValueError(f"gqa_b1_splits must be 1, 4, or 8, got {gqa_b1_splits}")
        if len(layers) != config.n_layer:
            raise ValueError(f"Expected {config.n_layer} layers, got {len(layers)}")

        self.config = config
        self._layout = _derive_layout(config)
        self.quant = quant_norm
        self.gqa_b1_splits = int(gqa_b1_splits)
        self.device = wte.device
        self.arch = _torch_arch(torch)
        self.use_pdl = (self.arch == "sm_120a") if use_pdl is None else (bool(use_pdl) and self.arch == "sm_120a")

        self.n_layer = config.n_layer
        self.seq_len = config.seq_len
        self.vocab_size = config.vocab_size
        self.n_embd = config.n_embd
        self.logit_scale = float(config.logit_scale)

        self.wte = wte.detach().to(torch.bfloat16).contiguous()
        self.cos_table = cos_table.detach().to(torch.bfloat16).view(self.seq_len, config.head_dim // 2).contiguous()
        self.sin_table = sin_table.detach().to(torch.bfloat16).view(self.seq_len, config.head_dim // 2).contiguous()

        def pack_lin(w_bf16: torch.Tensor) -> QuantLinear:
            wc = w_bf16.detach().to(torch.bfloat16).contiguous()
            out_f, in_f = int(wc.shape[0]), int(wc.shape[1])
            if quant_norm == "bf16":
                return QuantLinear(wc, None, None, out_f, in_f)
            if quant_norm == "mxfp8":
                wq, wsc = quantize_mxfp8(wc)
                return QuantLinear(wq, wsc, None, out_f, in_f)
            wq, wsc, outer = quantize_nvfp4(wc)
            return QuantLinear(wq, wsc, outer, out_f, in_f)

        self.layers: list[FusedDecodeLayer] = []
        for lw in layers:
            w_qkv = lw.w_qkv.detach().to(torch.bfloat16)
            if config.has_attn_gate:
                if lw.w_gate is not None:
                    w_gate = lw.w_gate.detach().to(torch.bfloat16)
                else:
                    w_gate = torch.zeros((config.n_head, config.n_embd), dtype=torch.bfloat16, device=self.device)
                w_qg = torch.cat((w_qkv, w_gate), dim=0).contiguous()
            else:
                w_qg = w_qkv.contiguous()
            v_lam = (
                lw.v_lam.detach().view(config.n_kv_head).to(torch.bfloat16).contiguous()
                if lw.v_lam is not None
                else None
            )
            self.layers.append(
                FusedDecodeLayer(
                    qkv_gate=pack_lin(w_qg),
                    w_o=pack_lin(lw.w_o),
                    w_fc=pack_lin(lw.w_fc),
                    w_mlp_proj=pack_lin(lw.w_mlp_proj),
                    v_lam=v_lam,
                    alpha_attn=float(lw.alpha_attn),
                    alpha_mlp=float(lw.alpha_mlp),
                    lam_r_next=float(lw.lam_r_next),
                    lam_0_next=float(lw.lam_0_next),
                    has_x0_next=bool(lw.has_x0_next),
                )
            )
        self.lm_head = pack_lin(lm_head_w)
        self._dummy_vlam = torch.zeros((config.n_kv_head,), dtype=torch.bfloat16, device=self.device)

        self.active_weight_bytes = self._compute_active_weight_bytes()
        self._scratch: dict[int, dict[str, Any]] = {}
        self._fns = self._load_functions()

        self.plan_id = _NEXT_PLAN_ID
        _NEXT_PLAN_ID += 1
        _PLAN_REGISTRY[self.plan_id] = weakref.ref(self)
        _ensure_custom_op_registered()

    @classmethod
    def from_module(
        cls,
        model: Any,
        *,
        quant: str = "bf16",
        use_pdl: bool | None = None,
        gqa_b1_splits: int = 1,
        rms_eps: float = 1e-6,
    ) -> FusedDecodePlan:
        """Build a ``FusedDecodePlan`` by inspecting a standard decoder module.

        Expects ``model`` to expose ``wte``, ``lm_head_w``, ``rope_cos``, ``rope_sin``,
        and ``blocks`` (each with ``w_qkv``, ``w_o``, ``w_fc``, ``w_mlp_proj``, and
        optional ``w_gate``, ``v_lam``, ``alpha_attn``, ``alpha_mlp``, ``x0_lambda_r``,
        ``x0_lambda_0``).
        """
        blocks = list(model.blocks)
        if not blocks:
            raise ValueError("model.blocks must be non-empty")
        blk0 = blocks[0]
        n_layer = len(blocks)
        vocab_size = int(model.wte.shape[0])
        n_embd = int(model.wte.shape[1])
        n_head = int(getattr(blk0, "n_head", getattr(getattr(model, "cfg", None), "n_head", 0)))
        n_kv_head = int(getattr(blk0, "n_kv_head", getattr(model, "n_kv_head", n_head)))
        head_dim = int(getattr(blk0, "head_dim", getattr(model, "head_dim", n_embd // n_head)))
        mlp_hidden = int(blk0.w_fc.shape[0])
        seq_len = int(getattr(model, "seq_len", model.rope_cos.shape[-2]))

        cfg_obj = getattr(model, "cfg", None)
        mlp_act = str(getattr(cfg_obj, "mlp_act", "relu2" if getattr(blk0, "is_relu2", False) else "gelu"))
        has_attn_gate = any(getattr(b, "w_gate", None) is not None for b in blocks)
        has_qk_norm = bool(getattr(blk0, "use_qk_norm", getattr(cfg_obj, "use_qk_norm", False)))
        has_value_residual = any(getattr(b, "v_lam", None) is not None for b in blocks)
        logit_scale = (
            float(model.logit_scale.detach().float().item())
            if getattr(model, "logit_scale", None) is not None
            else 1.0
        )

        config = FusedDecodeConfig(
            n_layer=n_layer,
            n_embd=n_embd,
            n_head=n_head,
            n_kv_head=n_kv_head,
            head_dim=head_dim,
            mlp_hidden=mlp_hidden,
            vocab_size=vocab_size,
            seq_len=seq_len,
            rms_eps=rms_eps,
            mlp_act=mlp_act,
            has_attn_gate=has_attn_gate,
            has_qk_norm=has_qk_norm,
            has_value_residual=has_value_residual,
            logit_scale=logit_scale,
        )

        layer_specs: list[FusedLayerWeights] = []
        for i, blk in enumerate(blocks):
            alpha_attn = (
                float(blk.alpha_attn.float().item()) if getattr(blk, "alpha_attn", None) is not None else 1.0
            )
            alpha_mlp = (
                float(blk.alpha_mlp.float().item()) if getattr(blk, "alpha_mlp", None) is not None else 1.0
            )
            if i + 1 < n_layer and getattr(blocks[i + 1], "x0_lambda_r", None) is not None:
                lam_r_next = float(blocks[i + 1].x0_lambda_r.float().item())
                lam_0_next = float(blocks[i + 1].x0_lambda_0.float().item())
                has_x0_next = True
            else:
                lam_r_next = 1.0
                lam_0_next = 0.0
                has_x0_next = False
            layer_specs.append(
                FusedLayerWeights(
                    w_qkv=blk.w_qkv,
                    w_o=blk.w_o,
                    w_fc=blk.w_fc,
                    w_mlp_proj=blk.w_mlp_proj,
                    w_gate=getattr(blk, "w_gate", None),
                    v_lam=getattr(blk, "v_lam", None),
                    alpha_attn=alpha_attn,
                    alpha_mlp=alpha_mlp,
                    lam_r_next=lam_r_next,
                    lam_0_next=lam_0_next,
                    has_x0_next=has_x0_next,
                )
            )

        return cls(
            config,
            wte=model.wte,
            cos_table=model.rope_cos,
            sin_table=model.rope_sin,
            layers=layer_specs,
            lm_head_w=model.lm_head_w,
            quant=quant,
            use_pdl=use_pdl,
            gqa_b1_splits=gqa_b1_splits,
        )

    def _compute_active_weight_bytes(self) -> int:
        total = 0
        for lp in self.layers:
            for lin in (lp.qkv_gate, lp.w_o, lp.w_fc, lp.w_mlp_proj):
                total += int(lin.w.numel() * lin.w.element_size())
                if lin.scales is not None:
                    total += int(lin.scales.numel() * lin.scales.element_size())
                if lin.outer is not None:
                    total += int(lin.outer.numel() * lin.outer.element_size())
        total += int(self.lm_head.w.numel() * self.lm_head.w.element_size())
        if self.lm_head.scales is not None:
            total += int(self.lm_head.scales.numel() * self.lm_head.scales.element_size())
        if self.lm_head.outer is not None:
            total += int(self.lm_head.outer.numel() * self.lm_head.outer.element_size())
        return total

    def _load_functions(self) -> dict[str, ctypes.c_void_p]:
        syms = [
            "lam_decode_embed_rms",
            "lam_bf16_d_rms_plain",
            "lam_bf16_d_rms_act",
            "lam_bf16_d_rms_lmhead",
            "lam_bf16_d_res_rms",
            "lam_bf16_mlp_res_x0_rms",
            "lam_mxfp8_d_rms_plain",
            "lam_mxfp8_d_rms_act",
            "lam_mxfp8_d_rms_lmhead",
            "lam_mxfp8_d_res_rms",
            "lam_mxfp8_mlp_res_x0_rms",
            "lam_nvfp4_d_rms_plain",
            "lam_nvfp4_d_rms_act_f16",
            "lam_nvfp4_d_rms_lmhead",
            "lam_nvfp4_d_res_rms",
            "lam_nvfp4_mlp_res_x0_rms",
            "lam_gqa_s1_w32_bf16",
            "lam_gqa_s1_w32_f16",
            "lam_gqa_s1_w8_u2_bf16",
            "lam_gqa_s1_w8_u2_f16",
            "lam_gqa_s4_w4_u2_bf16",
            "lam_gqa_s4_w4_u2_f16",
            "lam_gqa_s8_w4_u2_bf16",
            "lam_gqa_s8_w4_u2_f16",
        ]
        for q in ("bf16", "mxfp8", "nvfp4"):
            for bt in ("b16", "b32"):
                for sk in (1, 2, 4, 8):
                    syms.append(f"lam_tc32_{q}_{bt}_sk{sk}")
        return {s: _KERNEL_CACHE.get(self.arch, self.config, s) for s in syms}

    def _get_scratch(self, batch_size: int) -> dict[str, Any]:
        sc = self._scratch.get(batch_size)
        if sc is not None:
            return sc
        import torch

        cfg = self.config
        dev = self.device
        split_kv = self.gqa_b1_splits if batch_size == 1 else (8 if batch_size < 8 else 1)
        bm = 32 if batch_size > 16 else 16
        gy = (batch_size + bm - 1) // bm

        # Exact max split-K tiles across all projections that actually use SK > 1
        max_sk_tiles = 1
        if batch_size > 1:
            for out_f, in_f in (
                (cfg.qkv_gate_dim, cfg.n_embd),
                (cfg.n_embd, cfg.n_embd),
                (cfg.mlp_hidden, cfg.n_embd),
                (cfg.n_embd, cfg.mlp_hidden),
                (cfg.vocab_size, cfg.n_embd),
            ):
                if _pick_split_k(out_f, in_f, gy) > 1:
                    max_sk_tiles = max(max_sk_tiles, ((out_f + 31) // 32) * gy)

        sc = {
            "x": torch.empty((batch_size, cfg.n_embd), dtype=torch.bfloat16, device=dev),
            "x0": torch.empty((batch_size, cfg.n_embd), dtype=torch.bfloat16, device=dev),
            "x_f16": torch.empty((batch_size, cfg.n_embd), dtype=torch.float16, device=dev),
            "qkv_gate": torch.empty((batch_size, cfg.qkv_gate_dim), dtype=torch.bfloat16, device=dev),
            "y_bf16": torch.empty((batch_size, cfg.n_embd), dtype=torch.bfloat16, device=dev),
            "y_f16": torch.empty((batch_size, cfg.n_embd), dtype=torch.float16, device=dev),
            "mlp_h_bf16": torch.empty((batch_size, cfg.mlp_hidden), dtype=torch.bfloat16, device=dev),
            "mlp_h_f16": torch.empty((batch_size, cfg.mlp_hidden), dtype=torch.float16, device=dev),
            "v0": torch.empty((batch_size, cfg.n_kv_head, cfg.head_dim), dtype=torch.bfloat16, device=dev),
            "partial_o": torch.empty(
                (batch_size, cfg.n_head, max(split_kv, 1), cfg.head_dim), dtype=torch.float32, device=dev
            ),
            "partial_ml": torch.empty(
                (batch_size, cfg.n_head, max(split_kv, 1), 2), dtype=torch.float32, device=dev
            ),
            "done_cnt": torch.zeros((batch_size, cfg.n_head), dtype=torch.int32, device=dev),
            "tc_partial_c": (
                torch.empty((max_sk_tiles, 8, bm, 32), dtype=torch.float32, device=dev) if batch_size > 1 else None
            ),
            "tc_done_cnt": torch.zeros((max_sk_tiles,), dtype=torch.int32, device=dev) if batch_size > 1 else None,
            "sum_sq": torch.zeros((cfg.sq_slots, batch_size, _SQ_PER_ROW_F32), dtype=torch.float32, device=dev),
            "logits": torch.empty((batch_size, cfg.vocab_size), dtype=torch.bfloat16, device=dev),
            "split_kv": split_kv,
        }
        self._scratch[batch_size] = sc
        return sc

    def decode_step_op(
        self,
        token: Any,
        pos_idx: Any,
        k_cache: Any,
        v_cache: Any,
    ) -> Any:
        """Invoke via registered ``torch.ops.laminar.fused_decode_step`` custom op."""
        import torch

        return torch.ops.laminar.fused_decode_step(self.plan_id, token, pos_idx, k_cache, v_cache)

    def decode_step(
        self,
        token: Any,
        pos_idx: Any,
        k_cache: Any,
        v_cache: Any,
    ) -> Any:
        """Run one full N-layer + ``lm_head`` decode step into static scratch buffers."""
        import torch

        B = int(token.shape[0])
        sc = self._get_scratch(B)
        runner = _KERNEL_CACHE.runner()
        stream = int(torch.cuda.current_stream(self.device).cuda_stream)
        pdl = self.use_pdl
        pdl_i = 1 if pdl else 0
        fns = self._fns

        x_ptr = int(sc["x"].data_ptr())
        x0_ptr = int(sc["x0"].data_ptr())
        xf_ptr = int(sc["x_f16"].data_ptr()) if (B == 1 and self.quant == "nvfp4") else 0
        qg_ptr = int(sc["qkv_gate"].data_ptr())
        yb_ptr = int(sc["y_bf16"].data_ptr())
        yf_ptr = int(sc["y_f16"].data_ptr())
        hb_ptr = int(sc["mlp_h_bf16"].data_ptr())
        hf_ptr = int(sc["mlp_h_f16"].data_ptr())
        v0_ptr = int(sc["v0"].data_ptr())
        po_ptr = int(sc["partial_o"].data_ptr())
        pml_ptr = int(sc["partial_ml"].data_ptr())
        dc_ptr = int(sc["done_cnt"].data_ptr())
        sq_base = int(sc["sum_sq"].data_ptr())
        sq_slot_bytes = B * _SQ_PER_ROW_F32 * 4
        logits_ptr = int(sc["logits"].data_ptr())
        cos_ptr = int(self.cos_table.data_ptr())
        sin_ptr = int(self.sin_table.data_ptr())
        pos_ptr = int(pos_idx.data_ptr())

        runner.launch(
            fns["lam_decode_embed_rms"],
            (B, 1, 1),
            (self._layout["embed_threads"], 1, 1),
            [
                ctypes.c_uint64(int(self.wte.data_ptr())),
                ctypes.c_uint64(int(token.data_ptr())),
                ctypes.c_uint64(x_ptr),
                ctypes.c_uint64(x0_ptr),
                ctypes.c_uint64(xf_ptr),
                ctypes.c_uint64(sq_base),
                ctypes.c_int32(B),
                ctypes.c_int32(pdl_i),
            ],
            stream=stream,
            pdl=pdl,
        )

        kc_base = int(k_cache.data_ptr())
        vc_base = int(v_cache.data_ptr())
        layer_kv_bytes = int(k_cache.stride(0) * k_cache.element_size())

        if B == 1:
            self._run_b1(
                runner, stream, pdl, pdl_i, fns,
                x_ptr, x0_ptr, xf_ptr, qg_ptr, yb_ptr, yf_ptr, hb_ptr, hf_ptr,
                v0_ptr, po_ptr, pml_ptr, dc_ptr, sq_base, sq_slot_bytes, logits_ptr,
                cos_ptr, sin_ptr, pos_ptr, kc_base, vc_base, layer_kv_bytes,
            )
        else:
            tc_pc_ptr = int(sc["tc_partial_c"].data_ptr())
            tc_dc_ptr = int(sc["tc_done_cnt"].data_ptr())
            self._run_batched(
                B, runner, stream, pdl, pdl_i, fns,
                x_ptr, x0_ptr, qg_ptr, yb_ptr, hb_ptr,
                v0_ptr, po_ptr, pml_ptr, dc_ptr, tc_pc_ptr, tc_dc_ptr,
                sq_base, sq_slot_bytes, logits_ptr,
                cos_ptr, sin_ptr, pos_ptr, kc_base, vc_base, layer_kv_bytes,
            )

        return sc["logits"]

    def _run_b1(
        self,
        runner: CudaKernelRunner,
        stream: int,
        pdl: bool,
        pdl_i: int,
        fns: dict[str, ctypes.c_void_p],
        x_ptr: int,
        x0_ptr: int,
        xf_ptr: int,
        qg_ptr: int,
        yb_ptr: int,
        yf_ptr: int,
        hb_ptr: int,
        hf_ptr: int,
        v0_ptr: int,
        po_ptr: int,
        pml_ptr: int,
        dc_ptr: int,
        sq_base: int,
        sq_slot_bytes: int,
        logits_ptr: int,
        cos_ptr: int,
        sin_ptr: int,
        pos_ptr: int,
        kc_base: int,
        vc_base: int,
        layer_kv_bytes: int,
    ) -> None:
        cfg = self.config
        lay = self._layout
        q = self.quant
        sp = self.gqa_b1_splits
        suffix = "f16" if q == "nvfp4" else "bf16"
        if sp == 1:
            f_gqa = fns[f"lam_gqa_s1_w32_{suffix}"]
            gqa_grid, gqa_block = (1, cfg.n_head, 1), (1024, 1, 1)
        elif sp == 4:
            f_gqa = fns[f"lam_gqa_s4_w4_u2_{suffix}"]
            gqa_grid, gqa_block = (1, cfg.n_head, 4), (128, 1, 1)
        else:
            f_gqa = fns[f"lam_gqa_s8_w4_u2_{suffix}"]
            gqa_grid, gqa_block = (1, cfg.n_head, 8), (128, 1, 1)
        y_out_ptr = yf_ptr if q == "nvfp4" else yb_ptr
        qkv_m = cfg.qkv_gate_dim
        d = cfg.n_embd
        mlp = cfg.mlp_hidden
        final_sq = sq_base + (2 * cfg.n_layer) * sq_slot_bytes

        def launch_gqa(layer_idx: int, lp: FusedDecodeLayer) -> None:
            vlam_ptr = int(lp.v_lam.data_ptr()) if lp.v_lam is not None else int(self._dummy_vlam.data_ptr())
            if sp == 1:
                runner.launch(
                    f_gqa,
                    gqa_grid,
                    gqa_block,
                    [
                        ctypes.c_uint64(qg_ptr),
                        ctypes.c_uint64(cos_ptr),
                        ctypes.c_uint64(sin_ptr),
                        ctypes.c_uint64(kc_base + layer_idx * layer_kv_bytes),
                        ctypes.c_uint64(vc_base + layer_idx * layer_kv_bytes),
                        ctypes.c_uint64(v0_ptr),
                        ctypes.c_uint64(vlam_ptr),
                        ctypes.c_uint64(pos_ptr),
                        ctypes.c_uint64(y_out_ptr),
                        ctypes.c_int32(cfg.seq_len),
                        ctypes.c_int32(1 if layer_idx == 0 else 0),
                        ctypes.c_int32(pdl_i),
                    ],
                    stream=stream,
                    pdl=pdl,
                )
            else:
                runner.launch(
                    f_gqa,
                    gqa_grid,
                    gqa_block,
                    [
                        ctypes.c_uint64(qg_ptr),
                        ctypes.c_uint64(cos_ptr),
                        ctypes.c_uint64(sin_ptr),
                        ctypes.c_uint64(kc_base + layer_idx * layer_kv_bytes),
                        ctypes.c_uint64(vc_base + layer_idx * layer_kv_bytes),
                        ctypes.c_uint64(v0_ptr),
                        ctypes.c_uint64(vlam_ptr),
                        ctypes.c_uint64(pos_ptr),
                        ctypes.c_uint64(po_ptr),
                        ctypes.c_uint64(pml_ptr),
                        ctypes.c_uint64(dc_ptr),
                        ctypes.c_uint64(y_out_ptr),
                        ctypes.c_int32(cfg.seq_len),
                        ctypes.c_int32(1 if layer_idx == 0 else 0),
                        ctypes.c_int32(pdl_i),
                    ],
                    stream=stream,
                    pdl=pdl,
                )

        if q == "bf16":
            f_plain = fns["lam_bf16_d_rms_plain"]
            f_act = fns["lam_bf16_d_rms_act"]
            f_lm = fns["lam_bf16_d_rms_lmhead"]
            f_wo = fns["lam_bf16_d_res_rms"]
            f_down = fns["lam_bf16_mlp_res_x0_rms"]
            wo_r = lay["wo_rows_bf16"]
            wo_t = lay["wo_threads_bf16"]
            dn_t = lay["mlp_bf16_threads"]
            for i, lp in enumerate(self.layers):
                sq_pre_attn = sq_base + (2 * i) * sq_slot_bytes
                sq_pre_mlp = sq_base + (2 * i + 1) * sq_slot_bytes
                sq_next = sq_base + (2 * i + 2) * sq_slot_bytes
                runner.launch(
                    f_plain, ((qkv_m + 3) // 4, 1, 1), (128, 1, 1),
                    [
                        ctypes.c_uint64(int(lp.qkv_gate.w.data_ptr())),
                        ctypes.c_uint64(x_ptr), ctypes.c_uint64(sq_pre_attn), ctypes.c_uint64(qg_ptr),
                        ctypes.c_int32(qkv_m), ctypes.c_float(1.0), ctypes.c_int32(pdl_i),
                    ],
                    stream=stream, pdl=pdl,
                )
                launch_gqa(i, lp)
                runner.launch(
                    f_wo, ((d + wo_r - 1) // wo_r, 1, 1), (wo_t, 1, 1),
                    [
                        ctypes.c_uint64(int(lp.w_o.w.data_ptr())),
                        ctypes.c_uint64(y_out_ptr), ctypes.c_uint64(x_ptr), ctypes.c_uint64(sq_pre_mlp),
                        ctypes.c_int32(d), ctypes.c_float(lp.alpha_attn), ctypes.c_int32(pdl_i),
                    ],
                    stream=stream, pdl=pdl,
                )
                runner.launch(
                    f_act, ((mlp + 3) // 4, 1, 1), (128, 1, 1),
                    [
                        ctypes.c_uint64(int(lp.w_fc.w.data_ptr())),
                        ctypes.c_uint64(x_ptr), ctypes.c_uint64(sq_pre_mlp), ctypes.c_uint64(hb_ptr),
                        ctypes.c_int32(mlp), ctypes.c_float(1.0), ctypes.c_int32(pdl_i),
                    ],
                    stream=stream, pdl=pdl,
                )
                runner.launch(
                    f_down, (d, 1, 1), (dn_t, 1, 1),
                    [
                        ctypes.c_uint64(int(lp.w_mlp_proj.w.data_ptr())),
                        ctypes.c_uint64(hb_ptr), ctypes.c_uint64(x_ptr), ctypes.c_uint64(x0_ptr),
                        ctypes.c_uint64(sq_next), ctypes.c_int32(d),
                        ctypes.c_float(lp.alpha_mlp), ctypes.c_float(lp.lam_r_next), ctypes.c_float(lp.lam_0_next),
                        ctypes.c_int32(1 if lp.has_x0_next else 0), ctypes.c_int32(pdl_i),
                    ],
                    stream=stream, pdl=pdl,
                )
            runner.launch(
                f_lm, ((cfg.vocab_size + 3) // 4, 1, 1), (128, 1, 1),
                [
                    ctypes.c_uint64(int(self.lm_head.w.data_ptr())),
                    ctypes.c_uint64(x_ptr), ctypes.c_uint64(final_sq),
                    ctypes.c_uint64(logits_ptr), ctypes.c_int32(cfg.vocab_size),
                    ctypes.c_float(self.logit_scale), ctypes.c_int32(pdl_i),
                ],
                stream=stream, pdl=pdl,
            )
            return

        if q == "mxfp8":
            f_plain = fns["lam_mxfp8_d_rms_plain"]
            f_act = fns["lam_mxfp8_d_rms_act"]
            f_lm = fns["lam_mxfp8_d_rms_lmhead"]
            f_wo = fns["lam_mxfp8_d_res_rms"]
            f_down = fns["lam_mxfp8_mlp_res_x0_rms"]
            wo_r = lay["wo_rows_mx"]
            wo_t = lay["wo_threads_mx"]
            dn_r = lay["mlp_mx_rows"]
            for i, lp in enumerate(self.layers):
                sq_pre_attn = sq_base + (2 * i) * sq_slot_bytes
                sq_pre_mlp = sq_base + (2 * i + 1) * sq_slot_bytes
                sq_next = sq_base + (2 * i + 2) * sq_slot_bytes
                runner.launch(
                    f_plain, ((qkv_m + 7) // 8, 1, 1), (128, 1, 1),
                    [
                        ctypes.c_uint64(int(lp.qkv_gate.w.data_ptr())),
                        ctypes.c_uint64(int(lp.qkv_gate.scales.data_ptr())),
                        ctypes.c_uint64(x_ptr), ctypes.c_uint64(sq_pre_attn), ctypes.c_uint64(qg_ptr),
                        ctypes.c_int32(qkv_m), ctypes.c_float(1.0), ctypes.c_int32(pdl_i),
                    ],
                    stream=stream, pdl=pdl,
                )
                launch_gqa(i, lp)
                runner.launch(
                    f_wo, ((d + wo_r - 1) // wo_r, 1, 1), (wo_t, 1, 1),
                    [
                        ctypes.c_uint64(int(lp.w_o.w.data_ptr())),
                        ctypes.c_uint64(int(lp.w_o.scales.data_ptr())),
                        ctypes.c_uint64(y_out_ptr), ctypes.c_uint64(x_ptr), ctypes.c_uint64(sq_pre_mlp),
                        ctypes.c_int32(d), ctypes.c_float(lp.alpha_attn), ctypes.c_int32(pdl_i),
                    ],
                    stream=stream, pdl=pdl,
                )
                runner.launch(
                    f_act, ((mlp + 7) // 8, 1, 1), (128, 1, 1),
                    [
                        ctypes.c_uint64(int(lp.w_fc.w.data_ptr())),
                        ctypes.c_uint64(int(lp.w_fc.scales.data_ptr())),
                        ctypes.c_uint64(x_ptr), ctypes.c_uint64(sq_pre_mlp), ctypes.c_uint64(hb_ptr),
                        ctypes.c_int32(mlp), ctypes.c_float(1.0), ctypes.c_int32(pdl_i),
                    ],
                    stream=stream, pdl=pdl,
                )
                runner.launch(
                    f_down, ((d + dn_r - 1) // dn_r, 1, 1), (128, 1, 1),
                    [
                        ctypes.c_uint64(int(lp.w_mlp_proj.w.data_ptr())),
                        ctypes.c_uint64(int(lp.w_mlp_proj.scales.data_ptr())),
                        ctypes.c_uint64(hb_ptr), ctypes.c_uint64(x_ptr), ctypes.c_uint64(x0_ptr),
                        ctypes.c_uint64(sq_next), ctypes.c_int32(d),
                        ctypes.c_float(lp.alpha_mlp), ctypes.c_float(lp.lam_r_next), ctypes.c_float(lp.lam_0_next),
                        ctypes.c_int32(1 if lp.has_x0_next else 0), ctypes.c_int32(pdl_i),
                    ],
                    stream=stream, pdl=pdl,
                )
            runner.launch(
                f_lm, ((cfg.vocab_size + 7) // 8, 1, 1), (128, 1, 1),
                [
                    ctypes.c_uint64(int(self.lm_head.w.data_ptr())),
                    ctypes.c_uint64(int(self.lm_head.scales.data_ptr())),
                    ctypes.c_uint64(x_ptr), ctypes.c_uint64(final_sq),
                    ctypes.c_uint64(logits_ptr), ctypes.c_int32(cfg.vocab_size),
                    ctypes.c_float(self.logit_scale), ctypes.c_int32(pdl_i),
                ],
                stream=stream, pdl=pdl,
            )
            return

        # NVFP4 B=1 multi-warp path
        f_plain = fns["lam_nvfp4_d_rms_plain"]
        f_act = fns["lam_nvfp4_d_rms_act_f16"]
        f_lm = fns["lam_nvfp4_d_rms_lmhead"]
        f_wo = fns["lam_nvfp4_d_res_rms"]
        f_down = fns["lam_nvfp4_mlp_res_x0_rms"]
        wo_r = lay["wo_rows_nv"]
        wo_t = lay["wo_threads_nv"]
        dn_r = lay["mlp_nv_rows"]
        for i, lp in enumerate(self.layers):
            sq_pre_attn = sq_base + (2 * i) * sq_slot_bytes
            sq_pre_mlp = sq_base + (2 * i + 1) * sq_slot_bytes
            sq_next = sq_base + (2 * i + 2) * sq_slot_bytes
            runner.launch(
                f_plain, ((qkv_m + 7) // 8, 1, 1), (64, 1, 1),
                [
                    ctypes.c_uint64(int(lp.qkv_gate.w.data_ptr())),
                    ctypes.c_uint64(int(lp.qkv_gate.scales.data_ptr())),
                    ctypes.c_uint64(int(lp.qkv_gate.outer.data_ptr())),
                    ctypes.c_uint64(xf_ptr), ctypes.c_uint64(sq_pre_attn), ctypes.c_uint64(qg_ptr),
                    ctypes.c_int32(qkv_m), ctypes.c_float(1.0), ctypes.c_int32(pdl_i),
                ],
                stream=stream, pdl=pdl,
            )
            launch_gqa(i, lp)
            runner.launch(
                f_wo, ((d + wo_r - 1) // wo_r, 1, 1), (wo_t, 1, 1),
                [
                    ctypes.c_uint64(int(lp.w_o.w.data_ptr())),
                    ctypes.c_uint64(int(lp.w_o.scales.data_ptr())),
                    ctypes.c_uint64(int(lp.w_o.outer.data_ptr())),
                    ctypes.c_uint64(y_out_ptr), ctypes.c_uint64(x_ptr), ctypes.c_uint64(xf_ptr),
                    ctypes.c_uint64(sq_pre_mlp), ctypes.c_int32(d),
                    ctypes.c_float(lp.alpha_attn), ctypes.c_int32(pdl_i),
                ],
                stream=stream, pdl=pdl,
            )
            runner.launch(
                f_act, ((mlp + 15) // 16, 1, 1), (128, 1, 1),
                [
                    ctypes.c_uint64(int(lp.w_fc.w.data_ptr())),
                    ctypes.c_uint64(int(lp.w_fc.scales.data_ptr())),
                    ctypes.c_uint64(int(lp.w_fc.outer.data_ptr())),
                    ctypes.c_uint64(xf_ptr), ctypes.c_uint64(sq_pre_mlp), ctypes.c_uint64(hf_ptr),
                    ctypes.c_int32(mlp), ctypes.c_float(1.0), ctypes.c_int32(pdl_i),
                ],
                stream=stream, pdl=pdl,
            )
            runner.launch(
                f_down, ((d + dn_r - 1) // dn_r, 1, 1), (128, 1, 1),
                [
                    ctypes.c_uint64(int(lp.w_mlp_proj.w.data_ptr())),
                    ctypes.c_uint64(int(lp.w_mlp_proj.scales.data_ptr())),
                    ctypes.c_uint64(int(lp.w_mlp_proj.outer.data_ptr())),
                    ctypes.c_uint64(hf_ptr), ctypes.c_uint64(x_ptr), ctypes.c_uint64(xf_ptr),
                    ctypes.c_uint64(x0_ptr), ctypes.c_uint64(sq_next), ctypes.c_int32(d),
                    ctypes.c_float(lp.alpha_mlp), ctypes.c_float(lp.lam_r_next), ctypes.c_float(lp.lam_0_next),
                    ctypes.c_int32(1 if lp.has_x0_next else 0), ctypes.c_int32(pdl_i),
                ],
                stream=stream, pdl=pdl,
            )
        runner.launch(
            f_lm, ((cfg.vocab_size + 15) // 16, 1, 1), (128, 1, 1),
            [
                ctypes.c_uint64(int(self.lm_head.w.data_ptr())),
                ctypes.c_uint64(int(self.lm_head.scales.data_ptr())),
                ctypes.c_uint64(int(self.lm_head.outer.data_ptr())),
                ctypes.c_uint64(xf_ptr), ctypes.c_uint64(final_sq),
                ctypes.c_uint64(logits_ptr), ctypes.c_int32(cfg.vocab_size),
                ctypes.c_float(self.logit_scale), ctypes.c_int32(pdl_i),
            ],
            stream=stream, pdl=pdl,
        )

    def _run_batched(
        self,
        B: int,
        runner: CudaKernelRunner,
        stream: int,
        pdl: bool,
        pdl_i: int,
        fns: dict[str, ctypes.c_void_p],
        x_ptr: int,
        x0_ptr: int,
        qg_ptr: int,
        yb_ptr: int,
        hb_ptr: int,
        v0_ptr: int,
        po_ptr: int,
        pml_ptr: int,
        dc_ptr: int,
        tc_pc_ptr: int,
        tc_dc_ptr: int,
        sq_base: int,
        sq_slot_bytes: int,
        logits_ptr: int,
        cos_ptr: int,
        sin_ptr: int,
        pos_ptr: int,
        kc_base: int,
        vc_base: int,
        layer_kv_bytes: int,
    ) -> None:
        cfg = self.config
        q = self.quant
        use_b32 = B > 16
        b_tag = "b32" if use_b32 else "b16"
        f_by_sk = {sk: fns[f"lam_tc32_{q}_{b_tag}_sk{sk}"] for sk in (1, 2, 4, 8)}
        bm = 32 if use_b32 else 16
        gy = (B + bm - 1) // bm

        if B >= 8:
            f_gqa = fns["lam_gqa_s1_w8_u2_bf16"]
            gqa_sp, gqa_bt = 1, 256
        else:
            f_gqa = fns["lam_gqa_s8_w4_u2_bf16"]
            gqa_sp, gqa_bt = 8, 128

        sk_qkv = _pick_split_k(cfg.qkv_gate_dim, cfg.n_embd, gy)
        sk_wo = _pick_split_k(cfg.n_embd, cfg.n_embd, gy)
        sk_fc = _pick_split_k(cfg.mlp_hidden, cfg.n_embd, gy)
        sk_dn = _pick_split_k(cfg.n_embd, cfg.mlp_hidden, gy)
        sk_lm = _pick_split_k(cfg.vocab_size, cfg.n_embd, gy)

        def launch_tc(
            sk: int,
            lin: QuantLinear,
            in_ptr: int,
            out_ptr: int,
            sq_in: int,
            sq_next: int,
            ep_mode: int,
            alpha_sc: float,
            lr: float = 1.0,
            l0: float = 0.0,
        ) -> None:
            sc_ptr = int(lin.scales.data_ptr()) if lin.scales is not None else 0
            ou_ptr = int(lin.outer.data_ptr()) if lin.outer is not None else 0
            runner.launch(
                f_by_sk[sk],
                ((lin.out_features + 31) // 32, gy, sk),
                (128, 1, 1),
                [
                    ctypes.c_uint64(int(lin.w.data_ptr())),
                    ctypes.c_uint64(sc_ptr),
                    ctypes.c_uint64(ou_ptr),
                    ctypes.c_uint64(in_ptr),
                    ctypes.c_uint64(out_ptr),
                    ctypes.c_uint64(x0_ptr),
                    ctypes.c_uint64(sq_in),
                    ctypes.c_uint64(sq_next),
                    ctypes.c_uint64(tc_pc_ptr),
                    ctypes.c_uint64(tc_dc_ptr),
                    ctypes.c_int32(B),
                    ctypes.c_int32(lin.out_features),
                    ctypes.c_int32(lin.in_features),
                    ctypes.c_int32(ep_mode),
                    ctypes.c_float(alpha_sc),
                    ctypes.c_float(lr),
                    ctypes.c_float(l0),
                    ctypes.c_int32(pdl_i),
                ],
                stream=stream,
                pdl=pdl,
            )

        for i, lp in enumerate(self.layers):
            sq_pre_attn = sq_base + (2 * i) * sq_slot_bytes
            sq_pre_mlp = sq_base + (2 * i + 1) * sq_slot_bytes
            sq_next = sq_base + (2 * i + 2) * sq_slot_bytes

            launch_tc(sk_qkv, lp.qkv_gate, x_ptr, qg_ptr, sq_pre_attn, 0, 0, 1.0)
            vlam_ptr = int(lp.v_lam.data_ptr()) if lp.v_lam is not None else int(self._dummy_vlam.data_ptr())
            runner.launch(
                f_gqa,
                (B, cfg.n_head, gqa_sp),
                (gqa_bt, 1, 1),
                [
                    ctypes.c_uint64(qg_ptr), ctypes.c_uint64(cos_ptr), ctypes.c_uint64(sin_ptr),
                    ctypes.c_uint64(kc_base + i * layer_kv_bytes),
                    ctypes.c_uint64(vc_base + i * layer_kv_bytes),
                    ctypes.c_uint64(v0_ptr), ctypes.c_uint64(vlam_ptr), ctypes.c_uint64(pos_ptr),
                    ctypes.c_uint64(po_ptr), ctypes.c_uint64(pml_ptr), ctypes.c_uint64(dc_ptr),
                    ctypes.c_uint64(yb_ptr),
                    ctypes.c_int32(cfg.seq_len), ctypes.c_int32(1 if i == 0 else 0), ctypes.c_int32(pdl_i),
                ],
                stream=stream,
                pdl=pdl,
            )
            launch_tc(sk_wo, lp.w_o, yb_ptr, x_ptr, 0, sq_pre_mlp, 2, lp.alpha_attn)
            launch_tc(sk_fc, lp.w_fc, x_ptr, hb_ptr, sq_pre_mlp, 0, 1, 1.0)
            launch_tc(
                sk_dn, lp.w_mlp_proj, hb_ptr, x_ptr, 0, sq_next,
                3 if lp.has_x0_next else 2, lp.alpha_mlp, lp.lam_r_next, lp.lam_0_next,
            )
        final_sq = sq_base + (2 * cfg.n_layer) * sq_slot_bytes
        launch_tc(sk_lm, self.lm_head, x_ptr, logits_ptr, final_sq, 0, 0, self.logit_scale)
