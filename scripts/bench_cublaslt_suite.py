#!/usr/bin/env python3
"""Generate a self-contained Laminar vs cuBLASLt MFU/BFU benchmark bundle for any CUDA SM.

Emits Laminar kernels locally via `laminar emit` (zero Rust dependency on the target GPU host),
bundles them with a standalone CUDA C++ runner linking `-lcublasLt -lcublas`, and supports
cross-compiling with `nvcc -arch=sm_XX -Xptxas=-v` to audit registers/spills before running.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def find_laminar_bin() -> Path:
    for rel in ("target/release/laminar", "target/debug/laminar"):
        p = REPO_ROOT / rel
        if p.is_file():
            return p
    raise FileNotFoundError("laminar CLI not found; build with `cargo build --release -p laminar-cli`")


def lam_suite_for_arch(arch: str) -> str:
    """Return a .lam file containing Laminar GEMM & GEMV kernels tailored to `arch`."""
    sm = int("".join(ch for ch in arch if ch.isdigit()))
    kernels: list[str] = []

    if sm == 75:
        kernels.append(
            """
#[occupancy(min_blocks = 1, max_spills = 0)]
kernel lam_gemm_f16_f32 {
    op tiled_gemm(m = 4096, n = 4096, k = 4096, weight = f16, act = f16, out = f16);
    schedule {
        threads: 256, tile: (128, 128, 32),
        split_k: 1, vec_bytes: 16, unroll: 2,
        load: cached_ca, stages: 2, preload: 0,
        reduce: warp, mma: cuda_m16n8k8_f16,
    }
}

#[occupancy(min_blocks = 2, max_spills = 0)]
kernel lam_gemm_f16_f32_s64 {
    op tiled_gemm(m = 128, n = 4096, k = 4096, weight = f16, act = f16, out = f16);
    schedule {
        threads: 128, tile: (64, 64, 32),
        split_k: 1, vec_bytes: 16, unroll: 2,
        load: cached_ca, stages: 2, preload: 0,
        reduce: warp, mma: cuda_m16n8k8_f16,
    }
}

#[occupancy(min_blocks = 2, max_spills = 0)]
kernel lam_gemm_f16_f16 {
    op tiled_gemm(m = 4096, n = 4096, k = 4096, weight = f16, act = f16, out = f16);
    schedule {
        threads: 256, tile: (128, 128, 32),
        split_k: 1, vec_bytes: 16, unroll: 2,
        load: cached_ca, stages: 2, preload: 0,
        reduce: warp, mma: cuda_m16n8k8_f16_accum,
    }
}

#[occupancy(min_blocks = 2, max_spills = 0)]
kernel lam_gemm_f16_f16_s64 {
    op tiled_gemm(m = 128, n = 4096, k = 4096, weight = f16, act = f16, out = f16);
    schedule {
        threads: 128, tile: (64, 64, 32),
        split_k: 1, vec_bytes: 16, unroll: 2,
        load: cached_ca, stages: 2, preload: 0,
        reduce: warp, mma: cuda_m16n8k8_f16_accum,
    }
}

#[occupancy(min_blocks = 2, max_spills = 0)]
kernel lam_gemm_i8_s32 {
    op tiled_gemm(m = 4096, n = 4096, k = 4096, weight = int8, act = int8, out = f16);
    schedule {
        threads: 256, tile: (128, 128, 64),
        split_k: 1, vec_bytes: 16, unroll: 2,
        load: cached_ca, stages: 2, preload: 0,
        reduce: warp, mma: cuda_m8n8k16_int8,
    }
}

#[occupancy(min_blocks = 2, max_spills = 0)]
kernel lam_gemm_i8_s32_s64 {
    op tiled_gemm(m = 128, n = 4096, k = 4096, weight = int8, act = int8, out = f16);
    schedule {
        threads: 128, tile: (64, 64, 64),
        split_k: 1, vec_bytes: 16, unroll: 2,
        load: cached_ca, stages: 2, preload: 0,
        reduce: warp, mma: cuda_m8n8k16_int8,
    }
}
"""
        )
    elif sm == 90:
        kernels.append(
            """
#[occupancy(min_blocks = 1, max_spills = 0)]
kernel lam_gemm_bf16_wgmma {
    op tiled_gemm(m = 4096, n = 4096, k = 4096, weight = bf16, act = bf16, out = bf16);
    schedule {
        threads: 256, tile: (128, 128, 64),
        split_k: 1, vec_bytes: 16, unroll: 2,
        load: cp_async, stages: 4, preload: 0,
        reduce: warp, mma: cuda_wgmma_sm90,
    }
}

#[occupancy(min_blocks = 1, max_spills = 0)]
kernel lam_gemm_bf16_wgmma_256 {
    op tiled_gemm(m = 4096, n = 4096, k = 4096, weight = bf16, act = bf16, out = bf16);
    schedule {
        threads: 256, tile: (128, 256, 64),
        split_k: 1, vec_bytes: 16, unroll: 2,
        load: cp_async, stages: 4, preload: 0,
        reduce: warp, mma: cuda_wgmma_sm90,
    }
}

#[occupancy(min_blocks = 1, max_spills = 0)]
kernel lam_gemm_f16_wgmma {
    op tiled_gemm(m = 4096, n = 4096, k = 4096, weight = f16, act = f16, out = f16);
    schedule {
        threads: 256, tile: (128, 128, 64),
        split_k: 1, vec_bytes: 16, unroll: 2,
        load: cp_async, stages: 4, preload: 0,
        reduce: warp, mma: cuda_wgmma_sm90,
    }
}

#[occupancy(min_blocks = 1, max_spills = 0)]
kernel lam_gemm_f16_wgmma_256 {
    op tiled_gemm(m = 4096, n = 4096, k = 4096, weight = f16, act = f16, out = f16);
    schedule {
        threads: 256, tile: (128, 256, 64),
        split_k: 1, vec_bytes: 16, unroll: 2,
        load: cp_async, stages: 4, preload: 0,
        reduce: warp, mma: cuda_wgmma_sm90,
    }
}

#[occupancy(min_blocks = 1, max_spills = 0)]
kernel lam_gemm_fp8_wgmma {
    op tiled_gemm(m = 4096, n = 4096, k = 4096, weight = fp8_e4m3, act = fp8_e4m3, out = bf16);
    schedule {
        threads: 256, tile: (128, 128, 128),
        split_k: 1, vec_bytes: 16, unroll: 2,
        load: cp_async, stages: 4, preload: 0,
        reduce: warp, mma: cuda_wgmma_sm90,
    }
}

#[occupancy(min_blocks = 1, max_spills = 0)]
kernel lam_gemm_fp8_wgmma_256 {
    op tiled_gemm(m = 4096, n = 4096, k = 4096, weight = fp8_e4m3, act = fp8_e4m3, out = bf16);
    schedule {
        threads: 256, tile: (128, 256, 128),
        split_k: 1, vec_bytes: 16, unroll: 2,
        load: cp_async, stages: 4, preload: 0,
        reduce: warp, mma: cuda_wgmma_sm90,
    }
}

#[occupancy(min_blocks = 1, max_spills = 0)]
kernel lam_gemm_i8_wgmma_256 {
    op tiled_gemm(m = 4096, n = 4096, k = 4096, weight = int8, act = int8, out = bf16);
    schedule {
        threads: 256, tile: (128, 256, 128),
        split_k: 1, vec_bytes: 16, unroll: 2,
        load: cp_async, stages: 4, preload: 0,
        reduce: warp, mma: cuda_wgmma_sm90,
    }
}

#[occupancy(min_blocks = 1, max_spills = 0)]
kernel lam_gemm_bf16_mma {
    op tiled_gemm(m = 4096, n = 4096, k = 4096, weight = bf16, act = bf16, out = bf16);
    schedule {
        threads: 256, tile: (128, 128, 32),
        split_k: 1, vec_bytes: 16, unroll: 2,
        load: cp_async, stages: 3, preload: 0,
        reduce: warp, mma: cuda_m16n8k16_bf16,
    }
}

#[occupancy(min_blocks = 2, max_spills = 0)]
kernel lam_gemm_bf16_mma_s64 {
    op tiled_gemm(m = 128, n = 4096, k = 4096, weight = bf16, act = bf16, out = bf16);
    schedule {
        threads: 128, tile: (64, 64, 64),
        split_k: 1, vec_bytes: 16, unroll: 2,
        load: cp_async, stages: 3, preload: 0,
        reduce: warp, mma: cuda_m16n8k16_bf16,
    }
}

#[occupancy(min_blocks = 1, max_spills = 0)]
kernel lam_gemm_i8_s32 {
    op tiled_gemm(m = 4096, n = 4096, k = 4096, weight = int8, act = int8, out = bf16);
    schedule {
        threads: 256, tile: (128, 128, 64),
        split_k: 1, vec_bytes: 16, unroll: 2,
        load: cp_async, stages: 3, preload: 0,
        reduce: warp, mma: cuda_m16n8k32_int8,
    }
}

#[occupancy(min_blocks = 2, max_spills = 0)]
kernel lam_gemm_i8_s32_s64 {
    op tiled_gemm(m = 128, n = 4096, k = 4096, weight = int8, act = int8, out = bf16);
    schedule {
        threads: 128, tile: (64, 64, 64),
        split_k: 1, vec_bytes: 16, unroll: 2,
        load: cp_async, stages: 3, preload: 0,
        reduce: warp, mma: cuda_m16n8k32_int8,
    }
}

#[occupancy(min_blocks = 1, max_spills = 0)]
kernel lam_gemm_fp8_f32_s64 {
    op tiled_gemm(m = 128, n = 4096, k = 4096, weight = fp8_e4m3, act = fp8_e4m3, out = bf16);
    schedule {
        threads: 128, tile: (64, 64, 64),
        split_k: 1, vec_bytes: 16, unroll: 2,
        load: cp_async, stages: 3, preload: 0,
        reduce: warp, mma: cuda_m16n8k16_bf16,
    }
}
"""
        )
    else:
        # sm_80, sm_86, sm_89, sm_120a
        kernels.append(
            """
#[occupancy(min_blocks = 1, max_spills = 0)]
kernel lam_gemm_bf16_f32 {
    op tiled_gemm(m = 4096, n = 4096, k = 4096, weight = bf16, act = bf16, out = bf16);
    schedule {
        threads: 256, tile: (128, 128, 64),
        split_k: 1, vec_bytes: 16, unroll: 2,
        load: cp_async, stages: 3, preload: 0,
        reduce: warp, mma: cuda_m16n8k16_bf16,
    }
}

#[occupancy(min_blocks = 2, max_spills = 0)]
kernel lam_gemm_bf16_f32_s64 {
    op tiled_gemm(m = 128, n = 4096, k = 4096, weight = bf16, act = bf16, out = bf16);
    schedule {
        threads: 128, tile: (64, 64, 64),
        split_k: 1, vec_bytes: 16, unroll: 2,
        load: cp_async, stages: 3, preload: 0,
        reduce: warp, mma: cuda_m16n8k16_bf16,
    }
}

#[occupancy(min_blocks = 1, max_spills = 0)]
kernel lam_gemm_f16_f32 {
    op tiled_gemm(m = 4096, n = 4096, k = 4096, weight = f16, act = f16, out = f16);
    schedule {
        threads: 256, tile: (128, 128, 64),
        split_k: 1, vec_bytes: 16, unroll: 2,
        load: cp_async, stages: 3, preload: 0,
        reduce: warp, mma: cuda_m16n8k16_f16,
    }
}

#[occupancy(min_blocks = 2, max_spills = 0)]
kernel lam_gemm_f16_f32_s64 {
    op tiled_gemm(m = 128, n = 4096, k = 4096, weight = f16, act = f16, out = f16);
    schedule {
        threads: 128, tile: (64, 64, 64),
        split_k: 1, vec_bytes: 16, unroll: 2,
        load: cp_async, stages: 3, preload: 0,
        reduce: warp, mma: cuda_m16n8k16_f16,
    }
}

#[occupancy(min_blocks = 1, max_spills = 0)]
kernel lam_gemm_f16_f16 {
    op tiled_gemm(m = 4096, n = 4096, k = 4096, weight = f16, act = f16, out = f16);
    schedule {
        threads: 256, tile: (128, 128, 64),
        split_k: 1, vec_bytes: 16, unroll: 2,
        load: cp_async, stages: 3, preload: 0,
        reduce: warp, mma: cuda_m16n8k16_f16_accum,
    }
}

#[occupancy(min_blocks = 2, max_spills = 0)]
kernel lam_gemm_f16_f16_s64 {
    op tiled_gemm(m = 128, n = 4096, k = 4096, weight = f16, act = f16, out = f16);
    schedule {
        threads: 128, tile: (64, 64, 64),
        split_k: 1, vec_bytes: 16, unroll: 2,
        load: cp_async, stages: 3, preload: 0,
        reduce: warp, mma: cuda_m16n8k16_f16_accum,
    }
}

#[occupancy(min_blocks = 1, max_spills = 0)]
kernel lam_gemm_i8_s32 {
    op tiled_gemm(m = 4096, n = 4096, k = 4096, weight = int8, act = int8, out = bf16);
    schedule {
        threads: 256, tile: (128, 128, 64),
        split_k: 1, vec_bytes: 16, unroll: 2,
        load: cp_async, stages: 3, preload: 0,
        reduce: warp, mma: cuda_m16n8k32_int8,
    }
}

#[occupancy(min_blocks = 2, max_spills = 0)]
kernel lam_gemm_i8_s32_s64 {
    op tiled_gemm(m = 128, n = 4096, k = 4096, weight = int8, act = int8, out = bf16);
    schedule {
        threads: 128, tile: (64, 64, 64),
        split_k: 1, vec_bytes: 16, unroll: 2,
        load: cp_async, stages: 3, preload: 0,
        reduce: warp, mma: cuda_m16n8k32_int8,
    }
}
"""
        )
        if sm >= 89:
            kernels.append(
                """
#[occupancy(min_blocks = 1, max_spills = 0)]
kernel lam_gemm_fp8_f32 {
    op tiled_gemm(m = 4096, n = 4096, k = 4096, weight = fp8_e4m3, act = fp8_e4m3, out = bf16);
    schedule {
        threads: 256, tile: (128, 128, 64),
        split_k: 1, vec_bytes: 16, unroll: 2,
        load: cp_async, stages: 3, preload: 0,
        reduce: warp, mma: cuda_m16n8k16_bf16,
    }
}

#[occupancy(min_blocks = 1, max_spills = 0)]
kernel lam_gemm_fp8_f32_s64 {
    op tiled_gemm(m = 128, n = 4096, k = 4096, weight = fp8_e4m3, act = fp8_e4m3, out = bf16);
    schedule {
        threads: 128, tile: (64, 64, 64),
        split_k: 1, vec_bytes: 16, unroll: 2,
        load: cp_async, stages: 3, preload: 0,
        reduce: warp, mma: cuda_m16n8k16_bf16,
    }
}

#[occupancy(min_blocks = 1, max_spills = 0)]
kernel lam_gemm_fp8_f16 {
    op tiled_gemm(m = 4096, n = 4096, k = 4096, weight = fp8_e4m3, act = fp8_e4m3, out = f16);
    schedule {
        threads: 256, tile: (128, 128, 64),
        split_k: 1, vec_bytes: 16, unroll: 2,
        load: cp_async, stages: 3, preload: 0,
        reduce: warp, mma: cuda_m16n8k32_fp8_f16_accum,
    }
}

#[occupancy(min_blocks = 2, max_spills = 0)]
kernel lam_gemm_fp8_f16_s64 {
    op tiled_gemm(m = 128, n = 4096, k = 4096, weight = fp8_e4m3, act = fp8_e4m3, out = f16);
    schedule {
        threads: 128, tile: (64, 64, 128),
        split_k: 1, vec_bytes: 16, unroll: 2,
        load: cp_async, stages: 3, preload: 0,
        reduce: warp, mma: cuda_m16n8k32_fp8_f16_accum,
    }
}
"""
            )
        if sm >= 120:
            kernels.append(
                """
#[occupancy(min_blocks = 1, max_spills = 0)]
kernel lam_gemm_nvfp4 {
    op tiled_gemm(m = 4096, n = 4096, k = 4096, weight = nvfp4, act = nvfp4, out = bf16);
    schedule {
        threads: 256, tile: (128, 128, 128),
        split_k: 1, vec_bytes: 16, unroll: 2,
        load: cp_async, stages: 3, preload: 0,
        reduce: warp, mma: cuda_mxf4nvf4_sm120,
    }
}
"""
            )

    # Decode GEMV kernels (M=1 memory-bandwidth BFU)
    load_pol = "streaming_cs" if sm == 75 else "evict_first_l2"
    kernels.append(
        f"""
#[occupancy(min_blocks = 4, max_spills = 0)]
kernel lam_gemv_f16 {{
    op quant_gemv(m = 4096, k = 4096, weight = f16, act = f16, out = f16);
    schedule {{
        threads: 128, rows_per_warp: 2, tile: (8, 1, 64),
        split_k: 1, vec_bytes: 16, unroll: 4,
        load: {load_pol}, stages: 1, preload: 0,
        reduce: warp, mma: none,
    }}
}}

#[occupancy(min_blocks = 4, max_spills = 0)]
kernel lam_gemv_i8 {{
    op quant_gemv(m = 4096, k = 4096, weight = int8, act = int8, out = f16);
    schedule {{
        threads: 128, rows_per_warp: 2, tile: (8, 1, 128),
        split_k: 1, vec_bytes: 16, unroll: 4,
        load: {load_pol}, stages: 1, preload: 0,
        reduce: warp, mma: none,
    }}
}}

#[occupancy(min_blocks = 4, max_spills = 0)]
kernel lam_gemv_q4g32 {{
    op quant_gemv(m = 4096, k = 4096, weight = int4_g32, act = f16, out = f16);
    schedule {{
        threads: 128, rows_per_warp: 2, tile: (8, 1, 128),
        split_k: 1, vec_bytes: 16, unroll: 4,
        load: {load_pol}, stages: 1, preload: 0,
        reduce: warp, mma: none,
    }}
}}
"""
    )
    if sm >= 80:
        kernels.append(
            f"""
#[occupancy(min_blocks = 4, max_spills = 0)]
kernel lam_gemv_bf16 {{
    op quant_gemv(m = 4096, k = 4096, weight = bf16, act = bf16, out = bf16);
    schedule {{
        threads: 128, rows_per_warp: 2, tile: (8, 1, 64),
        split_k: 1, vec_bytes: 16, unroll: 4,
        load: {load_pol}, stages: 1, preload: 0,
        reduce: warp, mma: none,
    }}
}}
"""
        )
    if sm >= 89:
        kernels.append(
            f"""
#[occupancy(min_blocks = 4, max_spills = 0)]
kernel lam_gemv_fp8 {{
    op quant_gemv(m = 4096, k = 4096, weight = fp8_e4m3, act = bf16, out = bf16);
    schedule {{
        threads: 128, rows_per_warp: 2, tile: (8, 1, 128),
        split_k: 1, vec_bytes: 16, unroll: 4,
        load: {load_pol}, stages: 1, preload: 0,
        reduce: warp, mma: none,
    }}
}}

#[occupancy(min_blocks = 4, max_spills = 0)]
kernel lam_gemv_nvfp4 {{
    op quant_gemv(m = 4096, k = 4096, weight = nvfp4, act = bf16, out = bf16);
    schedule {{
        threads: 128, rows_per_warp: 2, tile: (8, 1, 256),
        split_k: 1, vec_bytes: 16, unroll: 4,
        load: {load_pol}, stages: 1, preload: 0,
        reduce: warp, mma: none,
    }}
}}
"""
        )
    return "\n".join(kernels)


RUNNER_CU = r"""
#include <cstdint>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#if __has_include(<cublasLt.h>)
#include <cublasLt.h>
#else
#include <library_types.h>
extern "C" {
typedef enum { CUBLAS_STATUS_SUCCESS = 0 } cublasStatus_t;
typedef enum { CUBLAS_OP_N = 0, CUBLAS_OP_T = 1 } cublasOperation_t;
typedef enum {
    CUBLAS_COMPUTE_16F = 64,
    CUBLAS_COMPUTE_32F = 68,
    CUBLAS_COMPUTE_32I = 72
} cublasComputeType_t;
typedef enum {
    CUBLASLT_MATMUL_DESC_TRANSA = 3,
    CUBLASLT_MATMUL_DESC_TRANSB = 4,
    CUBLASLT_MATMUL_DESC_FAST_ACCUM = 25
} cublasLtMatmulDescAttributes_t;
typedef enum {
    CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES = 1
} cublasLtMatmulPreferenceAttributes_t;
typedef struct cublasLtContext* cublasLtHandle_t;
typedef struct { uint64_t data[8]; } cublasLtMatmulAlgo_t;
typedef struct cublasLtMatmulDescOpaque_t* cublasLtMatmulDesc_t;
typedef struct cublasLtMatrixLayoutOpaque_t* cublasLtMatrixLayout_t;
typedef struct cublasLtMatmulPreferenceOpaque_t* cublasLtMatmulPreference_t;
typedef struct {
    cublasLtMatmulAlgo_t algo;
    size_t workspaceSize;
    cublasStatus_t state;
    float wavesCount;
    int reserved[4];
} cublasLtMatmulHeuristicResult_t;
cublasStatus_t cublasLtCreate(cublasLtHandle_t*);
cublasStatus_t cublasLtDestroy(cublasLtHandle_t);
cublasStatus_t cublasLtMatmulDescCreate(cublasLtMatmulDesc_t*, cublasComputeType_t, cudaDataType_t);
cublasStatus_t cublasLtMatmulDescDestroy(cublasLtMatmulDesc_t);
cublasStatus_t cublasLtMatmulDescSetAttribute(cublasLtMatmulDesc_t, cublasLtMatmulDescAttributes_t, const void*, size_t);
cublasStatus_t cublasLtMatrixLayoutCreate(cublasLtMatrixLayout_t*, cudaDataType_t, uint64_t, uint64_t, int64_t);
cublasStatus_t cublasLtMatrixLayoutDestroy(cublasLtMatrixLayout_t);
cublasStatus_t cublasLtMatmulPreferenceCreate(cublasLtMatmulPreference_t*);
cublasStatus_t cublasLtMatmulPreferenceDestroy(cublasLtMatmulPreference_t);
cublasStatus_t cublasLtMatmulPreferenceSetAttribute(cublasLtMatmulPreference_t, cublasLtMatmulPreferenceAttributes_t, const void*, size_t);
cublasStatus_t cublasLtMatmulAlgoGetHeuristic(cublasLtHandle_t, cublasLtMatmulDesc_t, cublasLtMatrixLayout_t, cublasLtMatrixLayout_t, cublasLtMatrixLayout_t, cublasLtMatrixLayout_t, cublasLtMatmulPreference_t, int, cublasLtMatmulHeuristicResult_t*, int*);
cublasStatus_t cublasLtMatmul(cublasLtHandle_t, cublasLtMatmulDesc_t, const void*, const void*, cublasLtMatrixLayout_t, const void*, cublasLtMatrixLayout_t, const void*, const void*, cublasLtMatrixLayout_t, void*, cublasLtMatrixLayout_t, const cublasLtMatmulAlgo_t*, void*, size_t, cudaStream_t);
}
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CHECK_CUDA(x) do { \
    cudaError_t _e = (x); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        exit(1); \
    } \
} while (0)

#define CHECK_LT(x) do { \
    cublasStatus_t _s = (x); \
    if (_s != CUBLAS_STATUS_SUCCESS) { \
        fprintf(stderr, "cuBLASLt error %s:%d: status=%d\n", __FILE__, __LINE__, int(_s)); \
        exit(1); \
    } \
} while (0)

// Include emitted Laminar kernels (linked as separate .o or included via extern "C").
extern "C" {
#if BENCH_SM == 75
__global__ void lam_gemm_f16_f32(const __half*, const __half*, __half*, int, int, int, int);
__global__ void lam_gemm_f16_f32_s64(const __half*, const __half*, __half*, int, int, int, int);
__global__ void lam_gemm_f16_f16(const __half*, const __half*, __half*, int, int, int, int);
__global__ void lam_gemm_f16_f16_s64(const __half*, const __half*, __half*, int, int, int, int);
__global__ void lam_gemm_i8_s32(const int8_t*, const int8_t*, __half*, int, int, int, int);
__global__ void lam_gemm_i8_s32_s64(const int8_t*, const int8_t*, __half*, int, int, int, int);
#elif BENCH_SM == 90
__global__ void lam_gemm_bf16_wgmma(const __nv_bfloat16*, const __nv_bfloat16*, __nv_bfloat16*, int, int, int, int);
__global__ void lam_gemm_bf16_wgmma_256(const __nv_bfloat16*, const __nv_bfloat16*, __nv_bfloat16*, int, int, int, int);
__global__ void lam_gemm_f16_wgmma(const __half*, const __half*, __half*, int, int, int, int);
__global__ void lam_gemm_f16_wgmma_256(const __half*, const __half*, __half*, int, int, int, int);
__global__ void lam_gemm_fp8_wgmma(const uint8_t*, const uint8_t*, __nv_bfloat16*, int, int, int, int);
__global__ void lam_gemm_fp8_wgmma_256(const uint8_t*, const uint8_t*, __nv_bfloat16*, int, int, int, int);
__global__ void lam_gemm_i8_wgmma_256(const int8_t*, const int8_t*, __nv_bfloat16*, int, int, int, int);
__global__ void lam_gemm_bf16_mma(const __nv_bfloat16*, const __nv_bfloat16*, __nv_bfloat16*, int, int, int, int);
__global__ void lam_gemm_bf16_mma_s64(const __nv_bfloat16*, const __nv_bfloat16*, __nv_bfloat16*, int, int, int, int);
__global__ void lam_gemm_i8_s32(const int8_t*, const int8_t*, __nv_bfloat16*, int, int, int, int);
__global__ void lam_gemm_i8_s32_s64(const int8_t*, const int8_t*, __nv_bfloat16*, int, int, int, int);
__global__ void lam_gemm_fp8_f32_s64(const uint8_t*, const uint8_t*, __nv_bfloat16*, int, int, int, int);
#else
__global__ void lam_gemm_bf16_f32(const __nv_bfloat16*, const __nv_bfloat16*, __nv_bfloat16*, int, int, int, int);
__global__ void lam_gemm_bf16_f32_s64(const __nv_bfloat16*, const __nv_bfloat16*, __nv_bfloat16*, int, int, int, int);
__global__ void lam_gemm_f16_f32(const __half*, const __half*, __half*, int, int, int, int);
__global__ void lam_gemm_f16_f32_s64(const __half*, const __half*, __half*, int, int, int, int);
__global__ void lam_gemm_f16_f16(const __half*, const __half*, __half*, int, int, int, int);
__global__ void lam_gemm_f16_f16_s64(const __half*, const __half*, __half*, int, int, int, int);
__global__ void lam_gemm_i8_s32(const int8_t*, const int8_t*, __nv_bfloat16*, int, int, int, int);
__global__ void lam_gemm_i8_s32_s64(const int8_t*, const int8_t*, __nv_bfloat16*, int, int, int, int);
#if BENCH_SM >= 89
__global__ void lam_gemm_fp8_f32(const uint8_t*, const uint8_t*, __nv_bfloat16*, int, int, int, int);
__global__ void lam_gemm_fp8_f32_s64(const uint8_t*, const uint8_t*, __nv_bfloat16*, int, int, int, int);
__global__ void lam_gemm_fp8_f16(const uint8_t*, const uint8_t*, __half*, int, int, int, int);
__global__ void lam_gemm_fp8_f16_s64(const uint8_t*, const uint8_t*, __half*, int, int, int, int);
#endif
#if BENCH_SM >= 120
__global__ void lam_gemm_nvfp4(const uint8_t*, const uint8_t*, const uint8_t*, const uint8_t*, const float*, __nv_bfloat16*, int, int, int, int);
#endif
#endif

__global__ void lam_gemv_f16(const __half*, const uint8_t*, const float*, const __half*, __half*, int, int, int);
__global__ void lam_gemv_i8(const int8_t*, const uint8_t*, const float*, const int8_t*, __half*, int, int, int);
__global__ void lam_gemv_q4g32(const uint8_t*, const uint8_t*, const float*, const __half*, __half*, int, int, int);
#if BENCH_SM >= 80
__global__ void lam_gemv_bf16(const __nv_bfloat16*, const uint8_t*, const float*, const __nv_bfloat16*, __nv_bfloat16*, int, int, int);
#endif
#if BENCH_SM >= 89
__global__ void lam_gemv_fp8(const uint8_t*, const uint8_t*, const float*, const __nv_bfloat16*, __nv_bfloat16*, int, int, int);
__global__ void lam_gemv_nvfp4(const uint8_t*, const uint8_t*, const float*, const __nv_bfloat16*, __nv_bfloat16*, int, int, int);
#endif
}

template <typename Fn>
static double bench_ms(Fn&& fn, int warmup = 8, int iters = 30) {
    for (int i = 0; i < warmup; ++i) fn();
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<float> times(iters);
    cudaEvent_t st, ed;
    CHECK_CUDA(cudaEventCreate(&st));
    CHECK_CUDA(cudaEventCreate(&ed));
    for (int i = 0; i < iters; ++i) {
        CHECK_CUDA(cudaEventRecord(st));
        fn();
        CHECK_CUDA(cudaEventRecord(ed));
        CHECK_CUDA(cudaEventSynchronize(ed));
        CHECK_CUDA(cudaEventElapsedTime(&times[i], st, ed));
    }
    CHECK_CUDA(cudaEventDestroy(st));
    CHECK_CUDA(cudaEventDestroy(ed));
    std::sort(times.begin(), times.end());
    return double(times[iters / 2]);
}

static uint4* g_l2_flush_buf = nullptr;
static size_t g_l2_flush_u4 = 0;

__global__ void l2_flush_kernel(uint4* buf, size_t n) {
    size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x;
    if (i < n) buf[i] = make_uint4(uint32_t(i), 0u, 0u, 0u);
}

template <typename Fn>
static double bench_ms_cold(Fn&& fn, int warmup = 4, int iters = 20) {
    for (int i = 0; i < warmup; ++i) fn();
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<float> times(iters);
    cudaEvent_t st, ed;
    CHECK_CUDA(cudaEventCreate(&st));
    CHECK_CUDA(cudaEventCreate(&ed));
    for (int i = 0; i < iters; ++i) {
        if (g_l2_flush_buf && g_l2_flush_u4 > 0) {
            l2_flush_kernel<<<uint32_t((g_l2_flush_u4 + 255) / 256), 256>>>(g_l2_flush_buf, g_l2_flush_u4);
        }
        CHECK_CUDA(cudaEventRecord(st));
        fn();
        CHECK_CUDA(cudaEventRecord(ed));
        CHECK_CUDA(cudaEventSynchronize(ed));
        CHECK_CUDA(cudaEventElapsedTime(&times[i], st, ed));
    }
    CHECK_CUDA(cudaEventDestroy(st));
    CHECK_CUDA(cudaEventDestroy(ed));
    std::sort(times.begin(), times.end());
    return double(times[iters / 2]);
}

// Compute C[M, N] = A[M, K] @ B[N, K]^T (all row-major) using cuBLASLt via col-major identity:
// C_col[N, M] = B_col[K, N]^T @ A_col[K, M].
static double bench_cublaslt_gemm(
    cublasLtHandle_t lt,
    void* workspace, size_t ws_bytes,
    int M, int N, int K,
    cudaDataType_t a_type, cudaDataType_t b_type, cudaDataType_t c_type,
    cublasComputeType_t compute_type, cudaDataType_t scale_type,
    const void* dA, const void* dB, void* dC,
    bool fast_accum = false,
    bool cold_l2 = false
) {
    cublasLtMatmulDesc_t op = nullptr;
    CHECK_LT(cublasLtMatmulDescCreate(&op, compute_type, scale_type));
    cublasOperation_t op_t = CUBLAS_OP_T;
    cublasOperation_t op_n = CUBLAS_OP_N;
    CHECK_LT(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &op_t, sizeof(op_t)));
    CHECK_LT(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n)));
    if (fast_accum) {
        int8_t fa = 1;
        cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fa, sizeof(fa));
    }
    cublasLtMatrixLayout_t lay_b = nullptr, lay_a = nullptr, lay_c = nullptr;
    CHECK_LT(cublasLtMatrixLayoutCreate(&lay_b, b_type, K, N, K));
    CHECK_LT(cublasLtMatrixLayoutCreate(&lay_a, a_type, K, M, K));
    CHECK_LT(cublasLtMatrixLayoutCreate(&lay_c, c_type, N, M, N));

    cublasLtMatmulPreference_t pref = nullptr;
    CHECK_LT(cublasLtMatmulPreferenceCreate(&pref));
    CHECK_LT(cublasLtMatmulPreferenceSetAttribute(
        pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes)));

    cublasLtMatmulHeuristicResult_t heur[8];
    int returned = 0;
    cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(
        lt, op, lay_b, lay_a, lay_c, lay_c, pref, 8, heur, &returned);
    if (st != CUBLAS_STATUS_SUCCESS || returned == 0) {
        cublasLtMatmulPreferenceDestroy(pref);
        cublasLtMatrixLayoutDestroy(lay_b);
        cublasLtMatrixLayoutDestroy(lay_a);
        cublasLtMatrixLayoutDestroy(lay_c);
        cublasLtMatmulDescDestroy(op);
        return -1.0;
    }

    float alpha_f = 1.0f, beta_f = 0.0f;
    __half alpha_h = __float2half(1.0f), beta_h = __float2half(0.0f);
    int32_t alpha_i = 1, beta_i = 0;
    const void* alpha = (scale_type == CUDA_R_16F) ? (const void*)&alpha_h
                      : (scale_type == CUDA_R_32I) ? (const void*)&alpha_i
                                                   : (const void*)&alpha_f;
    const void* beta  = (scale_type == CUDA_R_16F) ? (const void*)&beta_h
                      : (scale_type == CUDA_R_32I) ? (const void*)&beta_i
                                                   : (const void*)&beta_f;

    // Pick best heuristic among top candidates
    double best_ms = 1e9;
    int best_idx = 0;
    int try_n = std::min(returned, 4);
    for (int i = 0; i < try_n; ++i) {
        if (heur[i].state != CUBLAS_STATUS_SUCCESS) continue;
        double ms = bench_ms([&]() {
            CHECK_LT(cublasLtMatmul(
                lt, op, alpha, dB, lay_b, dA, lay_a, beta, dC, lay_c, dC, lay_c,
                &heur[i].algo, workspace, ws_bytes, 0));
        }, 3, 10);
        if (ms < best_ms) {
            best_ms = ms;
            best_idx = i;
        }
    }
    auto launch_lt = [&]() {
        CHECK_LT(cublasLtMatmul(
            lt, op, alpha, dB, lay_b, dA, lay_a, beta, dC, lay_c, dC, lay_c,
            &heur[best_idx].algo, workspace, ws_bytes, 0));
    };
    double final_ms = cold_l2 ? bench_ms_cold(launch_lt, 4, 20) : bench_ms(launch_lt, 8, 30);

    cublasLtMatmulPreferenceDestroy(pref);
    cublasLtMatrixLayoutDestroy(lay_b);
    cublasLtMatrixLayoutDestroy(lay_a);
    cublasLtMatrixLayoutDestroy(lay_c);
    cublasLtMatmulDescDestroy(op);
    return final_ms;
}

__global__ void copy_bw_kernel(const uint4* __restrict__ src, uint4* __restrict__ dst, size_t n) {
    size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x;
    if (i < n) dst[i] = src[i];
}

int main() {
    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
    printf("=== GPU: %s | sm_%d%d | SMs=%d | L2=%.1f MB | SMEM/blk=%zu KB | VRAM=%.1f GB ===\n",
           prop.name, prop.major, prop.minor, prop.multiProcessorCount,
           prop.l2CacheSize / (1024.0 * 1024.0),
           prop.sharedMemPerBlockOptin / 1024,
           prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));

    // 1. Empirical DRAM copy bandwidth (256 MB copy = 512 MB moved)
    size_t bw_bytes = 256ull * 1024 * 1024;
    void *bw_src = nullptr, *bw_dst = nullptr;
    CHECK_CUDA(cudaMalloc(&bw_src, bw_bytes));
    CHECK_CUDA(cudaMalloc(&bw_dst, bw_bytes));
    CHECK_CUDA(cudaMemset(bw_src, 1, bw_bytes));
    size_t n_u4 = bw_bytes / 16;
    double copy_ms = bench_ms([&]() {
        copy_bw_kernel<<<uint32_t((n_u4 + 255) / 256), 256>>>((const uint4*)bw_src, (uint4*)bw_dst, n_u4);
    }, 5, 20);
    double emp_bw_gbs = (2.0 * bw_bytes) / (copy_ms * 1e6);
    printf("Empirical DRAM Copy Bandwidth: %.1f GB/s (%.3f ms for 512 MB)\n\n", emp_bw_gbs, copy_ms);
    // Keep 128 MB buffer to flush L2 between timed decode GEMV iterations (for 50-96 MB L2 GPUs)
    g_l2_flush_buf = (uint4*)bw_dst;
    g_l2_flush_u4 = (128ull * 1024 * 1024) / 16;
    CHECK_CUDA(cudaFree(bw_src));

    cublasLtHandle_t lt = nullptr;
    CHECK_LT(cublasLtCreate(&lt));
    size_t ws_bytes = 32ull * 1024 * 1024;
    void* ws = nullptr;
    CHECK_CUDA(cudaMalloc(&ws, ws_bytes));

    const int maxM = 4096, maxN = 11008, maxK = 11008;
    void *dA = nullptr, *dB = nullptr, *dC_lam = nullptr, *dC_lt = nullptr;
    void *dS_a = nullptr, *dS_b = nullptr, *dOuter = nullptr;
    CHECK_CUDA(cudaMalloc(&dA, size_t(maxM) * maxK * 2));
    CHECK_CUDA(cudaMalloc(&dB, size_t(maxN) * maxK * 2));
    CHECK_CUDA(cudaMalloc(&dC_lam, size_t(maxM) * maxN * 4));
    CHECK_CUDA(cudaMalloc(&dC_lt, size_t(maxM) * maxN * 4));
    CHECK_CUDA(cudaMalloc(&dS_a, size_t(maxM) * maxK));
    CHECK_CUDA(cudaMalloc(&dS_b, size_t(maxN) * maxK));
    CHECK_CUDA(cudaMalloc(&dOuter, size_t(maxN) * 4));

    // Deterministic small-magnitude init so F16/BF16/FP8/INT8 never overflow
    std::vector<__half> h_f16(size_t(maxM) * maxK);
    std::vector<__nv_bfloat16> h_bf16(size_t(maxM) * maxK);
    std::vector<int8_t> h_i8(size_t(maxM) * maxK);
    std::vector<uint8_t> h_fp8(size_t(maxM) * maxK);
    for (size_t i = 0; i < h_f16.size(); ++i) {
        int r = int((uint32_t(i) * 1315423911u) & 0x7fffffffu) % 17 - 8;
        float v = float(r) * 0.05f;
        h_f16[i] = __float2half(v);
        h_bf16[i] = __float2bfloat16(v);
        h_i8[i] = int8_t(int((uint32_t(i) * 2654435761u) & 0x7fffffffu) % 7 - 3);
        h_fp8[i] = uint8_t(__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3));
    }

    struct Shape { int M, N, K; const char* tag; };
    Shape gemm_shapes[] = {
        {4096, 4096, 4096, "4096x4096x4096"},
        {2048, 4096, 4096, "2048x4096x4096"},
        {2048, 11008, 4096, "2048x11008x4096"},
        {512, 4096, 4096, "512x4096x4096"},
        {128, 4096, 4096, "128x4096x4096"},
    };

    printf("%-22s %-16s %9s %9s %8s %9s\n",
           "Kernel", "Shape", "Lam TF/s", "cuBL TF/s", "%cuBL", "MaxErr");
    printf("-------------------------------------------------------------------------------\n");

    auto check_f16_err = [&](int M, int N) -> float {
        size_t n = size_t(M) * N;
        std::vector<__half> a(n), b(n);
        CHECK_CUDA(cudaMemcpy(a.data(), dC_lam, n * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(b.data(), dC_lt, n * 2, cudaMemcpyDeviceToHost));
        float mx = 0.0f;
        for (size_t i = 0; i < n; ++i) mx = fmaxf(mx, fabsf(__half2float(a[i]) - __half2float(b[i])));
        return mx;
    };
    auto check_bf16_err = [&](int M, int N) -> float {
        size_t n = size_t(M) * N;
        std::vector<__nv_bfloat16> a(n), b(n);
        CHECK_CUDA(cudaMemcpy(a.data(), dC_lam, n * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(b.data(), dC_lt, n * 2, cudaMemcpyDeviceToHost));
        float mx = 0.0f;
        for (size_t i = 0; i < n; ++i) mx = fmaxf(mx, fabsf(__bfloat162float(a[i]) - __bfloat162float(b[i])));
        return mx;
    };
    // CPU spot-check for C[0..3, 0..3]
    auto cpu_check_fp8 = [&](int M, int N, int K) -> float {
        std::vector<__nv_bfloat16> got(size_t(4) * N);
        CHECK_CUDA(cudaMemcpy(got.data(), dC_lam, got.size() * 2, cudaMemcpyDeviceToHost));
        float mx = 0.0f;
        for (int r = 0; r < 4; ++r) {
            for (int c = 0; c < 4; ++c) {
                float ref = 0.0f;
                for (int k = 0; k < K; ++k) {
                    float va = __half2float(__half(__nv_cvt_fp8_to_halfraw(h_fp8[size_t(r) * K + k], __NV_E4M3)));
                    float vb = __half2float(__half(__nv_cvt_fp8_to_halfraw(h_fp8[size_t(c) * K + k], __NV_E4M3)));
                    ref += va * vb;
                }
                float g = __bfloat162float(got[size_t(r) * N + c]);
                mx = fmaxf(mx, fabsf(g - ref) / fmaxf(1.0f, fabsf(ref)));
            }
        }
        return mx;
    };
    auto cpu_check_i8 = [&](int M, int N, int K, bool out_bf16) -> float {
        std::vector<uint16_t> got(size_t(4) * N);
        CHECK_CUDA(cudaMemcpy(got.data(), dC_lam, got.size() * 2, cudaMemcpyDeviceToHost));
        float mx = 0.0f;
        for (int r = 0; r < 4; ++r) {
            for (int c = 0; c < 4; ++c) {
                int32_t ref = 0;
                for (int k = 0; k < K; ++k) {
                    ref += int32_t(h_i8[size_t(r) * K + k]) * int32_t(h_i8[size_t(c) * K + k]);
                }
                float g = out_bf16 ? __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&got[size_t(r) * N + c]))
                                   : __half2float(*reinterpret_cast<const __half*>(&got[size_t(r) * N + c]));
                mx = fmaxf(mx, fabsf(g - float(ref)) / fmaxf(1.0f, fabsf(float(ref))));
            }
        }
        return mx;
    };

    // --- F16 (F32 accum & F16 accum) ---
    CHECK_CUDA(cudaMemcpy(dA, h_f16.data(), size_t(maxM) * 4096 * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dB, h_f16.data(), size_t(maxN) * 4096 * 2, cudaMemcpyHostToDevice));
#if BENCH_SM == 75
    CHECK_CUDA(cudaFuncSetAttribute(lam_gemm_f16_f32, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
    CHECK_CUDA(cudaFuncSetAttribute(lam_gemm_f16_f16, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
    CHECK_CUDA(cudaFuncSetAttribute(lam_gemm_i8_s32, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
#elif BENCH_SM == 90
    CHECK_CUDA(cudaFuncSetAttribute(lam_gemm_f16_wgmma, cudaFuncAttributeMaxDynamicSharedMemorySize, 131072));
    CHECK_CUDA(cudaFuncSetAttribute(lam_gemm_f16_wgmma_256, cudaFuncAttributeMaxDynamicSharedMemorySize, 196608));
#elif BENCH_SM >= 80
    CHECK_CUDA(cudaFuncSetAttribute(lam_gemm_f16_f32, cudaFuncAttributeMaxDynamicSharedMemorySize, 98304));
    CHECK_CUDA(cudaFuncSetAttribute(lam_gemm_f16_f16, cudaFuncAttributeMaxDynamicSharedMemorySize, 98304));
#endif
    for (auto s : gemm_shapes) {
        double flops = 2.0 * s.M * s.N * s.K;
        dim3 grid((s.N + 127) / 128, (s.M + 127) / 128, 1);
        dim3 grid64((s.N + 63) / 64, (s.M + 63) / 64, 1);
#if BENCH_SM == 90
        dim3 grid256((s.N + 255) / 256, (s.M + 127) / 128, 1);
        double lam_ms = (s.M > 512)
            ? bench_ms([&]() { lam_gemm_f16_wgmma_256<<<grid256, 256, 196608>>>((const __half*)dA, (const __half*)dB, (__half*)dC_lam, s.M, s.N, s.K, 0); })
            : bench_ms([&]() { lam_gemm_f16_wgmma<<<grid, 256, 131072>>>((const __half*)dA, (const __half*)dB, (__half*)dC_lam, s.M, s.N, s.K, 0); });
        double lt_ms = bench_cublaslt_gemm(lt, ws, ws_bytes, s.M, s.N, s.K,
            CUDA_R_16F, CUDA_R_16F, CUDA_R_16F, CUBLAS_COMPUTE_32F, CUDA_R_32F, dA, dB, dC_lt);
        float err = check_f16_err(s.M, s.N);
        printf("%-22s %-16s %9.1f %9.1f %7.1f%% %9.2e\n",
               "f16_wgmma_f32acc", s.tag, flops / (lam_ms * 1e9), flops / (lt_ms * 1e9), 100.0 * lt_ms / lam_ms, err);
#elif BENCH_SM == 75
        double lam_ms = (s.M <= 256)
            ? bench_ms([&]() { lam_gemm_f16_f32_s64<<<grid64, 128>>>((const __half*)dA, (const __half*)dB, (__half*)dC_lam, s.M, s.N, s.K, 0); })
            : bench_ms([&]() { lam_gemm_f16_f32<<<grid, 256>>>((const __half*)dA, (const __half*)dB, (__half*)dC_lam, s.M, s.N, s.K, 0); });
        double lt_ms = bench_cublaslt_gemm(lt, ws, ws_bytes, s.M, s.N, s.K,
            CUDA_R_16F, CUDA_R_16F, CUDA_R_16F, CUBLAS_COMPUTE_32F, CUDA_R_32F, dA, dB, dC_lt);
        float err = check_f16_err(s.M, s.N);
        printf("%-22s %-16s %9.1f %9.1f %7.1f%% %9.2e\n",
               "f16_f32acc", s.tag, flops / (lam_ms * 1e9), flops / (lt_ms * 1e9), 100.0 * lt_ms / lam_ms, err);

        double lam16_ms = (s.M <= 256)
            ? bench_ms([&]() { lam_gemm_f16_f16_s64<<<grid64, 128>>>((const __half*)dA, (const __half*)dB, (__half*)dC_lam, s.M, s.N, s.K, 0); })
            : bench_ms([&]() { lam_gemm_f16_f16<<<grid, 256>>>((const __half*)dA, (const __half*)dB, (__half*)dC_lam, s.M, s.N, s.K, 0); });
        double lt16_ms = bench_cublaslt_gemm(lt, ws, ws_bytes, s.M, s.N, s.K,
            CUDA_R_16F, CUDA_R_16F, CUDA_R_16F, CUBLAS_COMPUTE_16F, CUDA_R_16F, dA, dB, dC_lt);
        float err16 = check_f16_err(s.M, s.N);
        printf("%-22s %-16s %9.1f %9.1f %7.1f%% %9.2e\n",
               "f16_f16acc (2x)", s.tag, flops / (lam16_ms * 1e9), flops / (lt16_ms * 1e9), 100.0 * lt16_ms / lam16_ms, err16);
#else
        double lam_ms = (s.M <= 256)
            ? bench_ms([&]() { lam_gemm_f16_f32_s64<<<grid64, 128>>>((const __half*)dA, (const __half*)dB, (__half*)dC_lam, s.M, s.N, s.K, 0); })
            : bench_ms([&]() { lam_gemm_f16_f32<<<grid, 256, 98304>>>((const __half*)dA, (const __half*)dB, (__half*)dC_lam, s.M, s.N, s.K, 0); });
        double lt_ms = bench_cublaslt_gemm(lt, ws, ws_bytes, s.M, s.N, s.K,
            CUDA_R_16F, CUDA_R_16F, CUDA_R_16F, CUBLAS_COMPUTE_32F, CUDA_R_32F, dA, dB, dC_lt);
        float err = check_f16_err(s.M, s.N);
        printf("%-22s %-16s %9.1f %9.1f %7.1f%% %9.2e\n",
               "f16_f32acc", s.tag, flops / (lam_ms * 1e9), flops / (lt_ms * 1e9), 100.0 * lt_ms / lam_ms, err);

        double lam16_ms = (s.M <= 256)
            ? bench_ms([&]() { lam_gemm_f16_f16_s64<<<grid64, 128>>>((const __half*)dA, (const __half*)dB, (__half*)dC_lam, s.M, s.N, s.K, 0); })
            : bench_ms([&]() { lam_gemm_f16_f16<<<grid, 256, 98304>>>((const __half*)dA, (const __half*)dB, (__half*)dC_lam, s.M, s.N, s.K, 0); });
        double lt16_ms = bench_cublaslt_gemm(lt, ws, ws_bytes, s.M, s.N, s.K,
            CUDA_R_16F, CUDA_R_16F, CUDA_R_16F, CUBLAS_COMPUTE_16F, CUDA_R_16F, dA, dB, dC_lt);
        float err16 = check_f16_err(s.M, s.N);
        printf("%-22s %-16s %9.1f %9.1f %7.1f%% %9.2e\n",
               "f16_f16acc (2x)", s.tag, flops / (lam16_ms * 1e9), flops / (lt16_ms * 1e9), 100.0 * lt16_ms / lam16_ms, err16);
#endif
    }

    // --- BF16 (sm_80+) ---
#if BENCH_SM >= 80
    CHECK_CUDA(cudaMemcpy(dA, h_bf16.data(), size_t(maxM) * 4096 * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dB, h_bf16.data(), size_t(maxN) * 4096 * 2, cudaMemcpyHostToDevice));
#if BENCH_SM == 90
    CHECK_CUDA(cudaFuncSetAttribute(lam_gemm_bf16_wgmma, cudaFuncAttributeMaxDynamicSharedMemorySize, 131072));
    CHECK_CUDA(cudaFuncSetAttribute(lam_gemm_bf16_wgmma_256, cudaFuncAttributeMaxDynamicSharedMemorySize, 196608));
#else
    CHECK_CUDA(cudaFuncSetAttribute(lam_gemm_bf16_f32, cudaFuncAttributeMaxDynamicSharedMemorySize, 98304));
#endif
    for (auto s : gemm_shapes) {
        double flops = 2.0 * s.M * s.N * s.K;
        dim3 grid((s.N + 127) / 128, (s.M + 127) / 128, 1);
        dim3 grid256((s.N + 255) / 256, (s.M + 127) / 128, 1);
        dim3 grid64((s.N + 63) / 64, (s.M + 63) / 64, 1);
#if BENCH_SM == 90
        double lam_ms = (s.M <= 256)
            ? bench_ms([&]() { lam_gemm_bf16_mma_s64<<<grid64, 128>>>((const __nv_bfloat16*)dA, (const __nv_bfloat16*)dB, (__nv_bfloat16*)dC_lam, s.M, s.N, s.K, 0); })
            : bench_ms([&]() { lam_gemm_bf16_wgmma<<<grid, 256, 131072>>>((const __nv_bfloat16*)dA, (const __nv_bfloat16*)dB, (__nv_bfloat16*)dC_lam, s.M, s.N, s.K, 0); });
        double lt_ms = bench_cublaslt_gemm(lt, ws, ws_bytes, s.M, s.N, s.K,
            CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, CUBLAS_COMPUTE_32F, CUDA_R_32F, dA, dB, dC_lt);
        float err = check_bf16_err(s.M, s.N);
        printf("%-22s %-16s %9.1f %9.1f %7.1f%% %9.2e\n",
               "bf16_wgmma_128", s.tag, flops / (lam_ms * 1e9), flops / (lt_ms * 1e9), 100.0 * lt_ms / lam_ms, err);
        if (s.M > 256) {
            double w256_ms = bench_ms([&]() {
                lam_gemm_bf16_wgmma_256<<<grid256, 256, 196608>>>((const __nv_bfloat16*)dA, (const __nv_bfloat16*)dB, (__nv_bfloat16*)dC_lam, s.M, s.N, s.K, 0);
            });
            printf("%-22s %-16s %9.1f %9.1f %7.1f%% %9.2e\n",
                   "bf16_wgmma_256", s.tag, flops / (w256_ms * 1e9), flops / (lt_ms * 1e9), 100.0 * lt_ms / w256_ms, check_bf16_err(s.M, s.N));
        }
        double mma_ms = bench_ms([&]() {
            lam_gemm_bf16_mma<<<grid, 256>>>((const __nv_bfloat16*)dA, (const __nv_bfloat16*)dB, (__nv_bfloat16*)dC_lam, s.M, s.N, s.K, 0);
        });
        printf("%-22s %-16s %9.1f %9.1f %7.1f%% %9.2e\n",
               "bf16_mma_baseline", s.tag, flops / (mma_ms * 1e9), flops / (lt_ms * 1e9), 100.0 * lt_ms / mma_ms, check_bf16_err(s.M, s.N));
#else
        double lam_ms = (s.M <= 256)
            ? bench_ms([&]() { lam_gemm_bf16_f32_s64<<<grid64, 128>>>((const __nv_bfloat16*)dA, (const __nv_bfloat16*)dB, (__nv_bfloat16*)dC_lam, s.M, s.N, s.K, 0); })
            : bench_ms([&]() { lam_gemm_bf16_f32<<<grid, 256, 98304>>>((const __nv_bfloat16*)dA, (const __nv_bfloat16*)dB, (__nv_bfloat16*)dC_lam, s.M, s.N, s.K, 0); });
        double lt_ms = bench_cublaslt_gemm(lt, ws, ws_bytes, s.M, s.N, s.K,
            CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, CUBLAS_COMPUTE_32F, CUDA_R_32F, dA, dB, dC_lt);
        float err = check_bf16_err(s.M, s.N);
        printf("%-22s %-16s %9.1f %9.1f %7.1f%% %9.2e\n",
               "bf16_f32acc", s.tag, flops / (lam_ms * 1e9), flops / (lt_ms * 1e9), 100.0 * lt_ms / lam_ms, err);
#endif
    }
#endif

    // --- INT8 (all sm_75+) ---
    CHECK_CUDA(cudaMemcpy(dA, h_i8.data(), size_t(maxM) * 4096, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dB, h_i8.data(), size_t(maxN) * 4096, cudaMemcpyHostToDevice));
#if BENCH_SM == 90
    CHECK_CUDA(cudaFuncSetAttribute(lam_gemm_i8_wgmma_256, cudaFuncAttributeMaxDynamicSharedMemorySize, 196608));
#endif
    for (auto s : gemm_shapes) {
        double flops = 2.0 * s.M * s.N * s.K;
        dim3 grid((s.N + 127) / 128, (s.M + 127) / 128, 1);
        dim3 grid256((s.N + 255) / 256, (s.M + 127) / 128, 1);
        dim3 grid64((s.N + 63) / 64, (s.M + 63) / 64, 1);
#if BENCH_SM == 75
        double lam_ms = (s.M <= 256)
            ? bench_ms([&]() { lam_gemm_i8_s32_s64<<<grid64, 128>>>((const int8_t*)dA, (const int8_t*)dB, (__half*)dC_lam, s.M, s.N, s.K, 0); })
            : bench_ms([&]() { lam_gemm_i8_s32<<<grid, 256>>>((const int8_t*)dA, (const int8_t*)dB, (__half*)dC_lam, s.M, s.N, s.K, 0); });
#elif BENCH_SM == 90
        double lam_ms = (s.M <= 256)
            ? bench_ms([&]() { lam_gemm_i8_s32_s64<<<grid64, 128>>>((const int8_t*)dA, (const int8_t*)dB, (__nv_bfloat16*)dC_lam, s.M, s.N, s.K, 0); })
            : (s.M > 512)
                ? bench_ms([&]() { lam_gemm_i8_wgmma_256<<<grid256, 256, 196608>>>((const int8_t*)dA, (const int8_t*)dB, (__nv_bfloat16*)dC_lam, s.M, s.N, s.K, 0); })
                : bench_ms([&]() { lam_gemm_i8_s32<<<grid, 256>>>((const int8_t*)dA, (const int8_t*)dB, (__nv_bfloat16*)dC_lam, s.M, s.N, s.K, 0); });
#else
        double lam_ms = (s.M <= 256)
            ? bench_ms([&]() { lam_gemm_i8_s32_s64<<<grid64, 128>>>((const int8_t*)dA, (const int8_t*)dB, (__nv_bfloat16*)dC_lam, s.M, s.N, s.K, 0); })
            : bench_ms([&]() { lam_gemm_i8_s32<<<grid, 256>>>((const int8_t*)dA, (const int8_t*)dB, (__nv_bfloat16*)dC_lam, s.M, s.N, s.K, 0); });
#endif
        double lt_ms = bench_cublaslt_gemm(lt, ws, ws_bytes, s.M, s.N, s.K,
            CUDA_R_8I, CUDA_R_8I, CUDA_R_32I, CUBLAS_COMPUTE_32I, CUDA_R_32I, dA, dB, dC_lt);
        float err = cpu_check_i8(s.M, s.N, s.K, BENCH_SM != 75);
        printf("%-22s %-16s %9.1f %9.1f %7.1f%% %9.2e\n",
               "int8_s32acc", s.tag, flops / (lam_ms * 1e9),
               lt_ms > 0 ? flops / (lt_ms * 1e9) : 0.0,
               lt_ms > 0 ? 100.0 * lt_ms / lam_ms : 0.0, err);
    }

    // --- FP8 E4M3 (sm_89+) ---
#if BENCH_SM >= 89
    CHECK_CUDA(cudaMemcpy(dA, h_fp8.data(), size_t(maxM) * 4096, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dB, h_fp8.data(), size_t(maxN) * 4096, cudaMemcpyHostToDevice));
#if BENCH_SM == 90
    CHECK_CUDA(cudaFuncSetAttribute(lam_gemm_fp8_wgmma, cudaFuncAttributeMaxDynamicSharedMemorySize, 131072));
    CHECK_CUDA(cudaFuncSetAttribute(lam_gemm_fp8_wgmma_256, cudaFuncAttributeMaxDynamicSharedMemorySize, 196608));
#endif
    for (auto s : gemm_shapes) {
        double flops = 2.0 * s.M * s.N * s.K;
        dim3 grid((s.N + 127) / 128, (s.M + 127) / 128, 1);
        dim3 grid256((s.N + 255) / 256, (s.M + 127) / 128, 1);
        dim3 grid64((s.N + 63) / 64, (s.M + 63) / 64, 1);
        double lt_ms = bench_cublaslt_gemm(lt, ws, ws_bytes, s.M, s.N, s.K,
            CUDA_R_8F_E4M3, CUDA_R_8F_E4M3, CUDA_R_16BF, CUBLAS_COMPUTE_32F, CUDA_R_32F, dA, dB, dC_lt, true);
#if BENCH_SM == 90
        double lam_ms = (s.M <= 256)
            ? bench_ms([&]() { lam_gemm_fp8_f32_s64<<<grid64, 128>>>((const uint8_t*)dA, (const uint8_t*)dB, (__nv_bfloat16*)dC_lam, s.M, s.N, s.K, 0); })
            : bench_ms([&]() { lam_gemm_fp8_wgmma<<<grid, 256, 131072>>>((const uint8_t*)dA, (const uint8_t*)dB, (__nv_bfloat16*)dC_lam, s.M, s.N, s.K, 0); });
        float err = cpu_check_fp8(s.M, s.N, s.K);
        printf("%-22s %-16s %9.1f %9.1f %7.1f%% %9.2e\n",
               "fp8_wgmma_128", s.tag, flops / (lam_ms * 1e9),
               lt_ms > 0 ? flops / (lt_ms * 1e9) : 0.0,
               lt_ms > 0 ? 100.0 * lt_ms / lam_ms : 0.0, err);
        if (s.M > 256) {
            double w256_ms = bench_ms([&]() {
                lam_gemm_fp8_wgmma_256<<<grid256, 256, 196608>>>((const uint8_t*)dA, (const uint8_t*)dB, (__nv_bfloat16*)dC_lam, s.M, s.N, s.K, 0);
            });
            printf("%-22s %-16s %9.1f %9.1f %7.1f%% %9.2e\n",
                   "fp8_wgmma_256", s.tag, flops / (w256_ms * 1e9),
                   lt_ms > 0 ? flops / (lt_ms * 1e9) : 0.0,
                   lt_ms > 0 ? 100.0 * lt_ms / w256_ms : 0.0, cpu_check_fp8(s.M, s.N, s.K));
        }
#else
        double lam_ms = (s.M <= 256)
            ? bench_ms([&]() { lam_gemm_fp8_f32_s64<<<grid64, 128>>>((const uint8_t*)dA, (const uint8_t*)dB, (__nv_bfloat16*)dC_lam, s.M, s.N, s.K, 0); })
            : bench_ms([&]() { lam_gemm_fp8_f32<<<grid, 256>>>((const uint8_t*)dA, (const uint8_t*)dB, (__nv_bfloat16*)dC_lam, s.M, s.N, s.K, 0); });
        float err = cpu_check_fp8(s.M, s.N, s.K);
        printf("%-22s %-16s %9.1f %9.1f %7.1f%% %9.2e\n",
               "fp8_f32acc", s.tag, flops / (lam_ms * 1e9),
               lt_ms > 0 ? flops / (lt_ms * 1e9) : 0.0,
               lt_ms > 0 ? 100.0 * lt_ms / lam_ms : 0.0, err);

        double lam16_ms = (s.M <= 256)
            ? bench_ms([&]() { lam_gemm_fp8_f16_s64<<<grid64, 128>>>((const uint8_t*)dA, (const uint8_t*)dB, (__half*)dC_lam, s.M, s.N, s.K, 0); })
            : bench_ms([&]() { lam_gemm_fp8_f16<<<grid, 256>>>((const uint8_t*)dA, (const uint8_t*)dB, (__half*)dC_lam, s.M, s.N, s.K, 0); });
        printf("%-22s %-16s %9.1f %9.1f %7.1f%% %9s\n",
               "fp8_f16acc (2x)", s.tag, flops / (lam16_ms * 1e9),
               lt_ms > 0 ? flops / (lt_ms * 1e9) : 0.0,
               lt_ms > 0 ? 100.0 * lt_ms / lam16_ms : 0.0, "-");
#endif
    }
#endif

    // --- NVFP4 (sm_120a) ---
#if BENCH_SM >= 120
    CHECK_CUDA(cudaMemset(dS_a, 0x38, size_t(maxM) * 512));
    CHECK_CUDA(cudaMemset(dS_b, 0x38, size_t(maxN) * 512));
    CHECK_CUDA(cudaFuncSetAttribute(lam_gemm_nvfp4, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536));
    for (auto s : gemm_shapes) {
        double flops = 2.0 * s.M * s.N * s.K;
        dim3 grid((s.N + 127) / 128, (s.M + 127) / 128, 1);
        double nv_ms = bench_ms([&]() {
            lam_gemm_nvfp4<<<grid, 256, 65536>>>((const uint8_t*)dA, (const uint8_t*)dS_a, (const uint8_t*)dB, (const uint8_t*)dS_b, (const float*)dOuter, (__nv_bfloat16*)dC_lam, s.M, s.N, s.K, 0);
        });
        printf("%-22s %-16s %9.1f %9s %8s %9s\n",
               "nvfp4_sm120", s.tag, flops / (nv_ms * 1e9), "-", "-", "-");
    }
#endif

    // --- Decode GEMV (M=1 cold-DRAM memory-bandwidth BFU vs cuBLASLt & empirical DRAM ceiling) ---
    printf("\n%-22s %-16s %9s %8s %9s %8s\n",
           "Decode GEMV (B=1)", "Shape (NxK)", "Lam GB/s", "BFU%", "cuBL GB/s", "vs cuBL");
    printf("-------------------------------------------------------------------------------\n");
    struct GvShape { int N, K; const char* tag; };
    GvShape gv_shapes[] = {
        {4096, 4096, "4096x4096"},
        {11008, 4096, "11008x4096"},
        {4096, 11008, "4096x11008"},
    };
    CHECK_CUDA(cudaMemset(dS_b, 0x38, size_t(maxN) * 512));
    std::vector<float> h_ones(maxN, 1.0f);
    CHECK_CUDA(cudaMemcpy(dOuter, h_ones.data(), maxN * 4, cudaMemcpyHostToDevice));
    for (auto g : gv_shapes) {
        dim3 grid((g.N + 7) / 8, 1, 1);
        size_t smem_f32 = size_t(g.K) * sizeof(float);
        size_t smem_i8 = size_t(g.K);
        // F16 GEMV (cold DRAM via 128 MB L2 flush)
        double f16_bytes = double(g.N) * g.K * 2.0 + (g.K + g.N) * 2.0;
        double lam_ms = bench_ms_cold([&]() {
            lam_gemv_f16<<<grid, 128, smem_f32>>>((const __half*)dB, (const uint8_t*)dS_b, (const float*)dOuter, (const __half*)dA, (__half*)dC_lam, g.N, g.K, 0);
        });
        double lt_ms = bench_cublaslt_gemm(lt, ws, ws_bytes, 1, g.N, g.K,
            CUDA_R_16F, CUDA_R_16F, CUDA_R_16F, CUBLAS_COMPUTE_32F, CUDA_R_32F, dA, dB, dC_lt, false, true);
        double lam_bw = f16_bytes / (lam_ms * 1e6);
        double lt_bw = lt_ms > 0 ? f16_bytes / (lt_ms * 1e6) : 0.0;
        printf("%-22s %-16s %9.1f %7.1f%% %9.1f %7.2fx\n",
               "gemv_f16", g.tag, lam_bw, 100.0 * lam_bw / emp_bw_gbs, lt_bw, lt_ms > 0 ? lt_ms / lam_ms : 0.0);

        // INT8 GEMV (dp4a)
        double i8_bytes = double(g.N) * g.K + g.K + g.N * 2.0;
        double i8_ms = bench_ms_cold([&]() {
            lam_gemv_i8<<<grid, 128, smem_i8>>>((const int8_t*)dB, (const uint8_t*)dS_b, (const float*)dOuter, (const int8_t*)dA, (__half*)dC_lam, g.N, g.K, 0);
        });
        double i8_bw = i8_bytes / (i8_ms * 1e6);
        printf("%-22s %-16s %9.1f %7.1f%% %9s %8s\n",
               "gemv_int8_dp4a", g.tag, i8_bw, 100.0 * i8_bw / emp_bw_gbs, "-", "-");

        // INT4 G32 GEMV
        double q4_bytes = double(g.N) * g.K * 0.5625 + g.K * 2.0 + g.N * 2.0;
        double q4_ms = bench_ms_cold([&]() {
            lam_gemv_q4g32<<<grid, 128, smem_f32>>>((const uint8_t*)dB, (const uint8_t*)dS_b, (const float*)dOuter, (const __half*)dA, (__half*)dC_lam, g.N, g.K, 0);
        });
        double q4_bw = q4_bytes / (q4_ms * 1e6);
        printf("%-22s %-16s %9.1f %7.1f%% %9s %8s\n",
               "gemv_int4_g32", g.tag, q4_bw, 100.0 * q4_bw / emp_bw_gbs, "-", "-");

#if BENCH_SM >= 89
        // FP8 GEMV
        double fp8_bytes = double(g.N) * g.K + (g.K + g.N) * 2.0;
        double fp8_ms = bench_ms_cold([&]() {
            lam_gemv_fp8<<<grid, 128, smem_f32>>>((const uint8_t*)dB, (const uint8_t*)dS_b, (const float*)dOuter, (const __nv_bfloat16*)dA, (__nv_bfloat16*)dC_lam, g.N, g.K, 0);
        });
        double fp8_bw = fp8_bytes / (fp8_ms * 1e6);
        printf("%-22s %-16s %9.1f %7.1f%% %9s %8s\n",
               "gemv_fp8", g.tag, fp8_bw, 100.0 * fp8_bw / emp_bw_gbs, "-", "-");

        // NVFP4 GEMV
        double nv_bytes = double(g.N) * g.K * 0.5625 + (g.K + g.N) * 2.0;
        double nv_ms = bench_ms_cold([&]() {
            lam_gemv_nvfp4<<<grid, 128, smem_f32>>>((const uint8_t*)dB, (const uint8_t*)dS_b, (const float*)dOuter, (const __nv_bfloat16*)dA, (__nv_bfloat16*)dC_lam, g.N, g.K, 0);
        });
        double nv_bw = nv_bytes / (nv_ms * 1e6);
        printf("%-22s %-16s %9.1f %7.1f%% %9s %8s\n",
               "gemv_nvfp4", g.tag, nv_bw, 100.0 * nv_bw / emp_bw_gbs, "-", "-");
#endif
    }

    cublasLtDestroy(lt);
    cudaFree(ws);
    cudaFree(bw_dst);
    cudaFree(dA); cudaFree(dB); cudaFree(dC_lam); cudaFree(dC_lt);
    cudaFree(dS_a); cudaFree(dS_b); cudaFree(dOuter);
    return 0;
}
"""


def generate_bundle(arch: str, out_dir: Path) -> None:
    laminar = find_laminar_bin()
    out_dir.mkdir(parents=True, exist_ok=True)
    lam_path = out_dir / "suite.lam"
    lam_path.write_text(lam_suite_for_arch(arch))

    build_dir = out_dir / "kernels"
    cmd = [
        str(laminar),
        "build",
        str(lam_path),
        "--arch",
        arch,
        "--out-dir",
        str(build_dir),
    ]
    subprocess.run(cmd, check=True)

    sm = int("".join(ch for ch in arch if ch.isdigit()))
    arch_flag = {
        75: "sm_75",
        80: "sm_80",
        86: "sm_86",
        89: "sm_89",
        90: "sm_90a",
        120: "sm_120a",
    }[sm]
    compute_flag = arch_flag.replace("sm_", "compute_")

    (out_dir / "runner.cu").write_text(RUNNER_CU)

    cu_files = sorted(p.name for p in build_dir.glob("*.cu"))
    makefile = f"""ARCH := {arch_flag}
COMPUTE := {compute_flag}
SM := {sm}
NVCC ?= nvcc
GENCODE := -gencode=arch=$(COMPUTE),code=$(ARCH)
CXXFLAGS := -O3 --std=c++20 $(GENCODE) -DBENCH_SM=$(SM) -Xptxas=-v

OBJS := {' '.join(f'kernels/{Path(f).stem}.o' for f in cu_files)}

all: bench_runner

kernels/%.o: kernels/%.cu
\t$(NVCC) $(CXXFLAGS) -c $< -o $@

runner.o: runner.cu
\t$(NVCC) $(CXXFLAGS) -c $< -o $@

CUBLASLT_LIB ?= $(shell if [ -n "$$CONDA_PREFIX" ] && [ -e "$$CONDA_PREFIX/lib/libcublasLt.so.13" ]; then echo "-L$$CONDA_PREFIX/lib -Xlinker -rpath,$$CONDA_PREFIX/lib -l:libcublasLt.so.13"; else echo "-lcublasLt"; fi)

bench_runner: $(OBJS) runner.o
\t$(NVCC) -O3 $(GENCODE) $(OBJS) runner.o $(CUBLASLT_LIB) -o $@

clean:
\trm -f kernels/*.o runner.o bench_runner
"""
    (out_dir / "Makefile").write_text(makefile)
    print(f"Generated bundle for {arch} ({arch_flag}) in {out_dir} ({len(cu_files)} kernels)")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--archs",
        default="cuda-sm75,cuda-sm80,cuda-sm86,cuda-sm89,cuda-sm90a,cuda-sm120a",
        help="Comma-separated Laminar CUDA arches to emit bundles for",
    )
    ap.add_argument(
        "--out-root",
        default="/tmp/laminar-cublaslt-bench",
        help="Output root directory",
    )
    args = ap.parse_args()

    out_root = Path(args.out_root)
    for arch in [a.strip() for a in args.archs.split(",") if a.strip()]:
        generate_bundle(arch, out_root / arch)
    return 0


if __name__ == "__main__":
    sys.exit(main())
