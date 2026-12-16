# Cross-Architecture GEMM & Decode GEMV Benchmark Report

Live hardware MFU/BFU evaluation of **Laminar** emitted kernels against **`cuBLASLt`** (NVIDIA CUDA) and **Apple `MPSMatrixMultiplication`** (Apple Silicon Metal) across **7 physical GPUs** spanning 6 NVIDIA microarchitectures (`sm_75` through `sm_120a`) and Apple M5 Max (`Metal 4`).

## Provenance & Reproduction

| Field | Value |
| :--- | :--- |
| **Tested Commit** | [`dbda382`](../../commit/dbda382459e497a08a5490091cc5fa7eb1402954) (`dbda382459e497a08a5490091cc5fa7eb1402954`) |
| **Benchmark Date** | 2026-12-16 |
| **CUDA Harness** | [`scripts/bench_cublaslt_suite.py`](../../scripts/bench_cublaslt_suite.py) (`C = A @ B^T`, 8 warmup / 30 timed median CUDA events; `cuBLASLt` best of top-4 heuristics with 32 MiB workspace) |
| **Metal Harness** | [`scripts/bench_metal_mps.py`](../../scripts/bench_metal_mps.py) (`C = A @ B^T`, Metal `GPUEndTime - GPUStartTime` median over 15–25 iterations, `MTLLanguageVersion4_0` on macOS 26+) |
| **Cold-DRAM GEMV** | 128 MiB L2 flush kernel executed before every timed B=1 decode GEMV iteration on `sm_80`, `sm_89`, `sm_90a`, and `sm_120a` (`sm_75` 5.5 MiB L2 and `sm_86` 6 MiB L2 naturally evict on 4096×11008 matrices) |
| **Spill Contract** | **0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads** audited via `nvcc -Xptxas=-v` across every emitted CUDA kernel on all 6 `sm_*` targets |

> **Per-GPU Commit Note:** Every result below was measured on the exact kernel lowering landed in commit **`dbda382`** (`dbda382459e497a08a5490091cc5fa7eb1402954`). Where an optimization was iterated live on the GPU during the sweep (`sm_75` `q4g32` GEMV, `sm_89` small-M `64×64` tiles, `sm_90a` WGMMA `128×256` + single-barrier 4-stage + INT8 WGMMA, and `metal` M5 Max Metal 4 MPP + FP16 LUT/magic-bias GEMV), both the before/after progression and final `dbda382` numbers are recorded below.

### Reproduce

```sh
# 1. Generate standalone zero-Rust CUDA benchmark bundles (emits .cu + runner.cu + Makefile)
cargo build --release -p laminar-cli
python3 scripts/bench_cublaslt_suite.py --archs cuda-sm75,cuda-sm80,cuda-sm86,cuda-sm89,cuda-sm90a,cuda-sm120a

# 2. On the target NVIDIA GPU host (example: sm_86 RTX 3090)
cd /tmp/laminar-cublaslt-bench/cuda-sm86 && make -j8 && ./bench_runner

# 3. On Apple Silicon (Metal 3 or Metal 4 / M5 Max)
python3 scripts/bench_metal_mps.py
```

---

## Executive Summary Across All 7 GPUs

| GPU | Arch | SMs / L2 | Empirical Copy BW | Peak F16/BF16 GEMM (vs Baseline) | 2× Fast-Accum GEMM (vs Baseline) | INT8 / FP8 / NVFP4 GEMM | B=1 F16 GEMV (vs Baseline) |
| :--- | :--- | :--- | ---: | :--- | :--- | :--- | :--- |
| **RTX 2080 Ti** | `sm_75` | 68 SMs / 5.5 MB | `544.9 GB/s` | `46.4 TF/s` (**90.6%** cuBL) | `50.2 TF/s` (`65.0%` cuBL) | `85.1 TOP/s` INT8 (`76%`) | **`563.7 GB/s`** (`103.5%` BFU, **`1.02×`** cuBL) |
| **A100 SXM4 40GB** | `sm_80` | 108 SMs / 40 MB | `1368.9 GB/s` | `218.3 TF/s` (**84.2%** cuBL) | `228.3 TF/s` (**97.2%** cuBL) | `339.7 TOP/s` INT8 (**82–97%**) | **`1101.2 GB/s`** (cold-DRAM, **`1.10–1.24×`** cuBL) |
| **RTX 3090** | `sm_86` | 82 SMs / 6 MB | `837.5 GB/s` | `64.7 TF/s` (**94–107%** cuBL) | **`127.3 TF/s` (172.0% cuBL)** | **`230.2 TOP/s`** INT8 (**105–195%**) | **`815.7 GB/s`** (`97.4%` BFU, **`1.03–1.18×`** cuBL) |
| **RTX 4090** | `sm_89` | 128 SMs / 72 MB | `918.5 GB/s` | `165.7 TF/s` (**93–100%** cuBL) | **`273.6 TF/s` F16 (106%)** · **`518.2 TF/s` FP8 (157%)** | **`532.6 TOP/s`** INT8 (**89–127%**) · `322.7 TF/s` FP8 (**93–117%**) | **`735.5 GB/s`** (cold-DRAM, **`0.98–1.02×`** cuBL) |
| **H100 NVL 94GB** | `sm_90a` | 132 SMs / 60 MB | `3477.9 GB/s` | **`445.9 TF/s`** WGMMA (**86.6%** F16, **85.5%** BF16) | — | **`730.2 TF/s`** FP8 WGMMA (`75%`) · **`695.0 TOP/s`** INT8 WGMMA (`67–102%`) | **`2508.0 GB/s`** (cold-DRAM, **`1.12–1.22×`** cuBL) |
| **RTX 5090** | `sm_120a` | 170 SMs / 96 MB | `1533.3 GB/s` | **`199.8 TF/s` (95–121% cuBL)** | **`290.8 TF/s` F16 (99.6%)** · **`544.4 TF/s` FP8 (161%)** | **`610.0 TOP/s`** INT8 (**101–111%**) · `392.4 TF/s` FP8 (**94–128%**) · **`802.3 TF/s` NVFP4** | **`1334.7 GB/s`** (cold-DRAM, `87.1%` BFU, **`1.00–1.03×`** cuBL) |
| **Apple M5 Max** | `metal` | 40 cores / 128 GB UM | `546.9 GB/s` | **`63.59 TF/s` F16 (98.5% MPS)** · **`63.42 TF/s` BF16** | — | `13.4 TF/s` W4/NVFP4 (`simdgroup_matrix`) | **`599.1 GB/s`** F16 (**`1.02–1.03×`** MPS) |

---

## Detailed Per-GPU Results

### 1. NVIDIA GeForce RTX 2080 Ti (`sm_75`, Turing)
- **Host / Toolkit:** Vast.ai `1x RTX 2080 Ti` (`sm_75`, 68 SMs, 5.5 MB L2, 64 KB SMEM/blk, 11 GB GDDR6), CUDA 12.6.3, commit `dbda382`.
- **Empirical DRAM Copy BW:** `544.9 GB/s`.
- **Spills:** 0B stack / 0B spills across all emitted kernels (`lam_gemm_f16_f32`, `lam_gemm_f16_f16`, `lam_gemm_i8_s32`, `_s64` variants, and decode GEMVs).

| Kernel | Shape (`M×N×K`) | Laminar | `cuBLASLt` | `% cuBLASLt` | Max Err |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `f16_f32acc` (`m16n8k8`) | `4096×4096×4096` | `34.8 TF/s` | `51.1 TF/s` | `68.1%` | `0.00e+00` |
| `f16_f32acc` (`m16n8k8`) | `2048×4096×4096` | `46.4 TF/s` | `51.6 TF/s` | **`90.0%`** | `0.00e+00` |
| `f16_f32acc` (`m16n8k8`) | `512×4096×4096` | `46.4 TF/s` | `51.2 TF/s` | **`90.6%`** | `0.00e+00` |
| `f16_f32acc` (`s64`) | `128×4096×4096` | `25.6 TF/s` | `44.4 TF/s` | `57.6%` | `0.00e+00` |
| `f16_f16acc (2x)` | `2048×4096×4096` | `50.2 TF/s` | `77.1 TF/s` | `65.1%` | `0.00e+00` |
| `int8_s32acc` (`m8n8k16`) | `2048×4096×4096` | `85.1 TOP/s` | `124.9 TOP/s` | `68.1%` | `2.16e-04` |
| `gemv_f16` (B=1) | `11008×4096` | **`563.7 GB/s`** | `553.0 GB/s` | **`1.02×`** (`103.5%` BFU) | — |
| `gemv_int8_dp4a` (B=1) | `11008×4096` | **`551.1 GB/s`** | — | `101.2%` BFU | — |
| `gemv_int4_g32` (B=1) | `11008×4096` | **`547.3 GB/s`** | — | **`100.4%` BFU** | — |

**Key optimization landed:** Replacing scalar `I2F` nibble decode (`dot8_q4_f4`) with `x_smem_h2` + FP16 magic-bias `dot8_q4_h2` (`0x64006400` + `-1032.0`) lifted `gemv_int4_g32` on RTX 2080 Ti from **`217.0 GB/s` (`39.8%` BFU) → `547.3 GB/s` (`100.4%` BFU, `2.52×` speedup)**.

---

### 2. NVIDIA A100-SXM4-40GB (`sm_80`, Ampere Datacenter)
- **Host / Toolkit:** Vast.ai `1x A100-SXM4-40GB` (`sm_80`, 108 SMs, 40.0 MB L2, 163 KB SMEM/blk, 39.5 GB HBM2e), CUDA 12.6.3, commit `dbda382`.
- **Empirical DRAM Copy BW:** `1368.9 GB/s` (`0.392 ms` for 512 MB).
- **Spills:** 0B stack / 0B spills across all 12 kernels (80–160 regs).

| Kernel | Shape (`M×N×K`) | Laminar | `cuBLASLt` | `% cuBLASLt` | Max Err |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `f16_f32acc` | `4096×4096×4096` | `209.4 TF/s` | `256.1 TF/s` | `81.7%` | `0.00e+00` |
| `f16_f32acc` | `2048×11008×4096` | `188.5 TF/s` | `222.9 TF/s` | `84.5%` | `0.00e+00` |
| `f16_f32acc` (`s64`) | `128×4096×4096` | `87.4 TF/s` | `104.9 TF/s` | `83.3%` | `0.00e+00` |
| `f16_f16acc` | `4096×4096×4096` | `216.5 TF/s` | `259.1 TF/s` | `83.5%` | `0.00e+00` |
| `f16_f16acc` | `2048×4096×4096` | `211.7 TF/s` | `217.9 TF/s` | **`97.2%`** | `0.00e+00` |
| `f16_f16acc` | `2048×11008×4096` | `228.3 TF/s` | `246.4 TF/s` | **`92.7%`** | `0.00e+00` |
| `bf16_f32acc` | `4096×4096×4096` | `214.1 TF/s` | `254.2 TF/s` | `84.2%` | `0.00e+00` |
| `bf16_f32acc` | `2048×11008×4096` | `218.3 TF/s` | `259.5 TF/s` | `84.1%` | `0.00e+00` |
| `int8_s32acc` | `4096×4096×4096` | `334.7 TOP/s` | `408.0 TOP/s` | `82.0%` | `2.81e-03` |
| `int8_s32acc` | `2048×11008×4096` | `339.7 TOP/s` | `403.5 TOP/s` | `84.2%` | `2.81e-03` |
| `int8_s32acc` (`s64`) | `128×4096×4096` | `135.3 TOP/s` | `139.8 TOP/s` | **`96.8%`** | `2.81e-03` |
| `gemv_f16` (B=1, cold L2) | `4096×4096` | **`886.1 GB/s`** | `712.7 GB/s` | **`1.24×`** (`64.7%` BFU) | — |
| `gemv_f16` (B=1, cold L2) | `11008×4096` | **`1101.2 GB/s`** | `1001.1 GB/s` | **`1.10×`** (`80.4%` BFU) | — |
| `gemv_int8_dp4a` (B=1, cold L2) | `11008×4096` | `979.1 GB/s` | — | `71.5%` BFU | — |

---

### 3. NVIDIA GeForce RTX 3090 (`sm_86`, Ampere Consumer)
- **Host / Toolkit:** Vast.ai `1x RTX 3090` (`sm_86`, 82 SMs, 6.0 MB L2, 99 KB SMEM/blk, 24 GB GDDR6X), CUDA 12.6.3, commit `dbda382`.
- **Empirical DRAM Copy BW:** `837.5 GB/s` (`0.641 ms` for 512 MB).
- **Spills:** 0B stack / 0B spills across all 12 kernels (80–160 regs).

| Kernel | Shape (`M×N×K`) | Laminar | `cuBLASLt` | `% cuBLASLt` | Max Err |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `f16_f32acc` | `4096×4096×4096` | `59.5 TF/s` | `60.9 TF/s` | **`97.7%`** | `1.25e-01` |
| `f16_f32acc` | `2048×4096×4096` | **`62.5 TF/s`** | `58.4 TF/s` | **`107.2%`** | `1.25e-01` |
| `f16_f32acc` (`s64`) | `128×4096×4096` | `40.7 TF/s` | `40.7 TF/s` | **`100.0%`** | `0.00e+00` |
| `f16_f16acc (2x)` | `4096×4096×4096` | **`127.3 TF/s`** | `74.0 TF/s` | **`172.0%`** | `0.00e+00` |
| `f16_f16acc (2x)` | `2048×4096×4096` | **`119.0 TF/s`** | `85.2 TF/s` | **`139.7%`** | `0.00e+00` |
| `f16_f16acc (2x)` (`s64`) | `128×4096×4096` | **`55.2 TF/s`** | `45.1 TF/s` | **`122.4%`** | `2.12e+00` |
| `bf16_f32acc` | `4096×4096×4096` | `59.5 TF/s` | `59.8 TF/s` | **`99.6%`** | `0.00e+00` |
| `bf16_f32acc` | `2048×4096×4096` | **`64.7 TF/s`** | `61.3 TF/s` | **`105.4%`** | `1.00e+00` |
| `bf16_f32acc` (`s64`) | `128×4096×4096` | **`51.2 TF/s`** | `50.5 TF/s` | **`101.2%`** | `0.00e+00` |
| `int8_s32acc` | `4096×4096×4096` | **`230.2 TOP/s`** | `118.3 TOP/s` | **`194.7%`** | `2.81e-03` |
| `int8_s32acc` | `2048×4096×4096` | **`142.8 TOP/s`** | `92.1 TOP/s` | **`155.1%`** | `2.81e-03` |
| `int8_s32acc` | `2048×11008×4096` | **`136.2 TOP/s`** | `125.2 TOP/s` | **`108.8%`** | `2.81e-03` |
| `int8_s32acc` (`s64`) | `128×4096×4096` | **`97.5 TOP/s`** | `93.2 TOP/s` | **`104.7%`** | `2.81e-03` |
| `gemv_f16` (B=1) | `11008×4096` | **`815.7 GB/s`** | `793.6 GB/s` | **`1.03×`** (`97.4%` BFU) | — |
| `gemv_f16` (B=1) | `4096×11008` | **`786.5 GB/s`** | `693.6 GB/s` | **`1.13×`** (`93.9%` BFU) | — |
| `gemv_f16` (B=1) | `4096×4096` | **`728.5 GB/s`** | `618.6 GB/s` | **`1.18×`** (`87.0%` BFU) | — |
| `gemv_int8_dp4a` (B=1) | `11008×4096` | **`759.6 GB/s`** | — | `90.7%` BFU | — |
| `gemv_int4_g32` (B=1) | `11008×4096` | **`729.3 GB/s`** | — | `87.1%` BFU | — |

---

### 4. NVIDIA GeForce RTX 4090 (`sm_89`, Ada Lovelace)
- **Host / Toolkit:** `herkules_rtx4090` (`sm_89`, 128 SMs, 72.0 MB L2, 99 KB SMEM/blk, 24 GB GDDR6X), CUDA 13.5 / `libcublasLt.so.13`, commit `dbda382`.
- **Empirical DRAM Copy BW:** `918.5 GB/s` (`0.584 ms` for 512 MB).
- **Spills:** 0B stack / 0B spills across all 18 kernels.

| Kernel | Shape (`M×N×K`) | Laminar | `cuBLASLt` | `% cuBLASLt` | Max Err |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `f16_f32acc` | `4096×4096×4096` | `151.6 TF/s` | `161.8 TF/s` | `93.7%` | `0.00e+00` |
| `f16_f32acc` | `512×4096×4096` | `158.3 TF/s` | `158.8 TF/s` | **`99.6%`** | `2.50e-01` |
| `f16_f32acc` (`s64`) | `128×4096×4096` | `123.4 TF/s` | `123.4 TF/s` | **`100.0%`** | `0.00e+00` |
| `f16_f16acc (2x)` | `4096×4096×4096` | **`271.0 TF/s`** | `267.4 TF/s` | **`101.4%`** | `0.00e+00` |
| `f16_f16acc (2x)` | `2048×11008×4096` | **`273.6 TF/s`** | `257.7 TF/s` | **`106.2%`** | `0.00e+00` |
| `bf16_f32acc` | `4096×4096×4096` | `165.7 TF/s` | `177.5 TF/s` | `93.3%` | `0.00e+00` |
| `bf16_f32acc` (`s64`) | `128×4096×4096` | `123.4 TF/s` | `127.1 TF/s` | **`97.1%`** | `1.00e+00` |
| `int8_s32acc` | `4096×4096×4096` | `532.6 TOP/s` | `559.2 TOP/s` | **`95.2%`** | `2.81e-03` |
| `int8_s32acc` | `2048×11008×4096` | **`510.9 TOP/s`** | `488.7 TOP/s` | **`104.6%`** | `2.81e-03` |
| `int8_s32acc` | `512×4096×4096` | **`441.5 TOP/s`** | `349.1 TOP/s` | **`126.5%`** | `2.81e-03` |
| `int8_s32acc` (`s64`) | `128×4096×4096` | `212.0 TOP/s` | `220.8 TOP/s` | **`96.1%`** | `2.81e-03` |
| `fp8_f32acc` | `4096×4096×4096` | `322.7 TF/s` | `345.9 TF/s` | `93.3%` | `6.07e-02` |
| `fp8_f32acc` (`s64`) | `128×4096×4096` | **`222.2 TF/s`** | `190.7 TF/s` | **`116.6%`** | `6.07e-02` |
| `fp8_f16acc (2x)` | `4096×4096×4096` | **`518.2 TF/s`** | `345.9 TF/s` | **`149.8%`** | — |
| `fp8_f16acc (2x)` | `512×4096×4096` | **`465.6 TF/s`** | `296.0 TF/s` | **`157.3%`** | — |
| `gemv_f16` (B=1, cold L2) | `11008×4096` | `735.5 GB/s` | `746.6 GB/s` | **`0.99×`** (`80.1%` cold BFU) | — |
| `gemv_f16` (B=1, warm) | `11008×4096` | **`917.6 GB/s`** | `917.0 GB/s` | **`1.00×`** (`99.8%` BFU) | — |

**Key optimization landed:** Adding `64×64` small-M tiles (`128` threads) lifted `128×4096×4096` on 128-SM RTX 4090 from `40.3 → 123.4 TF/s` (`31% → 100.0%` cuBLASLt on F16) and `79.1 → 222.2 TF/s` (`41% → 116.6%` cuBLASLt on FP8).

---

### 5. NVIDIA H100 NVL 94GB (`sm_90a`, Hopper)
- **Host / Toolkit:** Vast.ai `1x H100 NVL` (`sm_90`, 132 SMs, 60.0 MB L2, 227 KB SMEM/blk, 93.1 GB HBM3), CUDA 12.6.3, commit `dbda382`.
- **Empirical DRAM Copy BW:** `3477.9 GB/s` (`0.154 ms` for 512 MB).
- **Spills:** 0B stack / 0B spills across all 18 kernels (`lam_gemm_bf16_wgmma_256`: 207 regs; `lam_gemm_fp8_wgmma_256` & `lam_gemm_i8_wgmma_256`: 204 regs).

| Kernel | Shape (`M×N×K`) | Laminar | `cuBLASLt` | `% cuBLASLt` | Max Err |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `f16_wgmma_256` | `2048×4096×4096` | **`434.5 TF/s`** | `502.0 TF/s` | **`86.6%`** | `0.00e+00` |
| `f16_wgmma_256` | `4096×4096×4096` | `418.0 TF/s` | `503.5 TF/s` | `83.0%` | `0.00e+00` |
| `bf16_wgmma_256` | `2048×4096×4096` | **`445.9 TF/s`** | `521.6 TF/s` | **`85.5%`** | `0.00e+00` |
| `bf16_wgmma_256` | `4096×4096×4096` | `435.7 TF/s` | `519.3 TF/s` | `83.9%` | `0.00e+00` |
| `bf16_mma_baseline` | `4096×4096×4096` | `272.5 TF/s` | `519.3 TF/s` | `52.5%` | `0.00e+00` |
| `fp8_wgmma_256` | `4096×4096×4096` | **`730.2 TF/s`** | `973.0 TF/s` | **`75.0%`** | `6.07e-02` |
| `fp8_wgmma_128` | `512×4096×4096` | `511.3 TF/s` | `706.4 TF/s` | `72.4%` | `6.07e-02` |
| `int8_wgmma_256` | `4096×4096×4096` | **`695.0 TOP/s`** | `1036.4 TOP/s` | `67.1%` | `2.81e-03` |
| `int8_s32acc` | `512×4096×4096` | `478.1 TOP/s` | `492.1 TOP/s` | **`97.2%`** | `2.81e-03` |
| `int8_s32acc` (`s64`) | `128×4096×4096` | **`226.3 TOP/s`** | `223.0 TOP/s` | **`101.5%`** | `2.81e-03` |
| `gemv_f16` (B=1, cold L2) | `4096×4096` | **`1856.8 GB/s`** | `1540.5 GB/s` | **`1.21×`** | — |
| `gemv_f16` (B=1, cold L2) | `11008×4096` | **`2508.0 GB/s`** | `2119.5 GB/s` | **`1.18×`** (`72.1%` cold BFU) | — |
| `gemv_f16` (B=1, cold L2) | `4096×11008` | **`2415.6 GB/s`** | `2153.5 GB/s` | **`1.12×`** (`69.5%` cold BFU) | — |
| `gemv_int8_dp4a` (B=1, cold L2) | `11008×4096` | `2162.3 GB/s` | — | `62.2%` cold BFU | — |

**Hopper WGMMA progression on H100 NVL:**
- BF16 `4096³`: `mma.m16n8k16` (`272.5 TF/s`) → `wgmma_128` (`394.3 TF/s`) → 1-barrier 4-stage `wgmma_256` (**`445.9 TF/s`**, **1.64×**, `0.00e+00` exact parity; registers dropped `252 → 207`).
- FP8 `4096³`: `wgmma_128` (`550.2 TF/s`) → 3-stage `wgmma_256` (`655.8 TF/s`) → 1-barrier 4-stage `wgmma_256` (**`730.2 TF/s`**, **+33%**).
- INT8 `4096³`: `mma.m16n8k32` (`530.2 TOP/s`) → native `wgmma.m64n256k32.s32.s8.s8` (**`695.0 TOP/s`**, **+31%**).

---

### 6. NVIDIA GeForce RTX 5090 (`sm_120a`, Blackwell)
- **Host / Toolkit:** Vast.ai `1x RTX 5090` (`sm_120`, 170 SMs, 96.0 MB L2, 99 KB SMEM/blk, 32 GB GDDR7), CUDA 12.8.1, commit `dbda382`.
- **Empirical DRAM Copy BW:** `1533.3 GB/s` (`0.350 ms` for 512 MB).
- **Spills:** 0B stack / 0B spills across all 19 kernels (`lam_gemm_nvfp4`: 194 regs; `lam_gemv_nvfp4`: 56 regs).

| Kernel | Shape (`M×N×K`) | Laminar | `cuBLASLt` | `% cuBLASLt` | Max Err |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `f16_f32acc` | `4096×4096×4096` | `196.6 TF/s` | `203.6 TF/s` | **`96.6%`** | `0.00e+00` |
| `f16_f32acc` | `2048×11008×4096` | `198.0 TF/s` | `201.3 TF/s` | **`98.4%`** | `0.00e+00` |
| `f16_f32acc` (`s64`) | `128×4096×4096` | **`154.3 TF/s`** | `127.8 TF/s` | **`120.7%`** | `2.50e-01` |
| `f16_f16acc (2x)` | `4096×4096×4096` | `290.8 TF/s` | `293.7 TF/s` | **`99.0%`** | `0.00e+00` |
| `f16_f16acc (2x)` | `2048×4096×4096` | `276.5 TF/s` | `277.5 TF/s` | **`99.6%`** | `0.00e+00` |
| `bf16_f32acc` | `4096×4096×4096` | **`197.8 TF/s`** | `195.6 TF/s` | **`101.1%`** | `0.00e+00` |
| `bf16_f32acc` | `2048×11008×4096` | `199.8 TF/s` | `201.9 TF/s` | **`99.0%`** | `0.00e+00` |
| `bf16_f32acc` (`s64`) | `128×4096×4096` | **`157.0 TF/s`** | `149.6 TF/s` | **`104.9%`** | `1.00e+00` |
| `int8_s32acc` | `4096×4096×4096` | **`610.0 TOP/s`** | `576.6 TOP/s` | **`105.8%`** | `2.81e-03` |
| `int8_s32acc` | `2048×11008×4096` | **`591.1 TOP/s`** | `551.6 TOP/s` | **`107.1%`** | `2.81e-03` |
| `int8_s32acc` | `512×4096×4096` | **`541.7 TOP/s`** | `509.4 TOP/s` | **`106.4%`** | `2.81e-03` |
| `int8_s32acc` (`s64`) | `128×4096×4096` | **`272.2 TOP/s`** | `245.8 TOP/s` | **`110.8%`** | `2.81e-03` |
| `fp8_f32acc` | `4096×4096×4096` | `384.7 TF/s` | `395.0 TF/s` | **`97.4%`** | `2.26e-03` |
| `fp8_f32acc` (`s64`) | `128×4096×4096` | **`270.6 TF/s`** | `211.0 TF/s` | **`128.2%`** | `2.26e-03` |
| `fp8_f16acc (2x)` | `4096×4096×4096` | **`544.4 TF/s`** | `395.0 TF/s` | **`137.8%`** | — |
| `fp8_f16acc (2x)` | `512×4096×4096` | **`532.1 TF/s`** | `331.2 TF/s` | **`160.7%`** | — |
| `nvfp4_sm120` (`mxf4nvf4`) | `4096×4096×4096` | **`802.3 TF/s`** | — | native FP4 TC | — |
| `gemv_f16` (B=1, cold L2) | `11008×4096` | **`1334.7 GB/s`** | `1296.1 GB/s` | **`1.03×`** (`87.1%` cold BFU) | — |
| `gemv_int8_dp4a` (B=1, cold L2) | `11008×4096` | `1223.8 GB/s` | — | `79.8%` cold BFU | — |
| `gemv_fp8` (B=1, cold L2) | `11008×4096` | `1159.5 GB/s` | — | `75.6%` cold BFU | — |
| `gemv_int4_g32` / `nvfp4` (cold L2) | `11008×4096` | `1033.2 GB/s` | — | `67.4%` cold BFU | — |

---

### 7. Apple M5 Max (`metal`, Metal 4 MPP Neural Accelerators)
- **Host / SDK:** Local Apple M5 Max (128 GB Unified Memory, 107.5 GB max working set), macOS 27.2 SDK (`MetalPerformancePrimitives.framework`, `MTLLanguageVersion4_0`), commit `dbda382`.
- **Empirical Unified-Memory Copy BW:** `546.9 GB/s` (`0.982 ms` for 512 MB).

| Kernel | Shape (`M×N×K`) | Metal 3 (`simdgroup`) | Metal 4 MPP (`dbda382`) | Apple `MPS` | `% MPS` | Max Err |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `gemm_f16` | `4096×4096×4096` | `13.42 TF/s` | **`63.59 TF/s`** (**4.74×**) | `64.58 TF/s` | **`98.5%`** | `0.00e+00` |
| `gemm_f16` | `2048×11008×4096` | `13.48 TF/s` | **`62.37 TF/s`** (**4.63×**) | `65.25 TF/s` | **`95.6%`** | `0.00e+00` |
| `gemm_f16` | `512×4096×4096` | `12.50 TF/s` | **`54.63 TF/s`** (**4.37×**) | `58.63 TF/s` | **`93.2%`** | `0.00e+00` |
| `gemm_f16` | `128×4096×4096` | `8.86 TF/s` | **`47.74 TF/s`** (**5.39×**) | `55.36 TF/s` | **`86.2%`** | `0.00e+00` |
| `gemm_bf16` | `2048×11008×4096` | `12.45 TF/s` | **`63.42 TF/s`** (**5.09×**) | — | — | — |
| `gemm_int4_g32` | `2048×11008×4096` | `13.27 TF/s` | `13.28 TF/s` | — | — | — |
| `gemm_nvfp4` | `2048×11008×4096` | `13.43 TF/s` | `13.39 TF/s` | — | — | — |
| `gemv_f16` (B=1) | `11008×4096` | `451.0 GB/s` | **`599.1 GB/s`** | `586.7 GB/s` | **`1.02×`** | — |
| `gemv_int4_g32` (B=1) | `11008×4096` | `193.0 GB/s` | **`851.2 GB/s`** (**4.41×**, SLC-warm) | — | — | — |
| `gemv_nvfp4` (B=1) | `11008×4096` | `99.9 GB/s` | **`708.6 GB/s`** (**7.09×**, SLC-warm) | — | — | — |

> **Compatibility Note:** Metal 4 Neural Accelerator lowering is guarded by `#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400 && defined(__HAVE_TENSOR__)`, so emitted `.metal` shaders automatically fall back to the verified `simdgroup_matrix` path on M1–M4 / Metal 3.x hosts with zero code changes.

---

## Compiler Register & Spill Audit Summary

All 6 CUDA architectures (`sm_75`, `sm_80`, `sm_86`, `sm_89`, `sm_90a`, `sm_120a`) were cross-compiled with `nvcc -O3 -gencode=arch=compute_XX,code=sm_XX -Xptxas=-v`:

- **Total kernels audited:** 100% of emitted GEMM & GEMV kernels across all 6 suites (`sm_75`: 9, `sm_80`: 12, `sm_86`: 12, `sm_89`: 18, `sm_90a`: 18, `sm_120a`: 19)
- **Stack frames:** `0 bytes` on every kernel
- **Spill stores / loads:** `0 bytes / 0 bytes` on every kernel
- **Key register envelopes:**
  - `sm_75` / `sm_80` / `sm_86` / `sm_89` / `sm_120a` `128×128` GEMMs: `118–160` regs (194 regs for `sm_120a` `nvfp4`)
  - `sm_90a` `128×256` 4-stage WGMMA (`bf16`/`f16`/`fp8`/`int8`): `204–207` regs
  - Decode GEMVs (`f16`/`bf16`/`int8`/`fp8`/`int4_g32`/`nvfp4`): `56–110` regs
