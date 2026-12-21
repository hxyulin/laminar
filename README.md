<div align="center">

# Laminar

**Cross-Platform LLM Kernel Compiler, Machine-Specific Recipe Engine, Autodiff Graph IR, and In-Process GPU Runtime**

[![Rust](https://img.shields.io/badge/Rust-1.89%2B-orange?style=flat-square&logo=rust&logoColor=white)](https://www.rust-lang.org/)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![Backends](https://img.shields.io/badge/Backends-CUDA%20sm__75--120a%20%7C%20Metal%203%2F4%20%7C%20Vulkan%20%7C%20Level%20Zero%20%7C%20CPU-10b981?style=flat-square)](#features)
[![PyTorch](https://img.shields.io/badge/PyTorch-torch.compile%20backend-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](#python-sdk--torchcompile)
[![License](https://img.shields.io/badge/License-MIT%20%2F%20Apache--2.0-blue?style=flat-square)](Cargo.toml)

[Features](#features) · [Quick Start](#quick-start) · [The `.lam` DSL](#the-lam-dsl) · [Machine Recipes](docs/recipes.md) · [Benchmarks](#benchmarks) · [Workspace](#workspace)

</div>

---

## Features

- **6-Gen CUDA + Metal 4 + Vulkan + Intel Level Zero + Hybrid CPU Kernel Compiler (`.lam`)** — Declarative, Rust-inspired Tile-Schedule DSL (`map` / `reduce_rows`, `contract conv2d`, `tiled_gemm`, `dense_gemv`, `moe_desc`, `attention_desc`) compiling to **NVIDIA CUDA** across **Turing (`sm_75`)**, **Ampere (`sm_80`/`sm_86`)**, **Ada (`sm_89`)**, **Hopper (`sm_90a` WGMMA)**, and **Blackwell (`sm_120a` NVFP4/MXFP8)**; **Apple Silicon Metal 3 & Metal 4 Neural Accelerators** (`mpp::tensor_ops::matmul2d` on M5 with automatic `simdgroup_matrix` fallback on M1–M4); **Vulkan 1.2/1.3 Compute** (AMD RDNA3/4 LDS-staged `GL_KHR_cooperative_matrix` + Intel Iris Xe `fsv16` SIMD16 vision kernels); **Intel Level Zero** (OpenCL-C → SPIR-V with USM zero-copy, direct `BayerRG8` demosaic, Gen12 `TileY` VA-API `DMA-BUF` interop, and single-submit pre-recorded graphs); and **Hybrid CPU SIMD** (`AVX-512` / `AVX2+FMA+AVX-VNNI` / `NEON` with physical-core `HybridPool` + `CpuMma` microkernel atoms) — all under a strict **0-spill occupancy contract** and PDL safety audit.
- **Declarative Machine-Specific Recipes & Overrides (`28` Hardware Presets)** — Write one portable `.lam` kernel and deploy empirically tuned tiles, MMA paths, and load policies per GPU and shape bucket (`rtx2080ti`, `titan-rtx`, `rtx3090`, `a100-80gb`, `rtx4090`, `h100-sxm`, `h200-sxm`, `rtx5090`, `metal-m1..m5`, `rx7900xtx`, `rx9070xt`, `nuc-iris-xe`, `nuc-iris-xe-1ch`), with layered user JSON overrides via `--target` and `--recipe` ([guide](docs/recipes.md)).
- **Autodiff, Fusion & Generic Tensor IR** — Static reverse-mode autodiff over arbitrary scalar losses, activation checkpointing, Inductor-lite `FusedPointwise` DAG fusion, varlen `cu_seqlens` FlashAttention-2 Fwd+Bwd, zero-dependency `.safetensors` checkpoints, and extensible `OpKind::Custom` + `@laminar.custom_op` VJP hooks.
- **In-Process GPU/CPU Runtime (`laminar-runtime`)** — Zero-bloat `rlib` + `cdylib` runtime featuring dynamic `libcuda.so.1` + **CUDA Graphs**, a zero-Xcode **Metal** shim (auto-enabling Metal 4 on macOS 26+), dynamically-loaded **Vulkan 1.2/1.3 Compute** (`VulkanRuntime`) and **Intel Level Zero** (`LevelZeroRuntime` + `LevelZeroGraph` / USM zero-copy), `dlopen` CPU SIMD execution, content-addressed disk caching (`~/.cache/laminar`), and **DLPack** C-ABI interop.
- **Drop-In `torch.compile` & SPMD Distributed** — Zero-copy `torch.compile(model, backend="laminar")` FX graph bridge alongside automatic **DDP**, **ZeRO-2**, **FSDP**, and Megatron-style **Tensor Parallelism** passes over `StreamId::COMM` and dynamic `libnccl.so.2`.

---

## Quick Start

### Build & CLI

```sh
# Build the CLI (`laminar`) and in-process runtime (`liblaminar_runtime.{dylib,so}`)
cargo build --release

# Validate & format the self-hosted `.lam` kernel standard library
./target/release/laminar check stdlib/*.lam
./target/release/laminar fmt --check stdlib/*.lam

# Emit kernels with built-in machine recipes + optional local JSON overrides
./target/release/laminar recipes --target rtx3090
./target/release/laminar emit stdlib/qwen4_decode.lam --kernel qwen4_nvfp4_gemv_k2048 --arch cuda-sm120a
./target/release/laminar build my_kernels.lam --arch cuda-sm86 --target rtx3090 --recipe local_overrides.json --out-dir dist/rtx3090

# Lower a Hugging Face model config into fused ModelGraph IR + static arena plan
./target/release/laminar graph /path/to/model/config.json --backend cuda-sm120 --kv-len 4096
```

### Python SDK & `torch.compile`

```python
import torch, torch.nn as nn, torch.nn.functional as F
import laminar

# 1. Drop-in PyTorch acceleration (zero-copy GPU pointers on active CUDA stream)
laminar.register_torch_backend("laminar")

class FusedBlock(nn.Module):
    def forward(self, a, b, c):
        return torch.tanh(F.silu(a + b)) * c

fast = torch.compile(FusedBlock().cuda(), backend="laminar")

# 2. Standalone Graph tracing, autodiff, custom ops & zero-dep .safetensors checkpoints
g = laminar.Graph("mlp")
x = g.input("x", [laminar.Dim.BATCH_SEQ, laminar.Dim.const(128)], laminar.DType.BF16)
w = g.trainable_param("fc.weight", [laminar.Dim.const(128), laminar.Dim.const(128)], laminar.DType.BF16)
y = x.linear(w).unary("silu").softmax(-1)
g.output(y)

plan = g.compile(target="rtx-4090", batch=1, seq_len=1024)
laminar.save_safetensors("ckpt.safetensors", {"fc.weight": [0.0] * 128}, metadata={"step": "1"})
```

### Rust Symbolic Graph & SPMD Sharding

```rust
use laminar_core::{
    TargetSpec,
    graph::{DType, Dim, DistributedConfig, TrainConfig, apply_distributed_pass},
    nn,
    tensor::Graph,
};

let g = Graph::new("block");
let x = g.input("x", [Dim::BatchSeq, Dim::Const(128)], DType::Bf16);
let target = g.input("target", [Dim::BatchSeq, Dim::Const(128)], DType::Bf16);
let norm = nn::RmsNorm::new(&g, "norm", 128, 1e-6, false, DType::Bf16).trainable();
let mlp = nn::SwiGluMlp::new(&g, "mlp", 128, 256, DType::Bf16).trainable();

let loss = (x.clone() + mlp.forward(&norm.forward(&x))).mse_loss(&target);
let train = g.compile_train(&loss, &TrainConfig::adamw(1e-4), &TargetSpec::detect_local())?;
let fsdp = apply_distributed_pass(&train.training.graph, &DistributedConfig::fsdp(4, 0))?;
```

---

## The `.lam` DSL

`.lam` is an unambiguous LL(1) kernel language with Rust-style attributes (`#[...]`), typed pointer roles for automatic PDL `__restrict__` safety, and raw string intrinsics (`r#"..."#`). `.gitattributes` maps `*.lam` to Rust highlighting on GitHub.

```rust
#[doc("Qwen 4 NVFP4 decode GEMV (K=2048) with pre-PDL weight preload")]
#[pdl(wait_after_preload = true, trigger = early_stage(1))]
#[occupancy(min_blocks = 4, max_regs = 64, max_spills = 0, max_smem = 8192)]
kernel qwen4_nvfp4_gemv_k2048 {
    op quant_gemv(m = 2048, k = 2048, weight = nvfp4, act = bf16, out = bf16);

    schedule {
        threads: 128, rows_per_warp: 4, tile: (16, 1, 256),
        split_k: 1, vec_bytes: 16, unroll: 4,
        load: evict_first_l2, stages: 2, preload: 2,
        reduce: warp, mma: none,
    }

    epilogue { scale_outer(); add_residual(); }
}
```

Custom ops combine portable schedules with per-backend `intrinsic` blocks (`cuda`, `metal`, `vulkan`, `cpu`):

```rust
#[occupancy(min_blocks = 4, max_spills = 0)]
kernel custom_q4_gemv(weight w: int4_g64, act x: f16, out y: f16, param M: i32, param K: i32) {
    grid (256, 1, 1);
    smem 0;
    intrinsic cuda(min_sm = 89, pdl = false) { body r#"/* inline PTX / CUDA */"#; }
    intrinsic metal                          { body r#"/* Apple Silicon MSL */"#; }
}
```

---

## Benchmarks

### Cross-Architecture GEMM & Decode GEMV (`dbda382` — 7 Real GPUs, 0 Spills)

Benchmarked live against **`cuBLASLt`** (CUDA) and **Apple `MPSMatrixMultiplication`** (Metal), with **0 stack frame bytes and 0 spills** verified via `nvcc -Xptxas=-v` across all 6 CUDA architectures. Full per-shape tables, register audits, and reproduction scripts are in [`docs/benchmarks/multi-arch-gemm-gemv.md`](docs/benchmarks/multi-arch-gemm-gemv.md).

| GPU (Arch) | F16 / BF16 GEMM (vs cuBLASLt / MPS) | 2× Fast-Accum GEMM | INT8 / FP8 / NVFP4 GEMM | B=1 F16 Decode GEMV |
| :--- | :--- | :--- | :--- | :--- |
| **RTX 2080 Ti** (`sm_75`) | `46.4 TF/s` (**90.6%**) | `50.2 TF/s` (`65%`) | `85.1 TOP/s` INT8 (`76%`) | **`563.7 GB/s`** (**`1.02×`** cuBL; `q4g32`: `547.3 GB/s`) |
| **A100 SXM4** (`sm_80`) | `218.3 TF/s` (**84.2%**) | `228.3 TF/s` (**97.2%**) | `339.7 TOP/s` INT8 (**82–97%**) | **`1101.2 GB/s`** (**`1.10–1.24×`** cuBL, cold-L2) |
| **RTX 3090** (`sm_86`) | `64.7 TF/s` (**94–107%**) | **`127.3 TF/s` (172.0%!)** | **`230.2 TOP/s`** INT8 (**105–195%!**) | **`815.7 GB/s`** (`97.4%` BFU, **`1.03–1.18×`** cuBL) |
| **RTX 4090** (`sm_89`) | `165.7 TF/s` (**93–100%**) | **`273.6 TF/s` F16 (106%)** · **`518.2 TF/s` FP8 (157%!)** | **`532.6 TOP/s`** INT8 (**89–127%**) · `322.7 TF/s` FP8 (**93–117%**) | **`735.5 GB/s`** (**`0.99×`** cuBL, cold-L2; `917.6 GB/s` warm) |
| **H100 NVL** (`sm_90a`) | **`445.9 TF/s` WGMMA** (**86.6%** F16, **85.5%** BF16) | — | **`730.2 TF/s`** FP8 WGMMA (`75%`) · **`695.0 TOP/s`** INT8 (`67–102%`) | **`2508.0 GB/s`** (**`1.12–1.22×`** cuBL, cold-L2) |
| **RTX 5090** (`sm_120a`) | **`199.8 TF/s` (95–121%!)** | **`290.8 TF/s` F16 (99.6%)** · **`544.4 TF/s` FP8 (161%!)** | **`610.0 TOP/s`** INT8 (**101–111%**) · `392.4 TF/s` FP8 (**94–128%**) · **`802.3 TF/s` NVFP4** | **`1334.7 GB/s`** (**`1.00–1.03×`** cuBL, `87.1%` cold BFU) |
| **Apple M5 Max** (`metal`) | **`63.59 TF/s` F16 (98.5% MPS)** · **`63.42 TF/s` BF16** | — | `13.4 TF/s` W4/NVFP4 (`simdgroup_matrix`) | **`599.1 GB/s`** F16 (**`1.02–1.03×`** MPS) |

### Attention, Reductions & `torch.compile` (RTX 4090 `sm_89` vs. PyTorch 2.15)

| Kernel / Workload | Laminar | PyTorch 2.15 | Speedup / Utilization |
| :--- | ---: | ---: | :--- |
| **FlashAttention-2 Fwd** (`GQA D=128, B=2, S=4K, BF16`) | `159.7 TF/s` | `154.5 TF/s` | **`1.03×`** (`96.7%` BF16 peak; `9/9` wins up to `1.36×`) |
| **FlashAttention-2 KV-Outer Bwd** (`GQA D=128, S=2K`) | `103.8 TF/s` | `108.1 TF/s` | **`0.96×`** (`+25%`–`+64%` via 8×-coalesced `RED.E.ADD`) |
| **FP8 Tensor Core GEMM** (`NN`/`TN`/`TT`, `4096³`) | `334.7 TF/s` | — | **`101.4%`** Ada FP8 dense peak (zero-SHFL `ldmatrix.trans`) |
| **2-Pass Online Cross-Entropy** (`4096 × 32K`) | `0.62 ms` | `1.51 ms` | **`2.44×`** faster than PyTorch |
| **Softmax** (`4096 × 4096, BF16`) | `60.9 µs` | `100.8 µs` | **`1.65×`** faster than PyTorch (`err 3.8e-6`) |
| **`torch.compile(backend="laminar")`** (`16M BF16` fused PW) | `315.5 µs` | `508.5 µs` | **`1.61×`** faster & `2×` tighter error vs. FP32 |

### Intel NUC Iris Xe Vision Pipeline (`i7-1360P`, 96 EU — Vulkan & Level Zero vs. OpenVINO)

Full wall-clock measurements (including host submit + GPU execution + sync) for a 21-dispatch folded `PatchKeypointNet` (`474k` params) and a combined 23-dispatch 250 FPS pipeline (`BgrToNv12 1280×1024` + `WarpProjectiveCrop` + `PatchKeypointNet` in one command buffer / list), verified bit-exact / `0.000 px` parity against an FP64 oracle. Full report in [`docs/benchmarks/intel-iris-xe-vision.md`](docs/benchmarks/intel-iris-xe-vision.md).

| Workload (F16) | OpenVINO GPU | OpenVINO CPU | Laminar Vulkan (`fsv16`) | **Laminar Level Zero (`fsv16`)** | L0 Speedup |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **`PatchKeypointNet` `K=4`** (21 dispatches) | `1.18–1.30 ms` | `0.81 ms` | `0.802 ms` | **`0.555 ms`** (`p95 0.584`, GPU `0.500 ms`) | **`2.13–2.34×`** vs OV GPU · **`1.46×`** vs OV CPU |
| **`PatchKeypointNet` `K=12`** (21 dispatches) | `1.56–1.83 ms` | `2.04 ms` | `0.999 ms` | **`0.869 ms`** (`min 0.848`, GPU `0.809 ms`) | **`1.80–2.11×`** vs OV GPU · **`2.35×`** vs OV CPU |
| **Combined `K=4`** (+ `BgrToNv12` + `Warp`) | — | — | `0.866 ms` | **`0.651 ms`** (`p95 0.679`, GPU `0.592 ms`) | **`~1,536 FPS`** (incl. bit-exact VA-API NV12) |
| **Unified `BayerRG8` `1440×1080` (`1:4` + `DMA-BUF` NV12)** | — | — | — | **`0.93 ms` p50** (`3.36 ms` p95) | **`664.6 FPS`** compute · **`372.6 FPS`** w/ live VA-API H.264 |
| **`YOLO11n` (`640×640`, `2.73M`, `6.66 GF`)** | `8.955 ms` | `25.99 ms` | — | **`5.795 ms`** (`acc32`: `6.706 ms`) | **`1.55×`** vs OV GPU (`0.038 px` `acc32` parity) |
| **`YOLO26-E2E-Pose` (`640×640`, `2.52M`)** | `13.738 ms` | `25.09 ms` | — | **`5.679 ms`** (`acc32`: `6.466 ms`) | **`2.42×`** vs OV GPU (`23×` faster TopK) |

### Hybrid CPU SIMD Backend (`lower_cpu.rs` `CpuMma` + `HybridPool` & `stdlib/vision.lam`)

Compiled directly from declarative `.lam` kernels (`CpuAvx2Vnni16x6` / `CpuAvx2Fma16x4` / `CpuNeonFma8x4` + sysfs physical-core `HybridPool`), alongside Laminar's dedicated `vision_cpu.rs` FPN/keypoint runtime:

| Workload | Intel Core `i7-1360P` (`4P+8E`, AVX-VNNI) | Apple Silicon (`M5 Max`, NEON) |
| :--- | ---: | ---: |
| **`.lam` `TiledGemm` `U8×I8` `512³`** (`CpuAvx2Vnni16x6`) | **`0.179 ms`** — **`1,500.8 GOPS`** (`1.55 TOPS` peak) | `0.679 ms` — `395.6 GOPS` |
| **`.lam` `TiledGemm` `FP32` `512³`** (`CpuAvx2Fma16x4` / `CpuNeonFma8x4`) | **`0.501 ms`** — **`535.5 GFLOP/s`** (`546.3` peak) | **`0.294 ms`** — **`913.3 GFLOP/s`** (`930.0` peak) |
| **`.lam` `QuantGemv` `FP32` `4096²`** (4-row FMA) | **`1.424 ms`** — **`47.1 GB/s`** (`92%` DDR4-3200 peak) | **`0.243 ms`** — **`276.3 GB/s`** (`289.3` peak) |
| **`.lam` `contract conv2d` `U8×I8` `3×3 s=2`** (`240×320×32→48`) | **`0.215 ms`** (`min 0.214`) — **`2,465.8 GOPS`** (`2.48 TOPS` peak, hoisted epilogue + L1d `ox`-tiling; beats handwritten `0.220 ms`) | **`0.722 ms`** — **`735.1 GOPS`** |
| **`.lam` `contract conv2d` `U8×I8` `3×3 s=1 + res`** (`120×160×24→24`) | **`0.090 ms`** (`min 0.089`) — **`2,218.0 GOPS`** (isolated `8×12` tail + hoisted epilogue; beats handwritten `0.092 ms`) | — |
| **`.lam` `contract conv2d` `U8×I8` `1×1 s=1`** (`60×80×48→24`, packed) | **`0.0097 ms`** (`min 0.0095`) — **`1,141.9 GOPS`** (`-18.5%` vs handwritten `0.0119 ms`, zero-repack `8×12` tail) | **`0.041 ms`** — **`270.6 GOPS`** |
| **`.lam` 12-op `ProposalFPN`-shaped INT8 graph** (vertical `oy`-strip fusion) | **`1.017–1.022 ms`** p50 (**`min 0.979 ms`**, `-5.1%` p50 / `-9.1%` min vs handwritten `1.077 ms`, `0.000` diff) | — |
| **`.lam` 6-op `emit_cpu_bundle` graph** (`6× 1×1` packed, `SpinBarrier`) | **`0.152 ms`** (`0.146` min — `25 µs`/layer, single wakeup) | — |
| **`.lam` `stdlib/vision.lam` on Intel Level Zero** (`emit_level_zero`, Iris Xe) | **`0.054 ms`** (`1×1` packed, `206.4 GOPS`, `max_diff=0`) · **`0.267 ms`** p50 / **`0.257 ms`** min (**`2.06 TOPS`** peak `3×3 s=2` `dp4a` `block_read8`, **`2.50×`** speedup, `max_diff=0`) | — |
| **`.lam` `contract conv2d` `FP32` `3×3 s=1`** (`64×64×32→48`) | **`0.197 ms`** — **`574.0 GFLOP/s`** (`590.8` peak) | **`0.168 ms`** — **`674.1 GFLOP/s`** (`703.4` peak) |
| **`ProposalFPN` `960` INT8** (`vision_cpu.rs`, incl. `1440×1080` `u8` resize) | **`1.318 ms`** (`4.0` P-core IPC, **`1.80–1.90×`** vs OV CPU+rsz) | — |

---

## Workspace

| Path | Description |
| :--- | :--- |
| [`crates/laminar-core`](crates/laminar-core) | `.lam` compiler, multi-backend kernel lowerers (CUDA, Metal, Vulkan, Level Zero, CPU), Graph IR, autodiff, fusion, SPMD passes, arena planner, cost model, `.safetensors` I/O |
| [`crates/laminar-runtime`](crates/laminar-runtime) | In-process `rlib`/`cdylib` runtime: CUDA Driver + NVRTC PTX JIT, PTX+SASS spill/PDL auditor, parity oracle, autotuner, Metal, Vulkan Compute, Intel Level Zero, CPU shims, DLPack |
| [`crates/laminar-cli`](crates/laminar-cli) | `laminar` CLI (`check`, `fmt`, `emit`, `build`, `audit`, `autotune`, `recipes`, `targets`, `list`, `graph`, `compile-model`, `auto-schedule`, `co-opt`, `solve`) |
| [`docs/`](docs) | Benchmark reports ([`multi-arch-gemm-gemv.md`](docs/benchmarks/multi-arch-gemm-gemv.md), [`intel-iris-xe-vision.md`](docs/benchmarks/intel-iris-xe-vision.md)) and machine-specific recipe guide ([`recipes.md`](docs/recipes.md)) |
| [`python/laminar`](python/laminar) | Tier-1 Python SDK (`Graph`, `Tensor`, `nn`, in-process `runtime`, `@custom_op`, `.safetensors`, `torch.compile` backend) |
| [`stdlib/`](stdlib) | Self-hosted `.lam` kernel standard library embedded directly into `laminar-core` |
