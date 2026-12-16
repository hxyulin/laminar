<div align="center">

# Laminar

**Cross-Platform LLM Kernel Compiler, Machine-Specific Recipe Engine, Autodiff Graph IR, and In-Process GPU Runtime**

[![Rust](https://img.shields.io/badge/Rust-1.89%2B-orange?style=flat-square&logo=rust&logoColor=white)](https://www.rust-lang.org/)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![Backends](https://img.shields.io/badge/Backends-CUDA%20sm__75--120a%20%7C%20Metal%203%2F4%20%7C%20Vulkan%20RDNA%20%7C%20CPU-10b981?style=flat-square)](#features)
[![PyTorch](https://img.shields.io/badge/PyTorch-torch.compile%20backend-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](#python-sdk--torchcompile)
[![License](https://img.shields.io/badge/License-MIT%20%2F%20Apache--2.0-blue?style=flat-square)](Cargo.toml)

[Features](#features) · [Quick Start](#quick-start) · [The `.lam` DSL](#the-lam-dsl) · [Machine Recipes](docs/recipes.md) · [Benchmarks](#benchmarks) · [Workspace](#workspace)

</div>

---

## Features

- **6-Gen CUDA + Metal 4 + RDNA Vulkan Kernel Compiler (`.lam`)** — Declarative, Rust-inspired Tile-Schedule DSL compiling to **NVIDIA CUDA** across **Turing (`sm_75`)**, **Ampere (`sm_80`/`sm_86`)**, **Ada (`sm_89`)**, **Hopper (`sm_90a` WGMMA)**, and **Blackwell (`sm_120a` NVFP4/MXFP8)**; **Apple Silicon Metal 3 & Metal 4 Neural Accelerators** (`mpp::tensor_ops::matmul2d` on M5 with automatic `simdgroup_matrix` fallback on M1–M4); **AMD RDNA3/4 Vulkan** (LDS-staged `GL_KHR_cooperative_matrix`); and **CPU SIMD** (`AVX-512` / `AVX2` / `NEON`) — all under a strict **0-spill occupancy contract** and PDL safety audit.
- **Declarative Machine-Specific Recipes & Overrides (`26` Hardware Presets)** — Write one portable `.lam` kernel and deploy empirically tuned tiles, MMA paths, and load policies per GPU and shape bucket (`rtx2080ti`, `titan-rtx`, `rtx3090`, `a100-80gb`, `rtx4090`, `h100-sxm`, `h200-sxm`, `rtx5090`, `metal-m1..m5`, `rx7900xtx`, `rx9070xt`), with layered user JSON overrides via `--target` and `--recipe` ([guide](docs/recipes.md)).
- **Autodiff, Fusion & Generic Tensor IR** — Static reverse-mode autodiff over arbitrary scalar losses, activation checkpointing, Inductor-lite `FusedPointwise` DAG fusion, varlen `cu_seqlens` FlashAttention-2 Fwd+Bwd, zero-dependency `.safetensors` checkpoints, and extensible `OpKind::Custom` + `@laminar.custom_op` VJP hooks.
- **In-Process GPU/CPU Runtime (`laminar-runtime`)** — Zero-bloat `rlib` + `cdylib` runtime featuring dynamic `libcuda.so.1` + **CUDA Graphs**, a zero-Xcode **Metal** shim (auto-enabling Metal 4 on macOS 26+), `dlopen` CPU SIMD execution, content-addressed disk caching (`~/.cache/laminar`), and **DLPack** C-ABI interop.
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

---

## Workspace

| Path | Description |
| :--- | :--- |
| [`crates/laminar-core`](crates/laminar-core) | `.lam` compiler, 4-backend kernel lowerers, Graph IR, autodiff, fusion, SPMD passes, arena planner, cost model, `.safetensors` I/O |
| [`crates/laminar-runtime`](crates/laminar-runtime) | In-process `rlib`/`cdylib` runtime: CUDA Driver + CUDA Graphs, Metal shim, CPU SIMD `dlopen`, disk cache, DLPack, Ring/NCCL comms |
| [`crates/laminar-cli`](crates/laminar-cli) | `laminar` CLI (`check`, `fmt`, `emit`, `build`, `recipes`, `targets`, `list`, `graph`, `compile-model`, `auto-schedule`, `coopt`, `solve`) |
| [`docs/`](docs) | Cross-architecture benchmark reports ([`multi-arch-gemm-gemv.md`](docs/benchmarks/multi-arch-gemm-gemv.md)) and machine-specific recipe guide ([`recipes.md`](docs/recipes.md)) |
| [`python/laminar`](python/laminar) | Tier-1 Python SDK (`Graph`, `Tensor`, `nn`, in-process `runtime`, `@custom_op`, `.safetensors`, `torch.compile` backend) |
| [`python/laminar_opt`](python/laminar_opt) | Autotuner, hardware probe, 4-gate compiler/PDL/parity oracle, and `siphon` JIT deployer (`SIPHON_JIT_DIR`) |
| [`stdlib/`](stdlib) | Self-hosted `.lam` kernel standard library embedded directly into `laminar-core` |
