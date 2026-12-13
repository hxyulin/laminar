<div align="center">

# Laminar

**Multi-backend Tile-Schedule Kernel DSL, Autodiff Graph Compiler, and In-Process GPU Runtime for Training & Inference**

[![Rust](https://img.shields.io/badge/Rust-1.89%2B-orange?style=flat-square&logo=rust&logoColor=white)](https://www.rust-lang.org/)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![Backends](https://img.shields.io/badge/Backends-CUDA%20%7C%20Metal%20%7C%20Vulkan%20%7C%20CPU%20SIMD-10b981?style=flat-square)](#features)
[![PyTorch](https://img.shields.io/badge/PyTorch-torch.compile%20backend-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](#python-sdk--torchcompile)
[![License](https://img.shields.io/badge/License-MIT%20%2F%20Apache--2.0-blue?style=flat-square)](Cargo.toml)

[Features](#features) · [Quick Start](#quick-start) · [The `.lam` DSL](#the-lam-dsl) · [Benchmarks](#benchmarks) · [Workspace](#workspace)

</div>

---

## Features

- **Tile-Schedule Kernel DSL (`.lam`)** — Declarative, Rust-inspired kernel language compiling to **CUDA** (`sm_89` Ada / `sm_120a` Blackwell), **Apple Metal** (MSL 3.1), **Vulkan 1.3** (GLSL 4.60), and **CPU SIMD** (`AVX-512` / `AVX2` / `NEON`) with 0-spill occupancy contracts, PDL safety auditing, and inline PTX/MSL/GLSL escapes.
- **Autodiff, Fusion & Generic Tensor IR** — Static reverse-mode autodiff over arbitrary scalar losses, activation checkpointing, Inductor-lite `FusedPointwise` DAG fusion, varlen `cu_seqlens` FlashAttention-2 Fwd+Bwd, zero-dependency `.safetensors` checkpoints, and extensible `OpKind::Custom` + `@laminar.custom_op` VJP hooks.
- **In-Process GPU/CPU Runtime (`laminar-runtime`)** — Zero-bloat `rlib` + `cdylib` runtime featuring dynamic `libcuda.so.1` + **CUDA Graphs**, a zero-Xcode **Metal** shim for Apple Silicon unified memory, `dlopen` CPU SIMD execution, content-addressed disk caching (`~/.cache/laminar`), and **DLPack** C-ABI interop.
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

# Emit a Blackwell sm_120a or Ada sm_89 CUDA kernel
./target/release/laminar emit stdlib/qwen4_decode.lam --kernel qwen4_nvfp4_gemv_k2048 --arch cuda-sm120a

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

Measured live on **NVIDIA RTX 4090 (`sm_89`)** vs. PyTorch 2.15 (`cu132`), with **0 stack frame bytes and 0 spills** audited via `nvcc -Xptxas=-v` across both `sm_89` and `sm_120a`:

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
| [`crates/laminar-cli`](crates/laminar-cli) | `laminar` CLI (`check`, `fmt`, `emit`, `list`, `graph`, `compile-model`, `auto-schedule`, `coopt`, `solve`) |
| [`python/laminar`](python/laminar) | Tier-1 Python SDK (`Graph`, `Tensor`, `nn`, in-process `runtime`, `@custom_op`, `.safetensors`, `torch.compile` backend) |
| [`python/laminar_opt`](python/laminar_opt) | Autotuner, hardware probe, 4-gate compiler/PDL/parity oracle, and `siphon` JIT deployer (`SIPHON_JIT_DIR`) |
| [`stdlib/`](stdlib) | Self-hosted `.lam` kernel standard library embedded directly into `laminar-core` |
