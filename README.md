<div align="center">

<img src="site/public/favicon.svg" width="64" height="64" alt="Laminar logo" />

# Laminar

**Cross-Platform GPU & CPU Kernel Compiler, Schedule Recipe Engine, Graph IR, and In-Process Runtime**

*Write one kernel in `.lam`. Compile to CUDA, ROCm, Metal, Vulkan, Intel Level Zero, WGSL, and CPU SIMD—with zero register spills, machine-specific schedules, and FP64-verified parity.*

[![Docs](https://img.shields.io/badge/Docs-hxyulin.github.io%2Flaminar-10b981?style=flat-square)](https://hxyulin.github.io/laminar/)
[![Rust](https://img.shields.io/badge/Rust-1.89%2B-orange?style=flat-square&logo=rust&logoColor=white)](https://www.rust-lang.org/)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![Backends](https://img.shields.io/badge/Backends-CUDA%20%7C%20Metal%20%7C%20Vulkan%20%7C%20Level%20Zero%20%7C%20CPU-10b981?style=flat-square)](#supported-backends)
[![PyTorch](https://img.shields.io/badge/PyTorch-torch.compile%20backend-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](#python-sdk--torchcompile)
[![License](https://img.shields.io/badge/License-MIT%20%2F%20Apache--2.0-blue?style=flat-square)](Cargo.toml)

[Why Laminar](#why-laminar) · [Backends](#supported-backends) · [The `.lam` DSL](#the-lam-dsl) · [Quick Start](#quick-start) · [Benchmarks](#headline-benchmarks) · [Documentation](#workspace--documentation)

</div>

---

## Why Laminar?

Building high-performance compute kernels across vendors usually forces an ugly tradeoff: maintain separate hand-tuned CUDA, Metal, Vulkan, OpenCL, and C++ SIMD codebases, or accept heavy runtime overhead and missed hardware peaks from generic compilers. Laminar separates **portable kernel math** from **machine-specific scheduling** while enforcing hardware safety contracts at compile time.

- **One DSL, Three Tiers of Control** — Write portable elementwise, row-reduction, and bounded spatial ops in pure `.lam` (`map`, `reduce_rows`, `for`), or full shared-memory / Tensor-Core CTA kernels in `.lam` `block { ... }` (with `<T: dtype, comptime K: u32>` generics, `comptime if arch == ...`, `atomic_add`, `dot4_i8`, register-resident `frag<f32, M, N>`, XOR-swizzled `copy_tile`, and `mma_accum`) — lowering through `BlockIr` to **all backends + an automatic FP64 reference oracle** with zero Rust backend code. Drop into declarative hardware descriptors (`tiled_gemm`, `contract conv2d`, `attention_desc`, `moe_desc`, `scan`) for peak arch-specific tactics.
- **Verified by Construction, Binary Audit & Perf Ledger (`laminar prove`)** — `BlockIr`'s 4-pass static verifier makes divergent CTA barriers syntactically unrepresentable, synthesizes memory barriers deterministically, and enforces PDL dataflow rules. `laminar audit` verifies **0B stack frames / 0 register spills** on CUDA (PTX+SASS) and AMD ROCm (AMDGPU ELF64 `.note` MsgPack), and `laminar prove` combines guard-canary FP64 verification, binary audit, and per-kernel GPU perf ledgers (`perf_ledger.<target>.json`) — see [CONTRIBUTING.md](CONTRIBUTING.md).
- **Portable Intent, Machine-Specific Recipes** — Ship one `.lam` kernel and deploy empirically tuned tiles, MMA paths, and pipeline stages across **28 hardware presets**, with plain-JSON local overrides via `--target` and `--recipe` ([recipe guide](docs/recipes.md)).
- **Embeddable Compiler + Zero-Bloat Runtime** — Embed `laminar-core` with 100% additive Cargo backend features, run compiled kernels directly via `laminar-runtime` (disk cache, CUDA Graphs, USM zero-copy, DLPack), or accelerate PyTorch models via `torch.compile(backend="laminar")`.

---

## Supported Backends

| Backend | Target Hardware | Lowering & Execution Path |
| :--- | :--- | :--- |
| **NVIDIA CUDA** | Turing (`sm_75`), Ampere (`sm_80`/`sm_86`), Ada (`sm_89`), Hopper (`sm_90a`), Blackwell (`sm_120a`) | CUDA C++ / inline PTX (`mma.sync`, `WGMMA`, `NVFP4`/`MXFP8`, `PDL`), dynamic `libcuda.so.1`, NVRTC JIT, CUDA Graphs |
| **AMD ROCm / HIP** | RDNA 4 (`gfx1201`, RX 9070 XT) | Native `wave32` HIP (`wmma_{bf16,f16}_16x16x16`, `__builtin_amdgcn_sdot4`), dynamic `libamdhip64.so` / `libhiprtc.so`, ELF64 spill audit, `laminar verify` & `laminar prove` |
| **Apple Metal** | Apple Silicon M1–M5 | Metal 4 (`mpp::tensor_ops::matmul2d` on M5) with automatic Metal 3 (`simdgroup_matrix`) fallback, zero-Xcode runtime |
| **Vulkan 1.2/1.3** | AMD RDNA3/4, Intel Iris Xe, NVIDIA | GLSL 4.60 → SPIR-V 1.3 (`GL_KHR_cooperative_matrix`, `fsv16` SIMD16), dynamically-loaded `VulkanRuntime` |
| **Intel Level Zero** | Intel Gen12 / Iris Xe | OpenCL-C → SPIR-V (`dp4a`, USM zero-copy, `BayerRG8` demosaic, `TileY` VA-API `DMA-BUF`, pre-recorded graphs) |
| **CPU SIMD** | x86-64 (`AVX-512`, `AVX2+FMA+AVX-VNNI`), ARM64 (`NEON`) | C++20 `CpuMma` microkernels + sysfs physical-core `HybridPool` (`dlopen`), `RustCpu`, plus optional Keel JIT |

---

## The `.lam` DSL

`.lam` is a Rust-inspired, unambiguous LL(1) kernel language (`.gitattributes` enables Rust syntax highlighting for `*.lam` on GitHub).

### 1. Portable `ScalarKernel` (Zero Backend Codegen)

Typed pointer roles (`act`, `weight`, `meta`, `out`, `state`) enforce immutability and PDL safety; mixed-precision loads/stores (`bf16`, `f16`, `fp8_e4m3`) promote automatically. This 16-line kernel from [`stdlib/core/norm.lam`](stdlib/core/norm.lam) lowers through `BlockIr` to **CUDA, Metal, Vulkan, Level Zero, CPU SIMD, `RustCpu`, and an FP64 parity oracle**:

```rust
#[doc("Canonical model-agnostic RMSNorm (supports both centered 1+w and standard w modes).")]
#[occupancy(min_blocks = 2, max_spills = 0)]
kernel laminar_rmsnorm_bf16(
    act x: bf16,
    weight w: bf16,
    out y: bf16,
    param eps: f32,
    param dim: u32,
    param rows: u32,
    param plus_one: u32,
) {
    reduce_rows r in 0..rows, c in 0..dim {
        let xv = x[r, c];
        let inv = rsqrt(sum(xv * xv) / dim + eps);
        let wt = w[c];
        let scale = select(plus_one != 0, 1.0 + wt, wt);
        y[r, c] = xv * inv * scale;
    }
}
```

### 2. Hardware-Scheduled Descriptors & Composable Epilogues

For compute-bound contractions, GEMM, MoE, attention, and scans, declarative descriptors pair target-tuned hardware recipes with composable fused epilogues (from [`stdlib/vision.lam`](stdlib/vision.lam)):

```rust
#[occupancy(min_blocks = 1, max_spills = 0)]
kernel vision_conv2d_f32_k3s1_bias_relu(act bias: f32) {
    contract conv2d(
        in_ch = 32, out_ch = 48, in_h = 64, in_w = 64,
        kernel_h = 3, kernel_w = 3, stride = 1, pad = 1,
        weight = f32, act = f32, out = f32,
    ) {
        epilogue { relu(acc + load_scalar(bias, elem)) }
    }
}
```

Laminar also includes a typed SSA **`graph` IR** (`stdlib/graphs.lam`) with symbolic dimensions, type aliases, static reverse-mode autodiff, pointwise DAG fusion, static VRAM arena planning, and SPMD sharding (DDP / ZeRO-2 / FSDP / Tensor Parallelism). See the [`.lam` Language Reference](docs/LAM_LANGUAGE.md) for the full specification.

---

## Quick Start

### CLI

```sh
# Build the CLI (`laminar`) and in-process runtime (`liblaminar_runtime.{dylib,so}`)
cargo build --release

# Validate & format the self-hosted `.lam` standard library (120+ canonical kernels)
./target/release/laminar check stdlib/core/*.lam
./target/release/laminar fmt --check stdlib/core/*.lam

# Inspect hardware recipes and emit target-tuned source code
./target/release/laminar recipes --target rtx5090
./target/release/laminar emit stdlib/core/norm.lam --kernel laminar_rmsnorm_bf16 --target metal-m5-max
./target/release/laminar build my_kernels.lam --target rtx3090 --recipe local_overrides.json --out-dir dist/rtx3090

# Verify numerical parity against FP64 oracles (targets: cpu-rust, metal, cuda, vulkan)
./target/release/laminar verify --target cpu-rust --suite norm

# Audit CUDA PTX + SASS for 0B spills, register caps, and PDL safety
./target/release/laminar audit stdlib/core/norm.lam --target rtx5090
```

### Rust (Embed Only the Backends You Need)

`laminar-core` uses an additive Cargo feature matrix (`backend-cuda`, `backend-metal`, `backend-vulkan`, `backend-level-zero`, `backend-cpu-cpp`, `backend-keel`, `graph`, `vision`):

```toml
[dependencies]
laminar-core = { version = "0.3", default-features = false, features = ["backend-cuda", "graph"] }
```

```rust
use laminar_core::{KernelProgram, RecipeSet, TargetSpec};

let target = TargetSpec::from_preset("rtx5090").unwrap();
let mut prog = KernelProgram::from_lam(include_str!("my_kernel.lam"))?;
RecipeSet::builtin().apply_to_program(&target, &mut prog);
let emitted = prog.emit(target.arch)?;
```

### Python SDK & `torch.compile`

```python
import torch, torch.nn as nn, torch.nn.functional as F
import laminar

# 1. Drop-in PyTorch fusion backend (zero-copy GPU pointers on active CUDA stream)
laminar.register_torch_backend("laminar")

class FusedBlock(nn.Module):
    def forward(self, a, b, c):
        return torch.tanh(F.silu(a + b)) * c

fast = torch.compile(FusedBlock().cuda(), backend="laminar")

# 2. Standalone Graph IR, autodiff & zero-dependency .safetensors I/O
g = laminar.Graph("mlp")
x = g.input("x", [laminar.Dim.BATCH_SEQ, laminar.Dim.const(128)], laminar.DType.BF16)
w = g.trainable_param("fc.weight", [laminar.Dim.const(128), laminar.Dim.const(128)], laminar.DType.BF16)
g.output(x.linear(w).unary("silu").softmax(-1))

plan = g.compile(target="rtx-4090", batch=1, seq_len=1024)
```

---

## Headline Benchmarks

All CUDA kernels are verified at **0 stack frame bytes and 0 register spills** via `nvcc -Xptxas=-v` across all 6 GPU generations (`sm_75` → `sm_120a`). Vision and CPU kernels are verified bit-exact or within `< 0.04 px` against FP64 reference oracles.

| Domain & Hardware | Workload | Laminar Result | Baseline Comparison |
| :--- | :--- | :--- | :--- |
| **NVIDIA Blackwell** (`RTX 5090`, `sm_120a`) | GEMM (`F16` / `FP8` / `NVFP4`) | `199.8 TF/s` F16 · `544.4 TF/s` FP8 · **`802.3 TF/s` NVFP4** | **95–121%** F16 · **161%** FP8 vs. `cuBLASLt` |
| **Multi-GPU Decode** (`H100` / `5090` / `M5 Max`) | `B=1` F16 GEMV | **`2,508 GB/s`** H100 · **`1,335 GB/s`** 5090 · **`599 GB/s`** M5 Max | **1.12–1.22×** `cuBLASLt` · **1.03×** Apple MPS |
| **Apple Silicon** (`M5 Max`, Metal 4) | F16 / BF16 GEMM | **`63.59 TF/s`** F16 · **`63.42 TF/s`** BF16 | **98.5%** Apple `MPSMatrixMultiplication` |
| **NVIDIA Ada** (`RTX 4090`, `sm_89`) | FlashAttention-2, Softmax, CE, `torch.compile` | `159.7 TF/s` FA-2 · `0.62 ms` CE · `60.9 µs` Softmax | **1.03×** FA-2 · **2.44×** CE · **1.65×** Softmax · **1.61×** `torch.compile` vs. PyTorch 2.15 |
| **Intel Iris Xe** (`i7-1360P`, Level Zero) | `YOLO26-Pose` / `PatchKeypointNet` (`F16`) | **`5.68 ms`** YOLO26 · **`0.555 ms`** KeypointNet · **`373 FPS`** Bayer+H.264 | **2.42×** YOLO26 · **2.13–2.34×** KeypointNet vs. OpenVINO GPU |
| **Hybrid CPU SIMD** (`i7-1360P`, AVX-VNNI) | `.lam` INT8 `conv2d` & 12-op FPN | **`2,466 GOPS`** `3×3 s=2` (`0.215 ms`) · **`1.02 ms`** 12-op FPN | **-5% to -9%** faster than handwritten C++ (`0.000` diff) |
| **Apple Silicon CPU** (`M5 Max`, NEON) | `.lam` FP32 `TiledGemm` & `QuantGemv` | **`913.3 GFLOP/s`** GEMM · **`276.3 GB/s`** GEMV | Compiled directly from declarative `.lam` |

Full per-shape tables, register audits, and reproduction commands:
- [Multi-Architecture GEMM & GEMV Report (7 GPUs)](docs/benchmarks/multi-arch-gemm-gemv.md)
- [Intel Iris Xe Vision Pipeline Report (Vulkan & Level Zero vs. OpenVINO)](docs/benchmarks/intel-iris-xe-vision.md)

---

## Workspace & Documentation

| Path | Contents |
| :--- | :--- |
| [`crates/laminar-core`](crates/laminar-core) | `.lam` compiler, `BlockIr` 4-pass verifier, 6 backend lowerers, Graph IR, autodiff, fusion, SPMD passes, arena planner, cost model, `.safetensors` I/O |
| [`crates/laminar-runtime`](crates/laminar-runtime) | In-process `rlib`/`cdylib` runtime: CUDA Driver + NVRTC JIT, PTX+SASS auditor, parity oracle, autotuner, Metal, Vulkan, Level Zero, CPU shims, DLPack |
| [`crates/laminar-cli`](crates/laminar-cli) | `laminar` CLI (`check`, `fmt`, `emit`, `build`, `jit`, `audit`, `verify`, `autotune`, `recipes`, `targets`, `graph`, `solve`, `compile-model`, `doctor`) |
| [`stdlib/core`](stdlib/core) | Self-hosted canonical `.lam` standard library (activations, norms, linear, attention, MoE, spatial/vision, RoPE, quant, SSM, sampling) |
| [`python/laminar`](python/laminar) | Python SDK (`Graph`, `Tensor`, `nn`, in-process `runtime`, `@custom_op`, `.safetensors`, `torch.compile` backend) |
| [`docs/`](docs) | [`.lam` Language & CLI Reference](docs/LAM_LANGUAGE.md) · [Compiler Architecture](docs/COMPILER_ARCHITECTURE.md) · [Adding a Kernel](docs/ADDING_A_KERNEL.md) · [Machine Recipes](docs/recipes.md) · [Benchmarks](docs/benchmarks) |
