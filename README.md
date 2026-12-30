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
| **CPU SIMD** | x86-64 (`AVX-512`, `AVX2+FMA+AVX-VNNI`), ARM64 (`NEON`) | C++20 `CpuMma` microkernels + sysfs physical-core `HybridPool` (`dlopen`), `RustCpu`, plus Keel JIT for host CPU kernels |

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

The experimental [host language](docs/design/heterogeneous-laminar/README.md) composes synchronous f32 maps and zips on explicit CPU and Metal devices. Pass a named scalar helper to [map](examples/host/map.lam), capture a runtime gain in [zip](examples/host/zip.lam), or [send a CPU result to Metal](examples/host/enhance.lam). Use [host control flow](docs/design/heterogeneous-laminar/delivery.md#2c-host-control) to [choose a device](examples/host/choose.lam), [repeat a map](examples/host/repeat.lam) or [branch on a tensor value](examples/host/threshold.lam). A [checked slice](examples/host/window.lam) lets a map process a contiguous range of an input or intermediate tensor. CPU-only entries can also [emit standalone Rust](docs/design/heterogeneous-laminar/delivery.md#1b-typed-host-ir-and-generated-rust).

[Multi-axis maps](docs/design/heterogeneous-laminar/delivery.md#2d-multi-axis-maps) work on contiguous row-major matrices. The [matrix map](examples/host/matrix.lam) indexes elements by row and column. The [matrix zip](examples/host/matrix_zip.lam) checks that both inputs have the same rows and columns.

One dispatch can return [two tensors](examples/host/split_sign.lam) or [a normalized matrix and one scale per row](examples/host/normalize.lam). Use [row sums](examples/host/row_sums.lam) for a vector result. The [checked buffer example](examples/host/rectify_into.lam) calls a kernel with an explicit mutable output. The [state example](examples/host/add_bias_inplace.lam) reads and updates the same tensor across loop iterations. The [accumulator](examples/host/accumulate.lam) adds two shared inputs to mutable state. [Block ReLU](examples/host/block_relu.lam) uses an explicit grid and a bounds guard for the final block. [Tiled ReLU](examples/host/tile_relu.lam) uses a two-dimensional grid with lane-local storage. [Tiled transpose](examples/host/transpose.lam) exchanges values between lanes through a shared tile and returns a matrix with reversed axes. [Tiled matrix multiplication](examples/host/matmul.lam) multiplies `f32[M, K]` by `f32[K, N]` and returns `f32[M, N]`.

To write your own [shared blocks](docs/design/heterogeneous-laminar/delivery.md#3h-checked-shared-blocks), start with [tile mix](examples/host/tile_mix.lam) for repeated passes over a padded tile or [squared distance](examples/host/squared_distance.lam) for a custom reduction over K.

The [residual graph](examples/host/residual_graph.lam) combines a named kernel with multiplication and addition. Call it with `cpu.run(residual, &x, &gain)`. See [graph operator coverage](docs/design/heterogeneous-laminar/delivery.md#operator-coverage) for the supported subset.

Run `laminar host --cpu-info` to inspect parallelism and native core classes. The [CPU partition example](examples/host/partition.lam) uses `Cpu::with_threads`, `split_at` and `Cpu::combine` to change [worker budgets](docs/design/heterogeneous-laminar/delivery.md#4a-cpu-partitioning-and-discovery) across maps. The [CPU jobs example](examples/host/jobs.lam) uses [`submit` and `join`](docs/design/heterogeneous-laminar/delivery.md#4b-scoped-cpu-jobs) to run two maps on independent partitions. A [loop](examples/host/repeat_jobs.lam) can reuse the [CPU workers and compiled kernel](docs/design/heterogeneous-laminar/delivery.md#4c-reusable-cpu-workers-and-compiled-jobs) across iterations.

On Metal, [create two queues](examples/host/queues.lam) with `gpu.queue()?` or [submit work to CPU and GPU](examples/host/mixed_jobs.lam) before joining either result. [GPU jobs](docs/design/heterogeneous-laminar/delivery.md#4d-metal-queues-and-scoped-gpu-jobs) support named pointwise maps with one fresh output.

[Keep intermediate tensors on Metal](examples/host/resident.lam) with `gpu.upload(&x)?` and `gpu.download(&result)`. A [resident job](docs/design/heterogeneous-laminar/delivery.md#4e-gpu-resident-tensors) returns a GPU tensor on join. Other queues on the same GPU can use that tensor directly.

[Integer maps](docs/design/heterogeneous-laminar/delivery.md#5a-checked-integer-maps) support `u8`, `u32` and `i32` vectors with checked arithmetic, casts and comparisons. Run `laminar host examples/host/mark.lam --input '[50,32,51,32,43]'` to [mark non-space bytes](examples/host/mark.lam) in the expression `2 3 +`. Use [prefix sums and stable compaction](docs/design/heterogeneous-laminar/delivery.md#5b-prefix-sums-and-stable-compaction) to [keep those bytes in order](examples/host/compact.lam) on CPU or Metal.

The [postfix compiler](examples/host/postfix.lam) emits validated bytecode. Run `laminar host examples/host/postfix.lam --input '"2 3 + 4 *"'` to get `[2,3,10,4,11]`. See [host checks](docs/design/heterogeneous-laminar/delivery.md#5c-postfix-compiler-and-host-checks) for stack validation and error reporting.

The [Laminar subset compiler](examples/host/bootstrap.lam) can compile itself. It runs [natively through Keel](docs/design/heterogeneous-laminar/compiler.md#native-execution) by default on Apple Silicon macOS and x86-64 Linux. Run `laminar host examples/host/bootstrap.lam --bootstrap` to compare three stages, including source offsets. Use [`scripts/bootstrap.sh --native`](docs/design/heterogeneous-laminar/compiler.md#rebuild-the-frontend-and-keel-lowerer) with a saved compiler to rebuild the subset compiler, bytecode verifier, Keel lowerer, [general lexer](docs/design/heterogeneous-laminar/compiler.md#tokenize-kernel-source-in-laminar) and [parser](docs/design/heterogeneous-laminar/compiler.md#parse-module-declarations-in-laminar) together. The parser [selects the grammar for each declaration](docs/design/heterogeneous-laminar/compiler.md#select-the-top-level-grammar-in-laminar) and handles modules, types, [kernel headers, launch metadata and intrinsics](docs/design/heterogeneous-laminar/compiler.md#parse-concrete-kernels-in-laminar), [maps, row reductions and inline helper bodies](docs/design/heterogeneous-laminar/compiler.md#parse-scalar-kernel-bodies-in-laminar), [complete graphs](docs/design/heterogeneous-laminar/compiler.md#parse-complete-graphs-in-laminar), rewrite rules, functions, codecs, generics, [tile and block schedules](docs/design/heterogeneous-laminar/compiler.md#parse-schedules-in-laminar), [structured descriptors and tile expressions](docs/design/heterogeneous-laminar/compiler.md#parse-structured-descriptors-in-laminar), [block statements and bindings](docs/design/heterogeneous-laminar/compiler.md#parse-block-statements-and-bindings-in-laminar), [block expressions](docs/design/heterogeneous-laminar/compiler.md#parse-block-expressions-in-laminar), [block control flow](docs/design/heterogeneous-laminar/compiler.md#parse-block-control-flow-in-laminar), [memory statements](docs/design/heterogeneous-laminar/compiler.md#parse-block-memory-statements-in-laminar), [explicit tile and matrix operations](docs/design/heterogeneous-laminar/compiler.md#parse-explicit-tile-and-matrix-statements-in-laminar), [tile views and shorthand](docs/design/heterogeneous-laminar/compiler.md#parse-tile-views-and-shorthand-in-laminar), [block helper calls and returns](docs/design/heterogeneous-laminar/compiler.md#parse-block-helper-calls-and-returns-in-laminar) and [epilogues and tuning constraints](docs/design/heterogeneous-laminar/compiler.md#parse-epilogues-and-tuning-constraints-in-laminar). It [plans helper calls](docs/design/heterogeneous-laminar/compiler.md#plan-helper-expansion-in-laminar) and [binds parameter and local names](docs/design/heterogeneous-laminar/compiler.md#bind-inline-helper-names-in-laminar) when expanding scalar and block helpers.

Pass [`--frontend laminar`](docs/design/heterogeneous-laminar/compiler.md#use-the-built-in-frontend) to parse kernels with it. The frontend [checks higher-order arguments](docs/design/heterogeneous-laminar/compiler.md#check-function-arguments-and-evaluate-constants-in-laminar) and [evaluates compile-time values](docs/design/heterogeneous-laminar/compiler.md#evaluate-template-and-function-values-in-laminar), including short-circuit decisions in templates. It also [binds generic arguments and enumerates compile-time loops](docs/design/heterogeneous-laminar/compiler.md#specialize-generic-kernels-in-laminar). It [formats interpolated strings and names exported kernels](docs/design/heterogeneous-laminar/compiler.md#interpolate-strings-and-name-exports-in-laminar). It [substitutes template values and selects compile-time branches](docs/design/heterogeneous-laminar/compiler.md#expand-template-tokens-in-laminar). It [resolves codec parameters, methods and constants](docs/design/heterogeneous-laminar/compiler.md#assemble-templates-and-resolve-codecs-in-laminar). It [checks the types of graphs and intrinsic kernels](docs/design/heterogeneous-laminar/compiler.md#check-graphs-and-kernels-in-laminar). It also [checks rewrites and tuning spaces](docs/design/heterogeneous-laminar/compiler.md#check-rewrites-and-tuning-spaces-in-laminar). It [checks scalar kernel bodies](docs/design/heterogeneous-laminar/compiler.md#check-scalar-kernel-bodies-in-laminar), [descriptors](docs/design/heterogeneous-laminar/compiler.md#check-descriptors-in-laminar), [schedules](docs/design/heterogeneous-laminar/compiler.md#check-schedules-in-laminar), the [uniformity of block kernels](docs/design/heterogeneous-laminar/compiler.md#check-uniformity-in-laminar) and their [barriers](docs/design/heterogeneous-laminar/compiler.md#synthesize-barriers-in-laminar). Use `laminar expand` to inspect the generated kernels and `laminar symbols --templates --json` to trace them to their definitions. Both accept `--lexer-bytecode` and `--parser-bytecode`. Use [`laminar emit` with saved frontend passes](docs/design/heterogeneous-laminar/compiler.md#emit-kernels-with-a-saved-frontend) to produce backend source or Keel IR from a file. Rust independently checks the inferred types and emitted IR before execution. The [compiler guide](docs/design/heterogeneous-laminar/compiler.md) shows how to compile and execute a map expression and explains which features still require Rust.

`Cpu::new()` uses [Keel JIT](docs/design/heterogeneous-laminar/delivery.md#native-cpu-execution) by default in the host CLI and runtime on Apple Silicon macOS and x86-64 Linux. The default build uses a pinned Git dependency. For the interpreter build, use `cargo build -p laminar-cli --no-default-features`.

```sh
cargo run -p laminar-cli -- host examples/host/add_bias_inplace.lam --input '{"x":[-1,0,2],"bias":0.5,"steps":3}'
cargo run -p laminar-cli -- host examples/host/accumulate.lam --input '{"x":[1,-2],"y":[3,4],"initial":[10,20],"gain":2,"steps":2}'
cargo run -p laminar-cli -- host examples/host/block_relu.lam --plan 257
cargo run -p laminar-cli -- host examples/host/tile_relu.lam --plan 9x33
cargo run -p laminar-cli -- host examples/host/matmul.lam --plan 17x33x35
cargo run -p laminar-cli -- host examples/host/transpose.lam --input '{"x":{"shape":[2,3],"data":[1,2,3,4,5,6]}}'
cargo run -p laminar-cli -- host examples/host/normalize.lam --input '{"x":{"shape":[2,2],"data":[1,1,1,1]},"eps":3}'
cargo run -p laminar-cli -- host examples/host/matrix.lam --input '{"x":{"shape":[2,3],"data":[1,2,3,4,5,6]}}'
cargo run -p laminar-cli -- host examples/host/map.lam --input '[-2,0,3]'
cargo run -p laminar-cli -- host examples/host/zip.lam --input '{"x":[1,-3],"y":[10,20],"gain":2}'
cargo run -p laminar-cli -- host examples/host/zip.lam --emit-rust
cargo run -p laminar-cli -- host examples/host/window.lam --input '{"x":[10,20,30,40],"start":1,"end":3}'
cargo run -p laminar-cli -- host examples/host/repeat.lam --input '{"x":[1,-2],"gain":2,"steps":3}'
cargo run -p laminar-cli -- host examples/host/choose.lam --input '[2,-3]'
# On macOS with Metal
cargo run -p laminar-cli -- host examples/host/enhance.lam --input '{"x":[-30,0,30],"gain":0.25}'
```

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

### C programs

The default CLI includes [a C frontend powered by Keel](docs/C_FRONTEND.md).
Use `laminar cc --emit-ir` to inspect Keel IR or `laminar cc -c` to write an object.
The [Linux integration test](scripts/linux-cc.py) builds the C portions of a minimal
x86-64 Linux 6.12 kernel and boots it under QEMU.

```sh
./target/release/laminar cc examples/c/sum.c -o /tmp/laminar-sum
/tmp/laminar-sum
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
