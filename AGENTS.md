# AGENTS.md — Laminar

**Laminar** is the standalone Tile-Schedule Kernel DSL (`.lam`), Graph IR / co-optimizer / VRAM offload solver, AOT manifest & Rust host-binding generator, proof/perf-ledger harness, and autotuner used by Siphon across CUDA (`sm_120a`, `sm_89`), AMD ROCm (`gfx1201`), Apple Metal (`Metal 4` / `MSL 3.1`), Vulkan (GLSL 4.60 / SPIR-V 1.3), Intel Level Zero (OpenCL-C / SPIR-V), WGSL, and CPU SIMD (`AVX-512` / `AVX2` / `NEON`).

**Boundary vs Siphon (`/Users/hxyulin/dev/projects/siphon-engine`)**:
- **Laminar owns**: `.lam` language/compiler (including `block { ... }` generics/comptime & `TileFragment`/`CopyTile`), unified `NumberFormat`/`TensorFormat`/`CustomBlockQuant`, `TargetSpec`, `BlockQuant`/`TileLayout`, `TuneSpace`, `KernelContract`/`KernelTactic`, `ModelGraph` + `MemoryPlan` + `solver` + `coopt`, `cost_model` (`auto-schedule`), multi-backend kernel lowering (`lower_{cuda,rocm,metal,vulkan,cpu}`, `vision`, `vision_l0`), `LaminarManifest` + Rust host bindings (`bindgen`), and Rust `laminar-runtime` (`laminar prove` + `perf_ledger`, `laminar audit`, `laminar verify`, `laminar autotune`, NVRTC/HIPRTC JIT, `VulkanRuntime`, `LevelZeroRuntime`, parity oracle). Opt-in live Keel JIT lives in the excluded crate `crates/laminar-keel` so default workspace/CLI builds stay 100% git-dep-free and offline-ready.
- **Siphon owns**: safetensors weight loading, KV/GDN cache pools, continuous batching, speculative decoding (MTP/DFlash), and HTTP serving. Keep Laminar free of runtime serving/HTTP/safetensors I/O dependencies.

**Read These Dense Docs First (Before Grepping `dsl/` or `lang/`)**:
- `docs/COMPILER_ARCHITECTURE.md`: pipeline map, `stdlib/core/*.lam` index, `block_dsl` exact API, `MoeWeightEnc` ABI table, Cargo feature matrix, and backend gotchas.
- `docs/LAM_LANGUAGE.md`: complete `.lam` syntax (`map` / `reduce_rows` / `for` / `graph` / descriptors), type promotions, builtins, and verified `laminar` CLI subcommands.
- `docs/ADDING_A_KERNEL.md`: step-by-step cookbook for pure-`.lam` `ScalarKernel` vs hardware-scheduled kernels.
- **Searching `.lam` kernels (including `comptime`-generated names)**: use `./target/release/laminar symbols <pattern>` (shows exact `export` + `template` file:line provenance) and `laminar expand <file.lam> --kernel <pattern>` rather than relying solely on `rg` inside `stdlib/`.

---

## Host & Locking Protocols

### Local macOS (`Axiom`, Apple M5 Max — 128 GiB Unified, 40 GPU cores, 18 CPU cores)
Axiom is shared with Flux and Keel via `~/.local/bin/keel-lock`:
- **Heavy builds, tests, clippy**: wrap once at the outer command with shared lock:
  ```sh
  ~/.local/bin/keel-lock -s laminar-<label> -- cargo test --workspace
  ```
- **Timed macOS Metal/CPU benchmarks**: wrap with exclusive lock:
  ```sh
  ~/.local/bin/keel-lock -x laminar-<label> -- <bench-cmd>
  ```
- **Edits, formatting checks, and light file inspection**: run unlocked.
- Metal shaders compile at runtime via `[MTLDevice newLibraryWithSource]` (`clang++ -framework Metal -framework Foundation -O3`, zero Xcode required).

### Remote Linux GPU Host (`hxyulin_talos` — RTX 5090 `sm_120a`, 32 GB VRAM, 128 GiB RAM, Ryzen 9 9950X3D, Vulkan 1.4 NVIDIA + AMD RADV)
- **Use `scripts/remote.sh`** (handles `rsync`, remote `fish` shells, `PATH`, optional `--lock`, and optional `--pixi` for CUDA tools):
  ```sh
  # Sync + run Rust / GLSL / CPU checks on Talos
  scripts/remote.sh hxyulin_talos ~/dev/laminar cargo test --workspace

  # Run CUDA nvcc / nsys / ncu via Siphon's pixi CUDA 13.5 environment
  scripts/remote.sh --pixi hxyulin_talos ~/dev/laminar nvcc --cubin -arch=sm_120a -Xptxas=-v kernel.cu

  # Serialize live RTX 5090 GPU execution/benchmarks with /tmp/gpu.lock
  scripts/remote.sh --pixi --lock /tmp/gpu.lock hxyulin_talos ~/dev/laminar ./bench_bin
  ```
- **If running manual `ssh` commands**:
  - Always pipe into **`ssh -o BatchMode=yes hxyulin_talos 'bash -s' <<'EOF'`** (remote login shell may be `fish`).
  - Export `PATH="$HOME/.pixi/bin:$HOME/.cargo/bin:$PATH"`.
  - CUDA tools (`nvcc`, `nsys`, `ncu`) live in Siphon's pixi env: `pixi run --manifest-path /home/hxyulin/dev/siphon-cleanup-verify/pixi.toml <cmd>`.
  - Vulkan tools on Talos: `/usr/bin/glslc` and `spirv-val`.
  - Always serialize live GPU workloads with `flock /tmp/gpu.lock ...`.
  - Siphon release binary & Qwen 4 checkpoint on Talos:
    - Mirror: `/home/hxyulin/dev/siphon-cleanup-verify`
    - Model: `/home/hxyulin/models/qwen4-35b-a3b-nvfp4`
    - Runtime JIT override env var: `SIPHON_JIT_DIR=<bundle_dir>` (flagship flags: `--weights nvfp4 --lm-head nvfp4 --kv fp8 --gdn-state fp8 --indexer fp8`).
- **Never copy or symlink `.pixi/` between directories.** Always exclude `/target`, `/.git`, `.venv`, and `__pycache__` when syncing.
- **Do NOT touch `herkules_rtx4090`** unless explicitly asked by the user (it runs a persistent `siphon.service` holding the 4090).

---

## Mandatory Verification Gates

### Fast Iteration vs. Final Push Gate & Token/Turn Efficiency
To avoid redundant full-workspace rebuilds, repeated remote SSH roundtrips, and high input/output token burn during development:
- **Prototype CUDA kernels standalone on Talos first**: Before editing Rust `dsl/lower_cuda*.rs` lowering code, prototype and tune the kernel in a small standalone `/tmp/laminar_proto_*.cu` directly on Talos (`nvcc -O3 -arch=sm_120a -Xptxas=-v` + quick microbench/parity harness — ~3 s/tweak instead of 4–5 min Rust rebuild + `rsync` per tweak). Port into Rust lowering only once registers, spills (`0B`), and GB/s are locked in.
- **Batch remote Talos work into ONE SSH script**: `rsync` once, then run `nvcc` (`sm_120a` & `sm_89`) + `laminar audit` + `laminar verify` + live benchmark together inside a single `ssh -o BatchMode=yes hxyulin_talos 'bash -s' <<'EOF'` invocation (never 5–20 micro-SSH turns).
- **Minimize Cargo turns & compile time**: During edits, use `cargo check -p <crate> --tests` (fast typecheck, no codegen). For verification, chain `cargo fmt --all -- --check && cargo clippy ... && cargo test ...` into a single `keel-lock` command instead of separate turns.
- **Keep files small & modular (<= ~1,500 lines) to save read/write tokens**: Avoid growing monolithic files (`verify.rs`, `cpu_rust.rs`, `lower_metal.rs`, `lower_vulkan.rs`, `reference_eval.rs`). Place new op families in dedicated submodules (following `dsl/lower_cuda/`), use `rg -n` for targeted line offsets before `read_file` with tight `StartLine`/`EndLine` ranges, and make batched multi-hunk `edit_file` calls instead of sequential single-hunk edits.
- **Final push / release gate (once before pushing)**: run the full matrix below.

Run all applicable gates before committing or reporting completion:

1. **Formatting & Clippy (`-D warnings`, `clippy::pedantic`)**:
   ```sh
   cargo fmt --all -- --check
   ~/.local/bin/keel-lock -s laminar-verify -- cargo clippy --workspace --all-targets -- -D warnings
   ```
   Prefer `#[expect(clippy::..., reason = "...")]` over `#[allow(...)]`.
2. **Rust & Python Tests**:
   ```sh
   ~/.local/bin/keel-lock -s laminar-verify -- cargo test --workspace
   PYTHONPATH=python python3 -m unittest python/laminar/test_laminar_sdk.py
   ```
3. **Stdlib `.lam` Check & Canonical Formatting**:
   ```sh
   ./target/release/laminar check stdlib/*.lam
   ./target/release/laminar fmt --check stdlib/*.lam
   ```
4. **Multi-Backend Kernel Verification & Tier-1 Proof Ledger (`CONTRIBUTING.md`, when touching `dsl/` or `stdlib/*.lam`)**:
   - **3-Layer Honesty Rule (Concurrency & PDL Verification)**: Never conflate the three distinct proof layers when diagnosing or signing off on memory-model / PDL bugs:
     1. **Layer 1 — Static IR & PTX-MCM Spec UB (`BlockIr` Pass 2 + `laminar audit`)**: Proves spec-level legality independent of hardware timing (`UniformEarlyReturn` before `Pdl(Wait)` / `#5088`, loop `mbarrier.init` without `mbarrier.inval`, cross-proxy SMEM missing `fence.proxy.async`, `tcgen05.alloc` before `griddepcontrol.wait`, relaxed last-block atomic handoffs / `#5082`). Passing silicon does not excuse Layer 1 UB.
     2. **Layer 2 — Target-Arch SASS Lowering (`cuobjdump` via `laminar audit`)**: Verifies `ptxas` did not introduce `LDL`/`STL` spills, pre-`ACQBULK` mutable loads, `.CONSTANT` mutable reads, or CTA SMEM barrier-epoch races on the exact target SM (`sm_120a`, `sm_100a`, `sm_89`).
     3. **Layer 3 — Live Adversarial Silicon Reproduction (`laminar prove --adversarial-pdl`)**: Exercises real Hopper/Blackwell stream overlap with a delayed `griddepcontrol.launch_dependents` producer, `qNaN`-poisoned outputs, and empty-context edge shapes (`M=0` / `n_tokens=0`). Layer 3 amplifies latent races on silicon, but only Layers 1+2+3 together establish full proof.
   - **Tier-1 Proof & Perf-Ledger (`laminar prove`)**: runs guard-canary + FP64 oracle parity (`verify`), static binary spill/register audit (`audit`), and timed GPU microbenchmarks (`perf_ledger.<target>.json`) in ~5–10 s without multi-GB checkpoints:
     ```sh
     ./target/release/laminar prove --backend auto --compare-ledger perf_ledger.<target>.json --max-regression-pct 5.0
     ```
   - **CUDA (`sm_120a` & `sm_89`)**: `nvcc --cubin -O3 -Xptxas=-v` must report **0 errors, 0 stack frame bytes, 0 spill stores, 0 spill loads**.
   - **PTX + SASS Spill & PDL Audit**: `laminar audit <file.lam|file.cu|file.cubin> --target rtx5090` must report **0 violations** (0B stack frame, 0B spills, 0 `LDL`/`STL`, 0 pre-`ACQBULK` / `.CONSTANT` mutable reads).
   - **AMD ROCm (`gfx1201`)**: `laminar audit <file.lam|file.hip|file.hsaco> --target rx9070xt` (`0 B` private scratch / 0 violations) + `laminar verify --backend rocm` / `laminar prove --backend rocm`.
   - **Metal**: `laminar prove --backend metal` on Axiom M5 Max (`clang++ -framework Metal -framework Foundation -O3` when checking standalone `.metal`).
   - **Vulkan**: `/usr/bin/glslc -fshader-stage=comp --target-env=vulkan1.3 -O` + `spirv-val --target-env vulkan1.3` (0 errors) + live dispatch parity when modifying shaders.
   - **Intel Level Zero (Iris Xe)**: `clang-18` + `llvm-spirv-18` + `ZE_ENABLE_VALIDATION_LAYER=1 cargo test -p laminar-runtime --test level_zero_vision_tests` (0 validation errors + FP64 parity).
   - **CPU SIMD**: `clang++ -std=c++20 -O3` (NEON) / `g++ -std=c++20 -O3 -mavx512f` (AVX-512) + numerical parity vs independent `fp64` reference.
5. **Commit Conventions & Hygiene**:
   - Use Conventional Commits (`feat`, `fix`, `perf`, `chore`, `docs`, `refactor`, `test`).
   - Keep temporary verification/benchmark harnesses under `/tmp/laminar_*`, never inside the repo tree.
   - Never run blind `git checkout -- <file>`; check `git diff` first.
