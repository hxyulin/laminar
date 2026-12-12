# Laminar

**Laminar** is a standalone Tile-Schedule Kernel DSL compiler, Graph IR / fusion / activation-arena planner, and autotuner for LLM inference kernels across CUDA (`sm_89`, `sm_120a`), Apple Metal (MSL), Vulkan (GLSL), and CPU SIMD C++.

Laminar compiles kernels into `manifest.json` + `.cu`/`.cubin`/`.metal` artifacts consumed cleanly by inference runtimes such as [`siphon-engine`](../siphon-engine) via `SIPHON_JIT_DIR` / `SIPHON_METAL_JIT_DIR` or `~/.cache/siphon/kernels/<arch>/`.

## Workspace Layout

- `crates/laminar-core`: Standalone Rust library containing:
  - `config`: Zero-dependency Hugging Face `config.json` architecture detection and parsers (`TransformerConfig`, `Qwen4Config`, `TextConfig`, `ModelConfig`)
  - `dsl`: Tile-Schedule Kernel DSL (`KernelProgram`, `TileSchedule`, epilogue DAGs, `CustomKernelOp`, self-hosted `KernelStdlib`, and CUDA/Metal/Vulkan/CPU lowering)
  - `graph`: Declarative SSA `ModelGraph` IR, backend-aware fusion passes, static activation arena planner, and reference CPU executor
- `crates/laminar-cli`: `laminar` CLI (`list`, `emit`, `validate`, `export-stdlib`, `graph`)
- `bin/laminar-opt` & `python/laminar_opt`: Python autotuner, hardware probe, 4-gate compiler/PDL/parity oracle, and live `dsl-eval` deployer

## Quick Start

```sh
# Build the `laminar` compiler CLI
cargo build --release

# List all registered KernelStdlib programs and target architectures
./target/release/laminar list

# Emit a self-hosted kernel adapted for Blackwell sm_120a (JSON metadata + source)
./target/release/laminar emit qwen4_experts_gate_up_nvfp4_decode --arch cuda-sm120a --adapt --json

# Export the full stdlib as editable JSON specs (honors LAMINAR_STDLIB_PATH)
./target/release/laminar export-stdlib --out-dir /tmp/laminar_stdlib

# Lower a Hugging Face model directory or config.json into ModelGraph IR + arena plan
./target/release/laminar graph /path/to/model/config.json --backend cuda-sm120 --kv-len 4096

# Autotune, audit (ptxas 0-spill + PDL), and deploy a kernel into Siphon's JIT cache
./bin/laminar-opt dsl-eval qwen4_experts_gate_up_nvfp4_decode --arch cuda-sm120a
```

## Integrating with `siphon`

`laminar-opt dsl-eval` deploys compiled kernel overrides and `manifest.json` to `~/.cache/siphon/kernels/<arch>/` (or `--out-dir`). Run `siphon` with:

```sh
SIPHON_JIT_CACHE=1 siphon serve /path/to/model
# or with an explicit directory:
SIPHON_JIT_DIR=/path/to/overrides siphon serve /path/to/model
```
