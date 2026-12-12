# Laminar

**Laminar** is a standalone Tile-Schedule Kernel DSL compiler (`.lam` language), Graph IR / fusion / activation-arena planner, and autotuner for LLM inference kernels across CUDA (`sm_89`, `sm_120a`), Apple Metal (MSL), Vulkan (GLSL), and CPU SIMD C++.

Laminar compiles `.lam` kernels into `manifest.json` + `.cu`/`.cubin`/`.metal` artifacts consumed cleanly by inference runtimes such as [`siphon-engine`](../siphon-engine) via `SIPHON_JIT_DIR` / `SIPHON_METAL_JIT_DIR` or `~/.cache/siphon/kernels/<arch>/`.

## Workspace Layout

- `stdlib/`: Self-hosted `.lam` kernel standard library (single source of truth embedded into `laminar-core`):
  - `stdlib/qwen4_decode.lam` — 7 Qwen 4 decode kernels (NVFP4 GEMV, SwiGLU, routed expert gate+up & down_combine, RMSNorm+MXFP8 quant, MoE combine, QSA split-KV decode)
  - `stdlib/blackwell_sm120.lam` — Blackwell `sm_120a` Tensor Core GEMM (`bf16` / `mxf4nvf4`) and 16-CTA DSMEM cluster GEMV
  - `stdlib/portable_quant.lam` — Multi-backend custom kernels (`stdlib_q4_g64_affine_gemv`, `stdlib_flash_decode_splitkv`)
- `crates/laminar-core`: Standalone Rust library containing:
  - `lang`: Lexer, LL(1)/LALR(1) parser, and canonical pretty-printer for `.lam`
  - `dsl`: Tile-Schedule Kernel DSL (`KernelProgram`, `TileSchedule`, epilogue DAGs, `CustomKernelOp`, self-hosted `KernelStdlib`, and CUDA/Metal/Vulkan/CPU lowering)
  - `graph`: Declarative SSA `ModelGraph` IR, backend-aware fusion passes, static activation arena planner, and reference CPU executor
  - `config`: Zero-dependency Hugging Face `config.json` architecture detection and parsers
- `crates/laminar-cli`: `laminar` CLI (`list`, `emit`, `check`, `fmt`, `export-stdlib`, `graph`)
- `bin/laminar-opt` & `python/laminar_opt`: Python autotuner, hardware probe, 4-gate compiler/PDL/parity oracle, and live `dsl-eval` deployer

## The `.lam` Language

`.lam` is a Rust-inspired, unambiguous LL(1)/LALR(1) DSL with zero JSON boilerplate and Rust-style raw strings (`r#"..."#`) for inline PTX/CUDA/MSL/GLSL/C++ intrinsics:

```rust
#[doc("Qwen 4 NVFP4 decode GEMV (K=2048) with pre-PDL weight preload")]
#[pdl(wait_after_preload = true, trigger = early_stage(1))]
#[occupancy(min_blocks = 4, max_regs = 64, max_spills = 0, max_smem = 8192)]
kernel qwen4_nvfp4_gemv_k2048 {
    op quant_gemv(
        m = 2048,
        k = 2048,
        weight = nvfp4,
        act = bf16,
        out = bf16,
    );

    schedule {
        threads: 128,
        rows_per_warp: 4,
        tile: (16, 1, 256),
        split_k: 1,
        vec_bytes: 16,
        unroll: 4,
        load: evict_first_l2,
        stages: 2,
        preload: 2,
        reduce: warp,
        mma: none,
    }

    epilogue {
        scale_outer();
        add_residual();
    }
}
```

Custom multi-backend kernels declare typed pointer roles (`weight`, `act`, `out`, `scratch`, `state`, `meta`) for automatic PDL `__restrict__` safety alongside per-backend `intrinsic` blocks:

```rust
#[doc("Group-64 affine 4-bit GEMV")]
#[occupancy(min_blocks = 4, max_spills = 0)]
kernel stdlib_q4_g64_affine_gemv(
    weight w_q4: int4_g64,
    weight scales: f16,
    weight biases: f16,
    act x: f16,
    out out: f16,
    param M: i32,
    param K: i32,
) {
    grid (256, 1, 1);
    smem 0;

    schedule {
        threads: 128,
        rows_per_warp: 2,
        tile: (8, 1, 64),
        split_k: 1,
        vec_bytes: 16,
        unroll: 4,
        load: evict_first_l2,
        stages: 1,
        preload: 0,
        reduce: warp,
        mma: none,
    }

    intrinsic cuda(min_sm = 89, pdl = false) {
        helper r#"__device__ __forceinline__ __half2 q4_u2_to_half2_ptx(uint32_t b) { ... }"#;
        body r#"    // ... "#;
    }

    intrinsic metal {
        body r#"    // ... "#;
    }

    intrinsic vulkan(ext = ["GL_EXT_shader_explicit_arithmetic_types_float16"]) {
        body r#"    // ... "#;
    }

    intrinsic cpu(target = "avx2,fma", includes = ["<immintrin.h>"]) {
        body r#"    // ... "#;
    }
}
```

## Quick Start

```sh
# Build the `laminar` compiler CLI
cargo build --release

# List all registered KernelStdlib programs and target architectures
./target/release/laminar list

# Parse & validate `.lam` files (with exact line:col diagnostics)
./target/release/laminar check stdlib/*.lam
./target/release/laminar check stdlib/blackwell_sm120.lam --arch cuda-sm120a

# Format `.lam` files canonically (or verify formatting in CI)
./target/release/laminar fmt --check stdlib/*.lam
./target/release/laminar fmt --write path/to/kernel.lam

# Emit a stdlib kernel or `.lam` file adapted for Blackwell sm_120a
./target/release/laminar emit qwen4_experts_gate_up_nvfp4_decode --arch cuda-sm120a --adapt --json
./target/release/laminar emit stdlib/qwen4_decode.lam --kernel qwen4_nvfp4_gemv_k2048 --arch cuda-sm120a

# Export the full stdlib as editable `.lam` files (honors LAMINAR_STDLIB_PATH)
./target/release/laminar export-stdlib --out-dir /tmp/laminar_stdlib

# Lower a Hugging Face model directory or config.json into ModelGraph IR + arena plan
./target/release/laminar graph /path/to/model/config.json --backend cuda-sm120 --kv-len 4096

# Autotune, audit (ptxas 0-spill + PDL), and deploy a kernel (stdlib name or `.lam` file) into Siphon's JIT cache
./bin/laminar-opt dsl-eval qwen4_experts_gate_up_nvfp4_decode --arch cuda-sm120a
./bin/laminar-opt dsl-eval path/to/kernel.lam --arch cuda-sm120a
```

## Integrating with `siphon`

`laminar-opt dsl-eval` deploys compiled kernel overrides and `manifest.json` to `~/.cache/siphon/kernels/<arch>/` (or `--out-dir`). Run `siphon` with:

```sh
SIPHON_JIT_CACHE=1 siphon serve /path/to/model
# or with an explicit directory:
SIPHON_JIT_DIR=/path/to/overrides siphon serve /path/to/model
```
