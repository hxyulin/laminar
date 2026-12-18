# Machine-Specific Recipes & Schedule Overrides

Laminar separates **portable kernel intent** (`.lam` op + math + epilogue) from **machine-specific schedule tuning** (`RecipeSet`), so a single `.lam` kernel source can deploy empirically tuned tiles, MMA instructions, pipeline depths, and load policies across NVIDIA Turing (`sm_75`), Ampere (`sm_80`/`sm_86`), Ada (`sm_89`), Hopper (`sm_90a`), Blackwell (`sm_120a`), Apple Silicon Metal (M1–M5), AMD RDNA3/4 Vulkan, and Intel Iris Xe (Vulkan / Level Zero) — while allowing local machine overrides in plain JSON without touching kernel code.

Implementation: [`crates/laminar-core/src/recipes.rs`](../crates/laminar-core/src/recipes.rs)

---

## Quick Usage

### 1. Inspect Built-in Hardware Recipes

```sh
# List all built-in recipes across all architectures
laminar recipes

# Filter to a specific hardware preset (e.g., rtx3090, titan-rtx, h100-sxm, metal-m5-max, rx7900xtx)
laminar recipes --target rtx3090

# Dump JSON as a starter template for custom overrides
laminar recipes --target rtx3090 --json > my_rtx3090_recipes.json
```

### 2. Apply Recipes & Custom Overrides in `emit` or `build`

```sh
# Use built-in hardware recipes for a target preset
laminar build kernels.lam --arch cuda-sm86 --target rtx3090 --out-dir dist/rtx3090

# Layer one or more local JSON override files on top of built-in recipes
laminar emit kernels.lam --kernel proj_f16 --arch cuda-sm86 \
  --target rtx3090 \
  --recipe my_rtx3090_recipes.json
```

### 3. Rust API

```rust
use laminar_core::{KernelProgram, RecipeSet, TargetSpec};
use std::path::Path;

let target = TargetSpec::from_preset("rtx3090").unwrap();
let recipes = RecipeSet::builtin()
    .with_overrides(RecipeSet::from_file(Path::new("my_rtx3090_recipes.json"))?);

let mut prog = KernelProgram::from_lam(source)?;
if let Some(applied_id) = recipes.apply_to_program(&target, &mut prog) {
    println!("applied recipe {applied_id} for {}", target.id);
}
let emitted = prog.emit(target.arch)?;
```

---

## Override JSON Schema

User override files are standard JSON (`schema_version: 1`) matching `(target_id, arch, kernel_name, op, weight_enc, shape)` to partial `schedule` fields:

```json
{
  "schema_version": 1,
  "recipes": [
    {
      "id": "local-rtx3090-f16-fast-accum",
      "priority": 100,
      "match": {
        "target_id": "rtx3090",
        "op": "tiled_gemm",
        "weight_enc": "f16",
        "shape": { "m_min": 512 }
      },
      "schedule": {
        "block_threads": 256,
        "tile_m": 128,
        "tile_n": 128,
        "tile_k": 64,
        "load_policy": "cp_async",
        "stages": 3,
        "mma": "cuda_m16n8k16_f16_accum",
        "min_blocks_per_sm": 1
      },
      "notes": "2x GeForce F16 accum on RTX 3090 (127.3 TF/s = 172% cuBLASLt)"
    },
    {
      "id": "local-titan-rtx-qkv-override",
      "match": {
        "target_id": "titan-rtx",
        "kernel_name": "qkv_*",
        "op": "tiled_gemm"
      },
      "schedule": {
        "tile_m": 128,
        "tile_n": 128,
        "tile_k": 32,
        "load_policy": "cached_ca",
        "stages": 2,
        "mma": "cuda_m16n8k8_f16"
      }
    }
  ]
}
```

### Matching & Precedence Rules

Every matching entry is scored by explicit `priority` plus predicate specificity, and the highest-scoring entry wins:

1. **Explicit `priority`** (`priority × 10_000`) — user recipes passed via `--recipe` / `with_overrides()` default to `priority = 100` (built-ins use `10–15`), so user overrides always win unless lowered explicitly.
2. **`target_id`** (`+1_000`) — exact hardware preset match (e.g., `"rtx3090"`, `"titan-rtx"`, `"h100-sxm"`).
3. **`kernel_name`** (`+500`) — exact symbol name or `*`-suffix prefix match (e.g., `"qkv_*"`).
4. **`shape`** (`+200`) — inclusive `[m_min..m_max, n_min..n_max, k_min..k_max]` bucket.
5. **`weight_enc`** (`+100`) — primary encoding (`f16`, `bf16`, `fp8_e4m3`, `int8`, `int4_g32`, `nvfp4`, …).
6. **`op`** (`+50`) — operation kind (`tiled_gemm`, `quant_gemv`, `swiglu_fused`, `attention_decode`, `attention_prefill`, `rms_norm`, `moe_combine`).
7. **`arch`** (`+25`) — ISA family (`cuda-sm75`, `cuda-sm80`, `cuda-sm86`, `cuda-sm89`, `cuda-sm90a`, `cuda-sm120a`, `metal`, `vulkan`).

After applying the winning `ScheduleOverride`, Laminar runs `adapt_for_arch()` so unsupported ISA features (such as `cp.async` on `sm_75` or `wgmma` on `sm_86`) can never slip into emitted code.

---

## Built-in Target Presets (28)

| Family | Presets (`laminar targets`) | Built-in Highlight |
| :--- | :--- | :--- |
| **NVIDIA Turing (`sm_75`)** | `rtx2080ti`, `titan-rtx` | `ldmatrix` + `m16n8k8` / `m8n8k16` GEMM, `streaming_cs` + FP16 magic-bias `q4g32` GEMV |
| **NVIDIA Ampere (`sm_80`/`sm_86`)** | `a100-80gb`, `a100-40gb`, `rtx3090` | 3-stage `cp.async` `128×128×64` + small-M `64×64×64`, 2× F16-accum & full-rate INT8 TC |
| **NVIDIA Ada (`sm_89`)** | `rtx4090`, `rtx4090-48gb` | 2× GeForce FP8-F16 accum (`518 TF/s`), `64×64` small-M tiles, `kGroupM = 8` |
| **NVIDIA Hopper (`sm_90a`)** | `h100-sxm`, `h200-sxm` | 1-barrier 4-stage `128×256` & `128×128` WGMMA (BF16/F16/FP8/INT8) + `64×64` small-M |
| **NVIDIA Blackwell (`sm_120a`)** | `rtx5090`, `rtx-pro-6000`, `rtx-pro-6000-maxq`, `dgx-spark` | Native `mxf4nvf4` (`802 TF/s`), `mxf8f6f4`, PDL, 2× FP8-F16, `64×64` small-M |
| **Apple Silicon (`metal`)** | `metal-m5-max`, `metal-m4-max`, `metal-m3-max`, `metal-m2-ultra`, `metal-m1-max`, `m3-max`, `m4-max`, `m2-ultra` | Auto Metal 4 MPP Neural Accelerators on M5 (`63.6 TF/s` = `98.5%` MPS) + Metal 3 `simdgroup_matrix` fallback |
| **AMD RDNA3/4 (`vulkan`)** | `rx7900xtx`, `rx9070xt`, `vulkan-generic` | Bank-padded LDS-staged `64×64×32` `GL_KHR_cooperative_matrix` (`C = A @ B^T`) |
| **Intel Iris Xe (`vulkan` / `level-zero`)** | `nuc-iris-xe`, `nuc-iris-xe-1ch`, `vulkan-intel` | Zero-copy unified-memory SIMD16 `fsv16` vision kernels (`0.555 ms` `PatchKeypointNet K=4` via Level Zero; `0.651 ms` w/ `BgrToNv12` + `Warp`) |
| **CPU SIMD** | `cpu-avx512`, `cpu-neon` | AVX-512 / AVX2 / NEON C++20 lowering |
