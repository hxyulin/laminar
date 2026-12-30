# Laminar Compiler Architecture & Codegen Guide

Dense map of `laminar-core` and `laminar-runtime` for contributors and AI agents. Read this **before** grepping `crates/laminar-core/src/dsl/`.

---

## 1. End-to-End Compilation Pipeline

```text
.lam source (stdlib/core/*.lam)
  └─ lang/{parser,scalar_parser,typecheck,printer}.rs
       └─ KernelProgram { name, params, body: KernelBody, schedule, pdl, occupancy }
            │
            ├──[Path A: BlockIr — 49 canonical kernels + ALL ScalarKernel ops]
            │     scalar_ir.rs / lower_to_block_ir*.rs (uses block_dsl.rs, scalar_helpers.rs)
            │       └─ BlockKernel -> block_comptime.rs (Pass 0: ComptimeIf/ComptimeFor/fold)
            │           -> block_passes.rs (Passes 1-4 deterministic safety passes)
            │            ├─ emit_block_cuda.rs    (CUDA C++, ~1,030L)
            │            ├─ emit_block_metal.rs   (Metal MSL 3.1 + Metal 4 matmul2d, ~990L)
            │            ├─ emit_block_vulkan.rs  (Vulkan GLSL 4.60, ~1,380L)
            │            ├─ emit_block_l0.rs      (Intel Level Zero OpenCL-C, ~940L)
            │            ├─ emit_block_wgsl.rs    (WebGPU WGSL 1.0, ~840L)
            │            ├─ emit_block_cpu.rs     (CPU C++20 SIMD, ~1,000L)
            │            ├─ emit_block_keel.rs    (Keel SSA IR, ~2,900L)
            │            └─ eval_block_ir.rs      (Slot-indexed CPU f32 + FP64 oracle)
            │
            └──[Path B: Specialized Hardware Emitters — GEMM / MoE / Attention / Scan / Contract]
                  ├─ epilogue_expr.rs (shared composable epilogue AST across Contract & Scan)
                  ├─ lower_metal/parametric_gemm.rs (unified MetalWeightCodec -> MSL 3.1 + Metal 4 GEMM)
                  ├─ lower_moe_{cuda,metal}.rs + moe_ir.rs (MoeQuantDecodeSpec)
                  ├─ lower_tiled_gemm_{cuda,metal}{,_nvfp4}.rs
                  ├─ lower_attention_{cuda,metal}.rs
                  ├─ lower_canonical_vulkan.rs
                  ├─ lower_utility_{cuda,metal}.rs / lower_dflash_{cuda,metal}.rs
                  └─ cpu_rust/ (f32) + reference_eval/ (FP64)
```

### Explicit block launch grids

`BlockKernel.grid_exprs` retains the three dimension expressions from a top-level `grid` clause. An absent clause serializes as before. Set `grid_exprs: None` in Rust struct literals that rely on `launch.default_grid`. The [C++ grid lowerer](../crates/laminar-core/src/dsl/lower_cpu/grid.rs) resolves the expressions against integer ABI parameters. The [standalone execution tests](../crates/laminar-core/tests/block_cpu_launch.rs) compile the resulting C++ without a host dispatcher.

### `BlockIr` Pass 0 + 4-Pass Verifier (`block_comptime.rs`, `block_passes.rs`)
0. **Pass 0 (`block_comptime.rs`)**: `specialize_block_kernel` evaluates `ComptimeIf` / `ComptimeFor` (with hygienic iteration alpha-renaming) and folds compile-time constants before verification & backend emission.
1. Type-level barrier legality (`BlockStmt` vs `LaneStmt` — divergent CTA barriers are syntactically unrepresentable; unspecialized comptime rejected).
2. Deterministic memory-barrier synthesis (`memoryBarrierShared()` / `mem_threadgroup` / `cp.async` waits).
3. Proof-carrying alignment, quantized access, and Tensor-Core / `TileMmaCompute` tail guards. A write to a variable or buffer drops the guards that read it. After a branch or loop, an index keeps only the alignment that holds on every path.
4. Shared-memory epoch & PDL dataflow safety (`SharedAlloc::init_values` cooperative init + barrier, `TileMmaCompute` shared read/write hazard checks, no mutable global reads before `ACQBULK`).

---

## 2. Canonical Cross-Model Stdlib (`stdlib/core/mod.lam` — 120 Kernels)

All model-agnostic ops live in `stdlib/core/*.lam` and are registered in `crates/laminar-core/src/dsl/canonical.rs`:

| Submodule | Kernels | Lowering Path |
| :--- | ---: | :--- |
| `activation.lam` | 4 | Pure `.lam` `ScalarKernel` (`swiglu`, `relu2`, `clipped_swiglu`, `situ`) |
| `norm.lam` | 3 | Pure `.lam` `ScalarKernel` (`rmsnorm`, `post_norm_add_rmsnorm`, `layernorm`) |
| `residual.lam` | 8 | `add_inplace`, `add_bias` (`ScalarKernel`); `mhc_*`, `attn_res_mix`, `gated_stream_inject` (`BlockIr`) |
| `spatial.lam` | 5 | Pure `.lam` `ScalarKernel` (`conv2d`, `dwconv2d`, `maxpool2d`, `bilinear_resize_add`, `softmax2d_spatial`) |
| `rope.lam` | 6 | `BlockIr` (QK-norm + RoPE + BF16/NVFP4 KV append, partial interleaved RoPE) |
| `sampling.lam` | 7 | `BlockIr` (`argmax`, `dflash_{conv_apply,pack_taps,selector_score,topk_vocab}`) + `topk_f32_i32` / `sample_topkp_verify` |
| `quant.lam` | 9 | `BlockIr` (`quant_act_{nvfp4,fp8_e4m3}`, `quant_pack_nvfp4_b16`, `fwht256_{bf16_to_f32,bf16}`) + AbsVQ GPU encoders |
| `ssm.lam` | 5 | `BlockIr` (`conv1d_short`, `delta_rule_step`) + Mamba-2 (`conv1d_silu`, `ssd_scan`, `rmsnorm_gated`) |
| `attention.lam` | 12 | `BlockIr` (`gqa_attn_sink`, `sparse_kv_attn_sink_{bf16,nvfp4}`, `indexer_score`, `splitk_reduce`) + GQA/SplitK/DFlash |
| `linear.lam` | 25 | `BlockIr` (`embed_nvfp4`, `gemm_bf16_small_n`, `gemm_fp8_b32_ue8m0_bf16`) + NVFP4/FP8/INT8/BF16 GEMV/GEMM *(note: CUDA BF16 `GemmFp8B32Ue8m0` uses an intentional fast-path in `lower_utility_cuda.rs`)* |
| `moe.lam` | 66 | Scalar and block kernels for routing and expert operations, plus regular and CSR descriptors including QTIP V2 and T16 CSR |

> **Model-specific `.lam` files** (`stdlib/qwen4_*.lam`, `stdlib/mistral5.lam`, `cuda_modules/*.cu`) hold only model-specific ops that do not share a canonical ABI (e.g., `mistral5.lam` defines 38 Mistral 5-specific kernels while `MISTRAL5_KERNEL_NAMES` pulls 8 shared MoE/FWHT kernels directly from `stdlib/core/{moe,quant}.lam`). **Never** add new generic ops there; put all new ops in `stdlib/core/*.lam`.

---

## 3. `block_dsl.rs` Quick Reference (Exact API Names)

Import from `crate::dsl::block_dsl::*` when writing `BlockIr` builders in Rust:
- **Operators on `BlockExpr` / `&BlockExpr`**: `+`, `-`, `*`, `/`, `%`, `&`, `|`, `^`, `<<`, `>>`, unary `-`, `!`.
- **Literals & vars**: `var("x")`, `f32_lit(1.0)`, `u32_lit(0)`, `i32_lit(0)`, `u64_lit(0)`, `bool_lit(false)`, `tid_x()`, `bid_x()`, `bdim_x()`, `gdim_x()`. *(There is NO `BlockExpr::LitBool` or `BlockExpr::LitI32` — use `BlockExpr::BoolLit` / `bool_lit` and `i32_lit`.)*
- **Math & casts**: `.abs()`, `.sqrt()`, `.rsqrt()`, `.exp()`, `.log()`, `.tanh()`, `.sigmoid()`, `.silu()`, `.floor()`, `.ceil()`, `.round_even()`, `.sin()`, `.cos()`, `.max(b)`, `.min(b)`, `.clamp(lo, hi)`, `.pow(e)`, `.bf16_to_f32()`, `.f32_to_bf16()`, `.f16_to_f32()`, `.f32_to_f16()`, `.e4m3_to_f32()`, `.f32_to_e4m3()`, `.e2m1_to_f32()`, `.f32_to_e2m1()`, `.ue8m0_to_f32()`, `.to_u64()`, `.to_u32()`, `.to_i32()`, `.to_f32()`, `.to_u8()`, `.to_u16()`.
- **Comparisons / select**: `.eq_val(b)`, `.ne_val(b)`, `.lt(b)`, `.le(b)`, `.gt(b)`, `.ge(b)`, `.and(b)`, `.or(b)`, `fma(a, b, c)`, `select(cond, t, e)`.
- **Memory & statements**: `load_bf16(buf, idx)` (promotes to `f32`), `load_bf16_raw`, `load_f16`, `load_f32`, `load_u32`, `load_i32`, `load_u8`, `load_shared_f32`, `let_f32`, `let_u32`, `let_i32`, `let_u64`, `let_bool`, `l_for_u32`, `l_store_shared_f32`, `warp_reduce_sum`, `warp_reduce_max`, `warp_shfl_xor`.
- **Phase 3 `comptime`, LUTs, and Tile MMA**: `shared_lut_f16`, `shared_lut_f32`, `comptime_if`, `comptime_for`, `l_comptime_if`, `l_comptime_for`, `tile_mma_shared` (lowers natively to Apple10 Metal 4 `mpp::tensor_ops::matmul2d` + MSL 3.1/CUDA/Vulkan/L0/WGSL/CPU cooperative tiled FMA).
- **Kernel combinators**: `elementwise_1d(name, abi, launch, count_param, |idx| ...)`, `row_reduce_1d(...)`, `grid_stride_for(...)`, `mk_kernel(name, abi, launch, shared_allocs, body)`.
- **`LaunchGeometry` fields**: `block_dim: [u32; 3]`, `grid_expr: GridExpr` *(there is NO `.grid_dim` field!)*.
- **Formatting helper**: `crate::lang::format_lam` *(there is NO `format_program`)*.

---

## 4. `MoeWeightEnc` & Quantized ABI Layout Table (Read Before Touching MoE!)

Defined in `crates/laminar-core/src/dsl/moe_ir.rs` (`MoeQuantDecodeSpec`):

| `MoeWeightEnc` | `.lam` Keyword | Code ABI | Chunk Layout (`256` weights) | Codebook LUT | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `AbsVq4d256` | `absvq_4d256` | `u8` | `96 B` (`64 B` idx + `32 B` signs) | `256 × 4` u8 (`1 KiB`) | `3.0625 bpw` (`g256`), canonical |
| `AbsVq4096` | `absvq_4096` | `u8` | `80 B` (packed 12-bit idx + `32 B` signs) | `4096 × 8` u8 (`32 KiB`) | `2.5625 bpw` (`g256`), canonical |
| `AbsVq8d256` | `absvq_8d256` | `u8` | `64 B` (`32 × [idx_u8, sgn_u8]`) | `256 × 8` u8 (`2 KiB`) | `2.0625 bpw` (`g256`), BF16 SMEM pre-expand |
| `AbsVq8d16` | `absvq_8d16` | `u8` | `48 B` (`16 B` nibbles + `32 B` signs) | `16 × 8` u8 (`128 B`) | `1.5625 bpw` (`g256`), BF16 SMEM pre-expand |
| `QtipV2K3`–`QtipV2K7` | `qtip_v2_k3`–`qtip_v2_k7` | `u8` | `16 × K` bytes, 128 circular pairs | 256 fixed FP16 values | Six history bits before each pair |
| `T16K2`–`T16K8` | `t16_k2`–`t16_k8` | `u8` | `16 × K` bytes, 128 circular pairs | none | Ten-bit states advance by alternating floor and ceiling halves of K |
| `Mxfp4` | `mxfp4` | `u8` | E2M1 + UE8M0 block-32 scales | none | OCP MXFP4 (`4.25 bpw`) |
| `Nvfp4` / `Nvfp4Pe` | `nvfp4` / `nvfp4_pe` | `u8` | E2M1 + FP8 E4M3 block-16 + F32 `scale2` | none | `Nvfp4Pe` = per-expert `w_gs2[E]` |

The [Vulkan trellis decoder](../crates/laminar-core/src/dsl/lower_canonical_vulkan/trellis.rs) shares the AbsVQ CSR rotation and reduction loops. It reads FP16 group scales and wraps bit windows within each 256-weight chunk. The codebook binding stays in the ABI. QTIP uses a table embedded in the shader and T16 computes weights arithmetically.

---

## 5. Cargo Feature Matrix (100% Additive)

### `laminar-core` (`crates/laminar-core/Cargo.toml`)
- **Backends**: `backend-cuda`, `backend-rocm`, `backend-metal`, `backend-vulkan`, `backend-cpu-cpp`, `backend-level-zero`, `backend-keel`, `backend-wgsl`, `backend-webgl` (`all-backends` bundles all nine). Disabling a backend makes `emit_<backend>` return a clean `Err(...)` instead of breaking compilation.
- **Subsystems**: `graph` (`graph/`, `cost_model`, `checkpoint`, `nn`, `tensor`), `reference-eval` (`reference_eval/`).
- **Always compiled** (zero-cycle core): `dtype.rs`, `dsl/scalar_codec.rs`, `dsl/block_ir.rs`, `dsl/scalar_ir.rs`, `dsl/eval_block_ir.rs`, `lang/`.
- **`default`**: `["all-backends", "graph", "reference-eval"]`.
- Run `cargo test -p laminar-core --no-default-features` to exercise the parser, host compiler and evaluator without source emitters. The multi-backend suites require their respective emitters. The `gpt2` example requires `graph`.
- **Siphon minimal builds**: `siphon-runtime` uses `default-features = false` with **only** `backend-metal` (macOS) or `backend-cuda` (Linux) + opt-in `vulkan`; `siphon-cli` adds `graph`.

### `laminar-runtime` (`crates/laminar-runtime/Cargo.toml`)
- Features forward 1-to-1: `autotune`, `graph`, `verify` (`laminar-core/reference-eval`), `vulkan` (`ash` + `backend-vulkan`), `level-zero`, `vision-cpu`. The default `keel` feature selects the [native JIT](../crates/laminar-keel/src/host.rs) for host CPU kernels and [sequential programs](design/heterogeneous-laminar/compiler.md#native-execution) on Apple Silicon macOS and x86-64 Linux. The default build needs the pinned Keel Git revision. The `standard` feature groups the other default runtime capabilities. The [host execution guide](design/heterogeneous-laminar/delivery.md#native-cpu-execution) covers interpreter builds and CPU selection. Test the separate adapter with `cargo test --manifest-path crates/laminar-keel/Cargo.toml`.

---

## 6. Verification Architecture & Backend Gotchas
- **Tiered static + differential verification**:
  - `lowered_verifier.rs` (`< 50 ms` local static gate): checks uniform barriers, CUDA `cp.async` waits/alignment, Metal `matmul2d` tails / `16384.0h` overflow, Vulkan `memoryBarrierShared()` pairing, CPU UB patterns, **backend reserved-keyword declarations** (CUDA/Metal/Vulkan), **1-to-1 `verify_emitted_abi(program, emitted)`** across all canonical `BlockIr` kernels, and **deterministic codegen stability** (`moe.lam` + `linear.lam` SHA-256 hashes).
  - `codec_proofs.rs` (`< 50 ms`): exhaustive bit-pattern proofs across all `65,536` FP4 E2M1 packs, `4,096` `(E2M1, E4M3)` pairs, `256` FP8 E4M3 codes, `65,536` BF16/FP16 codes, `512` signed `AbsVq` `u8 / 64.0` BF16 0-ULP + `^ 0x8000` sign-toggle patterns (plus `256` 8-lane packed `absvq_sign_bf16u4` masks), and SWA ring-buffer geometries.
  - `crates/laminar-runtime/tests/codegen_fuzzer_tests.rs`: seeded `SplitMix64` differential fuzzer generating 60 valid `.lam` `ScalarKernel` programs (`map`, 1-pass & 2-pass `reduce_rows`, bounded `for` + `let mut` + `if/else if/else`, `u32`/`i32` bitwise ops, `bf16`/`f16`/`f32`, edge shapes, tricky keyword parameter names) verified across parse/format idempotence, `BlockIr` 4-pass checks, `verify_emitted_kernel` + `verify_emitted_abi`, `eval_block_ir(F64)` vs `F32`, combined-library live Metal 4 / CUDA GPU execution, and Vulkan `glslc` + `spirv-val`.
  - Fast CLI filtering & caching: `laminar verify --kernel <pattern>` compiles and runs only matching kernels; `laminar audit` supports `--kernel <pattern>`, `--jobs <N>` parallel worker pool, and content-addressed persistent caching (`~/.cache/laminar/audit_cache/`, bypassable with `--no-cache`).
- **Backend keyword escaping**: `emit_block_vulkan.rs` (`glsl_safe_ident`), `emit_block_metal.rs` (`metal_safe_ident`), and `emit_block_cuda.rs` (`cuda_safe_ident`) automatically escape backend-reserved keywords (`input`, `output`, `filter`, `common`, `half`, `device`, `threadgroup`, `texture`, `threadIdx`, etc.).
- **CUDA `0B` spills**: Test BOTH `sm_120a` AND `sm_89` with `nvcc --cubin -O3 -Xptxas=-v` (`0B` stack, `0B` spill stores/loads). Prototype non-trivial CUDA kernels in `/tmp/laminar_proto_*.cu` on Talos first (~3 s/tweak).
- **Dynamic test invariants**: Never add hardcoded kernel/contract count assertions (`assert_eq!(len, 120)`); assert set equality (`verified_set == expected`) and `passed_count == total && failed_count == 0`.
