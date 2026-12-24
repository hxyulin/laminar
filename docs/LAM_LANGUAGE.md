# Laminar `.lam` Language & CLI Reference

Dense specification of the `.lam` kernel DSL, graph IR, and `laminar` CLI. Prefer reading this before grepping `crates/laminar-core/src/lang/`.

---

## 1. Two Kernel Styles (Prefer Style 1 Whenever Possible)

### Style 1 — Inline `ScalarKernel` (`map` / `reduce_rows`) — **Zero Rust Codegen**
Automatically derives `KernelAbi` from parameters, lowers to `BlockIr` (passes 1–4), and compiles to **CUDA, Metal, Vulkan GLSL 4.60, Keel JIT, Level Zero OpenCL-C, CPU C++20 SIMD, `RustCpu` (`f32`), and automatic `FP64` parity oracle**.

**1D Elementwise / Spatial `map`** (supports `let`, `let mut`, `for`, `if / else if / else`, and arbitrary `ScalarBound::Expr` bounds like `0..rows * cols`):
```lam
kernel custom_geglu_bf16(
    act gate: bf16,
    act up: bf16,
    out y: bf16,
    param n_elems: u32,
) {
    map idx in 0..n_elems {
        let g = gate[idx];
        let u = up[idx];
        y[idx] = gelu(g) * u;
    }
}
```
Bounded inner loops (`for k in 0..bound`) and `let mut` accumulators work inside `map` (used by `stdlib/core/spatial.lam` for `conv2d`, `dwconv2d`, `maxpool2d`, `bilinear_resize_add`):
```lam
map idx in 0..total_out {
    let mut acc = 0.0;
    for k in 0..k_len {
        acc = acc + a[idx * k_len + k] * b[k];
    }
    y[idx] = acc;
}
```

**2D / 3D Grouped Row-Wise `reduce_rows`** (supports zero-, single-, or multi-pass CTA or warp reductions, pure per-column `let mut` / `for` / `if` preludes before reductions, `once { ... }` single-leader blocks, `grid_rows` / `grid_groups` launch-grid bounds, and `schedule { reduce: warp }`):
```lam
kernel custom_softmax_f32(
    act x: f32,
    out y: f32,
    param rows: u32,
    param cols: u32,
) {
    reduce_rows r in 0..rows, c in 0..cols {
        let v = x[r, c];
        let m = max(v);
        let e = exp(v - m);
        let s = sum(e);
        y[r, c] = e / s;
    }
}
```
Grouped 2D grid form (`reduce_rows g in 0..G, r in 0..R, c in 0..C`, mapping `g` to `blockIdx.y` and `r` to `blockIdx.x`, or `grid_groups` / `grid_rows` for launch-grid dimensions) and single-leader writes (`once { ... }` executes on `tid_x == 0` in `reduce: block` mode or `lane == 0` in `reduce: warp` mode):
```lam
reduce_rows g in 0..num_tokens, r in 0..n_heads, c in 0..head_dim {
    let v = x[g * n_heads * head_dim + r * head_dim + c];
    let amax = max(abs(v));
    let sc = max(amax * 2.232143e-3, 1e-12);
    q[(start_pos + g) * n_heads * head_dim + r * head_dim + c] = v / sc;
    once {
        scales[(start_pos + g) * n_heads + r] = sc;
    }
}
schedule {
    threads: 32,
    reduce: warp,
}
```

#### Parameter Roles & Types
| Role | Meaning | Mutability |
| :--- | :--- | :--- |
| `act` / `weight` | Read-only global buffer (`*const T`) | Immutable (PDL-safe) |
| `meta` | Read-only metadata / index buffer (`*const T`, e.g. `meta token_ids: u32`) | Immutable (PDL-safe) |
| `out` / `state` | Read-write global buffer (`*mut T`) | Mutable |
| `param` | Scalar launch argument passed by value | Scalar (`u32`, `i32`, `u64`, `i64`, `f32`, `f64`) |

Element types: `bf16`, `f16`, `f32`, `f64`, `i8`, `u8`, `i16`, `u16`, `i32`, `u32`, `i64`, `u64`, `fp8_e4m3`, `nvfp4`, `mxfp8`, `int4_g64`, `int4_g32`.

#### Automatic Type Promotion in `ScalarKernel`
- Loading from `bf16`, `f16`, or `fp8_e4m3` buffers automatically promotes to `f32` (`bf16_to_f32` / `f16_to_f32` / `e4m3_to_f32`).
- Storing an `f32` expression into a `bf16`, `f16`, or `fp8_e4m3` buffer automatically narrows (`f32_to_bf16` / `f32_to_f16` / `f32_to_e4m3`).
- Mixing integer types (`u32`/`i32`/`u64`/`i64`) with `f32` (e.g. `sum(xv * xv) / dim`) promotes integers to `f32`.
- Indexing: `buf[i]` (1D) and `buf[r, c]` (2D row-major `r * cols + c` inside `reduce_rows`).

#### Built-In Functions & Operators in `ScalarKernel`
- **Arithmetic / Bitwise / Compare / Logic**: `+`, `-`, `*`, `/`, `%`, `&`, `|`, `^`, `<<`, `>>`, unary `-`, `!`, `==`, `!=`, `<`, `<=`, `>`, `>=`, `&&`, `||`.
  - Precedence (lowest to highest, Rust-style): `||` < `&&` < comparisons (`== != < <= > >=`) < `|` < `^` < `&` < shifts (`<< >>`) < `+ -` < `* / %` < unary (`- !`).
  - Bitwise & shift operators require integer operands; `>>` is logical on unsigned (`u32`/`u64`) and arithmetic on signed (`i32`/`i64`).
- **Unary math**: `silu(x)`, `sigmoid(x)`, `gelu(x)`, `relu(x)`, `relu2(x)`, `erf(x)`, `sign(x)`, `exp(x)`, `log(x)`, `sqrt(x)`, `rsqrt(x)`, `abs(x)`, `tanh(x)`, `floor(x)`, `ceil(x)`, `sin(x)`, `cos(x)`.
- **Explicit FP rounding**: `round_to(bf16, x)` (`f32 -> bf16 -> f32`) and `round_to(f16, x)` (`f32 -> f16 -> f32`).
- **Binary / Ternary math**: `max(a, b)`, `min(a, b)`, `pow(a, b)`, `clamp(x, lo, hi)`, `fma(a, b, c)`, `select(cond, a, b)`.
- **Casts**: `f32(x)`, `u32(x)`, `i32(x)`, `u64(x)`, `i64(x)`.
- **Bounds**: `0..N` supports integer literals, `param` names, `grid_rows` (`gridDim.x`), `grid_groups` (`gridDim.y`), and general integer expressions (`ScalarBound::Expr`, e.g. `0..rows * cols`).
- **CTA / Warp Row Reductions** (valid inside `reduce_rows`, NOT inside `for`/`if`): `sum(expr)`, `max(expr)`, `min(expr)`, `mean(expr)`.
- **Single-leader block**: `once { ... }` inside `reduce_rows` runs scalar epilogue stores once per row (cannot be nested inside `if`, `for`, or another `once`).
- **Minimal `schedule { ... }`**: optional on `ScalarKernel`; supports `threads`, `tile`, `unroll`, `vec_bytes`, and `reduce: block | warp`.
- **Validation**: assigning to immutable `let` bindings, placing CTA reductions inside `for`/`if`, or referencing a `reduce_rows` column binding across a pass that mutates its source buffer is rejected at parse/lower time.

---

### Style 2 — Hardware-Scheduled Descriptors (Tensor Core GEMM, MoE, FlashAttention, Scan)
Used for kernels requiring explicit SMEM tiling, `mma.sync`, CSR routing, FWHT, or pipelined `uint4` loads (`stdlib/core/{linear,moe,attention,rope,quant,sampling,ssm}.lam`):
- `moe_desc(...)`, `tiled_gemm(...)`, `attention_desc(...)`, `utility_desc(...)`, `scan ...(...)`, `dflash_desc(...)`, `contract ...(...)`.
- Optional attributes: `#[doc("...")]`, `#[occupancy(min_blocks = N, max_spills = 0)]`, `#[pdl(enabled = true, wait_after_preload = true, trigger = early_stage(0))]`.
- Optional `schedule { threads: 256, tile: (1, 1, 256), unroll: 4, reduce: block, ... }`.
- Legacy `op ...;` form is still parsed for older `stdlib/qwen4_*.lam` files.

### Generics, `comptime`, & CTA `block { ... }` Kernels
Style 1 (`ScalarKernel`), Style 2 (hardware descriptors), and **Style 3 (`block { ... }` CTA-level `BlockKernel`)** all support generic dtype and `comptime` value parameters monomorphized before `BlockIr` lowering (zero runtime overhead; full 4-pass `BlockIr` verifier + FP64 oracle coverage on every instantiation; lossless `laminar fmt` round-tripping):

- **Generic kernel templates**: `kernel name<In: dtype, Out: dtype = In, comptime K: u32 = 4, comptime IsCsr: bool = false, comptime W: ident, comptime S: str>(...) { ... }` (distinguished from concrete `<N: dim = 1>` kernels by the presence of `: dtype` or `comptime` params).
- **CTA `block { ... }` syntax (`KernelBody::BlockKernel`)**: write shared-memory / tensor-core kernels directly in `.lam` with zero Rust code — supports `shared`, `local`, `if_uniform`, `for_uniform`, `lane_if`, `lane_for`, `sync`, `block_reduce_{sum,max,min}`, `warp_reduce_*`, `atomic_add`, `dot4_i8`, `quant_read`, `mma_tile`, register-resident `frag<elem, M, N>` (`frag_zero`, `mma_accum`, `frag_store`), and XOR-swizzled `copy_tile(..., swizzle = xor(bits, base, shift))`.
- **Target-arch `comptime if` inside `block { ... }`**: `comptime if arch == "cuda_sm120a" { ... } else comptime if backend == "rocm" { ... } else { ... }` is preserved through frontend monomorphization and evaluated in Pass 0 (`block_comptime.rs`) per target architecture.
- **Explicit exports**: `export name<bf16, f32> as my_kernel;` or interpolated string names `export name<T> as "laminar_swiglu_{T}";` (with optional `#[doc("...")]` override).
- **Top-level `for comptime` & `comptime if`**: supports ranges (`2..=8`, `0..4`), lists (`[bf16, f16, f32]`), and tuple lists (`for comptime (W, Slug) in [(absvq_4d256, "absvq4d256"), ...] { ... }`).
- **Template body metaprogramming**: `comptime if <cond> { ... } else { ... }` (dead-branch elimination in parameter lists, descriptor fields, and statements), `comptime for i in 0..N { ... }` (static unrolling), `comptime(expr)`, `ident("prefix_{K}")` (identifier synthesis), and `{expr}` interpolation in template strings/docs (`{{`/`}}` escape literal braces).

### `.lam` v2 Language Features (Inline Functions, First-Class `codec`, Higher-Order Epilogues, `SharedTile` / `TileView`)
All `.lam` v2 constructs evaluate in Pass 0 / the frontend before `BlockIr` verification — zero device call stack, zero spills, lossless `laminar fmt --check` round-tripping, and 100% backward compatibility with existing `.lam` files:

- **Inline Functions (`comptime fn`, `fn`, `uniform fn`)**:
  - `comptime fn cdiv(a: u32, b: u32) -> u32 { (a + b - 1u) / b }`: pure fuel-bounded compile-time evaluator usable in `shared`/`local`/`SharedTile` dimensions, `schedule`, `comptime if`/`for`, `export`, and expressions (automatically inlined if passed runtime arguments like `0u..cdiv(k, BK)`).
  - `fn ep_relu2(x: f32) -> f32 { let r: f32 = max(x, 0.0); r * r }`: pure lane/expression helper inlined with hygienic alpha-renaming into both `block { ... }` and `map` / `reduce_rows` (supports `if cond { a } else { b }` expressions, `&global<T>`, `&shared<T>`, and `&mut T`). CTA-collective statements (`sync`, `block_reduce_*`, etc.) are rejected inside plain `fn`.
  - `uniform fn stage_and_sum(src: &global<f32>, smem: &mut shared<f32>, n: u32) -> f32 { ... }`: CTA-level inline helper allowed to contain `sync`, `block_reduce_*`, `for_uniform`, `if_uniform`, `copy_tile`, `mma_accum`; statically rejected if called inside `lane_if` / `lane_for` / plain `fn` / `map` / `reduce_rows`.
- **First-Class `codec` Declarations & `W: Codec` Generic Parameters** (`stdlib/core/codecs.lam` defines `Bf16Codec`, `Fp8B128Codec`, `Int4G128Codec`):
  ```lam
  codec Int4G128Codec {
      storage: u32,
      group_size: 128,
      elems_per_word: 8,
      companions: (
          weight scales: bf16,
      ),
      fn decode_elem(w: &global<u32>, scales: &global<bf16>, row: u32, k: u32, k_stride: u32) -> f32 { ... }
  }
  ```
  Monomorphizing `weight w: W` automatically expands `w` into `weight w: <W::storage>` plus every companion parameter (`w_<name>: <dtype>`), resolves `W::storage` / `W::group_size` / `W::elems_per_word` / `W::num_companions`, and automatically threads `w`'s synthesized companions into `W::decode_*(w, ...)` calls.
- **Higher-Order Compile-Time Epilogues (`comptime Ep: fn(...) -> ...`)**:
  `kernel gemm_v2<W: Codec, comptime Ep: fn(f32) -> f32 = ep_identity>(...)` validates arity, parameter/return types, and uniformity legality at monomorphization time, then inlines `Ep(...)` with zero overhead (`stdlib/core/codecs.lam` provides `ep_identity`, `ep_silu`, `ep_relu2`, `ep_clipped_swiglu`).
- **Typed `SharedTile` & `TileView` Sugar in `block { ... }`**:
  ```lam
  shared smem_a: SharedTile<bf16, BM, BK, swizzle = xor(3, 0, 3)>;
  let mut acc: Frag<f32, 16, 16> = frag_zero();
  let g_a = TileView::from_global(a, rows = m, cols = k, stride = k);
  copy_tile(smem_a, g_a.subtile(0u, ko * BK, BM, BK), stages = 3);
  sync(cta, shared);
  mma_accum(acc, smem_a, smem_b);
  frag_store(acc, g_c.subtile(0u, 0u, 16, 16));
  ```
  Desugars directly to `SharedAlloc`, `CopyTileOp`, `FragZero`, `MmaAccumOp`, and `FragStoreOp` while remaining 100% compatible with `shared name: [T; N];` and explicit `copy_tile<...>` / `mma_accum<...>` syntax.

### Modules & Imports
`stdlib/core/mod.lam` composes submodules via `mod codecs; mod activation; mod attention; ...; mod spatial; mod ssm;`. Cross-file `import "codecs.lam";` makes imported `fn` / `comptime fn` / `uniform fn` / `codec` items visible to the importing file.

---

## 2. Typed SSA Graph IR (`graph`)
Used in `stdlib/graphs.lam` for whole-model fusion & static VRAM arena planning. Symbolic dimension parameters (`<B: dim = 1, H: dim = 4096, ...>`) stay explicit on every `graph` header (no implicit dims or silent broadcasting), while supporting:
- **Module-level & graph-local `type` aliases**: `type Act<B, D> = Tensor<[B, D], bf16>;`, `type W<M, K> = weight Tensor<[M, K], nvfp4>;`, or graph-local `type Act = Tensor<[B, H], bf16>;`.
- **Local `let` type inference**: `let h0 = rms_norm(x, attn_norm_w, ...);` infers exact shape & dtype statically; optional `: Tensor<...>` or `: Alias<...>` acts as a checked inline assertion.
- **Binary operator sugar**: `let out = x + residual;` (`add(x, residual)`) and `let prod = a * b;` (`mul(a, b)`).

```lam
type Act<B, D> = Tensor<[B, D], bf16>;
type NormW<H> = weight Tensor<[H], bf16>;
type Int4W<M, K> = weight Tensor<[M, K], int4_g64>;

graph llama3_decode_layer<B: dim = 1, H: dim = 4096, KV: dim = 1024, I: dim = 14336, L: dim = 4096>(
    x: Act<B, H>,
    attn_norm_w: NormW<H>,
    q_w: Int4W<H, H>,
    kv_cache: state Tensor<[B, 2, L, KV], f16>,
) -> Act<B, H> {
    let h0 = rms_norm(x, attn_norm_w, eps = 1e-5, one_plus_weight = false);
    let q: Act<B, H> = linear(h0, q_w);
    let out = x + q;
    return out;
}
```
Builtin graph ops: `rms_norm`, `linear`, `add` (`+`), `mul` (`*`), `silu_mul`, `rope`, `sdpa`, `conv1d`, `gdn_recurrent`, `moe_route`, `moe_experts`.

---

## 3. `laminar` CLI Cheatsheet (Verified Subcommands)

| Command | Purpose |
| :--- | :--- |
| `laminar check <files...>` | Parse & validate `.lam` files with `line:col` diagnostics |
| `laminar fmt [--check\|--write] <files...>` | Canonical idempotent `.lam` formatter |
| `laminar list` | List registered `KernelStdlib` kernels & target architectures |
| `laminar symbols [pat] [--path <file\|dir>] [--templates] [--json]` | Search concrete and `comptime`-monomorphized `.lam` kernel symbols with exact `export` + `template` provenance |
| `laminar expand <file.lam> [--kernel <pat>] [--out <file>]` | Expand generic templates, `export`, and `for comptime` blocks into concrete `.lam` source |
| `laminar lsp` | Built-in stdio Language Server (live diagnostics, hover expansion previews, go-to-def, workspace symbols, semantic tokens, formatting) |
| `laminar emit <file\|kernel> --target <arch>` | Emit CUDA / Metal / Vulkan / CPU / Level Zero / Keel source |
| `laminar build <files...>` | Compile `.lam` modules into a drop-in bundle + `manifest.json` + optional Rust bindings |
| `laminar jit <file\|kernel> --target <arch> --out-dir <dir>` | Compile single `.lam` kernel to `.cubin` / `.hsaco` / `.metal` for `SIPHON_JIT_DIR` / `SIPHON_ROCM_JIT_DIR` hot-swap |
| `laminar audit <file.lam\|.cu\|.cubin\|.hip\|.hsaco> --target <rtx5090\|rx9070xt> [--kernel <pat>] [--jobs <N>] [--no-cache] [--verify-lowered]` | Static CUDA PTX+SASS spill/`LDL`/`STL`/PDL audit or AMDGPU ELF64 `.note` MsgPack scratch/VGPR audit (with persistent audit cache and wildcard `--kernel` filtering) |
| `laminar verify --backend <cpu-rust\|metal\|cuda\|rocm\|vulkan> [--suite <all\|norm\|gemm\|attn\|moe\|dflash\|mamba\|frontier\|spatial>] [--kernel <pat>]` | Live hardware verification against FP64 oracles, 4 KiB qNaN guard canaries, and same-path determinism |
| `laminar prove [--backend auto\|metal\|cuda\|rocm\|cpu] [--kernel <pat>] [--record-ledger <json>] [--compare-ledger <json>] [--max-regression-pct 5.0]` | Tier-1 proof & perf-ledger gate: combines guard-canary FP64 verify, binary spill/register audit, and GPU microbenchmark regression checks |
| `laminar inspect / auto-schedule / autotune` | Schedule space inspection, analytical scoring, and empirical GPU autotuning |
| `laminar graph / co-opt / solve / compile-model` | HF `config.json` -> `ModelGraph` fusion, VRAM/offload solver, Rust dispatch codegen |
| `laminar doctor / targets / recipes` | Probe host GPUs/toolchains, hardware presets, and schedule recipes |

*(Note: there is NO `emit-bundle` subcommand — use `laminar build` or `laminar emit`.)*
