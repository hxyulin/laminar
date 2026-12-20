# Laminar `.lam` Language & CLI Reference

Dense specification of the `.lam` kernel DSL, graph IR, and `laminar` CLI. Prefer reading this before grepping `crates/laminar-core/src/lang/`.

---

## 1. Two Kernel Styles (Prefer Style 1 Whenever Possible)

### Style 1 — Inline `ScalarKernel` (`map` / `reduce_rows`) — **Zero Rust Codegen**
Automatically derives `KernelAbi` from parameters, lowers to `BlockIr` (passes 1–4), and compiles to **CUDA, Metal, Vulkan GLSL 4.60, Keel JIT, Level Zero OpenCL-C, `RustCpu` (`f32`), and automatic `FP64` parity oracle**.

**1D Elementwise / Spatial `map`** (supports `let`, `let mut`, `for`, `if / else if / else`):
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

**2D Row-Wise CTA `reduce_rows`** (supports zero-, single-, or multi-pass CTA reductions):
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

#### Parameter Roles & Types
| Role | Meaning | Mutability |
| :--- | :--- | :--- |
| `act` / `weight` | Read-only global buffer (`*const T`) | Immutable (PDL-safe) |
| `out` / `state` | Read-write global buffer (`*mut T`) | Mutable |
| `param` | Scalar launch argument passed by value | Scalar (`u32`, `i32`, `u64`, `i64`, `f32`, `f64`) |

Element types: `bf16`, `f16`, `f32`, `f64`, `i8`, `u8`, `i16`, `u16`, `i32`, `u32`, `i64`, `u64`, `fp8_e4m3`, `nvfp4`, `mxfp8`, `int4_g64`, `int4_g32`.

#### Automatic Type Promotion in `ScalarKernel`
- Loading from `bf16` or `f16` buffers automatically promotes to `f32` (`bf16_to_f32` / `f16_to_f32`).
- Storing an `f32` expression into a `bf16` or `f16` buffer automatically narrows (`f32_to_bf16` / `f32_to_f16`).
- Mixing `u32`/`i32` with `f32` (e.g. `sum(xv * xv) / dim`) promotes integers to `f32`.
- Indexing: `buf[i]` (1D) and `buf[r, c]` (2D row-major `r * cols + c` inside `reduce_rows`).

#### Built-In Functions & Operators in `ScalarKernel`
- **Arithmetic / Bitwise / Compare / Logic**: `+`, `-`, `*`, `/`, `%`, `&`, `|`, `^`, `<<`, `>>`, unary `-`, `!`, `==`, `!=`, `<`, `<=`, `>`, `>=`, `&&`, `||`.
  - Precedence (lowest to highest, Rust-style): `||` < `&&` < comparisons (`== != < <= > >=`) < `|` < `^` < `&` < shifts (`<< >>`) < `+ -` < `* / %` < unary (`- !`).
  - Bitwise & shift operators require integer operands; `>>` is logical on unsigned (`u32`/`u64`) and arithmetic on signed (`i32`/`i64`).
- **Unary math**: `silu(x)`, `sigmoid(x)`, `gelu(x)`, `relu(x)`, `exp(x)`, `log(x)`, `sqrt(x)`, `rsqrt(x)`, `abs(x)`, `tanh(x)`, `floor(x)`, `ceil(x)`, `sin(x)`, `cos(x)`.
- **Explicit FP rounding**: `round_to(bf16, x)` (`f32 -> bf16 -> f32`) and `round_to(f16, x)` (`f32 -> f16 -> f32`).
- **Binary / Ternary math**: `max(a, b)`, `min(a, b)`, `pow(a, b)`, `clamp(x, lo, hi)`, `fma(a, b, c)`, `select(cond, a, b)`.
- **Casts**: `f32(x)`, `u32(x)`, `i32(x)`.
- **CTA Row Reductions** (valid inside `reduce_rows`, NOT inside `for`/`if`): `sum(expr)`, `max(expr)`, `min(expr)`, `mean(expr)`.
- **Minimal `schedule { ... }`**: optional on `ScalarKernel`; defaults apply cleanly so minimal overrides like `schedule { threads: 128 }` parse and format without boilerplate.
- **Validation**: assigning to immutable `let` bindings, placing CTA reductions inside `for`/`if`, or referencing a `reduce_rows` column binding across a pass that mutates its source buffer is rejected at parse/lower time.

---

### Style 2 — Hardware-Scheduled Descriptors (Tensor Core GEMM, MoE, FlashAttention, Scan)
Used for kernels requiring explicit SMEM tiling, `mma.sync`, CSR routing, FWHT, or pipelined `uint4` loads (`stdlib/core/{linear,moe,attention,rope,quant,sampling,ssm}.lam`):
- `moe_desc(...)`, `tiled_gemm_desc(...)`, `attention_desc(...)`, `utility_desc(...)`, `scan_desc(...)`, `dflash_desc(...)`, `contract_desc(...)`.
- Optional attributes: `#[doc("...")]`, `#[occupancy(min_blocks = N, max_spills = 0)]`, `#[pdl(enabled = true, wait_after_preload = true, trigger = early_stage(0))]`.
- Optional `schedule { threads: 256, tile: (1, 1, 256), unroll: 4, reduce: block, ... }`.
- Legacy forms still parsed for backwards compatibility: `tile_program rows(...)` (being retired in favor of `ScalarKernel`) and `op ...;` (legacy `qwen4_*.lam`).

### Modules & Imports
`stdlib/core/mod.lam` composes submodules via `mod activation; mod attention; ...; mod spatial; mod ssm;`.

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
| `laminar emit <file\|kernel> --target <arch>` | Emit CUDA / Metal / Vulkan / CPU / Level Zero / Keel source |
| `laminar build <files...>` | Compile `.lam` modules into a drop-in bundle + `manifest.json` + optional Rust bindings |
| `laminar jit <file\|kernel> --out-dir <dir>` | Compile single `.lam` kernel to `.cubin` / `.metal` for `SIPHON_JIT_DIR` hot-swap |
| `laminar audit <file.lam\|.cu\|.cubin> --target rtx5090 [--kernel <pat>] [--jobs <N>] [--no-cache] [--verify-lowered]` | Static PTX + SASS spill, `LDL`/`STL`, register cap, and PDL dataflow audit (parallelized with `--jobs`, content-addressed persistent cache under `~/.cache/laminar/audit_cache/`, wildcard/substring `--kernel` filtering) |
| `laminar verify --target <cpu-rust\|metal\|cuda\|vulkan> [--suite <all\|norm\|gemm\|attn\|moe\|dflash\|mamba\|frontier\|spatial>] [--kernel <pat>]` | Live hardware verification against FP64 oracles, qNaN guard canaries, determinism; `--kernel` accepts comma-separated substrings or `*` wildcards and compiles/runs only matching kernels |
| `laminar inspect / auto-schedule / autotune` | Schedule space inspection, analytical scoring, and empirical GPU autotuning |
| `laminar graph / co-opt / solve / compile-model` | HF `config.json` -> `ModelGraph` fusion, VRAM/offload solver, Rust dispatch codegen |
| `laminar doctor / targets / recipes` | Probe host GPUs/toolchains, hardware presets, and schedule recipes |

*(Note: there is NO `emit-bundle` subcommand — use `laminar build` or `laminar emit`.)*
