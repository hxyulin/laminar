# Contributing to Laminar

Laminar is the multi-backend Tile-Schedule Kernel DSL (`.lam`), 4-pass verified `BlockIr`, Graph IR, and proof/autotuning toolkit powering [Siphon](https://github.com/hxyulin/siphon-engine) across NVIDIA CUDA (`sm_120a`, `sm_89`), AMD ROCm (`gfx1201`), Apple Metal (`Metal 4` + `MSL 3.1`), Vulkan 1.3/1.4, Intel Level Zero, WGSL, and CPU SIMD.

## 3-Tier Verification & Proof System

To catch kernel OOB overwrites, register spills, numerical drift, and latency regressions in **seconds** instead of waiting on 30-minute multi-GB model runs, Laminar + Siphon use a 3-tier verification pyramid:

### Tier 1 — Laminar Kernel Proof & Perf-Ledger Gate (`laminar prove`, ~5–10 s, zero checkpoints)
Runs directly on every kernel without any multi-GB LLM checkpoint:
1. **Static 4-pass `BlockIr` verifier**: thread uniformity, synthesized memory barriers, alignment/bounds/swizzle proofs, and cross-warp shared-memory race checks.
2. **Guard-Canary & FP64 Oracle (`laminar verify`)**: appends `4 KiB` quiet-NaN guard canaries immediately past every input and output GPU buffer (catching 1-byte OOB reads/writes immediately), verifies same-path determinism (`run1 == run2`), and checks outputs against independent `FP64` reference oracles across CUDA, ROCm, Metal, Vulkan, and Rust CPU.
3. **Binary Spill & Register Audit (`laminar audit`)**: enforces `0 B` stack frames, `0` spills, `0` `LDL`/`STL`, and Blackwell PDL dataflow safety (`CUDA`), or AMDGPU ELF64 `.note` MsgPack `0 B` private scratch (`ROCm`).
4. **Per-Kernel Performance Ledger (`perf_ledger.<target>.json`)**: records `{median_us, min_us, effective_gb_s, regs_or_vgprs, stack_bytes, lds_or_smem_bytes, max_abs_err, rel_l2_err}` per canonical kernel and automatically fails if any kernel gains spills, corrupts a canary, fails parity, or regresses beyond `--max-regression-pct` (default `5%`):

```sh
# Record baseline ledger on your target GPU (metal | cuda | rocm | cpu)
./target/release/laminar prove --backend auto --record-ledger perf_ledger.m5_max.json

# Gate a kernel/codegen change against the recorded ledger
./target/release/laminar prove --backend auto --compare-ledger perf_ledger.m5_max.json --max-regression-pct 5.0
```

### Tier 2 — Siphon Mini-Model Simulator & Real CLI/HTTP E2E (<15 s, in `siphon-engine`)
Exercises real on-disk `config.json` + `model.safetensors` loading, prefix-cache restore + negative controls, multi-slot batch isolation, rollback integrity, and live `siphon bench` + `siphon serve` HTTP/SSE across Qwen 3, Gemma 3, Muse Glimmer NVFP4 + DFlash-2, and Nemotron-H Mamba-2 — all in <15 seconds with zero multi-GB checkpoints.

### Tier 3 — Full-Checkpoint Release Gate (in `siphon-engine`, milestone/release boundaries)
Full multi-GB checkpoint suites (`prefix`, `images`, `prefill`, `verify`, `batch`, `spec`) reserved for quantization recipe changes, KV compression changes, long-context RoPE/SWA changes, and release milestones.

## Adding New Kernels

See [docs/ADDING_A_KERNEL.md](docs/ADDING_A_KERNEL.md) and [docs/LAM_LANGUAGE.md](docs/LAM_LANGUAGE.md):
- **Pure `.lam` `ScalarKernel`** (`map` / `reduce_rows` / `for`): zero backend codegen; automatically lowers to all 8 backends + `FP64` oracle.
- **Pure `.lam` `block { ... }` kernel** (with `<T: dtype, comptime K: u32>`, `comptime if arch == ...` / `backend == ...`, `shared`, `sync`, `atomic_add`, `dot4_i8`, `frag<f32, 16, 16>`, `copy_tile(..., swizzle = xor(3, 0, 3))`, `frag_zero`, `mma_accum`, `frag_store`): write once in `.lam` (even externally inside Siphon for rapid model bring-up) and get 4-pass static safety + all 8 backends + `laminar prove` automatically.

## Mandatory Local Checks

```sh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
./target/release/laminar check stdlib/*.lam stdlib/core/*.lam
./target/release/laminar fmt --check stdlib/*.lam stdlib/core/*.lam
PYTHONPATH=python python3 -m unittest python/laminar/test_laminar_sdk.py
```

- The host runtime and CLI default to [Keel JIT](crates/laminar-keel/Cargo.toml) on Apple Silicon macOS and x86-64 Linux. Cache its pinned Git revision for offline builds. Use `cargo build --locked -p laminar-cli --no-default-features` for the interpreter. The adapter is outside the workspace test set. Run `cargo test --manifest-path crates/laminar-keel/Cargo.toml` when changing native CPU execution.
- **Commit style**: Use Conventional Commits (`feat`, `fix`, `perf`, `chore`, `docs`, `refactor`, `test`). Prefer `#[expect(clippy::..., reason = "...")]` over `#[allow(...)]`.
