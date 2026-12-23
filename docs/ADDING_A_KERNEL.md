# Adding a Kernel to Laminar

Choose **Path 1** (`map` / `reduce_rows` / `for` `ScalarKernel`) for elementwise, row-reduction, or bounded spatial ops, or **Path 1b** (`.lam` `block { ... }` with generics, `comptime if arch == ...`, `shared`, `sync`, `atomic_add`, `dot4_i8`, `frag`, `copy_tile` XOR swizzle, and `mma_accum`) for shared-memory / Tensor-Core CTA kernels with zero Rust backend code. Only use **Path 2** for peak arch-specific tactics (Blackwell `tcgen05`/TMA, RDNA 4 split-warp WMMA).

---

## Path 1 — Pure `.lam` `ScalarKernel` (Recommended — Zero Backend Codegen!)

1. **Write the kernel in `stdlib/core/<category>.lam`** (e.g. `activation.lam`, `norm.lam`, `spatial.lam`):
   ```lam
   #[doc("Brief one-line description.")]
   #[occupancy(min_blocks = 2, max_spills = 0)]
   kernel laminar_my_op_bf16(
       act x: bf16,
       out y: bf16,
       param n_elems: u32,
   ) {
       map idx in 0..n_elems {
           let v = x[idx];
           y[idx] = silu(v);
       }
   }
   ```
   - `KernelAbi`, CUDA, Metal, Vulkan, Keel, Level Zero, `RustCpuRuntime` (`f32`), and the `FP64` reference oracle (`eval_block_ir`) are all derived **automatically**.
2. **Register the symbol** (only if exposing as a canonical stdlib op):
   - Add symbol to `CANONICAL_CORE_KERNEL_NAMES` (and `CANONICAL_*_KERNEL_NAMES` if categorized) in `crates/laminar-core/src/dsl/canonical.rs`.
   - Add symbol to `BLOCK_IR_CANONICAL_KERNEL_NAMES` in `crates/laminar-core/src/dsl/lower_to_block_ir.rs` and its launch-grid formula in `canonical_block_launch` (`crates/laminar-core/src/dsl/eval_block_ir.rs`).
   - Add symbol to `VERIFIED_CANONICAL_KERNELS` (`crates/laminar-runtime/src/verify/mod.rs`) and a contract case in the matching `crates/laminar-runtime/src/verify/<category>.rs`.
   - *(No `cpu_rust/` or `reference_eval/` implementation needed — `eval_block_ir` handles both!)*
3. **Verify locally (one chained `keel-lock` command)**:
   ```sh
   cargo fmt --all -- --check && \
   ~/.local/bin/keel-lock -s laminar-check -- sh -c '
     cargo clippy -p laminar-core --all-targets -- -D warnings &&
     cargo test --release --workspace &&
     cargo build --release -p laminar-cli &&
     ./target/release/laminar check stdlib/*.lam stdlib/core/*.lam &&
     ./target/release/laminar fmt --check stdlib/*.lam stdlib/core/*.lam
   '
   ```
4. **Verify on Talos RTX 5090 (one `rsync` + one batched SSH script)**:
   - `nvcc --cubin -O3 -arch=sm_120a -Xptxas=-v` & `-arch=sm_89` (**0B stack / 0B spills**)
   - `/usr/bin/glslc -fshader-stage=comp --target-env=vulkan1.3 -O` + `spirv-val --target-env vulkan1.3` (**0 errors**)
   - `flock /tmp/gpu.lock ./target/release/laminar verify --target cuda --suite all --stress` (**0 failed**)

---

## Path 2 — Hardware-Scheduled Kernel (GEMM / MoE / Attention / Custom `BlockIr`)

1. **Prototype CUDA first on Talos** in `/tmp/laminar_proto_<name>.cu` (`nvcc -O3 -arch=sm_120a -Xptxas=-v` + microbench, ~3 s/tweak) until registers, `0B` spills, and GB/s are locked in.
2. **Declare the kernel in `stdlib/core/<category>.lam`** using the matching descriptor (`moe_desc`, `tiled_gemm_desc`, `attention_desc`, `utility_desc`, `scan_desc`).
   - For a new MoE quantization format: add one `MoeWeightEnc` variant + `MoeQuantDecodeSpec` entry in `crates/laminar-core/src/dsl/moe_ir.rs` (reusing the shared CTA/CSR/FWHT schedules in `lower_moe_{cuda,metal}.rs` and `lower_canonical_vulkan.rs`).
   - For a custom `BlockIr` builder: use `crate::dsl::block_dsl::*` (`elementwise_1d`, `row_reduce_1d`, operator-overloaded `BlockExpr`) — you automatically get CUDA, Metal, Vulkan, Keel, `RustCpu`, and `FP64` oracle.
3. **Wire CPU/FP64 & verification**:
   - If lowered through `BlockIr`: `eval_block_ir` handles both `cpu_rust` and `reference_eval` automatically.
   - If using a specialized emitter (`lower_moe_*`, `lower_tiled_gemm_*`, `lower_attention_*`): add the `f32` runner in `crates/laminar-runtime/src/cpu_rust/<family>.rs`, `FP64` oracle in `crates/laminar-core/src/dsl/reference_eval/<family>.rs`, and contract in `crates/laminar-runtime/src/verify/<family>.rs`.
4. **Check feature gates**: ensure `cargo check -p laminar-core --no-default-features --features backend-{cuda,metal,vulkan}` all compile cleanly with 0 warnings.
5. **Run the full macOS + batched Talos audit (`laminar audit --target rtx5090` + `laminar verify --target cuda`)**.
