# Intel NUC Iris Xe Vision Benchmarks (Vulkan vs. Level Zero vs. OpenVINO)

Live hardware measurements for Laminar's dynamically-loaded **Vulkan 1.2/1.3 Compute** (`VulkanRuntime`) and **Intel Level Zero** (`LevelZeroRuntime`) backends executing real-time 250 Hz vision workloads on **Intel Core i7-1360P / Iris Xe Graphics (96 EU, Gen12.2)**.

- **Commits**: `7b08e5b` (Vulkan runtime + `nuc-iris-xe` targets + vision kernels), `380b706` (Level Zero runtime + OpenCL-C/SPIR-V lowering + showdown benchmark)
- **Implementation**:
  - Vulkan vision lowering: [`crates/laminar-core/src/dsl/vision.rs`](../../crates/laminar-core/src/dsl/vision.rs)
  - Level Zero vision & CNN lowering: [`crates/laminar-core/src/dsl/lower_level_zero.rs`](../../crates/laminar-core/src/dsl/lower_level_zero.rs), [`crates/laminar-core/src/dsl/vision_l0.rs`](../../crates/laminar-core/src/dsl/vision_l0.rs), [`crates/laminar-core/src/dsl/vision_l0_cnn.rs`](../../crates/laminar-core/src/dsl/vision_l0_cnn.rs)
  - Hybrid CPU SIMD lowering & microkernels: [`crates/laminar-core/src/dsl/cpu_microkernels.rs`](../../crates/laminar-core/src/dsl/cpu_microkernels.rs), [`crates/laminar-core/src/dsl/lower_cpu.rs`](../../crates/laminar-core/src/dsl/lower_cpu.rs), [`crates/laminar-core/src/dsl/vision_cpu.rs`](../../crates/laminar-core/src/dsl/vision_cpu.rs)
  - Declarative `.lam` vision stdlib: [`stdlib/vision.lam`](../../stdlib/vision.lam)
  - Runtimes: [`crates/laminar-runtime/src/vulkan.rs`](../../crates/laminar-runtime/src/vulkan.rs), [`crates/laminar-runtime/src/level_zero.rs`](../../crates/laminar-runtime/src/level_zero.rs), [`crates/laminar-runtime/src/vision_session_l0.rs`](../../crates/laminar-runtime/src/vision_session_l0.rs), [`crates/laminar-runtime/src/vision_session_cpu.rs`](../../crates/laminar-runtime/src/vision_session_cpu.rs)

---

## Hardware & Software Environment

| Component | Configuration |
| :--- | :--- |
| **Host** | Intel NUC 13 Pro (`i7-1360P`, 4P + 8E cores, 18 MiB L3 LLC) |
| **iGPU** | Intel Iris Xe Graphics, 96 EU (768 FP32 ALUs, SIMD16 native, ~1.25–1.30 GHz boost) |
| **Memory** | 2 × 16 GiB DDR4-3200 dual-channel (`51.2 GB/s` peak; `nuc-iris-xe-1ch` preset models single-channel `25.6 GB/s`) |
| **Vulkan Stack** | Mesa ANV `25.2.8` (Vulkan 1.3), `glslc` + `spirv-val`, zero-copy `HOST_VISIBLE \| HOST_COHERENT` unified memory |
| **Level Zero Stack** | `libze1 1.16.1`, `libze-intel-gpu1 23.43.27642.40`, `clang-18` + `llvm-spirv-18`, USM host/shared zero-copy, pre-recorded `LevelZeroGraph` & immediate command lists |
| **Reference Runtime** | OpenVINO `2025.4.1` (CPU FP32/INT8 and iGPU FP16 OpenCL plugin) |

---

## Vision Ops & Iris Xe Kernel Design

Laminar lowers six fused vision primitives to both **GLSL 4.60 / SPIR-V (Vulkan)** and **OpenCL-C / SPIR-V (Level Zero)** with zero runtime crate dependencies (both `libvulkan.so.1` and `libze_loader.so.1` are dynamically loaded via `dlopen`):

1. **`Conv2d3x3Fused`** — fused 3×3 convolution + bias + optional residual add + ReLU/SiLU, supporting `fsv16` (16-channel SIMD16-vectorized blocked layout with K4 vectorization and `0:0` register spills) and Winograd `F(2×2, 3×3)`.
2. **`BilinearUpsampleAdd`** — fused 2× bilinear upsample + skip-connection add for FPN decoders.
3. **`Dsnt2dSoftArgmax`** — fused 2D spatial softmax + expected `(x, y)` sub-pixel corner coordinates + spatial variance `σ²` in FP32.
4. **`WarpProjectiveCrop`** — batched `3×3` homography / `2×3` affine bilinear crop directly from a full-resolution camera frame (`1280×1024` / `1440×1080`) into `fsv16` / `NHWC` ROI patches.
5. **`GapGmpMlp`** — fused global average + max pooling + 2-layer MLP classification head.
6. **`BgrToNv12`** — bit-exact full-resolution `BGR → NV12` conversion for hardware VA-API video recording directly on the iGPU (`0` CPU cycles).

### Why Direct `fsv16` Beat Winograd on Iris Xe

Both `fsv16` direct and `Fsv16Winograd` (`F(2×2, 3×3)`) compiled with **`0:0` register spills** and verified FP64 parity (`err = 9.54e-7` F32, `1.57e-3` F16-acc32). However, on 96-EU Gen12.2, 1-tile Winograd issued **282 memory sends** (`161.5–183.3 µs` GPU), whereas K4-vectorized direct `fsv16` issued only **40 sends** (`35.8 µs` GPU on Level Zero, `41.4 µs` GPU on Vulkan) — a **4.5×** win in favor of direct `fsv16`.

---

## Live Benchmark Results (`keel-lock -x`, Exclusive Host)

### 1. Single Kernel Progression (`Conv2d3x3Fused 48→48, 16×16, s=1, res+relu`, `K=4`, F16)

| Backend / Layout | Wall p50 | Wall p95 | Wall min | GPU p50 | Submit Overhead |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Vulkan Phase 0 (SLM NCHW) | — | — | — | `286.6 µs` | — |
| Vulkan Phase 0 (NHWC) | — | — | — | `128.0 µs` | `62.0 µs` |
| **Laminar Vulkan `fsv16` (SIMD16, 0:0 spills)** | `84.3 µs` | `86.3 µs` | `79.4 µs` | `41.4 µs` | `42.9 µs` |
| **Laminar Level Zero `fsv16` (Pre-recorded Graph)** | **`68.7 µs`** | **`72.7 µs`** | **`62.2 µs`** | **`35.8 µs`** | **`33.0 µs`** |
| **Laminar Level Zero `fsv16` (Immediate List)** | **`67.4 µs`** | `75.7 µs` | **`61.4 µs`** | — | — |

### 2. Full Folded `PatchKeypointNet` (474k Params, 21 Dispatches) & Combined 250 FPS Pipeline (23 Dispatches)

The **Combined 250 FPS Pipeline** executes **`BgrToNv12 (1280×1024)` + `WarpProjectiveCrop (K×64×64)` + full 21-dispatch `PatchKeypointNet`** inside **one pre-recorded Vulkan command buffer or Level Zero command list** (wall-clock includes host submit + GPU execution + host sync).

| Workload | Vulkan Phase 0 | OpenVINO GPU | OpenVINO CPU | **Laminar Vulkan (`fsv16`)** | **Laminar Level Zero (`fsv16`)** | L0 Speedup |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **`PatchKeypointNet` `K=4` F16-fp16** | `1.981 ms` | `1.18–1.30 ms` | `0.81 ms` | `0.802–0.839 ms` (`0.684 ms` GPU) | **`0.555 ms`** (`p95 0.584`, `min 0.530`, GPU `0.500 ms`) | **`2.13–2.34×`** vs OV GPU · **`1.46×`** vs OV CPU |
| **`PatchKeypointNet` `K=4` F16-acc32** | — | — | — | `0.822 ms` (`0.726 ms` GPU) | **`0.579 ms`** (`p95 0.611`, GPU `0.529 ms`) | — |
| **`PatchKeypointNet` `K=4` F32-acc32** | — | — | — | `0.799 ms` (`0.700 ms` GPU) | **`0.572 ms`** (`p95 0.602`, GPU `0.521 ms`) | — |
| **Combined 250 FPS `K=4` F16** | — | — | — | `0.866–0.897 ms` (`min 0.772`, GPU `0.688 ms`) | **`0.651 ms`** (`p95 0.679`, `min 0.626`, GPU `0.592 ms`) | **`~1,536 FPS`** end-to-end (incl. VA-API NV12) |
| **`PatchKeypointNet` `K=12` F16-fp16** | `2.521 ms` | `1.56–1.83 ms` | `2.04 ms` | `0.999–1.142 ms` (`min 0.944`, GPU `0.893 ms`) | **`0.899 ms`** (`p95 0.937`, `min 0.869`, GPU `0.833 ms`) | **`1.74–2.04×`** vs OV GPU · **`2.27×`** vs OV CPU |
| **`PatchKeypointNet` `K=12` F32-acc32** | — | — | — | `1.406–1.552 ms` (`1.235 ms` GPU) | **`1.146 ms`** (`p95 1.190`, GPU `1.069 ms`) | — |
| **Combined 250 FPS `K=12` F16** | — | — | — | `1.180–1.388 ms` (`1.067 ms` GPU) | **`1.028 ms`** (`min 0.987`, GPU `0.953 ms`) | **`~973 FPS`** end-to-end |

### 3. Stock Large-CNN ONNX End-to-End Showdown (`640×640`, Real Weights, Zero-Copy `6.25 MB` Arena)

Executed via Laminar's zero-dependency ONNX Level Zero compiler (`vision_onnx_l0.rs`) with `osv16_isv16` tiled `Conv1x1`/`Conv3x3`, `BufferOffset` zero-copy `Concat`/`Split` elimination (`17–19` concats & `9` splits → `0` dispatches), fused `SPPF` + `C2PSA` FlashAttention-Xe, and 3-pass radix + bitonic `TopK-300` (`0.188 ms` vs `4.333 ms` OpenVINO = **`23.0×` faster**):

| Stock ONNX Model (`640×640`) | OpenVINO CPU FP32 | OpenVINO GPU FP16 | **Laminar L0 FP16 (`acc16`)** | **Laminar L0 FP16 (`acc32`)** | Speedup vs OV GPU | Parity vs OV CPU FP32 |
| :--- | ---: | ---: | ---: | ---: | :--- | :--- |
| **`yolo11.onnx`** (`2.73M`, `6.66 GF`) | `25.99 ms` | `8.955 ms` | **`5.795 ms`** (`p95 5.943`, `1.18 TF/s`) | **`6.706 ms`** (`1.02 TF/s`) | **`1.55×`** (`1.70×` same-run) | `10/10` top-10, `0.246 px` (`0.038 px` `acc32`) |
| **`yolo26e2e_pose.onnx`** (`2.52M`, `5.59 GF`) | `25.09 ms` | `13.738 ms` | **`5.679 ms`** (`p95 5.842`, `1.01 TF/s`) | **`6.466 ms`** (`0.89 TF/s`) | **`2.42×`** | `0.169 px` box (`0.044 px` / `0.036 px` kpt `acc32`) |

#### Hardware Gen12.2 `dp4a` INT8 vs. FP16 Per-Layer Microbenchmark (`0` IGC Spills, `6.08e-5` FP64 Parity)

| Layer | OpenVINO GPU FP16 | Laminar L0 FP16 | **Laminar L0 `dp4a` INT8** | Speedup vs OV FP16 |
| :--- | ---: | ---: | ---: | :--- |
| `Conv1x1 256→64, 80×80` | `312.0 µs` (`0.67 TF/s`) | **`81.8 µs` (`2.56 TF/s`)** | `85.1 µs` (`2.47 TOP/s`) | **`3.81×`** (FP16) / **`3.67×`** (INT8) |
| `Conv3x3 s1 64→64, 80×80` | `431.0 µs` (`1.09 TF/s`) | `183.3 µs` (`2.57 TF/s`) | **`143.2 µs` (`3.30 TOP/s`)** | **`3.01×`** (`1.28×` vs L0 FP16) |
| `Conv3x3 s2 64→64, 160→80` | `518.0 µs` (`0.91 TF/s`) | `220.6 µs` (`2.14 TF/s`) | **`169.9 µs` (`2.78 TOP/s`)** | **`3.05×`** (`1.30×` vs L0 FP16) |

### 4. Single-Submit Unified `BayerRG8` + `DMA-BUF` `TileY` Pipeline (`1440×1080`, `K=4`, Zero OpenVINO)

`UnifiedVisionL0Session` ingests raw `1.55 MB` `BayerRG8` frames directly into ping-pong USM and executes **`BayerRg8LetterboxStem → ProposalFPN → FpnPeakExtract → WarpProjectiveCropBayerRg8 → PatchKeypointNet → BayerRg8ToNv12 (Gen12 TileY DMA-BUF)`** in **one Level Zero submit** (eliminating CPU Bayer demosaicing and linear-to-TileY VA-API copies; `0.000e0` bit-exact BayerRG8 demosaic parity vs. standard 3×3 bilinear reference):

| Mode (`1440×1080` `BayerRG8`, `K=4`, FP16) | Wall p50 | Wall p95 | Throughput | Notes |
| :--- | ---: | ---: | ---: | :--- |
| **Tracked (`PatchKeypointNet` only)** | **`0.74 ms`** | `0.81 ms` | **`1,317.3 FPS`** | Direct `BayerRG8` projective crop |
| **Tracked + `DMA-BUF` `TileY` NV12** | **`0.79 ms`** | `0.86 ms` | **`1,210.9 FPS`** | Only `+0.07 ms` for `1440×1080` NV12 |
| **Staggered `1:4` (ProposalFPN + Keypoint)** | **`0.81 ms`** | `3.28 ms` | **`712.5 FPS`** | `2.99 ms` GPU / `3.39 ms` wall ProposalFPN (`1.66–1.88×` vs OV GPU) |
| **Staggered `1:4` + `DMA-BUF` `TileY` NV12** | **`0.93 ms`** | `3.36 ms` | **`664.6 FPS`** | **`372.6 FPS`** end-to-end with live VA-API H.264 (`93.2%` CPU = ~1/12 cores) |
| **Every-frame `1:1` + `DMA-BUF` `TileY` NV12** | **`3.42 ms`** | `3.52 ms` | **`292.7 FPS`** | Full 2-stage detection + NV12 on every frame |

### 5. Hybrid Raptor Lake-P CPU SIMD Backend (`i7-1360P`, `4P+8E`, AVX2 + FMA + AVX-VNNI)

Using sysfs physical-core discovery (`/sys/devices/cpu_core`, `/sys/devices/cpu_atom`, HT-sibling exclusion), sense-reversing `SpinBarrier` (`0.20–0.63 µs`), E-core tail-cutoff work stealing, and zero-spill register-pinned `vpdpbusd` microkernels (`4.0–4.1` P-core IPC, `0` inner-loop YMM spills verified via `objdump -d`):

| Workload (`i7-1360P`, `T=12` physical cores) | OpenVINO CPU `2025.4.1` | **Laminar CPU** | Speedup |
| :--- | ---: | ---: | :--- |
| **`ProposalFPN` `960` INT8** *(incl. `1440×1080` `u8` resize)* | `1.71–1.78` + `0.65–0.72` rsz = `2.36–2.50 ms` | **`1.318 ms`** p50 (`1.430` p95) | **`1.80–1.90×`** vs OV+rsz (**`1.30×`** vs OV *without* rsz) |
| **`ProposalFPN` `1280` INT8** *(incl. `1440×1080` `u8` resize)* | `2.82` + `0.65` rsz = `3.47 ms` | **`2.780 ms`** p50 (`2.930` p95) | **`1.25×`** vs OV+rsz (beats OV *without* rsz) |
| **`PatchKeypointNet` `K=12` FP32** | `2.033 ms` crops (4P) + `0.15` warp | **`1.734 ms`** crops (`1.876 ms` w/ warp) | **`1.17×`** vs OV 4P |
| **`.lam` `TiledGemm` `U8×I8` `512³`** (`lower_cpu.rs` `CpuAvx2Vnni16x6`) | — | **`0.179 ms`** (**`1,500.8 GOPS`**) | `1.55 TOPS` peak from generic `.lam` |
| **`.lam` `TiledGemm` `FP32` `512³`** (`lower_cpu.rs` `CpuAvx2Fma16x4`) | — | **`0.501 ms`** (**`535.5 GFLOP/s`**) | `546.3 GFLOP/s` peak (`913.3 GFLOP/s` on M5 Max) |
| **`.lam` `QuantGemv` `FP32` `4096²`** (`lower_cpu.rs` 4-row FMA) | — | **`1.424 ms`** (**`47.1 GB/s`**) | **`92%`** of DDR4-3200 peak (`276.3 GB/s` on M5 Max) |
| **`.lam` `contract conv2d` `U8×I8` `3×3 s=2`** (`240×320×32→48`, `vision_cpu.rs` / `lower_cpu.rs`) | — | **`0.215 ms`** (`min 0.214`, **`2,465.8 GOPS`**) | **`2.48 TOPS`** peak, hoisted stack epilogue + L1d `ox`-strip tiling + isolated `_VnniIso` loops (beats handwritten `0.220 ms`) |
| **`.lam` `contract conv2d` `U8×I8` `3×3 s=1 + res`** (`120×160×24→24`, `vision_cpu.rs`) | — | **`0.090 ms`** (`min 0.089`, **`2,218.0 GOPS`**) | Isolated `8×12` exact-tail `vnni_accum_8x12_asm` + hoisted residual epilogue (beats handwritten `0.092 ms`) |
| **`.lam` `contract conv2d` `U8×I8` `1×1 s=1`** (`60×80×48→24`, packed) | — | **`0.0097 ms`** (`min 0.0095`, **`1,141.9 GOPS`**) | **`-18.5%`** vs prior handwritten C++ (`0.0119 ms`), zero-repack + flat `12`-px sweep + isolated `8×12` tail |
| **`.lam`-backed 12-op `ProposalFPN`-shaped INT8 graph** (`vision_cpu.rs` vertical `oy`-strip fusion) | — | **`1.017–1.022 ms`** (`min 0.979 ms`) | **`-5.1%` p50 / `-9.1%` min** vs prior handwritten C++ (`1.077 ms`), automatic vertical `oy`-strip fusion (`Stem→Conv3×3`, `Conv→1×1`, 4-op FPN `1×1→Upsample→3×3→Head`), bit-exact `0.000` diff |
| **`.lam` 6-op `emit_cpu_bundle` graph** (`6× 1×1` packed, `SpinBarrier`) | — | **`0.152 ms`** (`0.146` min) | Single-wakeup multi-op `HybridPool` (`~25 µs`/layer, bit-exact parity) |
| **`.lam` `stdlib/vision.lam` on Intel Level Zero** (`emit_level_zero`, Iris Xe) | — | **`0.054 ms`** (`1×1`, `206.4 GOPS`) · **`0.267 ms`** p50 / **`0.257 ms`** min (`3×3 s=2`) | **`1,986.9 GOPS` (`2.06 TOPS` peak)** `dp4a` via `intel_sub_group_block_read8` + zero-cycle `sub_group_broadcast` activation row cache (**`2.50×`** speedup over `796 GOPS`, shared CPU-VNNI `oc16_ic4` weights, `max_diff=0`) |
| **Declarative `.lam` Vision Migration** (`vision_cpu.rs` & `vision_l0.rs`) | — | `vision_cpu`: `-1,045` handwritten lines · `vision_l0`: `-435` handwritten lines | Retired FP32 Conv2D, UpsampleAdd, Head1x1, GAP/GMP/MaskedPool MLP, duplicate `HybridPool`, and L0 `Conv2d3x3Fused`/`BilinearUpsampleAdd`/`GapGmpMlp`/`Dsnt2dSoftArgmax` (zero SLM, zero barriers on L0 tile ops) |
| **`.lam` `contract conv2d` `FP32` `3×3 s=1`** (`stdlib/vision.lam`) | — | **`0.197 ms`** (**`574.0 GFLOP/s`**) | **`590.8 GFLOP/s`** peak (`674.1 GFLOP/s` on M5 Max) |

---

## Numerical Parity & Validation Audit

Verified live on Iris Xe against an independent **FP64** reference oracle (`level_zero_vision_tests` & `vulkan_vision_tests`), including `ZE_ENABLE_VALIDATION_LAYER=1` (**0 API validation errors**):

| Op / Pipeline | Precision | Max Abs Error vs. FP64 Oracle |
| :--- | :--- | :--- |
| `Conv2d3x3Fused` (`48→48 s1 res+relu`, USM shared) | F32 | `2.146e-6` |
| `Conv2d3x3Fused` (`6→32 s2`, USM host) | F16 | `3.114e-3` |
| `BilinearUpsampleAdd` (`48, 8→16`) | F16 | `9.149e-4` |
| `Dsnt2dSoftArgmax` (`K=4`) | F16 (FP32 reduce) | corners `8.941e-8`, var `1.490e-8` |
| `WarpProjectiveCrop` (`64×64`) | F16 | `2.490e-4` |
| `GapGmpMlp` (`96→96→15`) | F16 | `2.214e-4` |
| `BgrToNv12` (`128×64`, `LevelZeroGraph`) | U8 | **bit-exact** (`max_diff = Y:0, UV:0`) |
| **Full `PatchKeypointNet` (21 dispatches)** | F16-fp16 | corners `4.56e-6` (`0.000 px`), sem `7.39e-5` |
| **Full `PatchKeypointNet` (21 dispatches)** | F32-acc32 | corners `5.96e-8`, sem `1.68e-8` |

---

## Reproduction

```sh
# Run unit + live GPU parity tests (gracefully skips hardware tests when driver absent)
cargo test -p laminar-runtime --test vulkan_vision_tests
cargo test -p laminar-runtime --test level_zero_vision_tests

# Verify with Intel Level Zero validation layer enabled
ZE_ENABLE_VALIDATION_LAYER=1 cargo test -p laminar-runtime --test level_zero_vision_tests -- --nocapture

# Run Vulkan vision benchmarks & Vulkan vs. Level Zero showdown on an Intel Iris Xe host
cargo run --release -p laminar-runtime --example bench_vision_vulkan
cargo run --release -p laminar-runtime --example bench_showdown_nuc
```
