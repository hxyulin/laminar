//! Zero-overhead Tensor Core CUDA C++ lowering for [`crate::dsl::tiled_gemm_ir::TiledGemmSpec`].
//!
//! Emits multi-stage shared-memory tiled MMA kernels across BF16, F16, FP8 E4M3, INT8, MXFP8,
//! and NVFP4 with:
//! - Hardware Tensor Core MMA (`m16n8k16` for BF16/F16/dequantized quant formats, `m16n8k32` for
//!   native INT8 `s8.s8.s32` and FP8 `e4m3.e4m3.f32`)
//! - 2-stage / 3-stage `cp.async` pipelining with bank-conflict-free SMEM swizzle/padding
//! - Strict PDL `__restrict__` hygiene and `pdl_wait()` / `pdl_trigger()` ordering
//! - Inline [`TileExpr`] epilogue DAG evaluated directly on MMA accumulator registers
//! - Guaranteed 0 register spills and 0 B local stack frame on `sm_120a` and `sm_89`

use std::collections::BTreeMap;
use std::fmt::Write as _;

use crate::dsl::{
    codec::{CudaCodecTier, FormatCodec},
    lower_contract_cuda::emit_cuda_epilogue_expr,
    schedule::{PdlTrigger, ReduceScope, TargetArch, TileSchedule},
    spec::{ArgRole, KernelProgram, QuantEncoding},
    tile_ir::TileParam,
    tiled_gemm_ir::{TiledGemmSpec, TiledGemmSwizzle},
};

/// Picks a balanced `(wm_warps, wn_warps)` grid whose product is `<= num_warps` and divides
/// `(m_tiles, n_tiles)`.
fn pick_warp_grid(m_tiles: u32, n_tiles: u32, num_warps: u32) -> (u32, u32) {
    let mut best = (1u32, 1u32);
    let mut best_prod = 1u32;
    for wm in 1..=m_tiles {
        if !m_tiles.is_multiple_of(wm) {
            continue;
        }
        for wn in 1..=n_tiles {
            if !n_tiles.is_multiple_of(wn) {
                continue;
            }
            let prod = wm * wn;
            if prod <= num_warps
                && (prod > best_prod
                    || (prod == best_prod && wm.abs_diff(wn) < best.0.abs_diff(best.1)))
            {
                best = (wm, wn);
                best_prod = prod;
            }
        }
    }
    best
}

fn format_cuda_signature(params: &[TileParam], pdl_enabled: bool) -> String {
    params
        .iter()
        .map(|p| match p {
            TileParam::Buffer {
                name,
                role,
                encoding,
                read_only,
                ..
            } => {
                let c_ty = encoding.cuda_storage_type();
                let const_q = if *read_only { "const " } else { "" };
                let restrict_q = if role.allows_cuda_restrict(pdl_enabled)
                    || (*role == ArgRole::Output && !*read_only)
                {
                    " __restrict__"
                } else {
                    ""
                };
                format!("{const_q}{c_ty}*{restrict_q} {name}")
            }
            TileParam::Scalar { name, encoding } => {
                let c_ty = match encoding {
                    QuantEncoding::I32 => "int",
                    other => other.cuda_storage_type(),
                };
                format!("{c_ty} {name}")
            }
        })
        .collect::<Vec<_>>()
        .join(",\n    ")
}

fn attrs_for(sched: &TileSchedule, is_sm89: bool) -> String {
    let cluster = if is_sm89 {
        String::new()
    } else if let ReduceScope::Cluster { size } = sched.reduce_scope {
        if size > 8 {
            format!("SIPHON_CLUSTER16_DIMS({size}) ")
        } else {
            format!("SIPHON_CLUSTER_DIMS({size}) ")
        }
    } else {
        String::new()
    };
    let threads = sched.block_threads.max(32);
    if sched.occupancy.min_blocks_per_sm > 0 {
        format!(
            "{cluster}__launch_bounds__({}, {})",
            threads, sched.occupancy.min_blocks_per_sm
        )
    } else {
        format!("{cluster}__launch_bounds__({threads})")
    }
}

/// Emits a [`TiledGemmSpec`] as a Tensor Core CUDA `__global__` kernel into `out`.
///
/// Returns the default launch grid `[gx, gy, gz]`.
#[expect(
    clippy::too_many_lines,
    clippy::similar_names,
    reason = "Coordinates INT8/FP8 m16n8k32 and BF16/F16/Quant m16n8k16 pipelined Tensor Core CUDA codegen with inline TileExpr epilogues."
)]
pub fn emit_tiled_gemm_desc_cuda(
    out: &mut String,
    sym: &str,
    spec: &TiledGemmSpec,
    program: &KernelProgram,
    arch: TargetArch,
    is_sm89: bool,
    pdl_enabled: bool,
) -> [u32; 3] {
    let sched = &program.schedule;
    let tier = CudaCodecTier::from_arch(arch);
    let full_params = spec.full_cuda_params();
    let buf_encs: BTreeMap<&str, QuantEncoding> = full_params
        .iter()
        .filter_map(|p| match p {
            TileParam::Buffer { name, encoding, .. } => Some((name.as_str(), *encoding)),
            TileParam::Scalar { .. } => None,
        })
        .collect();
    let sig = format_cuda_signature(&full_params, pdl_enabled);
    let attrs = attrs_for(sched, is_sm89);

    if spec.is_modelopt_nvfp4() {
        return super::lower_tiled_gemm_cuda_nvfp4::emit_modelopt_nvfp4_cuda(
            out, sym, spec, program, &sig, &attrs,
        );
    }

    if spec.is_strided_io() {
        return emit_strided_io_gemm_cuda(out, sym, spec, &sig, &attrs);
    }

    if spec.is_u32_bf16() {
        return emit_u32_bf16_gemm_cuda(out, sym, spec, &sig, &attrs);
    }

    let bm = sched.tile_m.max(16);
    let bn = sched.tile_n.max(16);
    let is_int8_tc = spec.act_enc == QuantEncoding::Int8 && spec.weight_enc == QuantEncoding::Int8;
    let is_fp8_tc = spec.act_enc == QuantEncoding::Fp8E4m3
        && spec.weight_enc == QuantEncoding::Fp8E4m3
        && matches!(
            arch,
            TargetArch::CudaSm89 | TargetArch::CudaSm90a | TargetArch::CudaSm120a
        );
    let is_8bit_tc = is_int8_tc || is_fp8_tc;
    let bk = if is_8bit_tc {
        sched.tile_k.max(32).next_multiple_of(32)
    } else {
        sched.tile_k.max(16).next_multiple_of(16)
    };
    let stages = sched.stages.clamp(1, 3);
    let num_warps = (sched.block_threads / 32).max(1);
    let m_tiles = (bm / 16).max(1);
    let n_tiles = (bn / 8).max(1);
    let (wm_warps, wn_warps) = pick_warp_grid(m_tiles, n_tiles, num_warps);
    let active_warps = wm_warps * wn_warps;
    let warp_m = bm / wm_warps;
    let warp_n = bn / wn_warps;
    let m_iters = warp_m / 16;
    let n_iters = warp_n / 8;

    let _ = writeln!(
        out,
        "\n// Composable TiledGemm IR | Tile: {bm}x{bn}x{bk} ({stages} stages, swizzle={}) | A: {} | B: {} | C: {} | Tier: {}",
        spec.swizzle.keyword(),
        spec.act_enc,
        spec.weight_enc,
        spec.out_enc,
        tier.e2m1_decode_strategy()
    );

    let (a_name, b_name, c_name, m_name, n_name, k_name) = if spec.interleaved_scales {
        ("x_q", "w_q", "out", "m", "n", "k")
    } else {
        ("a", "b", "c", "M", "N", "K")
    };
    let out_codec = spec.out_codec().expect("validated output codec");
    let weight_codec = spec.weight_codec().expect("validated weight codec");

    let grid_x = (spec.n as u32).div_ceil(bn).max(1);
    let grid_y = (spec.m as u32).div_ceil(bm).max(1);

    let _ = writeln!(
        out,
        "extern \"C\" __global__ {attrs}\nvoid {sym}(\n    {sig}\n) {{"
    );
    let _ = writeln!(
        out,
        "    constexpr int kBm = {bm}, kBn = {bn}, kBk = {bk}, kStages = {stages};\n\
             constexpr int kWnWarps = {wn_warps}, kActiveWarps = {active_warps};\n\
             constexpr int kWarpM = {warp_m}, kWarpN = {warp_n};\n\
             constexpr int kMIters = {m_iters}, kNIters = {n_iters};"
    );

    if pdl_enabled {
        let _ = writeln!(out, "    siphon_dsl::pdl_wait();");
        if matches!(sched.pdl.trigger, PdlTrigger::EarlyStage(_)) {
            let _ = writeln!(out, "    siphon_dsl::pdl_trigger();");
        }
    }

    // Tile rasterization (with optional 2D L2 swizzle).
    if spec.swizzle == TiledGemmSwizzle::L2Raster {
        let _ = writeln!(
            out,
            "    constexpr int kGroupM = 8;\n\
                 const int num_tiles_n = static_cast<int>(gridDim.x);\n\
                 const int num_tiles_m = static_cast<int>(gridDim.y);\n\
                 const int linear_id = static_cast<int>(blockIdx.y) * num_tiles_n + static_cast<int>(blockIdx.x);\n\
                 const int group_size = kGroupM * num_tiles_n;\n\
                 const int group_id = linear_id / group_size;\n\
                 const int first_m = group_id * kGroupM;\n\
                 const int gm = (num_tiles_m - first_m < kGroupM) ? (num_tiles_m - first_m) : kGroupM;\n\
                 const int in_group = linear_id - group_id * group_size;\n\
                 const int tile_m0 = (first_m + (in_group % gm)) * kBm;\n\
                 const int tile_n0 = (in_group / gm) * kBn;"
        );
    } else {
        let _ = writeln!(
            out,
            "    const int tile_n0 = static_cast<int>(blockIdx.x) * kBn;\n\
                 const int tile_m0 = static_cast<int>(blockIdx.y) * kBm;"
        );
    }

    let _ = writeln!(
        out,
        "    const int tid = static_cast<int>(threadIdx.x);\n\
             const int warp = tid >> 5;\n\
             const int lane = tid & 31;\n\
             const int wm = warp / kWnWarps;\n\
             const int wn = warp % kWnWarps;\n\
             const int g = lane >> 2;\n\
             const int t = lane & 3;\n\
             const int warp_m0 = wm * kWarpM;\n\
             const int warp_n0 = wn * kWarpN;"
    );

    if is_8bit_tc {
        emit_8bit_mma_body(
            out, spec, sched, is_int8_tc, bk, a_name, b_name, c_name, m_name, n_name, k_name,
            &buf_encs, out_codec,
        );
    } else {
        emit_16bit_mma_body(
            out,
            spec,
            sched,
            bk,
            a_name,
            b_name,
            c_name,
            m_name,
            n_name,
            k_name,
            &buf_encs,
            weight_codec,
            out_codec,
        );
    }

    if pdl_enabled && matches!(sched.pdl.trigger, PdlTrigger::AfterStore) {
        let _ = writeln!(out, "    siphon_dsl::pdl_trigger();");
    }
    let _ = writeln!(out, "}}");

    [grid_x, grid_y, 1]
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::similar_names,
    reason = "Emits pipelined INT8 s8.s8.s32 and FP8 e4m3.e4m3.f32 m16n8k32 Tensor Core CUDA loop + TileExpr epilogue."
)]
fn emit_8bit_mma_body(
    out: &mut String,
    spec: &TiledGemmSpec,
    sched: &TileSchedule,
    is_int8_tc: bool,
    bk: u32,
    a_name: &str,
    b_name: &str,
    c_name: &str,
    m_name: &str,
    n_name: &str,
    k_name: &str,
    buf_encs: &BTreeMap<&str, QuantEncoding>,
    out_codec: FormatCodec,
) {
    let elem_ty = if is_int8_tc { "int8_t" } else { "uint8_t" };
    let acc_ty = if is_int8_tc { "int32_t" } else { "float" };
    let acc_zero = if is_int8_tc { "0" } else { "0.0f" };
    let smem_stride = bk + 16; // 16B-aligned, bank-conflict-free (12*g+t mod 32)
    let k_chunks = bk / 32;
    let threads = sched.block_threads.max(32);

    let _ = writeln!(
        out,
        "    constexpr int kSmemStride = {smem_stride};\n\
             constexpr int kThreads = {threads};\n\
             constexpr int kKChunks = {k_chunks};\n\
             __shared__ __align__(16) {elem_ty} smem_a[kStages][kBm * kSmemStride];\n\
             __shared__ __align__(16) {elem_ty} smem_b[kStages][kBn * kSmemStride];\n\
             const bool warp_active = warp < kActiveWarps;\n\
             {acc_ty} acc[kMIters][kNIters][4];\n\
         #pragma unroll\n\
             for (int mi = 0; mi < kMIters; ++mi) {{\n\
         #pragma unroll\n\
                 for (int ni = 0; ni < kNIters; ++ni) {{\n\
                     acc[mi][ni][0] = {acc_zero}; acc[mi][ni][1] = {acc_zero};\n\
                     acc[mi][ni][2] = {acc_zero}; acc[mi][ni][3] = {acc_zero};\n\
                 }}\n\
             }}"
    );

    // Stage loader helper (16B vectorized cp.async when aligned & non-transposed, scalar safe fallback).
    let load_a_elem = if spec.trans_a {
        format!(
            "{a_name}[static_cast<size_t>(gk) * static_cast<size_t>({m_name}) + static_cast<size_t>(gm)]"
        )
    } else {
        format!(
            "{a_name}[static_cast<size_t>(gm) * static_cast<size_t>({k_name}) + static_cast<size_t>(gk)]"
        )
    };
    let load_b_elem = if spec.trans_b {
        format!(
            "{b_name}[static_cast<size_t>(gn) * static_cast<size_t>({k_name}) + static_cast<size_t>(gk)]"
        )
    } else {
        format!(
            "{b_name}[static_cast<size_t>(gk) * static_cast<size_t>({n_name}) + static_cast<size_t>(gn)]"
        )
    };

    let vec16_a = !spec.trans_a;
    let vec16_b = spec.trans_b;
    let use_cp_async_pipe = vec16_a && vec16_b && sched.stages >= 2;
    let mma_asm = if is_int8_tc {
        "asm volatile(\n\
                     \"mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 \"\n\
                     \"{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\"\n\
                     : \"+r\"(acc[mi][ni][0]), \"+r\"(acc[mi][ni][1]), \"+r\"(acc[mi][ni][2]), \"+r\"(acc[mi][ni][3])\n\
                     : \"r\"(a_frag[mi][0]), \"r\"(a_frag[mi][1]), \"r\"(a_frag[mi][2]), \"r\"(a_frag[mi][3]),\n\
                       \"r\"(b0), \"r\"(b1));"
    } else {
        "asm volatile(\n\
                     \"mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 \"\n\
                     \"{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\"\n\
                     : \"+f\"(acc[mi][ni][0]), \"+f\"(acc[mi][ni][1]), \"+f\"(acc[mi][ni][2]), \"+f\"(acc[mi][ni][3])\n\
                     : \"r\"(a_frag[mi][0]), \"r\"(a_frag[mi][1]), \"r\"(a_frag[mi][2]), \"r\"(a_frag[mi][3]),\n\
                       \"r\"(b0), \"r\"(b1));"
    };

    if use_cp_async_pipe {
        let _ = writeln!(
            out,
            "    const int num_k_tiles = ({k_name} + kBk - 1) / kBk;\n\
                 if (num_k_tiles <= 0) return;\n\
                 const bool k_aligned16 = (({k_name} & 15) == 0);\n\
                 auto load_stage_async = [&](int s, int k0) {{\n\
                     constexpr int kVecA = (kBm * kBk) / 16;\n\
                     constexpr int kVecB = (kBn * kBk) / 16;\n\
             #pragma unroll\n\
                     for (int idx = tid; idx < kVecA; idx += kThreads) {{\n\
                         const int row = (idx * 16) / kBk;\n\
                         const int col = (idx * 16) % kBk;\n\
                         const int gm = tile_m0 + row;\n\
                         const int gk = k0 + col;\n\
                         const bool valid = (gm < {m_name}) && (gk + 16 <= {k_name});\n\
                         const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(&smem_a[s][row * kSmemStride + col]));\n\
                         const {elem_ty}* src = valid ? (&{a_name}[static_cast<size_t>(gm) * static_cast<size_t>({k_name}) + static_cast<size_t>(gk)]) : {a_name};\n\
                         const int sz = valid ? 16 : 0;\n\
                         asm volatile(\"cp.async.cg.shared.global [%0], [%1], 16, %2;\" : : \"r\"(dst), \"l\"(src), \"r\"(sz) : \"memory\");\n\
                     }}\n\
             #pragma unroll\n\
                     for (int idx = tid; idx < kVecB; idx += kThreads) {{\n\
                         const int row = (idx * 16) / kBk;\n\
                         const int col = (idx * 16) % kBk;\n\
                         const int gn = tile_n0 + row;\n\
                         const int gk = k0 + col;\n\
                         const bool valid = (gn < {n_name}) && (gk + 16 <= {k_name});\n\
                         const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(&smem_b[s][row * kSmemStride + col]));\n\
                         const {elem_ty}* src = valid ? (&{b_name}[static_cast<size_t>(gn) * static_cast<size_t>({k_name}) + static_cast<size_t>(gk)]) : {b_name};\n\
                         const int sz = valid ? 16 : 0;\n\
                         asm volatile(\"cp.async.cg.shared.global [%0], [%1], 16, %2;\" : : \"r\"(dst), \"l\"(src), \"r\"(sz) : \"memory\");\n\
                     }}\n\
                     asm volatile(\"cp.async.commit_group;\" ::: \"memory\");\n\
                 }};\n\
                 if (k_aligned16) {{\n\
                     load_stage_async(0, 0);\n\
                     int st = 0;\n\
                     for (int kt = 0; kt < num_k_tiles; ++kt) {{\n\
                         if (kt + 1 < num_k_tiles) {{\n\
                             load_stage_async((st + 1) % kStages, (kt + 1) * kBk);\n\
                             asm volatile(\"cp.async.wait_group 1;\" ::: \"memory\");\n\
                         }} else {{\n\
                             asm volatile(\"cp.async.wait_group 0;\" ::: \"memory\");\n\
                         }}\n\
                         __syncthreads();\n\
                         if (warp_active) {{\n\
             #pragma unroll\n\
                             for (int kc = 0; kc < kKChunks; ++kc) {{\n\
                                 const int k_off = kc * 32 + t * 4;\n\
                                 uint32_t a_frag[kMIters][4];\n\
             #pragma unroll\n\
                                 for (int mi = 0; mi < kMIters; ++mi) {{\n\
                                     const int r0 = warp_m0 + mi * 16 + g;\n\
                                     const int r1 = r0 + 8;\n\
                                     a_frag[mi][0] = *reinterpret_cast<const uint32_t*>(&smem_a[st][r0 * kSmemStride + k_off]);\n\
                                     a_frag[mi][1] = *reinterpret_cast<const uint32_t*>(&smem_a[st][r1 * kSmemStride + k_off]);\n\
                                     a_frag[mi][2] = *reinterpret_cast<const uint32_t*>(&smem_a[st][r0 * kSmemStride + k_off + 16]);\n\
                                     a_frag[mi][3] = *reinterpret_cast<const uint32_t*>(&smem_a[st][r1 * kSmemStride + k_off + 16]);\n\
                                 }}\n\
             #pragma unroll\n\
                                 for (int ni = 0; ni < kNIters; ++ni) {{\n\
                                     const int bn_row = warp_n0 + ni * 8 + g;\n\
                                     const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smem_b[st][bn_row * kSmemStride + k_off]);\n\
                                     const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smem_b[st][bn_row * kSmemStride + k_off + 16]);\n\
             #pragma unroll\n\
                                     for (int mi = 0; mi < kMIters; ++mi) {{\n\
                                         {mma_asm}\n\
                                     }}\n\
                                 }}\n\
                             }}\n\
                         }}\n\
                         __syncthreads();\n\
                         st = (st + 1) % kStages;\n\
                     }}\n\
                 }} else {{\n\
                     for (int kt = 0; kt < num_k_tiles; ++kt) {{\n\
                         const int k0 = kt * kBk;\n\
                         for (int idx = tid; idx < kBm * kBk; idx += kThreads) {{\n\
                             const int row = idx / kBk, col = idx % kBk;\n\
                             const int gm = tile_m0 + row, gk = k0 + col;\n\
                             smem_a[0][row * kSmemStride + col] = (gm < {m_name} && gk < {k_name}) ? {load_a_elem} : static_cast<{elem_ty}>(0);\n\
                         }}\n\
                         for (int idx = tid; idx < kBn * kBk; idx += kThreads) {{\n\
                             const int row = idx / kBk, col = idx % kBk;\n\
                             const int gn = tile_n0 + row, gk = k0 + col;\n\
                             smem_b[0][row * kSmemStride + col] = (gn < {n_name} && gk < {k_name}) ? {load_b_elem} : static_cast<{elem_ty}>(0);\n\
                         }}\n\
                         __syncthreads();\n\
                         if (warp_active) {{\n\
             #pragma unroll\n\
                             for (int kc = 0; kc < kKChunks; ++kc) {{\n\
                                 const int k_off = kc * 32 + t * 4;\n\
                                 uint32_t a_frag[kMIters][4];\n\
             #pragma unroll\n\
                                 for (int mi = 0; mi < kMIters; ++mi) {{\n\
                                     const int r0 = warp_m0 + mi * 16 + g;\n\
                                     const int r1 = r0 + 8;\n\
                                     a_frag[mi][0] = *reinterpret_cast<const uint32_t*>(&smem_a[0][r0 * kSmemStride + k_off]);\n\
                                     a_frag[mi][1] = *reinterpret_cast<const uint32_t*>(&smem_a[0][r1 * kSmemStride + k_off]);\n\
                                     a_frag[mi][2] = *reinterpret_cast<const uint32_t*>(&smem_a[0][r0 * kSmemStride + k_off + 16]);\n\
                                     a_frag[mi][3] = *reinterpret_cast<const uint32_t*>(&smem_a[0][r1 * kSmemStride + k_off + 16]);\n\
                                 }}\n\
             #pragma unroll\n\
                                 for (int ni = 0; ni < kNIters; ++ni) {{\n\
                                     const int bn_row = warp_n0 + ni * 8 + g;\n\
                                     const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smem_b[0][bn_row * kSmemStride + k_off]);\n\
                                     const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smem_b[0][bn_row * kSmemStride + k_off + 16]);\n\
             #pragma unroll\n\
                                     for (int mi = 0; mi < kMIters; ++mi) {{\n\
                                         {mma_asm}\n\
                                     }}\n\
                                 }}\n\
                             }}\n\
                         }}\n\
                         __syncthreads();\n\
                     }}\n\
                 }}"
        );
    } else {
        let _ = writeln!(
            out,
            "    auto load_stage = [&](int s, int k0) {{\n\
                     constexpr int kVecA = (kBm * kBk) / 16;\n\
                     constexpr int kVecB = (kBn * kBk) / 16;"
        );
        if vec16_a {
            let _ = writeln!(
                out,
                "        for (int idx = tid; idx < kVecA; idx += kThreads) {{\n\
                             const int row = (idx * 16) / kBk;\n\
                             const int col = (idx * 16) % kBk;\n\
                             const int gm = tile_m0 + row;\n\
                             const int gk = k0 + col;\n\
                             uint4* dst = reinterpret_cast<uint4*>(&smem_a[s][row * kSmemStride + col]);\n\
                             if (gm < {m_name} && gk + 16 <= {k_name}) {{\n\
                                 *dst = *reinterpret_cast<const uint4*>(&{a_name}[static_cast<size_t>(gm) * static_cast<size_t>({k_name}) + static_cast<size_t>(gk)]);\n\
                             }} else {{\n\
                                 {elem_ty} tmp[16];\n\
             #pragma unroll\n\
                                 for (int q = 0; q < 16; ++q) {{\n\
                                     const int gkq = gk + q;\n\
                                     tmp[q] = (gm < {m_name} && gkq < {k_name}) ? {a_name}[static_cast<size_t>(gm) * static_cast<size_t>({k_name}) + static_cast<size_t>(gkq)] : static_cast<{elem_ty}>(0);\n\
                                 }}\n\
                                 *dst = *reinterpret_cast<const uint4*>(tmp);\n\
                             }}\n\
                         }}"
            );
        } else {
            let _ = writeln!(
                out,
                "        for (int idx = tid; idx < kBm * kBk; idx += kThreads) {{\n\
                             const int row = idx / kBk;\n\
                             const int col = idx % kBk;\n\
                             const int gm = tile_m0 + row;\n\
                             const int gk = k0 + col;\n\
                             smem_a[s][row * kSmemStride + col] = (gm < {m_name} && gk < {k_name}) ? {load_a_elem} : static_cast<{elem_ty}>(0);\n\
                         }}"
            );
        }
        if vec16_b {
            let _ = writeln!(
                out,
                "        for (int idx = tid; idx < kVecB; idx += kThreads) {{\n\
                             const int row = (idx * 16) / kBk;\n\
                             const int col = (idx * 16) % kBk;\n\
                             const int gn = tile_n0 + row;\n\
                             const int gk = k0 + col;\n\
                             uint4* dst = reinterpret_cast<uint4*>(&smem_b[s][row * kSmemStride + col]);\n\
                             if (gn < {n_name} && gk + 16 <= {k_name}) {{\n\
                                 *dst = *reinterpret_cast<const uint4*>(&{b_name}[static_cast<size_t>(gn) * static_cast<size_t>({k_name}) + static_cast<size_t>(gk)]);\n\
                             }} else {{\n\
                                 {elem_ty} tmp[16];\n\
             #pragma unroll\n\
                                 for (int q = 0; q < 16; ++q) {{\n\
                                     const int gkq = gk + q;\n\
                                     tmp[q] = (gn < {n_name} && gkq < {k_name}) ? {b_name}[static_cast<size_t>(gn) * static_cast<size_t>({k_name}) + static_cast<size_t>(gkq)] : static_cast<{elem_ty}>(0);\n\
                                 }}\n\
                                 *dst = *reinterpret_cast<const uint4*>(tmp);\n\
                             }}\n\
                         }}"
            );
        } else {
            let _ = writeln!(
                out,
                "        for (int idx = tid; idx < kBn * kBk; idx += kThreads) {{\n\
                             const int row = idx / kBk;\n\
                             const int col = idx % kBk;\n\
                             const int gn = tile_n0 + row;\n\
                             const int gk = k0 + col;\n\
                             smem_b[s][row * kSmemStride + col] = (gn < {n_name} && gk < {k_name}) ? {load_b_elem} : static_cast<{elem_ty}>(0);\n\
                         }}"
            );
        }
        let _ = writeln!(out, "    }};");
        let _ = writeln!(
            out,
            "    const int num_k_tiles = ({k_name} + kBk - 1) / kBk;\n\
                 for (int kt = 0; kt < num_k_tiles; ++kt) {{\n\
                     const int st = kt % kStages;\n\
                     load_stage(st, kt * kBk);\n\
                     __syncthreads();\n\
                     if (warp_active) {{\n\
             #pragma unroll\n\
                         for (int kc = 0; kc < kKChunks; ++kc) {{\n\
                             const int k_off = kc * 32 + t * 4;\n\
                             uint32_t a_frag[kMIters][4];\n\
             #pragma unroll\n\
                             for (int mi = 0; mi < kMIters; ++mi) {{\n\
                                 const int r0 = warp_m0 + mi * 16 + g;\n\
                                 const int r1 = r0 + 8;\n\
                                 a_frag[mi][0] = *reinterpret_cast<const uint32_t*>(&smem_a[st][r0 * kSmemStride + k_off]);\n\
                                 a_frag[mi][1] = *reinterpret_cast<const uint32_t*>(&smem_a[st][r1 * kSmemStride + k_off]);\n\
                                 a_frag[mi][2] = *reinterpret_cast<const uint32_t*>(&smem_a[st][r0 * kSmemStride + k_off + 16]);\n\
                                 a_frag[mi][3] = *reinterpret_cast<const uint32_t*>(&smem_a[st][r1 * kSmemStride + k_off + 16]);\n\
                             }}\n\
             #pragma unroll\n\
                             for (int ni = 0; ni < kNIters; ++ni) {{\n\
                                 const int bn_row = warp_n0 + ni * 8 + g;\n\
                                 const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smem_b[st][bn_row * kSmemStride + k_off]);\n\
                                 const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smem_b[st][bn_row * kSmemStride + k_off + 16]);\n\
             #pragma unroll\n\
                                 for (int mi = 0; mi < kMIters; ++mi) {{\n\
                                     {mma_asm}\n\
                                 }}\n\
                             }}\n\
                         }}\n\
                     }}\n\
                     __syncthreads();\n\
                 }}"
        );
    }

    emit_epilogue_store(
        out, spec, c_name, m_name, n_name, buf_encs, out_codec, false,
    );
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Emits pipelined BF16/F16/Quant-dequant m16n8k16 Tensor Core CUDA loop + TileExpr epilogue."
)]
fn emit_16bit_mma_body(
    out: &mut String,
    spec: &TiledGemmSpec,
    sched: &TileSchedule,
    bk: u32,
    a_name: &str,
    b_name: &str,
    c_name: &str,
    m_name: &str,
    n_name: &str,
    k_name: &str,
    buf_encs: &BTreeMap<&str, QuantEncoding>,
    weight_codec: FormatCodec,
    out_codec: FormatCodec,
) {
    let is_f16 = spec.act_enc == QuantEncoding::F16 && spec.weight_enc == QuantEncoding::F16;
    let stage_ty = if is_f16 { "__half" } else { "__nv_bfloat16" };
    let mma_op = if is_f16 {
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32"
    } else {
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32"
    };
    let encode_stage = |expr: &str| -> String {
        if is_f16 {
            format!("__float2half_rn({expr})")
        } else {
            format!("siphon_dsl::f32_to_bf16({expr})")
        }
    };
    let smem_stride = bk + 8; // 16B-aligned, bank-conflict-free for 16-bit elements
    let k_chunks = bk / 16;
    let threads = sched.block_threads.max(32);

    let _ = writeln!(
        out,
        "    constexpr int kSmemStride = {smem_stride};\n\
             constexpr int kThreads = {threads};\n\
             constexpr int kKChunks = {k_chunks};\n\
             __shared__ __align__(16) {stage_ty} smem_a[kStages][kBm * kSmemStride];\n\
             __shared__ __align__(16) {stage_ty} smem_b[kStages][kBn * kSmemStride];\n\
             const bool warp_active = warp < kActiveWarps;\n\
             float acc[kMIters][kNIters][4];\n\
         #pragma unroll\n\
             for (int mi = 0; mi < kMIters; ++mi) {{\n\
         #pragma unroll\n\
                 for (int ni = 0; ni < kNIters; ++ni) {{\n\
                     acc[mi][ni][0] = 0.0f; acc[mi][ni][1] = 0.0f;\n\
                     acc[mi][ni][2] = 0.0f; acc[mi][ni][3] = 0.0f;\n\
                 }}\n\
             }}"
    );

    let a_fast_u4 = !spec.trans_a
        && matches!(
            (spec.act_enc, is_f16),
            (QuantEncoding::Bf16, false) | (QuantEncoding::F16, true)
        );
    let b_fast_u4 = spec.trans_b
        && matches!(
            (spec.weight_enc, is_f16),
            (QuantEncoding::Bf16, false) | (QuantEncoding::F16, true)
        );

    let _ = writeln!(out, "    auto load_stage = [&](int s, int k0) {{");
    if a_fast_u4 {
        let _ = writeln!(
            out,
            "        constexpr int kVecA = (kBm * kBk) / 8;\n\
                 for (int idx = tid; idx < kVecA; idx += kThreads) {{\n\
                     const int row = (idx * 8) / kBk;\n\
                     const int col = (idx * 8) % kBk;\n\
                     const int gm = tile_m0 + row;\n\
                     const int gk = k0 + col;\n\
                     uint4* dst = reinterpret_cast<uint4*>(&smem_a[s][row * kSmemStride + col]);\n\
                     if (gm < {m_name} && gk + 8 <= {k_name}) {{\n\
                         *dst = *reinterpret_cast<const uint4*>(&{a_name}[static_cast<size_t>(gm) * static_cast<size_t>({k_name}) + static_cast<size_t>(gk)]);\n\
                     }} else {{\n\
                         {stage_ty} tmp[8];\n\
         #pragma unroll\n\
                         for (int q = 0; q < 8; ++q) {{\n\
                             const int gkq = gk + q;\n\
                             tmp[q] = (gm < {m_name} && gkq < {k_name}) ? {a_name}[static_cast<size_t>(gm) * static_cast<size_t>({k_name}) + static_cast<size_t>(gkq)] : {};\n\
                         }}\n\
                         *dst = *reinterpret_cast<const uint4*>(tmp);\n\
                     }}\n\
                 }}",
            encode_stage("0.0f")
        );
    } else {
        let act_codec = spec.act_codec().expect("validated act codec");
        let raw_a = if spec.trans_a {
            format!(
                "{a_name}[static_cast<size_t>(gk) * static_cast<size_t>({m_name}) + static_cast<size_t>(gm)]"
            )
        } else {
            format!(
                "{a_name}[static_cast<size_t>(gm) * static_cast<size_t>({k_name}) + static_cast<size_t>(gk)]"
            )
        };
        let dec_a = act_codec.cuda_decode_scalar(&raw_a);
        let _ = writeln!(
            out,
            "        for (int idx = tid; idx < kBm * kBk; idx += kThreads) {{\n\
                     const int row = idx / kBk;\n\
                     const int col = idx % kBk;\n\
                     const int gm = tile_m0 + row;\n\
                     const int gk = k0 + col;\n\
                     const float fv = (gm < {m_name} && gk < {k_name}) ? {dec_a} : 0.0f;\n\
                     smem_a[s][row * kSmemStride + col] = {};\n\
                 }}",
            encode_stage("fv")
        );
    }

    if b_fast_u4 {
        let _ = writeln!(
            out,
            "        constexpr int kVecB = (kBn * kBk) / 8;\n\
                 for (int idx = tid; idx < kVecB; idx += kThreads) {{\n\
                     const int row = (idx * 8) / kBk;\n\
                     const int col = (idx * 8) % kBk;\n\
                     const int gn = tile_n0 + row;\n\
                     const int gk = k0 + col;\n\
                     uint4* dst = reinterpret_cast<uint4*>(&smem_b[s][row * kSmemStride + col]);\n\
                     if (gn < {n_name} && gk + 8 <= {k_name}) {{\n\
                         *dst = *reinterpret_cast<const uint4*>(&{b_name}[static_cast<size_t>(gn) * static_cast<size_t>({k_name}) + static_cast<size_t>(gk)]);\n\
                     }} else {{\n\
                         {stage_ty} tmp[8];\n\
         #pragma unroll\n\
                         for (int q = 0; q < 8; ++q) {{\n\
                             const int gkq = gk + q;\n\
                             tmp[q] = (gn < {n_name} && gkq < {k_name}) ? {b_name}[static_cast<size_t>(gn) * static_cast<size_t>({k_name}) + static_cast<size_t>(gkq)] : {};\n\
                         }}\n\
                         *dst = *reinterpret_cast<const uint4*>(tmp);\n\
                     }}\n\
                 }}",
            encode_stage("0.0f")
        );
    } else if spec.weight_enc == QuantEncoding::Nvfp4 {
        let _ = writeln!(
            out,
            "        const size_t k_bytes = static_cast<size_t>({k_name}) >> 1;\n\
                 const size_t k_groups = static_cast<size_t>({k_name}) >> 4;\n\
                 for (int idx = tid; idx < kBn * (kBk / 2); idx += kThreads) {{\n\
                     const int row = idx / (kBk / 2);\n\
                     const int byte_col = idx % (kBk / 2);\n\
                     const int gn = tile_n0 + row;\n\
                     const int gk0 = k0 + byte_col * 2;\n\
                     float v0 = 0.0f, v1 = 0.0f;\n\
                     if (gn < {n_name} && gk0 + 1 < {k_name}) {{\n\
                         const uint8_t packed = {b_name}[static_cast<size_t>(gn) * k_bytes + static_cast<size_t>(gk0 >> 1)];\n\
                         const float sc = siphon_dsl::e4m3_to_f32(b_scales[static_cast<size_t>(gn) * k_groups + static_cast<size_t>(gk0 >> 4)]);\n\
                         const float2 pair = siphon_dsl::e2m1x2_to_float2(packed);\n\
                         v0 = pair.x * sc;\n\
                         v1 = pair.y * sc;\n\
                     }}\n\
                     smem_b[s][row * kSmemStride + byte_col * 2 + 0] = {};\n\
                     smem_b[s][row * kSmemStride + byte_col * 2 + 1] = {};\n\
                 }}",
            encode_stage("v0"),
            encode_stage("v1")
        );
    } else if spec.weight_enc == QuantEncoding::Mxfp8 {
        let _ = writeln!(
            out,
            "        const size_t k_groups = static_cast<size_t>({k_name}) >> 5;\n\
                 for (int idx = tid; idx < kBn * kBk; idx += kThreads) {{\n\
                     const int row = idx / kBk;\n\
                     const int col = idx % kBk;\n\
                     const int gn = tile_n0 + row;\n\
                     const int gk = k0 + col;\n\
                     float fv = 0.0f;\n\
                     if (gn < {n_name} && gk < {k_name}) {{\n\
                         const float raw = siphon_dsl::e4m3_to_f32({b_name}[static_cast<size_t>(gn) * static_cast<size_t>({k_name}) + static_cast<size_t>(gk)]);\n\
                         const float sc = siphon_dsl::ue8m0_to_f32(b_scales[static_cast<size_t>(gn) * k_groups + static_cast<size_t>(gk >> 5)]);\n\
                         fv = raw * sc;\n\
                     }}\n\
                     smem_b[s][row * kSmemStride + col] = {};\n\
                 }}",
            encode_stage("fv")
        );
    } else {
        let raw_b = if spec.trans_b {
            format!(
                "{b_name}[static_cast<size_t>(gn) * static_cast<size_t>({k_name}) + static_cast<size_t>(gk)]"
            )
        } else {
            format!(
                "{b_name}[static_cast<size_t>(gk) * static_cast<size_t>({n_name}) + static_cast<size_t>(gn)]"
            )
        };
        let dec_b = weight_codec.cuda_decode_scalar(&raw_b);
        let _ = writeln!(
            out,
            "        for (int idx = tid; idx < kBn * kBk; idx += kThreads) {{\n\
                     const int row = idx / kBk;\n\
                     const int col = idx % kBk;\n\
                     const int gn = tile_n0 + row;\n\
                     const int gk = k0 + col;\n\
                     const float fv = (gn < {n_name} && gk < {k_name}) ? {dec_b} : 0.0f;\n\
                     smem_b[s][row * kSmemStride + col] = {};\n\
                 }}",
            encode_stage("fv")
        );
    }
    let _ = writeln!(out, "    }};");

    let _ = writeln!(
        out,
        "    const int num_k_tiles = ({k_name} + kBk - 1) / kBk;\n\
             for (int kt = 0; kt < num_k_tiles; ++kt) {{\n\
                 const int st = kt % kStages;\n\
                 load_stage(st, kt * kBk);\n\
                 __syncthreads();\n\
                 if (warp_active) {{\n\
         #pragma unroll\n\
                     for (int kc = 0; kc < kKChunks; ++kc) {{\n\
                         const int k_off = kc * 16 + t * 2;\n\
                         uint32_t a_frag[kMIters][4];\n\
         #pragma unroll\n\
                         for (int mi = 0; mi < kMIters; ++mi) {{\n\
                             const int r0 = warp_m0 + mi * 16 + g;\n\
                             const int r1 = r0 + 8;\n\
                             a_frag[mi][0] = *reinterpret_cast<const uint32_t*>(&smem_a[st][r0 * kSmemStride + k_off]);\n\
                             a_frag[mi][1] = *reinterpret_cast<const uint32_t*>(&smem_a[st][r1 * kSmemStride + k_off]);\n\
                             a_frag[mi][2] = *reinterpret_cast<const uint32_t*>(&smem_a[st][r0 * kSmemStride + k_off + 8]);\n\
                             a_frag[mi][3] = *reinterpret_cast<const uint32_t*>(&smem_a[st][r1 * kSmemStride + k_off + 8]);\n\
                         }}\n\
         #pragma unroll\n\
                         for (int ni = 0; ni < kNIters; ++ni) {{\n\
                             const int bn_row = warp_n0 + ni * 8 + g;\n\
                             const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smem_b[st][bn_row * kSmemStride + k_off]);\n\
                             const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smem_b[st][bn_row * kSmemStride + k_off + 8]);\n\
         #pragma unroll\n\
                             for (int mi = 0; mi < kMIters; ++mi) {{\n\
                                 asm volatile(\n\
                                     \"{mma_op} \"\n\
                                     \"{{%0,%1,%2,%3}}, {{%4,%5,%6,%7}}, {{%8,%9}}, {{%0,%1,%2,%3}};\"\n\
                                     : \"+f\"(acc[mi][ni][0]), \"+f\"(acc[mi][ni][1]), \"+f\"(acc[mi][ni][2]), \"+f\"(acc[mi][ni][3])\n\
                                     : \"r\"(a_frag[mi][0]), \"r\"(a_frag[mi][1]), \"r\"(a_frag[mi][2]), \"r\"(a_frag[mi][3]),\n\
                                       \"r\"(b0), \"r\"(b1));\n\
                             }}\n\
                         }}\n\
                     }}\n\
                 }}\n\
                 __syncthreads();\n\
             }}"
    );

    let has_outer = !spec.interleaved_scales && weight_codec.has_outer_scale();
    emit_epilogue_store(
        out, spec, c_name, m_name, n_name, buf_encs, out_codec, has_outer,
    );
}

#[expect(
    clippy::too_many_arguments,
    reason = "Renders the inline TileExpr epilogue over all 4 MMA accumulator outputs per (mi, ni) tile."
)]
fn emit_epilogue_store(
    out: &mut String,
    spec: &TiledGemmSpec,
    c_name: &str,
    m_name: &str,
    n_name: &str,
    buf_encs: &BTreeMap<&str, QuantEncoding>,
    out_codec: FormatCodec,
    has_outer: bool,
) {
    let mut acc_map = BTreeMap::new();
    acc_map.insert("acc", "val");
    if has_outer {
        acc_map.insert("outer_scale", "outer_val");
    }
    let ep_expr = if let Some(ref expr) = spec.epilogue {
        emit_cuda_epilogue_expr(expr, &acc_map, buf_encs, "gr", "0", "gc")
    } else if has_outer {
        "(val * outer_val)".to_owned()
    } else {
        "val".to_owned()
    };

    let _ = writeln!(
        out,
        "    if (warp_active) {{\n\
                 auto store_elem = [&](int gr, int gc, float val) {{"
    );
    if has_outer {
        let _ = writeln!(
            out,
            "            const float outer_val = (b_outer != nullptr) ? b_outer[gc] : 1.0f;"
        );
    }
    let _ = writeln!(out, "            float res = {ep_expr};");
    if spec.accumulate {
        let existing = out_codec.cuda_decode_scalar(&format!(
            "{c_name}[static_cast<size_t>(gr) * static_cast<size_t>({n_name}) + static_cast<size_t>(gc)]"
        ));
        let _ = writeln!(out, "            res += {existing};");
    }
    let encoded = out_codec.cuda_encode_scalar("res");
    let _ = writeln!(
        out,
        "            {c_name}[static_cast<size_t>(gr) * static_cast<size_t>({n_name}) + static_cast<size_t>(gc)] = {encoded};\n\
                 }};\n\
         #pragma unroll\n\
                 for (int mi = 0; mi < kMIters; ++mi) {{\n\
                     const int r0 = tile_m0 + warp_m0 + mi * 16 + g;\n\
                     const int r1 = r0 + 8;\n\
         #pragma unroll\n\
                     for (int ni = 0; ni < kNIters; ++ni) {{\n\
                         const int c0 = tile_n0 + warp_n0 + ni * 8 + 2 * t;\n\
                         const int c1 = c0 + 1;\n\
                         if (r0 < {m_name}) {{\n\
                             if (c0 < {n_name}) store_elem(r0, c0, static_cast<float>(acc[mi][ni][0]));\n\
                             if (c1 < {n_name}) store_elem(r0, c1, static_cast<float>(acc[mi][ni][1]));\n\
                         }}\n\
                         if (r1 < {m_name}) {{\n\
                             if (c0 < {n_name}) store_elem(r1, c0, static_cast<float>(acc[mi][ni][2]));\n\
                             if (c1 < {n_name}) store_elem(r1, c1, static_cast<float>(acc[mi][ni][3]));\n\
                         }}\n\
                     }}\n\
                 }}\n\
             }}"
    );
}

/// Emits dense BF16 `u32_dims` GEMM kernels (`laminar_gemm_bf16` Split-K Tensor Core / M=1 GEMV and
/// `laminar_gemm_bf16_small_n` 8-warp K-reduction small-N GEMM) with 0 spills on `sm_89` & `sm_120a`.
#[expect(
    clippy::too_many_lines,
    reason = "Emits exact zero-spill Split-K BF16 Tensor Core and small-N K-reduction CUDA kernels."
)]
fn emit_u32_bf16_gemm_cuda(
    out: &mut String,
    sym: &str,
    spec: &TiledGemmSpec,
    sig: &str,
    attrs: &str,
) -> [u32; 3] {
    if spec.bm <= 4 && spec.bn <= 8 {
        let _ = writeln!(
            out,
            "\n// Composable TiledGemm IR (dense BF16 small-N K-reduction, BM=2, BN=4, 8 warps)\n\
             extern \"C\" __global__ {attrs} void {sym}(\n\
                 {sig}\n\
             ) {{\n\
                 constexpr uint32_t kBm = 2u;\n\
                 constexpr uint32_t kBn = 4u;\n\
                 const uint32_t n0 = blockIdx.x * kBn;\n\
                 const uint32_t m0 = blockIdx.y * kBm;\n\
                 if (n0 >= n || m0 >= m) return;\n\
                 const uint32_t tid = threadIdx.x;\n\
                 const uint32_t warp = tid >> 5u;\n\
                 const uint32_t lane = tid & 31u;\n\
                 float acc[kBm][kBn];\n\
                 #pragma unroll\n\
                 for (uint32_t mi = 0u; mi < kBm; ++mi) {{\n\
                     #pragma unroll\n\
                     for (uint32_t ni = 0u; ni < kBn; ++ni) acc[mi][ni] = 0.0f;\n\
                 }}\n\
                 const __nv_bfloat16* x_rows[kBm];\n\
                 const __nv_bfloat16* w_rows[kBn];\n\
                 #pragma unroll\n\
                 for (uint32_t mi = 0u; mi < kBm; ++mi) {{\n\
                     const uint32_t mr = min(m0 + mi, m - 1u);\n\
                     x_rows[mi] = x + static_cast<uint64_t>(mr) * static_cast<uint64_t>(k);\n\
                 }}\n\
                 #pragma unroll\n\
                 for (uint32_t ni = 0u; ni < kBn; ++ni) {{\n\
                     const uint32_t nr = min(n0 + ni, n - 1u);\n\
                     w_rows[ni] = w + static_cast<uint64_t>(nr) * static_cast<uint64_t>(k);\n\
                 }}\n\
                 if ((k & 7u) == 0u) {{\n\
                     const uint32_t n_vec = k >> 3u;\n\
                     const uint4* xp0 = reinterpret_cast<const uint4*>(x_rows[0]);\n\
                     const uint4* xp1 = reinterpret_cast<const uint4*>(x_rows[1]);\n\
                     const uint4* wp[kBn] = {{\n\
                         reinterpret_cast<const uint4*>(w_rows[0]),\n\
                         reinterpret_cast<const uint4*>(w_rows[1]),\n\
                         reinterpret_cast<const uint4*>(w_rows[2]),\n\
                         reinterpret_cast<const uint4*>(w_rows[3]),\n\
                     }};\n\
                     for (uint32_t i = tid; i < n_vec; i += 256u) {{\n\
                         const uint4 x0 = __ldg(xp0 + i);\n\
                         const uint4 x1 = __ldg(xp1 + i);\n\
                         #pragma unroll\n\
                         for (uint32_t ni = 0u; ni < kBn; ++ni) {{\n\
                             const uint4 wv = __ldg(wp[ni] + i);\n\
                             const float w0 = siphon_dsl::bf16_lo(wv.x), w1 = siphon_dsl::bf16_hi(wv.x);\n\
                             const float w2 = siphon_dsl::bf16_lo(wv.y), w3 = siphon_dsl::bf16_hi(wv.y);\n\
                             const float w4 = siphon_dsl::bf16_lo(wv.z), w5 = siphon_dsl::bf16_hi(wv.z);\n\
                             const float w6 = siphon_dsl::bf16_lo(wv.w), w7 = siphon_dsl::bf16_hi(wv.w);\n\
                             float a0 = acc[0][ni];\n\
                             a0 = fmaf(siphon_dsl::bf16_lo(x0.x), w0, a0);\n\
                             a0 = fmaf(siphon_dsl::bf16_hi(x0.x), w1, a0);\n\
                             a0 = fmaf(siphon_dsl::bf16_lo(x0.y), w2, a0);\n\
                             a0 = fmaf(siphon_dsl::bf16_hi(x0.y), w3, a0);\n\
                             a0 = fmaf(siphon_dsl::bf16_lo(x0.z), w4, a0);\n\
                             a0 = fmaf(siphon_dsl::bf16_hi(x0.z), w5, a0);\n\
                             a0 = fmaf(siphon_dsl::bf16_lo(x0.w), w6, a0);\n\
                             a0 = fmaf(siphon_dsl::bf16_hi(x0.w), w7, a0);\n\
                             acc[0][ni] = a0;\n\
                             float a1 = acc[1][ni];\n\
                             a1 = fmaf(siphon_dsl::bf16_lo(x1.x), w0, a1);\n\
                             a1 = fmaf(siphon_dsl::bf16_hi(x1.x), w1, a1);\n\
                             a1 = fmaf(siphon_dsl::bf16_lo(x1.y), w2, a1);\n\
                             a1 = fmaf(siphon_dsl::bf16_hi(x1.y), w3, a1);\n\
                             a1 = fmaf(siphon_dsl::bf16_lo(x1.z), w4, a1);\n\
                             a1 = fmaf(siphon_dsl::bf16_hi(x1.z), w5, a1);\n\
                             a1 = fmaf(siphon_dsl::bf16_lo(x1.w), w6, a1);\n\
                             a1 = fmaf(siphon_dsl::bf16_hi(x1.w), w7, a1);\n\
                             acc[1][ni] = a1;\n\
                         }}\n\
                     }}\n\
                 }} else {{\n\
                     for (uint32_t c = tid; c < k; c += 256u) {{\n\
                         const float xv0 = __bfloat162float(x_rows[0][c]);\n\
                         const float xv1 = __bfloat162float(x_rows[1][c]);\n\
                         #pragma unroll\n\
                         for (uint32_t ni = 0u; ni < kBn; ++ni) {{\n\
                             const float wv = __bfloat162float(w_rows[ni][c]);\n\
                             acc[0][ni] = fmaf(xv0, wv, acc[0][ni]);\n\
                             acc[1][ni] = fmaf(xv1, wv, acc[1][ni]);\n\
                         }}\n\
                     }}\n\
                 }}\n\
                 __shared__ float s_red[8u][kBm * kBn];\n\
                 #pragma unroll\n\
                 for (uint32_t mi = 0u; mi < kBm; ++mi) {{\n\
                     #pragma unroll\n\
                     for (uint32_t ni = 0u; ni < kBn; ++ni) {{\n\
                         const float v = siphon_dsl::warp_sum_f32(acc[mi][ni]);\n\
                         if (lane == 0u) s_red[warp][mi * kBn + ni] = v;\n\
                     }}\n\
                 }}\n\
                 __syncthreads();\n\
                 if (tid < kBm * kBn) {{\n\
                     const uint32_t mi = tid / kBn;\n\
                     const uint32_t ni = tid % kBn;\n\
                     float tot = 0.0f;\n\
                     #pragma unroll\n\
                     for (uint32_t wi = 0u; wi < 8u; ++wi) tot += s_red[wi][tid];\n\
                     if (m0 + mi < m && n0 + ni < n) {{\n\
                         y[static_cast<uint64_t>(m0 + mi) * static_cast<uint64_t>(n) + (n0 + ni)] = __float2bfloat16_rn(tot);\n\
                     }}\n\
                 }}\n\
             }}"
        );
        return [
            u32::try_from(spec.n.div_ceil(4)).unwrap_or(1).max(1),
            u32::try_from(spec.m.div_ceil(2)).unwrap_or(1).max(1),
            1,
        ];
    }

    let _ = writeln!(
        out,
        "\n// Composable TiledGemm IR (dense BF16 M=1 GEMV + 16-row Split-K Tensor Core GEMM)\n\
         extern \"C\" __global__ {attrs} void {sym}(\n\
             {sig}\n\
         ) {{\n\
             const uint32_t tid = threadIdx.x;\n\
             const uint32_t warp = tid >> 5u;\n\
             const uint32_t lane = tid & 31u;\n\
             if (m == 1u) {{\n\
                 const uint32_t row = blockIdx.x * 4u + warp;\n\
                 if (row >= n) return;\n\
                 const __nv_bfloat16* wr = w + static_cast<uint64_t>(row) * static_cast<uint64_t>(k);\n\
                 float acc = 0.0f;\n\
                 if ((k & 7u) == 0u) {{\n\
                     const uint32_t n_vec = k >> 3u;\n\
                     const uint4* wv = reinterpret_cast<const uint4*>(wr);\n\
                     const uint4* xv = reinterpret_cast<const uint4*>(x);\n\
                     for (uint32_t i = lane; i < n_vec; i += 32u) {{\n\
                         const uint4 a = wv[i];\n\
                         const uint4 b = xv[i];\n\
                         acc = fmaf(siphon_dsl::bf16_lo(a.x), siphon_dsl::bf16_lo(b.x), acc);\n\
                         acc = fmaf(siphon_dsl::bf16_hi(a.x), siphon_dsl::bf16_hi(b.x), acc);\n\
                         acc = fmaf(siphon_dsl::bf16_lo(a.y), siphon_dsl::bf16_lo(b.y), acc);\n\
                         acc = fmaf(siphon_dsl::bf16_hi(a.y), siphon_dsl::bf16_hi(b.y), acc);\n\
                         acc = fmaf(siphon_dsl::bf16_lo(a.z), siphon_dsl::bf16_lo(b.z), acc);\n\
                         acc = fmaf(siphon_dsl::bf16_hi(a.z), siphon_dsl::bf16_hi(b.z), acc);\n\
                         acc = fmaf(siphon_dsl::bf16_lo(a.w), siphon_dsl::bf16_lo(b.w), acc);\n\
                         acc = fmaf(siphon_dsl::bf16_hi(a.w), siphon_dsl::bf16_hi(b.w), acc);\n\
                     }}\n\
                 }} else {{\n\
                     for (uint32_t c = lane; c < k; c += 32u) {{\n\
                         acc = fmaf(__bfloat162float(wr[c]), __bfloat162float(x[c]), acc);\n\
                     }}\n\
                 }}\n\
                 acc = siphon_dsl::warp_sum_f32(acc);\n\
                 if (lane == 0u) y[row] = __float2bfloat16_rn(acc);\n\
                 return;\n\
             }}\n\
             if ((k & 63u) == 0u) {{\n\
                 constexpr uint32_t kSlots = 2u;\n\
                 constexpr uint32_t kSlotVecs = 128u;\n\
                 __shared__ __align__(128) uint4 ring[4u * kSlots * kSlotVecs];\n\
                 const uint32_t g = lane >> 2u;\n\
                 const uint32_t t = lane & 3u;\n\
                 const uint32_t r0 = blockIdx.x * 16u;\n\
                 const uint32_t m0 = blockIdx.y * 16u;\n\
                 const uint32_t k_stages = k >> 6u;\n\
                 const uint32_t stages = (k_stages > warp) ? ((k_stages - warp + 3u) >> 2u) : 0u;\n\
                 uint4* buf = ring + warp * kSlots * kSlotVecs;\n\
                 const uint64_t policy = siphon_dsl::evict_first_policy();\n\
                 auto issue = [&](uint32_t i) {{\n\
                     if (i < stages) {{\n\
                         const uint32_t st = warp + i * 4u;\n\
                         uint4* slot = buf + (i & 1u) * kSlotVecs;\n\
                         #pragma unroll\n\
                         for (uint32_t q = 0u; q < 4u; ++q) {{\n\
                             const uint32_t idx = q * 32u + lane;\n\
                             const uint32_t r = idx >> 3u;\n\
                             const uint32_t c = idx & 7u;\n\
                             const uint32_t row = min(r0 + r, n - 1u);\n\
                             siphon_dsl::cp_async16_cg_evict_ptr(\n\
                                 slot + r * 8u + c,\n\
                                 w + static_cast<uint64_t>(row) * static_cast<uint64_t>(k) + st * 64u + c * 8u,\n\
                                 policy\n\
                             );\n\
                         }}\n\
                     }}\n\
                     siphon_dsl::cp_async_commit();\n\
                 }};\n\
                 issue(0u);\n\
                 const uint32_t col_row0 = m0 + g;\n\
                 const uint32_t col_row1 = m0 + g + 8u;\n\
                 const bool live0 = col_row0 < m;\n\
                 const bool live1 = col_row1 < m;\n\
                 const uint4* xp0 = reinterpret_cast<const uint4*>(x + static_cast<uint64_t>(live0 ? col_row0 : 0u) * static_cast<uint64_t>(k));\n\
                 const uint4* xp1 = reinterpret_cast<const uint4*>(x + static_cast<uint64_t>(live1 ? col_row1 : 0u) * static_cast<uint64_t>(k));\n\
                 float acc0[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};\n\
                 float acc1[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};\n\
                 for (uint32_t i = 0u; i < stages; ++i) {{\n\
                     issue(i + 1u);\n\
                     const uint32_t st = warp + i * 4u;\n\
                     siphon_dsl::cp_async_wait_n<1>();\n\
                     __syncwarp();\n\
                     const uint4* slot = buf + (i & 1u) * kSlotVecs;\n\
                     #pragma unroll\n\
                     for (uint32_t kk = 0u; kk < 4u; ++kk) {{\n\
                         const uint32_t k0 = kk * 16u;\n\
                         const uint32_t* w0 = reinterpret_cast<const uint32_t*>(slot + g * 8u) + (k0 >> 1u);\n\
                         const uint32_t* w8 = reinterpret_cast<const uint32_t*>(slot + (g + 8u) * 8u) + (k0 >> 1u);\n\
                         const uint32_t a0 = w0[t];\n\
                         const uint32_t a1 = w8[t];\n\
                         const uint32_t a2 = w0[t + 4u];\n\
                         const uint32_t a3 = w8[t + 4u];\n\
                         const uint32_t xv_off = (st * 64u + k0) >> 3u;\n\
                         uint32_t b00 = 0u, b01 = 0u, b10 = 0u, b11 = 0u;\n\
                         if (live0) {{\n\
                             const uint32_t* xr0 = reinterpret_cast<const uint32_t*>(xp0 + xv_off);\n\
                             b00 = xr0[t];\n\
                             b01 = xr0[t + 4u];\n\
                         }}\n\
                         if (live1) {{\n\
                             const uint32_t* xr1 = reinterpret_cast<const uint32_t*>(xp1 + xv_off);\n\
                             b10 = xr1[t];\n\
                             b11 = xr1[t + 4u];\n\
                         }}\n\
                         siphon_dsl::mma_bf16_m16n8k16(acc0, a0, a1, a2, a3, b00, b01);\n\
                         siphon_dsl::mma_bf16_m16n8k16(acc1, a0, a1, a2, a3, b10, b11);\n\
                     }}\n\
                     __syncwarp();\n\
                 }}\n\
                 siphon_dsl::cp_async_wait_n<0>();\n\
                 __syncthreads();\n\
                 float4* red = reinterpret_cast<float4*>(ring);\n\
                 red[(warp * 2u + 0u) * 32u + lane] = make_float4(acc0[0], acc0[1], acc0[2], acc0[3]);\n\
                 red[(warp * 2u + 1u) * 32u + lane] = make_float4(acc1[0], acc1[1], acc1[2], acc1[3]);\n\
                 __syncthreads();\n\
                 if (warp != 0u) return;\n\
                 #pragma unroll\n\
                 for (uint32_t wi = 1u; wi < 4u; ++wi) {{\n\
                     const float4 p0 = red[(wi * 2u + 0u) * 32u + lane];\n\
                     const float4 p1 = red[(wi * 2u + 1u) * 32u + lane];\n\
                     acc0[0] += p0.x; acc0[1] += p0.y; acc0[2] += p0.z; acc0[3] += p0.w;\n\
                     acc1[0] += p1.x; acc1[1] += p1.y; acc1[2] += p1.z; acc1[3] += p1.w;\n\
                 }}\n\
                 const uint32_t row0 = r0 + g;\n\
                 const uint32_t row8 = row0 + 8u;\n\
                 #pragma unroll\n\
                 for (uint32_t e = 0u; e < 4u; ++e) {{\n\
                     const uint32_t col0 = m0 + 2u * t + (e & 1u);\n\
                     const uint32_t col1 = m0 + 8u + 2u * t + (e & 1u);\n\
                     const uint32_t row = (e < 2u) ? row0 : row8;\n\
                     if (row < n) {{\n\
                         if (col0 < m) y[static_cast<uint64_t>(col0) * static_cast<uint64_t>(n) + row] = __float2bfloat16_rn(acc0[e]);\n\
                         if (col1 < m) y[static_cast<uint64_t>(col1) * static_cast<uint64_t>(n) + row] = __float2bfloat16_rn(acc1[e]);\n\
                     }}\n\
                 }}\n\
                 return;\n\
             }}\n\
             const uint32_t n0 = blockIdx.x * 16u;\n\
             const uint32_t m0 = blockIdx.y * 16u;\n\
             const uint32_t row = n0 + (tid >> 3u);\n\
             const uint32_t col = m0 + (tid & 7u);\n\
             for (uint32_t co = col; co < min(m0 + 16u, m); co += 8u) {{\n\
                 if (row < n) {{\n\
                     float acc = 0.0f;\n\
                     const __nv_bfloat16* xr = x + static_cast<uint64_t>(co) * static_cast<uint64_t>(k);\n\
                     const __nv_bfloat16* wr = w + static_cast<uint64_t>(row) * static_cast<uint64_t>(k);\n\
                     for (uint32_t c = 0u; c < k; ++c) acc = fmaf(__bfloat162float(xr[c]), __bfloat162float(wr[c]), acc);\n\
                     y[static_cast<uint64_t>(co) * static_cast<uint64_t>(n) + row] = __float2bfloat16_rn(acc);\n\
                 }}\n\
             }}\n\
         }}"
    );
    [
        u32::try_from(spec.n.div_ceil(16)).unwrap_or(1).max(1),
        u32::try_from(spec.m.div_ceil(16)).unwrap_or(1).max(1),
        1,
    ]
}

/// Emits strided-slice `BF16` / `MXFP8` / `INT8` multi-row GEMV (`bm <= 8`) and 32x32x32 Tensor
/// Core `m16n8k16` GEMM (`bm == 32`) kernels with exact `(x_stride, y_stride, x_col_offset,
/// y_col_offset)` ABI.
#[expect(
    clippy::too_many_lines,
    reason = "Emits zero-spill CUDA multi-row GEMV (bf16/mxfp8/int8 -> bf16/f32) and 32x32x32 MMA GEMM."
)]
fn emit_strided_io_gemm_cuda(
    out: &mut String,
    sym: &str,
    spec: &TiledGemmSpec,
    sig: &str,
    attrs: &str,
) -> [u32; 3] {
    if spec.bm <= 8 {
        let out_f32 = spec.out_enc == QuantEncoding::F32;
        let store_stmt = if out_f32 {
            "y[dst] = s;"
        } else {
            "y[dst] = __float2bfloat16_rn(s);"
        };
        let helper_sym = format!("{sym}_rows_impl");
        let (w_params, w_args, body) = match spec.weight_enc {
            QuantEncoding::Bf16 => (
                "const __nv_bfloat16* __restrict__ w",
                "w",
                format!(
                    "    const __nv_bfloat16* wr = w + static_cast<uint64_t>(out_n) * static_cast<uint64_t>(k);\n\
                         const bool vec8_ok = (((k | x_stride | x_col_offset) & 7u) == 0u) &&\n\
                                              ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u) &&\n\
                                              ((reinterpret_cast<uintptr_t>(w) & 15u) == 0u);\n\
                         const uint32_t k_vec = vec8_ok ? (k & ~255u) : 0u;\n\
                         float acc[R];\n\
                         #pragma unroll\n\
                         for (int r = 0; r < R; ++r) acc[r] = 0.0f;\n\
                         for (uint32_t idx = lane * 8u; idx < k_vec; idx += 256u) {{\n\
                             const uint4 wv = *reinterpret_cast<const uint4*>(wr + idx);\n\
                             const float w0 = siphon_dsl::bf16_lo(wv.x), w1 = siphon_dsl::bf16_hi(wv.x);\n\
                             const float w2 = siphon_dsl::bf16_lo(wv.y), w3 = siphon_dsl::bf16_hi(wv.y);\n\
                             const float w4 = siphon_dsl::bf16_lo(wv.z), w5 = siphon_dsl::bf16_hi(wv.z);\n\
                             const float w6 = siphon_dsl::bf16_lo(wv.w), w7 = siphon_dsl::bf16_hi(wv.w);\n\
                             #pragma unroll\n\
                             for (int r = 0; r < R; ++r) {{\n\
                                 const __nv_bfloat16* xr = x + static_cast<uint64_t>(row0 + static_cast<uint32_t>(r)) * static_cast<uint64_t>(x_stride) + x_col_offset;\n\
                                 const uint4 xv = *reinterpret_cast<const uint4*>(xr + idx);\n\
                                 acc[r] = fmaf(siphon_dsl::bf16_lo(xv.x), w0, acc[r]);\n\
                                 acc[r] = fmaf(siphon_dsl::bf16_hi(xv.x), w1, acc[r]);\n\
                                 acc[r] = fmaf(siphon_dsl::bf16_lo(xv.y), w2, acc[r]);\n\
                                 acc[r] = fmaf(siphon_dsl::bf16_hi(xv.y), w3, acc[r]);\n\
                                 acc[r] = fmaf(siphon_dsl::bf16_lo(xv.z), w4, acc[r]);\n\
                                 acc[r] = fmaf(siphon_dsl::bf16_hi(xv.z), w5, acc[r]);\n\
                                 acc[r] = fmaf(siphon_dsl::bf16_lo(xv.w), w6, acc[r]);\n\
                                 acc[r] = fmaf(siphon_dsl::bf16_hi(xv.w), w7, acc[r]);\n\
                             }}\n\
                         }}\n\
                         for (uint32_t c = k_vec + lane; c < k; c += 32u) {{\n\
                             const float fw = __bfloat162float(wr[c]);\n\
                             #pragma unroll\n\
                             for (int r = 0; r < R; ++r) {{\n\
                                 const __nv_bfloat16* xr = x + static_cast<uint64_t>(row0 + static_cast<uint32_t>(r)) * static_cast<uint64_t>(x_stride) + x_col_offset;\n\
                                 acc[r] = fmaf(__bfloat162float(xr[c]), fw, acc[r]);\n\
                             }}\n\
                         }}\n\
                         #pragma unroll\n\
                         for (int r = 0; r < R; ++r) {{\n\
                             const float s = siphon_dsl::warp_sum_f32(acc[r]);\n\
                             if (lane == 0u) {{\n\
                                 const uint64_t dst = static_cast<uint64_t>(row0 + static_cast<uint32_t>(r)) * static_cast<uint64_t>(y_stride) + static_cast<uint64_t>(y_col_offset) + static_cast<uint64_t>(out_n);\n\
                                 {store_stmt}\n\
                             }}\n\
                         }}"
                ),
            ),
            QuantEncoding::Mxfp8 => (
                "const uint8_t* __restrict__ w_q, const uint8_t* __restrict__ w_s",
                "w_q, w_s",
                format!(
                    "    const uint32_t n_blocks = k >> 5u;\n\
                         const uint8_t* qr = w_q + static_cast<uint64_t>(out_n) * static_cast<uint64_t>(k);\n\
                         const uint8_t* sr = w_s + static_cast<uint64_t>(out_n) * static_cast<uint64_t>(n_blocks);\n\
                         const bool vec8_ok = (((x_stride | x_col_offset) & 7u) == 0u) &&\n\
                                              ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u) &&\n\
                                              ((reinterpret_cast<uintptr_t>(qr) & 7u) == 0u);\n\
                         float acc[R];\n\
                         #pragma unroll\n\
                         for (int r = 0; r < R; ++r) acc[r] = 0.0f;\n\
                         uint32_t b0 = 0u;\n\
                         if (vec8_ok) {{\n\
                             const uint32_t lane_blk8 = lane >> 2u;\n\
                             const uint32_t lane_off8 = (lane & 3u) * 8u;\n\
                             for (; b0 + 8u <= n_blocks; b0 += 8u) {{\n\
                                 const uint32_t b = b0 + lane_blk8;\n\
                                 const float sc = __uint_as_float(static_cast<uint32_t>(sr[b]) << 23u);\n\
                                 const uint32_t elem = (b << 5u) + lane_off8;\n\
                                 const uint2 qv = *reinterpret_cast<const uint2*>(qr + elem);\n\
                                 const float2 q01 = siphon_dsl::e4m3x2_to_float2(qv.x & 0xffffu);\n\
                                 const float2 q23 = siphon_dsl::e4m3x2_to_float2(qv.x >> 16u);\n\
                                 const float2 q45 = siphon_dsl::e4m3x2_to_float2(qv.y & 0xffffu);\n\
                                 const float2 q67 = siphon_dsl::e4m3x2_to_float2(qv.y >> 16u);\n\
                                 #pragma unroll\n\
                                 for (int r = 0; r < R; ++r) {{\n\
                                     const __nv_bfloat16* xr = x + static_cast<uint64_t>(row0 + static_cast<uint32_t>(r)) * static_cast<uint64_t>(x_stride) + x_col_offset;\n\
                                     const uint4 xv = *reinterpret_cast<const uint4*>(xr + elem);\n\
                                     float sub = fmaf(q01.x, siphon_dsl::bf16_lo(xv.x), 0.0f);\n\
                                     sub = fmaf(q01.y, siphon_dsl::bf16_hi(xv.x), sub);\n\
                                     sub = fmaf(q23.x, siphon_dsl::bf16_lo(xv.y), sub);\n\
                                     sub = fmaf(q23.y, siphon_dsl::bf16_hi(xv.y), sub);\n\
                                     sub = fmaf(q45.x, siphon_dsl::bf16_lo(xv.z), sub);\n\
                                     sub = fmaf(q45.y, siphon_dsl::bf16_hi(xv.z), sub);\n\
                                     sub = fmaf(q67.x, siphon_dsl::bf16_lo(xv.w), sub);\n\
                                     sub = fmaf(q67.y, siphon_dsl::bf16_hi(xv.w), sub);\n\
                                     acc[r] = fmaf(sub, sc, acc[r]);\n\
                                 }}\n\
                             }}\n\
                         }}\n\
                         for (uint32_t b = b0; b < n_blocks; ++b) {{\n\
                             const float sc = __uint_as_float(static_cast<uint32_t>(sr[b]) << 23u);\n\
                             const uint32_t elem = (b << 5u) + lane;\n\
                             const float qf = siphon_dsl::e4m3_to_f32(qr[elem]);\n\
                             #pragma unroll\n\
                             for (int r = 0; r < R; ++r) {{\n\
                                 const __nv_bfloat16* xr = x + static_cast<uint64_t>(row0 + static_cast<uint32_t>(r)) * static_cast<uint64_t>(x_stride) + x_col_offset;\n\
                                 acc[r] = fmaf(qf * __bfloat162float(xr[elem]), sc, acc[r]);\n\
                             }}\n\
                         }}\n\
                         #pragma unroll\n\
                         for (int r = 0; r < R; ++r) {{\n\
                             const float s = siphon_dsl::warp_sum_f32(acc[r]);\n\
                             if (lane == 0u) {{\n\
                                 const uint64_t dst = static_cast<uint64_t>(row0 + static_cast<uint32_t>(r)) * static_cast<uint64_t>(y_stride) + static_cast<uint64_t>(y_col_offset) + static_cast<uint64_t>(out_n);\n\
                                 {store_stmt}\n\
                             }}\n\
                         }}"
                ),
            ),
            QuantEncoding::Int8 => (
                "const int8_t* __restrict__ w_q, const float* __restrict__ w_s",
                "w_q, w_s",
                format!(
                    "    const int8_t* qr = w_q + static_cast<uint64_t>(out_n) * static_cast<uint64_t>(k);\n\
                         const float row_scale = w_s[out_n];\n\
                         const bool vec8_ok = (((x_stride | x_col_offset | k) & 7u) == 0u) &&\n\
                                              ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u) &&\n\
                                              ((reinterpret_cast<uintptr_t>(qr) & 7u) == 0u);\n\
                         float acc[R];\n\
                         #pragma unroll\n\
                         for (int r = 0; r < R; ++r) acc[r] = 0.0f;\n\
                         uint32_t col0 = 0u;\n\
                         if (vec8_ok) {{\n\
                             for (; col0 + 256u <= k; col0 += 256u) {{\n\
                                 const uint32_t elem = col0 + lane * 8u;\n\
                                 const uint2 qv = *reinterpret_cast<const uint2*>(qr + elem);\n\
                                 const float q0 = static_cast<float>(static_cast<int8_t>(qv.x & 0xffu));\n\
                                 const float q1 = static_cast<float>(static_cast<int8_t>((qv.x >> 8u) & 0xffu));\n\
                                 const float q2 = static_cast<float>(static_cast<int8_t>((qv.x >> 16u) & 0xffu));\n\
                                 const float q3 = static_cast<float>(static_cast<int8_t>(qv.x >> 24u));\n\
                                 const float q4 = static_cast<float>(static_cast<int8_t>(qv.y & 0xffu));\n\
                                 const float q5 = static_cast<float>(static_cast<int8_t>((qv.y >> 8u) & 0xffu));\n\
                                 const float q6 = static_cast<float>(static_cast<int8_t>((qv.y >> 16u) & 0xffu));\n\
                                 const float q7 = static_cast<float>(static_cast<int8_t>(qv.y >> 24u));\n\
                                 #pragma unroll\n\
                                 for (int r = 0; r < R; ++r) {{\n\
                                     const __nv_bfloat16* xr = x + static_cast<uint64_t>(row0 + static_cast<uint32_t>(r)) * static_cast<uint64_t>(x_stride) + x_col_offset;\n\
                                     const uint4 xv = *reinterpret_cast<const uint4*>(xr + elem);\n\
                                     float sub = fmaf(q0, siphon_dsl::bf16_lo(xv.x), acc[r]);\n\
                                     sub = fmaf(q1, siphon_dsl::bf16_hi(xv.x), sub);\n\
                                     sub = fmaf(q2, siphon_dsl::bf16_lo(xv.y), sub);\n\
                                     sub = fmaf(q3, siphon_dsl::bf16_hi(xv.y), sub);\n\
                                     sub = fmaf(q4, siphon_dsl::bf16_lo(xv.z), sub);\n\
                                     sub = fmaf(q5, siphon_dsl::bf16_hi(xv.z), sub);\n\
                                     sub = fmaf(q6, siphon_dsl::bf16_lo(xv.w), sub);\n\
                                     acc[r] = fmaf(q7, siphon_dsl::bf16_hi(xv.w), sub);\n\
                                 }}\n\
                             }}\n\
                         }}\n\
                         for (uint32_t col = col0 + lane; col < k; col += 32u) {{\n\
                             const float qf = static_cast<float>(qr[col]);\n\
                             #pragma unroll\n\
                             for (int r = 0; r < R; ++r) {{\n\
                                 const __nv_bfloat16* xr = x + static_cast<uint64_t>(row0 + static_cast<uint32_t>(r)) * static_cast<uint64_t>(x_stride) + x_col_offset;\n\
                                 acc[r] = fmaf(qf, __bfloat162float(xr[col]), acc[r]);\n\
                             }}\n\
                         }}\n\
                         #pragma unroll\n\
                         for (int r = 0; r < R; ++r) {{\n\
                             const float s = siphon_dsl::warp_sum_f32(acc[r]) * row_scale;\n\
                             if (lane == 0u) {{\n\
                                 const uint64_t dst = static_cast<uint64_t>(row0 + static_cast<uint32_t>(r)) * static_cast<uint64_t>(y_stride) + static_cast<uint64_t>(y_col_offset) + static_cast<uint64_t>(out_n);\n\
                                 {store_stmt}\n\
                             }}\n\
                         }}"
                ),
            ),
            _ => unreachable!("guarded by is_strided_io"),
        };
        let y_ty = if out_f32 { "float" } else { "__nv_bfloat16" };
        let row_setup = if spec.bm >= 8 {
            "    const uint32_t row0 = blockIdx.y * 8u;\n\
                 if (row0 >= m || out_n >= n) return;\n\
                 const uint32_t rows = (m - row0 < 8u) ? (m - row0) : 8u;"
        } else {
            "    const uint32_t row0 = 0u;\n\
                 if (out_n >= n || m == 0u) return;\n\
                 const uint32_t rows = m;"
        };
        let _ = writeln!(
            out,
            "\ntemplate <int R>\n\
             __device__ __forceinline__ void {helper_sym}(\n\
                 const __nv_bfloat16* x, {w_params}, {y_ty}* __restrict__ y,\n\
                 uint32_t row0, uint32_t out_n, uint32_t k, uint32_t x_stride, uint32_t y_stride,\n\
                 uint32_t x_col_offset, uint32_t y_col_offset, uint32_t lane\n\
             ) {{\n\
             {body}\n\
             }}\n\n\
             // Composable TiledGemm IR (strided-slice {} GEMV -> {})\n\
             extern \"C\" __global__ {attrs} void {sym}(\n\
                 {sig}\n\
             ) {{\n\
                 const uint32_t warp_id = threadIdx.x >> 5u;\n\
                 const uint32_t lane = threadIdx.x & 31u;\n\
                 const uint32_t out_n = blockIdx.x * 4u + warp_id;\n\
             {row_setup}\n\
                 switch (rows) {{\n\
                     case 1u: {helper_sym}<1>(x, {w_args}, y, row0, out_n, k, x_stride, y_stride, x_col_offset, y_col_offset, lane); break;\n\
                     case 2u: {helper_sym}<2>(x, {w_args}, y, row0, out_n, k, x_stride, y_stride, x_col_offset, y_col_offset, lane); break;\n\
                     case 3u: {helper_sym}<3>(x, {w_args}, y, row0, out_n, k, x_stride, y_stride, x_col_offset, y_col_offset, lane); break;\n\
                     case 4u: {helper_sym}<4>(x, {w_args}, y, row0, out_n, k, x_stride, y_stride, x_col_offset, y_col_offset, lane); break;\n\
                     case 5u: {helper_sym}<5>(x, {w_args}, y, row0, out_n, k, x_stride, y_stride, x_col_offset, y_col_offset, lane); break;\n\
                     case 6u: {helper_sym}<6>(x, {w_args}, y, row0, out_n, k, x_stride, y_stride, x_col_offset, y_col_offset, lane); break;\n\
                     case 7u: {helper_sym}<7>(x, {w_args}, y, row0, out_n, k, x_stride, y_stride, x_col_offset, y_col_offset, lane); break;\n\
                     case 8u: {helper_sym}<8>(x, {w_args}, y, row0, out_n, k, x_stride, y_stride, x_col_offset, y_col_offset, lane); break;\n\
                     default: break;\n\
                 }}\n\
             }}",
            spec.weight_enc, spec.out_enc
        );
        return [u32::try_from(spec.n.div_ceil(4)).unwrap_or(1).max(1), 1, 1];
    }

    // 32x32x32 BF16 Tensor Core MMA tiled GEMM with strided slice I/O.
    let (scale_setup, blk_decl, b_load, store_block) = match spec.weight_enc {
        QuantEncoding::Mxfp8 => (
            "    const uint32_t n_blocks = k >> 5u;\n",
            "        const uint32_t blk = k0 >> 5u;\n",
            "            if (gn < n && gk < k) {\n\
                             const float sc = __uint_as_float(static_cast<uint32_t>(w_s[static_cast<uint64_t>(gn) * static_cast<uint64_t>(n_blocks) + blk]) << 23u);\n\
                             const __nv_bfloat16 dq = __float2bfloat16_rn(siphon_dsl::e4m3_to_f32(w_q[static_cast<uint64_t>(gn) * static_cast<uint64_t>(k) + gk]) * sc);\n\
                             Bs[ln][lk] = *reinterpret_cast<const uint16_t*>(&dq);\n\
                         } else {\n\
                             Bs[ln][lk] = 0u;\n\
                         }",
            "    if (gm0 < m) {\n\
                     const uint64_t r0 = static_cast<uint64_t>(gm0) * static_cast<uint64_t>(y_stride) + y_col_offset;\n\
                     if (gn00 < n) y[r0 + gn00] = __float2bfloat16_rn(c0[0]);\n\
                     if (gn01 < n) y[r0 + gn01] = __float2bfloat16_rn(c0[1]);\n\
                     if (gn10 < n) y[r0 + gn10] = __float2bfloat16_rn(c1[0]);\n\
                     if (gn11 < n) y[r0 + gn11] = __float2bfloat16_rn(c1[1]);\n\
                 }\n\
                 if (gm1 < m) {\n\
                     const uint64_t r1 = static_cast<uint64_t>(gm1) * static_cast<uint64_t>(y_stride) + y_col_offset;\n\
                     if (gn00 < n) y[r1 + gn00] = __float2bfloat16_rn(c0[2]);\n\
                     if (gn01 < n) y[r1 + gn01] = __float2bfloat16_rn(c0[3]);\n\
                     if (gn10 < n) y[r1 + gn10] = __float2bfloat16_rn(c1[2]);\n\
                     if (gn11 < n) y[r1 + gn11] = __float2bfloat16_rn(c1[3]);\n\
                 }",
        ),
        QuantEncoding::Int8 => (
            "    __shared__ float Ns[32];\n\
                 if (tid < 32u) { const uint32_t gn = n0 + tid; Ns[tid] = (gn < n) ? w_s[gn] : 0.0f; }\n\
                 __syncthreads();\n",
            "",
            "            if (gn < n && gk < k) {\n\
                             const __nv_bfloat16 dq = __float2bfloat16_rn(static_cast<float>(w_q[static_cast<uint64_t>(gn) * static_cast<uint64_t>(k) + gk]));\n\
                             Bs[ln][lk] = *reinterpret_cast<const uint16_t*>(&dq);\n\
                         } else {\n\
                             Bs[ln][lk] = 0u;\n\
                         }",
            "    const float s00 = Ns[sg_n + tid_in_grp * 2u];\n\
                 const float s01 = Ns[sg_n + tid_in_grp * 2u + 1u];\n\
                 const float s10 = Ns[sg_n + tid_in_grp * 2u + 8u];\n\
                 const float s11 = Ns[sg_n + tid_in_grp * 2u + 9u];\n\
                 if (gm0 < m) {\n\
                     const uint64_t r0 = static_cast<uint64_t>(gm0) * static_cast<uint64_t>(y_stride) + y_col_offset;\n\
                     if (gn00 < n) y[r0 + gn00] = __float2bfloat16_rn(c0[0] * s00);\n\
                     if (gn01 < n) y[r0 + gn01] = __float2bfloat16_rn(c0[1] * s01);\n\
                     if (gn10 < n) y[r0 + gn10] = __float2bfloat16_rn(c1[0] * s10);\n\
                     if (gn11 < n) y[r0 + gn11] = __float2bfloat16_rn(c1[1] * s11);\n\
                 }\n\
                 if (gm1 < m) {\n\
                     const uint64_t r1 = static_cast<uint64_t>(gm1) * static_cast<uint64_t>(y_stride) + y_col_offset;\n\
                     if (gn00 < n) y[r1 + gn00] = __float2bfloat16_rn(c0[2] * s00);\n\
                     if (gn01 < n) y[r1 + gn01] = __float2bfloat16_rn(c0[3] * s01);\n\
                     if (gn10 < n) y[r1 + gn10] = __float2bfloat16_rn(c1[2] * s10);\n\
                     if (gn11 < n) y[r1 + gn11] = __float2bfloat16_rn(c1[3] * s11);\n\
                 }",
        ),
        _ => (
            "",
            "",
            "            if (gn < n && gk < k) {\n\
                             const __nv_bfloat16 bv = w[static_cast<uint64_t>(gn) * static_cast<uint64_t>(k) + gk];\n\
                             Bs[ln][lk] = *reinterpret_cast<const uint16_t*>(&bv);\n\
                         } else {\n\
                             Bs[ln][lk] = 0u;\n\
                         }",
            "    if (gm0 < m) {\n\
                     const uint64_t r0 = static_cast<uint64_t>(gm0) * static_cast<uint64_t>(y_stride) + y_col_offset;\n\
                     if (gn00 < n) y[r0 + gn00] = __float2bfloat16_rn(c0[0]);\n\
                     if (gn01 < n) y[r0 + gn01] = __float2bfloat16_rn(c0[1]);\n\
                     if (gn10 < n) y[r0 + gn10] = __float2bfloat16_rn(c1[0]);\n\
                     if (gn11 < n) y[r0 + gn11] = __float2bfloat16_rn(c1[1]);\n\
                 }\n\
                 if (gm1 < m) {\n\
                     const uint64_t r1 = static_cast<uint64_t>(gm1) * static_cast<uint64_t>(y_stride) + y_col_offset;\n\
                     if (gn00 < n) y[r1 + gn00] = __float2bfloat16_rn(c0[2]);\n\
                     if (gn01 < n) y[r1 + gn01] = __float2bfloat16_rn(c0[3]);\n\
                     if (gn10 < n) y[r1 + gn10] = __float2bfloat16_rn(c1[2]);\n\
                     if (gn11 < n) y[r1 + gn11] = __float2bfloat16_rn(c1[3]);\n\
                 }",
        ),
    };
    let _ = writeln!(
        out,
        "\n// Composable TiledGemm IR (strided-slice 32x32x32 {} Tensor Core m16n8k16 GEMM)\n\
         extern \"C\" __global__ {attrs} void {sym}(\n\
             {sig}\n\
         ) {{\n\
             const uint32_t m0 = blockIdx.y * 32u;\n\
             const uint32_t n0 = blockIdx.x * 32u;\n\
             const uint32_t tid = threadIdx.x;\n\
             const uint32_t warp_id = tid >> 5u;\n\
             const uint32_t lane = tid & 31u;\n\
             const uint32_t group = lane >> 2u;\n\
             const uint32_t tid_in_grp = lane & 3u;\n\
             __shared__ uint16_t As[32][36];\n\
             __shared__ uint16_t Bs[32][36];\n\
         {scale_setup}\
             float c0[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};\n\
             float c1[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};\n\
             const uint32_t sg_m = (warp_id >> 1u) * 16u;\n\
             const uint32_t sg_n = (warp_id & 1u) * 16u;\n\
             for (uint32_t k0 = 0u; k0 < k; k0 += 32u) {{\n\
         {blk_decl}\
                 #pragma unroll\n\
                 for (uint32_t t = tid; t < 1024u; t += 128u) {{\n\
                     const uint32_t lm = t >> 5u;\n\
                     const uint32_t lk = t & 31u;\n\
                     const uint32_t gm = m0 + lm;\n\
                     const uint32_t gk = k0 + lk;\n\
                     if (gm < m && gk < k) {{\n\
                         const __nv_bfloat16 xv = x[static_cast<uint64_t>(gm) * static_cast<uint64_t>(x_stride) + x_col_offset + gk];\n\
                         As[lm][lk] = *reinterpret_cast<const uint16_t*>(&xv);\n\
                     }} else {{\n\
                         As[lm][lk] = 0u;\n\
                     }}\n\
                     const uint32_t ln = t >> 5u;\n\
                     const uint32_t gn = n0 + ln;\n\
         {b_load}\n\
                 }}\n\
                 __syncthreads();\n\
                 #pragma unroll\n\
                 for (uint32_t kk = 0u; kk < 32u; kk += 16u) {{\n\
                     const uint32_t k_lo = kk + tid_in_grp * 2u;\n\
                     const uint32_t k_hi = k_lo + 8u;\n\
                     const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&As[sg_m + group][k_lo]);\n\
                     const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&As[sg_m + group + 8u][k_lo]);\n\
                     const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&As[sg_m + group][k_hi]);\n\
                     const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&As[sg_m + group + 8u][k_hi]);\n\
                     const uint32_t b00 = *reinterpret_cast<const uint32_t*>(&Bs[sg_n + group][k_lo]);\n\
                     const uint32_t b01 = *reinterpret_cast<const uint32_t*>(&Bs[sg_n + group][k_hi]);\n\
                     siphon_dsl::mma_bf16_m16n8k16(c0, a0, a1, a2, a3, b00, b01);\n\
                     const uint32_t b10 = *reinterpret_cast<const uint32_t*>(&Bs[sg_n + 8u + group][k_lo]);\n\
                     const uint32_t b11 = *reinterpret_cast<const uint32_t*>(&Bs[sg_n + 8u + group][k_hi]);\n\
                     siphon_dsl::mma_bf16_m16n8k16(c1, a0, a1, a2, a3, b10, b11);\n\
                 }}\n\
                 __syncthreads();\n\
             }}\n\
             const uint32_t gm0 = m0 + sg_m + group;\n\
             const uint32_t gm1 = gm0 + 8u;\n\
             const uint32_t gn00 = n0 + sg_n + tid_in_grp * 2u;\n\
             const uint32_t gn01 = gn00 + 1u;\n\
             const uint32_t gn10 = gn00 + 8u;\n\
             const uint32_t gn11 = gn10 + 1u;\n\
         {store_block}\n\
         }}",
        spec.weight_enc
    );
    [u32::try_from(spec.n.div_ceil(32)).unwrap_or(1).max(1), 1, 1]
}
