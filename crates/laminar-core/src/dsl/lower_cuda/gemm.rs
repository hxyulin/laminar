//! Tiled GEMM (Ampere/Ada/Hopper/Blackwell Tensor Core & general) CUDA codegen.

use std::fmt::Write as _;

use crate::dsl::{
    epilogue::{EpilogueContext, EpilogueRequirements, emit_cuda_epilogue},
    schedule::{L2Swizzle, LoadPolicy, MmaInst, TargetArch, WarpSpecialize},
    spec::{ArgRole, KernelProgram, QuantEncoding},
};

use super::{
    cluster_attr, cuda_from_f32, cuda_store_fn, cuda_to_f32, launch_bounds_attr, ptr_param,
};

fn pick_cuda_warp_grid(m_tiles: u32, n_tiles: u32, num_warps: u32) -> (u32, u32) {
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

pub(super) fn swizzle_expr_for_chunks(chunks: u32) -> &'static str {
    match chunks {
        8.. => "(c8) ^ ((r) & 7)",
        4 => "(c8) ^ (((r) >> 1) & 3)",
        _ => "(c8) ^ (((r) >> 2) & 1)",
    }
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::fn_params_excessive_bools,
    reason = "Passes unpacked KernelBody::TiledGemm fields directly for multi-fragment CUDA MMA (NT/NN/TN/TT + accumulate) and general training codegen."
)]
pub(super) fn emit_tiled_gemm(
    out: &mut String,
    sym: &str,
    m: usize,
    n: usize,
    k: usize,
    weight_enc: QuantEncoding,
    act_enc: QuantEncoding,
    out_enc: QuantEncoding,
    trans_a: bool,
    trans_b: bool,
    accumulate: bool,
    program: &KernelProgram,
    arch: TargetArch,
    is_sm89: bool,
    pdl_enabled: bool,
    req: EpilogueRequirements,
) -> [u32; 3] {
    let sched = &program.schedule;
    let use_turing_tc = (arch == TargetArch::CudaSm75
        || matches!(
            sched.mma,
            MmaInst::CudaM16n8k8F16 | MmaInst::CudaM16n8k8F16Accum | MmaInst::CudaM8n8k16Int8
        ))
        && !trans_a
        && trans_b
        && !accumulate
        && matches!(
            (act_enc, weight_enc),
            (QuantEncoding::F16, QuantEncoding::F16) | (QuantEncoding::Int8, QuantEncoding::Int8)
        );
    if use_turing_tc {
        return emit_tiled_gemm_turing_sm75(out, sym, m, n, k, weight_enc, out_enc, program, req);
    }
    let use_wgmma = arch == TargetArch::CudaSm90a
        && sched.mma == MmaInst::CudaWgmmaSm90
        && !trans_a
        && trans_b
        && !accumulate
        && matches!(
            (act_enc, weight_enc),
            (QuantEncoding::Bf16, QuantEncoding::Bf16)
                | (QuantEncoding::F16, QuantEncoding::F16)
                | (QuantEncoding::Fp8E4m3, QuantEncoding::Fp8E4m3)
                | (QuantEncoding::Int8, QuantEncoding::Int8)
        );
    if use_wgmma {
        return emit_tiled_gemm_wgmma_sm90(
            out,
            sym,
            m,
            n,
            k,
            weight_enc,
            out_enc,
            program,
            pdl_enabled,
            req,
        );
    }
    let use_mxf4 = sched.mma == MmaInst::CudaMxf4Nvf4Sm120
        || (weight_enc == QuantEncoding::Nvfp4 && act_enc == QuantEncoding::Nvfp4);
    if use_mxf4 && !trans_a && trans_b && !accumulate {
        return emit_tiled_gemm_mxf4nvf4(
            out,
            sym,
            m,
            n,
            k,
            out_enc,
            program,
            is_sm89,
            pdl_enabled,
            req,
        );
    }
    let use_mxf8 = sched.mma == MmaInst::CudaMxf8Sm120
        || (weight_enc == QuantEncoding::Mxfp8 && act_enc == QuantEncoding::Mxfp8);
    if use_mxf8 && !trans_a && trans_b {
        return emit_tiled_gemm_mxf8(
            out,
            sym,
            m,
            n,
            k,
            out_enc,
            accumulate,
            program,
            is_sm89,
            pdl_enabled,
            req,
        );
    }
    let is_int8 = (act_enc == QuantEncoding::Int8 && weight_enc == QuantEncoding::Int8)
        || sched.mma == MmaInst::CudaM16n8k32Int8;
    if is_int8 {
        return emit_tiled_gemm_fp8_sm89(
            out,
            sym,
            m,
            n,
            k,
            out_enc,
            trans_a,
            trans_b,
            accumulate,
            true,
            program,
            is_sm89,
            pdl_enabled,
            req,
        );
    }
    let is_fp8 = act_enc == QuantEncoding::Fp8E4m3 && weight_enc == QuantEncoding::Fp8E4m3;
    if is_fp8 {
        return emit_tiled_gemm_fp8_sm89(
            out,
            sym,
            m,
            n,
            k,
            out_enc,
            trans_a,
            trans_b,
            accumulate,
            false,
            program,
            is_sm89,
            pdl_enabled,
            req,
        );
    }
    let is_bf16_or_f16 = matches!(act_enc, QuantEncoding::Bf16 | QuantEncoding::F16)
        && matches!(weight_enc, QuantEncoding::Bf16 | QuantEncoding::F16);
    if !is_bf16_or_f16 && (trans_a || !trans_b || accumulate) {
        return emit_tiled_gemm_general(
            out,
            sym,
            m,
            n,
            k,
            weight_enc,
            act_enc,
            out_enc,
            trans_a,
            trans_b,
            accumulate,
            program,
            pdl_enabled,
        );
    }
    let tm = (sched.tile_m.clamp(16, 128) / 16) * 16;
    let tn = (sched.tile_n.clamp(16, 128) / 8) * 8;
    let tk: u32 = match sched.tile_k {
        0..=23 => 16,
        24..=47 => 32,
        _ => 64,
    };
    let stages = sched.stages.clamp(1, 4);
    let num_warps = (sched.block_threads / 32).max(1);
    let (warp_rows, warp_cols) = pick_cuda_warp_grid(tm / 16, tn / 8, num_warps);
    let sub_m = (tm / 16) / warp_rows;
    let sub_n = (tn / 8) / warp_cols;
    let active_warps = warp_rows * warp_cols;
    let chunks_lhs = if trans_a { tm / 8 } else { tk / 8 };
    let chunks_rhs = if trans_b { tk / 8 } else { tn / 8 };
    let swizzle_lhs = swizzle_expr_for_chunks(chunks_lhs);
    let swizzle_rhs = swizzle_expr_for_chunks(chunks_rhs);
    let total_smem_bytes = (stages as usize) * ((tm + tn) as usize) * (tk as usize) * 2;
    let use_dynamic_smem = total_smem_bytes > 49_152;

    let grid_x = (n as u32).div_ceil(tn);
    let grid_y = (m as u32).div_ceil(tm);
    let grid_z = sched.split_k;

    let act_ty = act_enc.cuda_storage_type();
    let w_ty = weight_enc.cuda_storage_type();
    let effective_out_enc = req.quantize_out.unwrap_or(out_enc);
    let out_ty = if req.split_k_atomic_add {
        "float"
    } else {
        effective_out_enc.cuda_storage_type()
    };

    let mut params = vec![
        ptr_param(act_ty, "a", ArgRole::ActivationIn, true, pdl_enabled),
        ptr_param(w_ty, "b", ArgRole::ReadOnlyWeight, true, pdl_enabled),
        ptr_param(out_ty, "out", ArgRole::Output, false, pdl_enabled),
    ];
    if req.needs_residual {
        params.push(ptr_param(
            act_ty,
            "residual",
            ArgRole::ActivationIn,
            true,
            pdl_enabled,
        ));
    }
    if req.needs_bias {
        params.push(ptr_param(
            "float",
            "bias",
            ArgRole::ReadOnlyWeight,
            true,
            pdl_enabled,
        ));
    }
    params.push("int M".to_owned());
    params.push("int N".to_owned());
    params.push("int K".to_owned());
    params.push("int pdl_active".to_owned());

    let can_cp_async = matches!(act_enc, QuantEncoding::Bf16 | QuantEncoding::F16)
        && matches!(weight_enc, QuantEncoding::Bf16 | QuantEncoding::F16);
    let use_cp_async = matches!(sched.load_policy, LoadPolicy::CpAsync | LoadPolicy::TmaBulk)
        && stages >= 2
        && can_cp_async;
    let use_f16_accum = sched.mma == MmaInst::CudaM16n8k16F16Accum
        && act_enc == QuantEncoding::F16
        && weight_enc == QuantEncoding::F16;
    let mma_call = match sched.mma {
        MmaInst::CudaM16n8k16F16Accum if use_f16_accum => "siphon_dsl::mma_f16_m16n8k16_f16",
        MmaInst::CudaM16n8k16F16 | MmaInst::CudaM16n8k16F16Accum => "siphon_dsl::mma_f16_m16n8k16",
        _ => "siphon_dsl::mma_bf16_m16n8k16",
    };
    let lb_attr = if (sub_m * sub_n) > 8
        && sched.block_threads >= 256
        && sched.occupancy.min_blocks_per_sm >= 2
    {
        format!("__launch_bounds__({}, 1)", sched.block_threads)
    } else {
        launch_bounds_attr(sched)
    };

    let _ = writeln!(
        out,
        "\nextern \"C\" __global__ {}{}\nvoid {sym}(\n    {}\n) {{",
        cluster_attr(sched, is_sm89),
        lb_attr,
        params.join(",\n    ")
    );
    let smem_decl = if use_dynamic_smem {
        "extern __shared__ __align__(128) uint16_t dyn_smem[];\n\
         uint16_t (*smem_a)[kTileM * kTileK] = reinterpret_cast<uint16_t (*)[kTileM * kTileK]>(dyn_smem);\n\
         uint16_t (*smem_b)[kTileN * kTileK] = reinterpret_cast<uint16_t (*)[kTileN * kTileK]>(dyn_smem + kStages * kTileM * kTileK);"
    } else {
        "__shared__ alignas(128) uint16_t smem_a[kStages][kTileM * kTileK];\n\
         __shared__ alignas(128) uint16_t smem_b[kStages][kTileN * kTileK];"
    };
    let _ = writeln!(
        out,
        "    constexpr int kTileM = {tm};\n\
         constexpr int kTileN = {tn};\n\
         constexpr int kTileK = {tk};\n\
         constexpr int kChunksA = {chunks_lhs};\n\
         constexpr int kChunksB = {chunks_rhs};\n\
         constexpr int kStages = {stages};\n\
         constexpr int kBlockThreads = {};\n\
         constexpr int kSubM = {sub_m};\n\
         constexpr int kSubN = {sub_n};\n\
         constexpr int kWnGrid = {warp_cols};\n\
         constexpr int kActiveWarps = {active_warps};\n\
         constexpr int kDefaultM = {m};\n\
         constexpr int kDefaultN = {n};\n\
         constexpr int kDefaultK = {k};\n\
         (void)kDefaultM; (void)kDefaultN; (void)kDefaultK;\n\
         // L2-friendly CTA swizzling (4 on small-L2 Turing/GA102, 8 on large-L2 A100/Ada/Hopper/Blackwell).\n\
         const int linear_cta = static_cast<int>(blockIdx.y) * static_cast<int>(gridDim.x) + static_cast<int>(blockIdx.x);\n\
         constexpr int kGroupM = (SIPHON_CUDA_SM == 75 || SIPHON_CUDA_SM == 86) ? 4 : 8;\n\
         const int group_ctas = kGroupM * static_cast<int>(gridDim.x);\n\
         const int group_id = linear_cta / group_ctas;\n\
         const int first_m = group_id * kGroupM;\n\
         const int rem_m = static_cast<int>(gridDim.y) - first_m;\n\
         const int group_m = (rem_m < kGroupM) ? rem_m : kGroupM;\n\
         const int tile_m0 = (first_m + (linear_cta % group_m)) * kTileM;\n\
         const int tile_n0 = ((linear_cta % group_ctas) / group_m) * kTileN;\n\
         const int tid = static_cast<int>(threadIdx.x);\n\
         const int warp = tid >> 5;\n\
         const int lane = tid & 31;\n\
         auto swizzle_a = [](int r, int c8) -> int {{ return {swizzle_lhs}; }};\n\
         auto swizzle_b = [](int r, int c8) -> int {{ return {swizzle_rhs}; }};\n\
         {smem_decl}",
        sched.block_threads
    );

    if pdl_enabled {
        let _ = writeln!(out, "    if (pdl_active) {{ siphon_dsl::pdl_wait(); }}");
    } else {
        let _ = writeln!(out, "    (void)pdl_active;");
    }

    let is_mma = matches!(
        sched.mma,
        MmaInst::CudaM16n8k16Bf16
            | MmaInst::CudaM16n8k16F16
            | MmaInst::CudaM16n8k16F16Accum
            | MmaInst::CudaMxf4Nvf4Sm120
            | MmaInst::CudaMxf8Sm120
    );
    let double_buf_frags = (sub_m * sub_n) <= 8;
    let lhs_tile_vecs = (tm * tk) / 8;
    let rhs_tile_vecs = (tn * tk) / 8;
    let use_cutlass_fast_path = use_cp_async
        && is_mma
        && tk >= 32
        && (sub_m * sub_n) <= 16
        && active_warps == num_warps
        && lhs_tile_vecs.is_multiple_of(sched.block_threads)
        && rhs_tile_vecs.is_multiple_of(sched.block_threads);

    if use_f16_accum {
        let _ = writeln!(
            out,
            "\n    uint32_t acc[kSubM][kSubN][2];\n\
             #pragma unroll\n\
             for (int mi = 0; mi < kSubM; ++mi) {{\n\
                 #pragma unroll\n\
                 for (int ni = 0; ni < kSubN; ++ni) {{\n\
                     acc[mi][ni][0] = 0u; acc[mi][ni][1] = 0u;\n\
                 }}\n\
             }}"
        );
    } else {
        let _ = writeln!(
            out,
            "\n    float acc[kSubM][kSubN][4];\n\
             #pragma unroll\n\
             for (int mi = 0; mi < kSubM; ++mi) {{\n\
                 #pragma unroll\n\
                 for (int ni = 0; ni < kSubN; ++ni) {{\n\
                     acc[mi][ni][0] = 0.0f; acc[mi][ni][1] = 0.0f; acc[mi][ni][2] = 0.0f; acc[mi][ni][3] = 0.0f;\n\
                 }}\n\
             }}"
        );
    }
    let _ = writeln!(
        out,
        "    const int warp_m0 = (warp / kWnGrid) * (kSubM * 16);\n\
         const int warp_n0 = (warp % kWnGrid) * (kSubN * 8);\n\
         const int a_lane_row = lane & 15;\n\
         const int a_lane_c8 = lane >> 4;\n\
         const int a_km_row = ((lane >> 4) * 8) + (lane & 7);\n\
         const int a_km_m8 = (lane >> 3) & 1;\n\
         const int b_lane_row4 = ((lane >> 4) * 8) + (lane & 7);\n\
         const int b_lane_c8 = (lane >> 3) & 1;\n\
         const int b_kn_row = lane & 15;\n\
         const int b_kn_n8 = lane >> 4;\n\
         (void)a_lane_row; (void)a_lane_c8; (void)a_km_row; (void)a_km_m8;\n\
         (void)b_lane_row4; (void)b_lane_c8; (void)b_kn_row; (void)b_kn_n8;\n\
         const int num_k_tiles = (K + kTileK - 1) / kTileK;"
    );

    if use_cutlass_fast_path {
        let pending = stages.saturating_sub(2);
        let k_steps = tk / 16;
        let lhs_vecs_pt = lhs_tile_vecs / sched.block_threads;
        let rhs_vecs_pt = rhs_tile_vecs / sched.block_threads;
        let b_loads = sub_n.div_ceil(2);

        let a_cp_init = if trans_a {
            "                     const int rk = v / kChunksA;\n\
                     const int cm8 = v % kChunksA;\n\
                     const int scm8 = swizzle_a(rk, cm8);\n\
                     a_cp_smem[i] = smem_a_base + static_cast<uint32_t>((rk * kChunksA + scm8) * 16);\n\
                     a_cp_ptr[i] = reinterpret_cast<const uint16_t*>(a) + static_cast<size_t>(rk) * M + (tile_m0 + cm8 * 8);"
        } else {
            "                     const int r = v / kChunksA;\n\
                     const int c8 = v % kChunksA;\n\
                     const int sc8 = swizzle_a(r, c8);\n\
                     a_cp_smem[i] = smem_a_base + static_cast<uint32_t>((r * kChunksA + sc8) * 16);\n\
                     a_cp_ptr[i] = reinterpret_cast<const uint16_t*>(a) + static_cast<size_t>(tile_m0 + r) * K + c8 * 8;"
        };
        let a_cp_step = if trans_a {
            "static_cast<size_t>(kTileK) * M"
        } else {
            "kTileK"
        };
        let b_cp_init = if trans_b {
            "                     const int r = v / kChunksB;\n\
                     const int c8 = v % kChunksB;\n\
                     const int sc8 = swizzle_b(r, c8);\n\
                     b_cp_smem[i] = smem_b_base + static_cast<uint32_t>((r * kChunksB + sc8) * 16);\n\
                     b_cp_ptr[i] = reinterpret_cast<const uint16_t*>(b) + static_cast<size_t>(tile_n0 + r) * K + c8 * 8;"
        } else {
            "                     const int rk = v / kChunksB;\n\
                     const int cn8 = v % kChunksB;\n\
                     const int scn8 = swizzle_b(rk, cn8);\n\
                     b_cp_smem[i] = smem_b_base + static_cast<uint32_t>((rk * kChunksB + scn8) * 16);\n\
                     b_cp_ptr[i] = reinterpret_cast<const uint16_t*>(b) + static_cast<size_t>(rk) * N + (tile_n0 + cn8 * 8);"
        };
        let b_cp_step = if trans_b {
            "kTileK"
        } else {
            "static_cast<size_t>(kTileK) * N"
        };

        let a_ld_init = if trans_a {
            "                     const int m8 = (warp_m0 >> 3) + mi * 2 + a_km_m8;\n\
                     const int sm8 = swizzle_a(a_km_row, m8);\n\
                     a_ld_base[mi] = smem_a_base + static_cast<uint32_t>((a_km_row * kChunksA + sm8) * 16);"
        } else {
            "                     const int ar = warp_m0 + mi * 16 + a_lane_row;\n\
                     const int asc8 = swizzle_a(ar, a_lane_c8);\n\
                     a_ld_base[mi] = smem_a_base + static_cast<uint32_t>((ar * kChunksA + asc8) * 16);"
        };
        let b_ld_init = if trans_b {
            "                     const int br = warp_n0 + bi * 16 + b_lane_row4;\n\
                     const int bsc8 = swizzle_b(br, b_lane_c8);\n\
                     b_ld_base[bi] = smem_b_base + static_cast<uint32_t>((br * kChunksB + bsc8) * 16);"
        } else {
            "                     const int n8 = (warp_n0 >> 3) + bi * 2 + b_kn_n8;\n\
                     const int sn8 = swizzle_b(b_kn_row, n8);\n\
                     b_ld_base[bi] = smem_b_base + static_cast<uint32_t>((b_kn_row * kChunksB + sn8) * 16);"
        };
        let odd_b_init = if sub_n.is_multiple_of(2) {
            ""
        } else if trans_b {
            "                 {\n\
                     const int br = warp_n0 + (kSubN - 1) * 8 + (lane & 7);\n\
                     const int bsc8 = swizzle_b(br, b_lane_c8);\n\
                     b_ld_base[kBLoads - 1] = smem_b_base + static_cast<uint32_t>((br * kChunksB + bsc8) * 16);\n\
                 }\n"
        } else {
            "                 {\n\
                     const int n8 = (warp_n0 >> 3) + (kSubN - 1);\n\
                     const int sn8 = swizzle_b(b_kn_row, n8);\n\
                     b_ld_base[kBLoads - 1] = smem_b_base + static_cast<uint32_t>((b_kn_row * kChunksB + sn8) * 16);\n\
                 }\n"
        };

        let a_ld_stmt = if trans_a {
            "siphon_dsl::ldmatrix_x4_trans_smem(fa[buf][mi], a_ld_base[mi] + a_soff + ks_idx * static_cast<uint32_t>(16 * kTileM * 2));"
        } else {
            "siphon_dsl::ldmatrix_x4_smem(fa[buf][mi], (a_ld_base[mi] + a_soff) ^ (ks_idx * 32u));"
        };
        let b_ld_stmt = if trans_b {
            "siphon_dsl::ldmatrix_x4_smem(fb4, (b_ld_base[bi] + b_soff) ^ (ks_idx * 32u));"
        } else {
            "siphon_dsl::ldmatrix_x4_trans_smem(fb4, b_ld_base[bi] + b_soff + ks_idx * static_cast<uint32_t>(16 * kTileN * 2));"
        };
        let odd_b_load = if sub_n.is_multiple_of(2) {
            ""
        } else if trans_b {
            "                     siphon_dsl::ldmatrix_x2_smem(fb[buf][kSubN - 1], (b_ld_base[kBLoads - 1] + b_soff) ^ (ks_idx * 32u));\n"
        } else {
            "                     siphon_dsl::ldmatrix_x2_trans_smem(fb[buf][kSubN - 1], b_ld_base[kBLoads - 1] + b_soff + ks_idx * static_cast<uint32_t>(16 * kTileN * 2));\n"
        };

        let align_cond = match (trans_a, trans_b) {
            (false, true) => "((K % kTileK) == 0)",
            (false, false) => "((K % kTileK) == 0) && ((N & 7) == 0)",
            (true, false) => "((K % kTileK) == 0) && ((M & 7) == 0) && ((N & 7) == 0)",
            (true, true) => "((K % kTileK) == 0) && ((M & 7) == 0)",
        };

        let init_frag_load = if double_buf_frags {
            "                 load_frag_fast(0, 0u, 0u, 0u);\n"
        } else {
            ""
        };
        let b_ld_decls = if double_buf_frags {
            format!(
                "                 uint32_t b_ld_base[kBLoads];\n\
                 #pragma unroll\n\
                 for (int bi = 0; bi < kSubN / 2; ++bi) {{\n\
{b_ld_init}\n\
                 }}\n\
{odd_b_init}"
            )
        } else {
            String::new()
        };
        let (a_ld_decls, frag_decls, load_and_mma_defs) = if double_buf_frags {
            (
                format!(
                    "                 uint32_t a_ld_base[kSubM];\n\
                 #pragma unroll\n\
                 for (int mi = 0; mi < kSubM; ++mi) {{\n\
{a_ld_init}\n\
                 }}"
                ),
                "                 uint32_t fa[2][kSubM][4];\n\
                 uint32_t fb[2][kSubN][2];",
                format!(
                    "                 auto load_frag_fast = [&](int buf, uint32_t a_soff, uint32_t b_soff, uint32_t ks_idx) {{\n\
                     #pragma unroll\n\
                     for (int mi = 0; mi < kSubM; ++mi) {{\n\
                         {a_ld_stmt}\n\
                     }}\n\
                     #pragma unroll\n\
                     for (int bi = 0; bi < kSubN / 2; ++bi) {{\n\
                         uint32_t fb4[4];\n\
                         {b_ld_stmt}\n\
                         fb[buf][bi * 2][0] = fb4[0]; fb[buf][bi * 2][1] = fb4[1];\n\
                         fb[buf][bi * 2 + 1][0] = fb4[2]; fb[buf][bi * 2 + 1][1] = fb4[3];\n\
                     }}\n\
{odd_b_load}\
                 }};\n\
                 auto run_mma = [&](int cur, uint32_t a_soff_arg, uint32_t b_soff_arg, uint32_t ks_arg) {{\n\
                     (void)a_soff_arg; (void)b_soff_arg; (void)ks_arg;\n\
                     #pragma unroll\n\
                     for (int mi = 0; mi < kSubM; ++mi) {{\n\
                         #pragma unroll\n\
                         for (int nj = 0; nj < kSubN; ++nj) {{\n\
                             const int ni = (mi & 1) ? (kSubN - 1 - nj) : nj;\n\
                             {mma_call}(acc[mi][ni], fa[cur][mi][0], fa[cur][mi][1], fa[cur][mi][2], fa[cur][mi][3], fb[cur][ni][0], fb[cur][ni][1]);\n\
                         }}\n\
                     }}\n\
                 }};"
                ),
            )
        } else {
            let a_ld_stream = if trans_a {
                "const int m8 = (warp_m0 >> 3) + mi * 2 + a_km_m8;\n\
                         const uint32_t a_addr = smem_a_base + static_cast<uint32_t>((a_km_row * kChunksA + swizzle_a(a_km_row, m8)) * 16) + a_soff + ks_idx * static_cast<uint32_t>(16 * kTileM * 2);\n\
                         siphon_dsl::ldmatrix_x4_trans_smem(fa_cur, a_addr);"
                    .to_owned()
            } else {
                "const uint32_t a_addr = (a_ld_base0 + static_cast<uint32_t>(mi * 16 * kTileK * 2) + a_soff) ^ (ks_idx * 32u);\n\
                         siphon_dsl::ldmatrix_x4_smem(fa_cur, a_addr);"
                    .to_owned()
            };
            let a_decl = if trans_a {
                String::new()
            } else {
                "                 const int ar0 = warp_m0 + a_lane_row;\n\
                 const uint32_t a_ld_base0 = smem_a_base + static_cast<uint32_t>((ar0 * kChunksA + swizzle_a(ar0, a_lane_c8)) * 16);"
                    .to_owned()
            };
            let b_ld_stream = if trans_b {
                "const int br = warp_n0 + bi * 16 + b_lane_row4;\n\
                         const uint32_t b_addr = (smem_b_base + static_cast<uint32_t>((br * kChunksB + swizzle_b(br, b_lane_c8)) * 16) + b_soff) ^ (ks_idx * 32u);\n\
                         siphon_dsl::ldmatrix_x4_smem(fb4, b_addr);"
            } else {
                "const int n8 = (warp_n0 >> 3) + bi * 2 + b_kn_n8;\n\
                         const uint32_t b_addr = smem_b_base + static_cast<uint32_t>((b_kn_row * kChunksB + swizzle_b(b_kn_row, n8)) * 16) + b_soff + ks_idx * static_cast<uint32_t>(16 * kTileN * 2);\n\
                         siphon_dsl::ldmatrix_x4_trans_smem(fb4, b_addr);"
            };
            let odd_b_stream = if sub_n.is_multiple_of(2) {
                ""
            } else if trans_b {
                "                     {\n\
                         const int br = warp_n0 + (kSubN - 1) * 8 + (lane & 7);\n\
                         const uint32_t b_addr = (smem_b_base + static_cast<uint32_t>((br * kChunksB + swizzle_b(br, b_lane_c8)) * 16) + b_soff) ^ (ks_idx * 32u);\n\
                         siphon_dsl::ldmatrix_x2_smem(fb[0][kSubN - 1], b_addr);\n\
                     }\n"
            } else {
                "                     {\n\
                         const int n8 = (warp_n0 >> 3) + (kSubN - 1);\n\
                         const uint32_t b_addr = smem_b_base + static_cast<uint32_t>((b_kn_row * kChunksB + swizzle_b(b_kn_row, n8)) * 16) + b_soff + ks_idx * static_cast<uint32_t>(16 * kTileN * 2);\n\
                         siphon_dsl::ldmatrix_x2_trans_smem(fb[0][kSubN - 1], b_addr);\n\
                     }\n"
            };
            (
                a_decl,
                "",
                format!(
                    "                 auto run_mma = [&](int cur, uint32_t a_soff, uint32_t b_soff, uint32_t ks_idx) {{\n\
                     (void)cur;\n\
                     uint32_t fb[1][kSubN][2];\n\
                     #pragma unroll\n\
                     for (int bi = 0; bi < kSubN / 2; ++bi) {{\n\
                         uint32_t fb4[4];\n\
                         {b_ld_stream}\n\
                         fb[0][bi * 2][0] = fb4[0]; fb[0][bi * 2][1] = fb4[1];\n\
                         fb[0][bi * 2 + 1][0] = fb4[2]; fb[0][bi * 2 + 1][1] = fb4[3];\n\
                     }}\n\
{odd_b_stream}\
                     #pragma unroll\n\
                     for (int mi = 0; mi < kSubM; ++mi) {{\n\
                         uint32_t fa_cur[4];\n\
                         {a_ld_stream}\n\
                         #pragma unroll\n\
                         for (int nj = 0; nj < kSubN; ++nj) {{\n\
                             const int ni = (mi & 1) ? (kSubN - 1 - nj) : nj;\n\
                             {mma_call}(acc[mi][ni], fa_cur[0], fa_cur[1], fa_cur[2], fa_cur[3], fb[0][ni][0], fb[0][ni][1]);\n\
                         }}\n\
                     }}\n\
                 }};"
                ),
            )
        };
        let compact_cp = !double_buf_frags
            && sched.block_threads.is_multiple_of(chunks_lhs * 8)
            && sched.block_threads.is_multiple_of(chunks_rhs * 8);
        let (cp_decls, issue_defs) = if compact_cp {
            let a_row_dim = if trans_a { "M" } else { "K" };
            let b_row_dim = if trans_b { "K" } else { "N" };
            let a_cp0 = a_cp_init
                .replace("a_cp_smem[i]", "a_cp_smem0")
                .replace("a_cp_ptr[i]", "a_cp_ptr0");
            let b_cp0 = b_cp_init
                .replace("b_cp_smem[i]", "b_cp_smem0")
                .replace("b_cp_ptr[i]", "b_cp_ptr0");
            (
                format!(
                    "                 uint32_t a_cp_smem0;\n\
                 const uint16_t* a_cp_ptr0;\n\
                 {{\n\
                     const int v = tid;\n\
{a_cp0}\n\
                 }}\n\
                 uint32_t b_cp_smem0;\n\
                 const uint16_t* b_cp_ptr0;\n\
                 {{\n\
                     const int v = tid;\n\
{b_cp0}\n\
                 }}"
                ),
                format!(
                    "                 auto issue_a = [&](uint32_t a_soff) {{\n\
                     #pragma unroll\n\
                     for (int i = 0; i < kAVecsPT; ++i) {{\n\
                         siphon_dsl::cp_async16_cg_smem(a_cp_smem0 + a_soff + static_cast<uint32_t>(i * kBlockThreads * 16), a_cp_ptr0 + static_cast<size_t>(i * (kBlockThreads / kChunksA)) * {a_row_dim});\n\
                     }}\n\
                     a_cp_ptr0 += {a_cp_step};\n\
                 }};\n\
                 auto issue_b = [&](uint32_t b_soff) {{\n\
                     #pragma unroll\n\
                     for (int i = 0; i < kBVecsPT; ++i) {{\n\
                         siphon_dsl::cp_async16_cg_smem(b_cp_smem0 + b_soff + static_cast<uint32_t>(i * kBlockThreads * 16), b_cp_ptr0 + static_cast<size_t>(i * (kBlockThreads / kChunksB)) * {b_row_dim});\n\
                     }}\n\
                     b_cp_ptr0 += {b_cp_step};\n\
                 }};"
                ),
            )
        } else {
            (
                format!(
                    "                 uint32_t a_cp_smem[kAVecsPT];\n\
                 const uint16_t* a_cp_ptr[kAVecsPT];\n\
                 #pragma unroll\n\
                 for (int i = 0; i < kAVecsPT; ++i) {{\n\
                     const int v = tid + i * kBlockThreads;\n\
{a_cp_init}\n\
                 }}\n\
                 uint32_t b_cp_smem[kBVecsPT];\n\
                 const uint16_t* b_cp_ptr[kBVecsPT];\n\
                 #pragma unroll\n\
                 for (int i = 0; i < kBVecsPT; ++i) {{\n\
                     const int v = tid + i * kBlockThreads;\n\
{b_cp_init}\n\
                 }}"
                ),
                format!(
                    "                 auto issue_a = [&](uint32_t a_soff) {{\n\
                     #pragma unroll\n\
                     for (int i = 0; i < kAVecsPT; ++i) {{\n\
                         siphon_dsl::cp_async16_cg_smem(a_cp_smem[i] + a_soff, a_cp_ptr[i]);\n\
                         a_cp_ptr[i] += {a_cp_step};\n\
                     }}\n\
                 }};\n\
                 auto issue_b = [&](uint32_t b_soff) {{\n\
                     #pragma unroll\n\
                     for (int i = 0; i < kBVecsPT; ++i) {{\n\
                         siphon_dsl::cp_async16_cg_smem(b_cp_smem[i] + b_soff, b_cp_ptr[i]);\n\
                         b_cp_ptr[i] += {b_cp_step};\n\
                     }}\n\
                 }};"
                ),
            )
        };
        let _ = writeln!(
            out,
            "\n    // CUTLASS-grade branchless unrolled mainloop for interior tiles (supports NT, NN/dX, TN/dW, TT):\n\
             // precomputed uint32_t SMEM offsets, XOR-swizzled ldmatrix(.trans), compile-time stage rotation, and interleaved cp.async + HMMA.\n\
             const bool full_m = (tile_m0 + kTileM <= M);\n\
             const bool full_n = (tile_n0 + kTileN <= N);\n\
             if (full_m && full_n && {align_cond} && num_k_tiles >= kStages) {{\n\
                 constexpr int kAVecsPT = {lhs_vecs_pt};\n\
                 constexpr int kBVecsPT = {rhs_vecs_pt};\n\
                 constexpr int kBLoads = {b_loads};\n\
                 (void)kBLoads;\n\
                 constexpr uint32_t kStageABytes = kTileM * kTileK * 2;\n\
                 constexpr uint32_t kStageBBytes = kTileN * kTileK * 2;\n\
                 const uint32_t smem_a_base = siphon_dsl::smem_addr(&smem_a[0][0]);\n\
                 const uint32_t smem_b_base = siphon_dsl::smem_addr(&smem_b[0][0]);\n\
{cp_decls}\n\
{a_ld_decls}\n\
{b_ld_decls}\
{frag_decls}\n\
{load_and_mma_defs}\n\
{issue_defs}\n\
                 #pragma unroll\n\
                 for (uint32_t s = 0; s < kStages - 1; ++s) {{\n\
                     issue_a(s * kStageABytes);\n\
                     issue_b(s * kStageBBytes);\n\
                     siphon_dsl::cp_async_commit();\n\
                 }}\n\
                 siphon_dsl::cp_async_wait<{pending}>();\n\
                 __syncthreads();\n\
{init_frag_load}\
                 const int main_iters = num_k_tiles - (kStages - 1);\n\
                 int kt = 0;\n\
                 for (; kt + kStages <= main_iters; kt += kStages) {{"
        );
        for s in 0..stages {
            let w_stage = (s + stages - 1) % stages;
            let next_r = (s + 1) % stages;
            for ks in 0..k_steps {
                if double_buf_frags {
                    let cur = ks & 1;
                    let nxt = (ks + 1) & 1;
                    if ks == 0 {
                        let _ = writeln!(
                            out,
                            "            load_frag_fast(1, {s}u * kStageABytes, {s}u * kStageBBytes, 1u);\n\
                             issue_a({w_stage}u * kStageABytes);\n\
                             run_mma(0, {s}u * kStageABytes, {s}u * kStageBBytes, 0u);"
                        );
                    } else if ks + 1 < k_steps {
                        let next_ks = ks + 1;
                        let _ = writeln!(
                            out,
                            "            load_frag_fast({nxt}, {s}u * kStageABytes, {s}u * kStageBBytes, {next_ks}u);\n\
                             run_mma({cur}, {s}u * kStageABytes, {s}u * kStageBBytes, {ks}u);"
                        );
                    } else {
                        let _ = writeln!(
                            out,
                            "            issue_b({w_stage}u * kStageBBytes);\n\
                             siphon_dsl::cp_async_commit();\n\
                             run_mma({cur}, {s}u * kStageABytes, {s}u * kStageBBytes, {ks}u);"
                        );
                    }
                } else if ks == 0 {
                    let _ = writeln!(
                        out,
                        "            issue_a({w_stage}u * kStageABytes);\n\
                         run_mma(0, {s}u * kStageABytes, {s}u * kStageBBytes, 0u);"
                    );
                } else if ks + 1 < k_steps {
                    let _ = writeln!(
                        out,
                        "            run_mma(0, {s}u * kStageABytes, {s}u * kStageBBytes, {ks}u);"
                    );
                } else {
                    let _ = writeln!(
                        out,
                        "            issue_b({w_stage}u * kStageBBytes);\n\
                         siphon_dsl::cp_async_commit();\n\
                         run_mma(0, {s}u * kStageABytes, {s}u * kStageBBytes, {ks}u);"
                    );
                }
            }
            if double_buf_frags {
                let _ = writeln!(
                    out,
                    "            siphon_dsl::cp_async_wait<{pending}>();\n\
                     __syncthreads();\n\
                     load_frag_fast(0, {next_r}u * kStageABytes, {next_r}u * kStageBBytes, 0u);"
                );
            } else {
                let _ = writeln!(
                    out,
                    "            siphon_dsl::cp_async_wait<{pending}>();\n\
                     __syncthreads();"
                );
            }
        }
        let _ = writeln!(
            out,
            "        }}\n\
             for (; kt < main_iters; ++kt) {{\n\
                 const uint32_t s = static_cast<uint32_t>(kt % kStages);\n\
                 const uint32_t ws = static_cast<uint32_t>((kt + kStages - 1) % kStages);\n\
                 const uint32_t ns = static_cast<uint32_t>((kt + 1) % kStages);\n\
                 const uint32_t a_so = s * kStageABytes;\n\
                 const uint32_t b_so = s * kStageBBytes;"
        );
        for ks in 0..k_steps {
            if double_buf_frags {
                let cur = ks & 1;
                let nxt = (ks + 1) & 1;
                if ks == 0 {
                    let _ = writeln!(
                        out,
                        "            load_frag_fast(1, a_so, b_so, 1u);\n\
                         issue_a(ws * kStageABytes);\n\
                         run_mma(0, a_so, b_so, 0u);"
                    );
                } else if ks + 1 < k_steps {
                    let next_ks = ks + 1;
                    let _ = writeln!(
                        out,
                        "            load_frag_fast({nxt}, a_so, b_so, {next_ks}u);\n\
                         run_mma({cur}, a_so, b_so, {ks}u);"
                    );
                } else {
                    let _ = writeln!(
                        out,
                        "            issue_b(ws * kStageBBytes);\n\
                         siphon_dsl::cp_async_commit();\n\
                         run_mma({cur}, a_so, b_so, {ks}u);"
                    );
                }
            } else if ks == 0 {
                let _ = writeln!(
                    out,
                    "            issue_a(ws * kStageABytes);\n\
                     run_mma(0, a_so, b_so, 0u);"
                );
            } else if ks + 1 < k_steps {
                let _ = writeln!(out, "            run_mma(0, a_so, b_so, {ks}u);");
            } else {
                let _ = writeln!(
                    out,
                    "            issue_b(ws * kStageBBytes);\n\
                     siphon_dsl::cp_async_commit();\n\
                     run_mma(0, a_so, b_so, {ks}u);"
                );
            }
        }
        if double_buf_frags {
            let _ = writeln!(
                out,
                "            siphon_dsl::cp_async_wait<{pending}>();\n\
                 __syncthreads();\n\
                 load_frag_fast(0, ns * kStageABytes, ns * kStageBBytes, 0u);\n\
             }}"
            );
        } else {
            let _ = writeln!(
                out,
                "            (void)ns;\n\
                 siphon_dsl::cp_async_wait<{pending}>();\n\
                 __syncthreads();\n\
             }}"
            );
        }
        let _ = writeln!(
            out,
            "         for (; kt < num_k_tiles; ++kt) {{\n\
                 const uint32_t s = static_cast<uint32_t>(kt % kStages);\n\
                 const uint32_t a_so = s * kStageABytes;\n\
                 const uint32_t b_so = s * kStageBBytes;"
        );
        for ks in 0..k_steps {
            if double_buf_frags {
                let cur = ks & 1;
                let nxt = (ks + 1) & 1;
                if ks + 1 < k_steps {
                    let next_ks = ks + 1;
                    let _ = writeln!(
                        out,
                        "            load_frag_fast({nxt}, a_so, b_so, {next_ks}u);\n\
                         run_mma({cur}, a_so, b_so, {ks}u);"
                    );
                } else {
                    let _ = writeln!(out, "            run_mma({cur}, a_so, b_so, {ks}u);");
                }
            } else {
                let _ = writeln!(out, "            run_mma(0, a_so, b_so, {ks}u);");
            }
        }
        if double_buf_frags {
            let _ = writeln!(
                out,
                "            if (kt + 1 < num_k_tiles) {{\n\
                     const uint32_t ns = static_cast<uint32_t>((kt + 1) % kStages);\n\
                     siphon_dsl::cp_async_wait<0>();\n\
                     __syncthreads();\n\
                     load_frag_fast(0, ns * kStageABytes, ns * kStageBBytes, 0u);\n\
                 }}\n\
             }}\n\
         }} else {{"
            );
        } else {
            let _ = writeln!(
                out,
                "            if (kt + 1 < num_k_tiles) {{\n\
                     siphon_dsl::cp_async_wait<0>();\n\
                     __syncthreads();\n\
                 }}\n\
             }}\n\
         }} else {{"
            );
        }
    }

    // General fallback (handles partial edge tiles, small K < kStages * kTileK, and non-cp.async conversions).
    let a_edge_load = if trans_a {
        match act_enc {
            QuantEncoding::Bf16 | QuantEncoding::F16 => {
                "reinterpret_cast<const uint16_t*>(a)[static_cast<size_t>(k0 + rk) * M + (tile_m0 + cm)]"
            }
            QuantEncoding::Fp8E4m3 | QuantEncoding::Mxfp8 => {
                "__bfloat16_as_ushort(__float2bfloat16_rn(siphon_dsl::e4m3_to_f32(reinterpret_cast<const uint8_t*>(a)[static_cast<size_t>(k0 + rk) * M + (tile_m0 + cm)])))"
            }
            _ => {
                "__bfloat16_as_ushort(__float2bfloat16_rn(static_cast<float>(a[static_cast<size_t>(k0 + rk) * M + (tile_m0 + cm)])))"
            }
        }
    } else {
        match act_enc {
            QuantEncoding::Bf16 | QuantEncoding::F16 => {
                "reinterpret_cast<const uint16_t*>(a)[static_cast<size_t>(tile_m0 + r) * K + (k0 + c)]"
            }
            QuantEncoding::Fp8E4m3 | QuantEncoding::Mxfp8 => {
                "__bfloat16_as_ushort(__float2bfloat16_rn(siphon_dsl::e4m3_to_f32(reinterpret_cast<const uint8_t*>(a)[static_cast<size_t>(tile_m0 + r) * K + (k0 + c)])))"
            }
            _ => {
                "__bfloat16_as_ushort(__float2bfloat16_rn(static_cast<float>(a[static_cast<size_t>(tile_m0 + r) * K + (k0 + c)])))"
            }
        }
    };
    let b_edge_load = if trans_b {
        match weight_enc {
            QuantEncoding::Bf16 | QuantEncoding::F16 => {
                "reinterpret_cast<const uint16_t*>(b)[static_cast<size_t>(tile_n0 + r) * K + (k0 + c)]"
            }
            QuantEncoding::Fp8E4m3 | QuantEncoding::Mxfp8 => {
                "__bfloat16_as_ushort(__float2bfloat16_rn(siphon_dsl::e4m3_to_f32(reinterpret_cast<const uint8_t*>(b)[static_cast<size_t>(tile_n0 + r) * K + (k0 + c)])))"
            }
            _ => {
                "__bfloat16_as_ushort(__float2bfloat16_rn(static_cast<float>(b[static_cast<size_t>(tile_n0 + r) * K + (k0 + c)])))"
            }
        }
    } else {
        match weight_enc {
            QuantEncoding::Bf16 | QuantEncoding::F16 => {
                "reinterpret_cast<const uint16_t*>(b)[static_cast<size_t>(k0 + rk) * N + (tile_n0 + cn)]"
            }
            QuantEncoding::Fp8E4m3 | QuantEncoding::Mxfp8 => {
                "__bfloat16_as_ushort(__float2bfloat16_rn(siphon_dsl::e4m3_to_f32(reinterpret_cast<const uint8_t*>(b)[static_cast<size_t>(k0 + rk) * N + (tile_n0 + cn)])))"
            }
            _ => {
                "__bfloat16_as_ushort(__float2bfloat16_rn(static_cast<float>(b[static_cast<size_t>(k0 + rk) * N + (tile_n0 + cn)])))"
            }
        }
    };
    let load_lhs_sync_loop = if trans_a {
        format!(
            "for (int idx = tid; idx < kTileK * kTileM; idx += kBlockThreads) {{\n\
                 const int rk = idx / kTileM;\n\
                 const int cm = idx % kTileM;\n\
                 const int scm8 = swizzle_a(rk, cm >> 3);\n\
                 smem_a[stage][(rk * kChunksA + scm8) * 8 + (cm & 7)] = (k0 + rk < K && tile_m0 + cm < M) ? ({a_edge_load}) : 0u;\n\
             }}"
        )
    } else {
        format!(
            "for (int idx = tid; idx < kTileM * kTileK; idx += kBlockThreads) {{\n\
                 const int r = idx / kTileK;\n\
                 const int c = idx % kTileK;\n\
                 const int sc8 = swizzle_a(r, c >> 3);\n\
                 smem_a[stage][(r * kChunksA + sc8) * 8 + (c & 7)] = (tile_m0 + r < M && k0 + c < K) ? ({a_edge_load}) : 0u;\n\
             }}"
        )
    };
    let weight_sync_loop = if trans_b {
        format!(
            "for (int idx = tid; idx < kTileN * kTileK; idx += kBlockThreads) {{\n\
                 const int r = idx / kTileK;\n\
                 const int c = idx % kTileK;\n\
                 const int sc8 = swizzle_b(r, c >> 3);\n\
                 smem_b[stage][(r * kChunksB + sc8) * 8 + (c & 7)] = (tile_n0 + r < N && k0 + c < K) ? ({b_edge_load}) : 0u;\n\
             }}"
        )
    } else {
        format!(
            "for (int idx = tid; idx < kTileK * kTileN; idx += kBlockThreads) {{\n\
                 const int rk = idx / kTileN;\n\
                 const int cn = idx % kTileN;\n\
                 const int scn8 = swizzle_b(rk, cn >> 3);\n\
                 smem_b[stage][(rk * kChunksB + scn8) * 8 + (cn & 7)] = (k0 + rk < K && tile_n0 + cn < N) ? ({b_edge_load}) : 0u;\n\
             }}"
        )
    };
    let _ = writeln!(
        out,
        "    auto load_stage_sync = [&](int stage, int k0) {{\n\
             {load_lhs_sync_loop}\n\
             {weight_sync_loop}\n\
             __syncthreads();\n\
         }};\n\
         for (int kt = 0; kt < num_k_tiles; ++kt) {{\n\
             const int stage = kt % kStages;\n\
             load_stage_sync(stage, kt * kTileK);"
    );

    if is_mma {
        let a_fb_load = if trans_a {
            "const int rk = kk + a_km_row;\n\
             const int m8 = (warp_m0 >> 3) + mi * 2 + a_km_m8;\n\
             const int sm8 = swizzle_a(rk, m8);\n\
             siphon_dsl::ldmatrix_x4_trans(fa[mi], &smem_a[stage][(rk * kChunksA + sm8) * 8]);"
        } else {
            "const int ar = warp_m0 + mi * 16 + a_lane_row;\n\
             const int asc8 = swizzle_a(ar, (kk >> 3) + a_lane_c8);\n\
             siphon_dsl::ldmatrix_x4(fa[mi], &smem_a[stage][(ar * kChunksA + asc8) * 8]);"
        };
        let b_fb_load = if trans_b {
            "const int br = warp_n0 + ni * 8 + b_lane_row4;\n\
             const int bsc8 = swizzle_b(br, (kk >> 3) + b_lane_c8);\n\
             siphon_dsl::ldmatrix_x4(fb4, &smem_b[stage][(br * kChunksB + bsc8) * 8]);"
        } else {
            "const int rk = kk + b_kn_row;\n\
             const int n8 = (warp_n0 >> 3) + ni + b_kn_n8;\n\
             const int sn8 = swizzle_b(rk, n8);\n\
             siphon_dsl::ldmatrix_x4_trans(fb4, &smem_b[stage][(rk * kChunksB + sn8) * 8]);"
        };
        let odd_b_fb = if sub_n.is_multiple_of(2) {
            ""
        } else if trans_b {
            "                 {\n\
                     constexpr int ni = kSubN - 1;\n\
                     const int br = warp_n0 + ni * 8 + (lane & 7);\n\
                     const int bsc8 = swizzle_b(br, (kk >> 3) + b_lane_c8);\n\
                     siphon_dsl::ldmatrix_x2(fb_buf[ni], &smem_b[stage][(br * kChunksB + bsc8) * 8]);\n\
                 }\n"
        } else {
            "                 {\n\
                     constexpr int ni = kSubN - 1;\n\
                     const int rk = kk + b_kn_row;\n\
                     const int n8 = (warp_n0 >> 3) + ni;\n\
                     const int sn8 = swizzle_b(rk, n8);\n\
                     siphon_dsl::ldmatrix_x2_trans(fb_buf[ni], &smem_b[stage][(rk * kChunksB + sn8) * 8]);\n\
                 }\n"
        };
        let _ = writeln!(
            out,
            "        if (warp < kActiveWarps) {{\n\
                 #pragma unroll\n\
                 for (int kk = 0; kk < kTileK; kk += 16) {{\n\
                     uint32_t fa[kSubM][4];\n\
                     #pragma unroll\n\
                     for (int mi = 0; mi < kSubM; ++mi) {{\n\
                         {a_fb_load}\n\
                     }}\n\
                     uint32_t fb_buf[kSubN][2];\n\
                     #pragma unroll\n\
                     for (int ni = 0; ni + 1 < kSubN; ni += 2) {{\n\
                         uint32_t fb4[4];\n\
                         {b_fb_load}\n\
                         fb_buf[ni][0] = fb4[0]; fb_buf[ni][1] = fb4[1];\n\
                         fb_buf[ni + 1][0] = fb4[2]; fb_buf[ni + 1][1] = fb4[3];\n\
                     }}\n\
{odd_b_fb}\
                     #pragma unroll\n\
                     for (int mi = 0; mi < kSubM; ++mi) {{\n\
                         #pragma unroll\n\
                         for (int ni = 0; ni < kSubN; ++ni) {{\n\
                             {mma_call}(acc[mi][ni], fa[mi][0], fa[mi][1], fa[mi][2], fa[mi][3], fb_buf[ni][0], fb_buf[ni][1]);\n\
                         }}\n\
                     }}\n\
                 }}\n\
             }}"
        );
    } else {
        let a0_idx = if trans_a {
            "(kk * kChunksA + swizzle_a(kk, out_rows[0] >> 3)) * 8 + (out_rows[0] & 7)"
        } else {
            "(out_rows[0] * kChunksA + swizzle_a(out_rows[0], kk >> 3)) * 8 + (kk & 7)"
        };
        let a1_idx = if trans_a {
            "(kk * kChunksA + swizzle_a(kk, out_rows[1] >> 3)) * 8 + (out_rows[1] & 7)"
        } else {
            "(out_rows[1] * kChunksA + swizzle_a(out_rows[1], kk >> 3)) * 8 + (kk & 7)"
        };
        let b0_idx = if trans_b {
            "(out_cols[0] * kChunksB + swizzle_b(out_cols[0], kk >> 3)) * 8 + (kk & 7)"
        } else {
            "(kk * kChunksB + swizzle_b(kk, out_cols[0] >> 3)) * 8 + (out_cols[0] & 7)"
        };
        let b1_idx = if trans_b {
            "(out_cols[1] * kChunksB + swizzle_b(out_cols[1], kk >> 3)) * 8 + (kk & 7)"
        } else {
            "(kk * kChunksB + swizzle_b(kk, out_cols[1] >> 3)) * 8 + (out_cols[1] & 7)"
        };
        let _ = writeln!(
            out,
            "        if (warp < kActiveWarps) {{\n\
                 #pragma unroll\n\
                 for (int mi = 0; mi < kSubM; ++mi) {{\n\
                     #pragma unroll\n\
                     for (int ni = 0; ni < kSubN; ++ni) {{\n\
                         const int out_rows[2] = {{warp_m0 + mi * 16 + (lane >> 2), warp_m0 + mi * 16 + (lane >> 2) + 8}};\n\
                         const int out_cols[2] = {{warp_n0 + ni * 8 + (lane & 3) * 2, warp_n0 + ni * 8 + (lane & 3) * 2 + 1}};\n\
                         for (int kk = 0; kk < kTileK; ++kk) {{\n\
                             const float a0 = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&smem_a[stage][{a0_idx}]));\n\
                             const float a1 = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&smem_a[stage][{a1_idx}]));\n\
                             const float b0 = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&smem_b[stage][{b0_idx}]));\n\
                             const float b1 = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&smem_b[stage][{b1_idx}]));\n\
                             acc[mi][ni][0] = fmaf(a0, b0, acc[mi][ni][0]);\n\
                             acc[mi][ni][1] = fmaf(a0, b1, acc[mi][ni][1]);\n\
                             acc[mi][ni][2] = fmaf(a1, b0, acc[mi][ni][2]);\n\
                             acc[mi][ni][3] = fmaf(a1, b1, acc[mi][ni][3]);\n\
                         }}\n\
                     }}\n\
                 }}\n\
             }}"
        );
    }

    let _ = writeln!(out, "        __syncthreads();\n    }}");
    if use_cutlass_fast_path {
        let _ = writeln!(out, "    }}");
    }

    if use_f16_accum {
        emit_cuda_gemm_epilogue_store_f16_accum(out, effective_out_enc, accumulate, true);
    } else {
        emit_cuda_gemm_epilogue_store(out, effective_out_enc, accumulate, program, req);
    }

    [grid_x, grid_y, grid_z]
}

fn emit_cuda_gemm_epilogue_store_f16_accum(
    out: &mut String,
    effective_out_enc: QuantEncoding,
    accumulate: bool,
    close_fn: bool,
) {
    let close_brace = if close_fn { "\n}" } else { "" };
    if effective_out_enc == QuantEncoding::F16 && !accumulate {
        let _ = writeln!(
            out,
            "\n    if (warp < kActiveWarps) {{\n\
                 #pragma unroll\n\
                 for (int mi = 0; mi < kSubM; ++mi) {{\n\
                     const int r0 = tile_m0 + warp_m0 + mi * 16 + (lane >> 2);\n\
                     const int r1 = r0 + 8;\n\
                     #pragma unroll\n\
                     for (int ni = 0; ni < kSubN; ++ni) {{\n\
                         const int c0 = tile_n0 + warp_n0 + ni * 8 + (lane & 3) * 2;\n\
                         if (r0 < M && c0 + 1 < N) {{\n\
                             *reinterpret_cast<uint32_t*>(&out[static_cast<size_t>(r0) * N + c0]) = acc[mi][ni][0];\n\
                         }} else if (r0 < M && c0 < N) {{\n\
                             out[static_cast<size_t>(r0) * N + c0] = __low2half(*reinterpret_cast<const __half2*>(&acc[mi][ni][0]));\n\
                         }}\n\
                         if (r1 < M && c0 + 1 < N) {{\n\
                             *reinterpret_cast<uint32_t*>(&out[static_cast<size_t>(r1) * N + c0]) = acc[mi][ni][1];\n\
                         }} else if (r1 < M && c0 < N) {{\n\
                             out[static_cast<size_t>(r1) * N + c0] = __low2half(*reinterpret_cast<const __half2*>(&acc[mi][ni][1]));\n\
                         }}\n\
                     }}\n\
                 }}\n\
             }}{close_brace}"
        );
    } else {
        let _ = writeln!(
            out,
            "\n    if (warp < kActiveWarps) {{\n\
                 #pragma unroll\n\
                 for (int mi = 0; mi < kSubM; ++mi) {{\n\
                     const int r0 = tile_m0 + warp_m0 + mi * 16 + (lane >> 2);\n\
                     const int r1 = r0 + 8;\n\
                     #pragma unroll\n\
                     for (int ni = 0; ni < kSubN; ++ni) {{\n\
                         const int c0 = tile_n0 + warp_n0 + ni * 8 + (lane & 3) * 2;\n\
                         const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&acc[mi][ni][0]));\n\
                         const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&acc[mi][ni][1]));\n\
                         if (r0 < M && c0 < N) siphon_dsl::store_elem(out, static_cast<size_t>(r0) * N + c0, f0.x);\n\
                         if (r0 < M && c0 + 1 < N) siphon_dsl::store_elem(out, static_cast<size_t>(r0) * N + c0 + 1, f0.y);\n\
                         if (r1 < M && c0 < N) siphon_dsl::store_elem(out, static_cast<size_t>(r1) * N + c0, f1.x);\n\
                         if (r1 < M && c0 + 1 < N) siphon_dsl::store_elem(out, static_cast<size_t>(r1) * N + c0 + 1, f1.y);\n\
                     }}\n\
                 }}\n\
             }}{close_brace}"
        );
    }
}

fn emit_cuda_gemm_epilogue_store(
    out: &mut String,
    effective_out_enc: QuantEncoding,
    accumulate: bool,
    program: &KernelProgram,
    req: EpilogueRequirements,
) {
    emit_cuda_gemm_epilogue_store_layout(
        out,
        effective_out_enc,
        accumulate,
        false,
        false,
        false,
        true,
        program,
        req,
    );
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::fn_params_excessive_bools,
    reason = "Supports normal and interleaved M/N MMA output layouts across vectorized bf162/half2, scaled W8A8 INT8, and general epilogues."
)]
fn emit_cuda_gemm_epilogue_store_layout(
    out: &mut String,
    effective_out_enc: QuantEncoding,
    accumulate: bool,
    interleave_m: bool,
    interleave_n: bool,
    scaled_ab: bool,
    close_fn: bool,
    program: &KernelProgram,
    req: EpilogueRequirements,
) {
    let close_brace = if close_fn { "\n}" } else { "" };
    let only_scale_outer = scaled_ab
        && program.epilogue.len() == 1
        && matches!(program.epilogue[0], crate::dsl::EpilogueOp::ScaleOuter);
    let fast_vec2_store = (program.epilogue.is_empty() || only_scale_outer)
        && !req.split_k_atomic_add
        && matches!(effective_out_enc, QuantEncoding::Bf16 | QuantEncoding::F16);
    let out_rows_expr = if interleave_m {
        "{tile_m0 + warp_m0 + mi * 16 + (lane >> 2) * 2, tile_m0 + warp_m0 + mi * 16 + (lane >> 2) * 2 + 1}"
    } else {
        "{tile_m0 + warp_m0 + mi * 16 + (lane >> 2), tile_m0 + warp_m0 + mi * 16 + (lane >> 2) + 8}"
    };
    if fast_vec2_store {
        let (vec_ty, pack_fn, unpack_fn, scalar_fn, scalar_to_f32) =
            if effective_out_enc == QuantEncoding::Bf16 {
                (
                    "__nv_bfloat162",
                    "__floats2bfloat162_rn",
                    "__bfloat1622float2",
                    "__float2bfloat16_rn",
                    "__bfloat162float",
                )
            } else {
                (
                    "__half2",
                    "__floats2half2_rn",
                    "__half22float2",
                    "__float2half_rn",
                    "__half2float",
                )
            };
        let vec_acc_stmt = if accumulate {
            format!(
                "const float2 prev = {unpack_fn}(*reinterpret_cast<const {vec_ty}*>(&out[static_cast<size_t>(r) * N + c0]));\n\
                 v0 += prev.x; v1 += prev.y;"
            )
        } else {
            String::new()
        };
        let scalar_acc0 = if accumulate {
            format!("v0 += {scalar_to_f32}(out[static_cast<size_t>(r) * N + c0]);")
        } else {
            String::new()
        };
        let scalar_acc1 = if accumulate {
            format!("v1 += {scalar_to_f32}(out[static_cast<size_t>(r) * N + c0 + 1]);")
        } else {
            String::new()
        };
        if interleave_n {
            let vec_acc_hi = if accumulate {
                format!(
                    "const float2 prev2 = {unpack_fn}(*reinterpret_cast<const {vec_ty}*>(&out[static_cast<size_t>(r) * N + c0 + 2]));\n\
                     v2 += prev2.x; v3 += prev2.y;"
                )
            } else {
                String::new()
            };
            let scalar_acc2 = if accumulate {
                format!("v2 += {scalar_to_f32}(out[static_cast<size_t>(r) * N + c0 + 2]);")
            } else {
                String::new()
            };
            let scalar_acc3 = if accumulate {
                format!("v3 += {scalar_to_f32}(out[static_cast<size_t>(r) * N + c0 + 3]);")
            } else {
                String::new()
            };
            let scale_ab_4 = if only_scale_outer {
                "const float sa = (scale_a != nullptr) ? scale_a[r] : 1.0f;\n\
                 v0 *= sa * ((scale_b != nullptr && c0 < N) ? __ldg(&scale_b[c0]) : 1.0f);\n\
                 v1 *= sa * ((scale_b != nullptr && c0 + 1 < N) ? __ldg(&scale_b[c0 + 1]) : 1.0f);\n\
                 v2 *= sa * ((scale_b != nullptr && c0 + 2 < N) ? __ldg(&scale_b[c0 + 2]) : 1.0f);\n\
                 v3 *= sa * ((scale_b != nullptr && c0 + 3 < N) ? __ldg(&scale_b[c0 + 3]) : 1.0f);"
            } else {
                ""
            };
            let _ = writeln!(
                out,
                "\n    // Vectorized 64-bit (2x bf162/half2) de-interleaving epilogue stores for transposed-B FP8/INT8 MMA fragments.\n\
                 if (warp < kActiveWarps) {{\n\
                     #pragma unroll\n\
                     for (int mi = 0; mi < kSubM; ++mi) {{\n\
                         const int out_rows[2] = {out_rows_expr};\n\
                         #pragma unroll\n\
                         for (int bi = 0; bi < kSubN / 2; ++bi) {{\n\
                             const int c0 = tile_n0 + warp_n0 + bi * 16 + (lane & 3) * 4;\n\
                             #pragma unroll\n\
                             for (int ri = 0; ri < 2; ++ri) {{\n\
                                 const int r = out_rows[ri];\n\
                                 if (r < M) {{\n\
                                     float v0 = static_cast<float>(acc[mi][bi * 2][ri * 2]);\n\
                                     float v1 = static_cast<float>(acc[mi][bi * 2 + 1][ri * 2]);\n\
                                     float v2 = static_cast<float>(acc[mi][bi * 2][ri * 2 + 1]);\n\
                                     float v3 = static_cast<float>(acc[mi][bi * 2 + 1][ri * 2 + 1]);\n\
                                     {scale_ab_4}\n\
                                     if (c0 + 3 < N && ((N & 3) == 0)) {{\n\
                                         {vec_acc_stmt}\n\
                                         {vec_acc_hi}\n\
                                         const {vec_ty} p0 = {pack_fn}(v0, v1);\n\
                                         const {vec_ty} p1 = {pack_fn}(v2, v3);\n\
                                         const uint2 packed = make_uint2(*reinterpret_cast<const uint32_t*>(&p0), *reinterpret_cast<const uint32_t*>(&p1));\n\
                                         *reinterpret_cast<uint2*>(&out[static_cast<size_t>(r) * N + c0]) = packed;\n\
                                     }} else {{\n\
                                         if (c0 < N) {{ {scalar_acc0} out[static_cast<size_t>(r) * N + c0] = {scalar_fn}(v0); }}\n\
                                         if (c0 + 1 < N) {{ {scalar_acc1} out[static_cast<size_t>(r) * N + c0 + 1] = {scalar_fn}(v1); }}\n\
                                         if (c0 + 2 < N) {{ {scalar_acc2} out[static_cast<size_t>(r) * N + c0 + 2] = {scalar_fn}(v2); }}\n\
                                         if (c0 + 3 < N) {{ {scalar_acc3} out[static_cast<size_t>(r) * N + c0 + 3] = {scalar_fn}(v3); }}\n\
                                     }}\n\
                                 }}\n\
                             }}\n\
                         }}\n\
                     }}\n\
                 }}{close_brace}"
            );
        } else {
            let scale_ab_2 = if only_scale_outer {
                "const float sa = (scale_a != nullptr) ? scale_a[r] : 1.0f;\n\
                 v0 *= sa * ((scale_b != nullptr && c0 < N) ? __ldg(&scale_b[c0]) : 1.0f);\n\
                 v1 *= sa * ((scale_b != nullptr && c0 + 1 < N) ? __ldg(&scale_b[c0 + 1]) : 1.0f);"
            } else {
                ""
            };
            let _ = writeln!(
                out,
                "\n    // Vectorized 32-bit bf162/half2 epilogue stores for all kSubM x kSubN 16x8 MMA fragments.\n\
                 if (warp < kActiveWarps) {{\n\
                     #pragma unroll\n\
                     for (int mi = 0; mi < kSubM; ++mi) {{\n\
                         const int out_rows[2] = {out_rows_expr};\n\
                         #pragma unroll\n\
                         for (int ni = 0; ni < kSubN; ++ni) {{\n\
                             const int c0 = tile_n0 + warp_n0 + ni * 8 + (lane & 3) * 2;\n\
                             #pragma unroll\n\
                             for (int ri = 0; ri < 2; ++ri) {{\n\
                                 const int r = out_rows[ri];\n\
                                 if (r < M) {{\n\
                                     float v0 = static_cast<float>(acc[mi][ni][ri * 2]);\n\
                                     float v1 = static_cast<float>(acc[mi][ni][ri * 2 + 1]);\n\
                                     {scale_ab_2}\n\
                                     if (c0 + 1 < N && ((N & 1) == 0)) {{\n\
                                         {vec_acc_stmt}\n\
                                         *reinterpret_cast<{vec_ty}*>(&out[static_cast<size_t>(r) * N + c0]) = {pack_fn}(v0, v1);\n\
                                     }} else {{\n\
                                         if (c0 < N) {{ {scalar_acc0} out[static_cast<size_t>(r) * N + c0] = {scalar_fn}(v0); }}\n\
                                         if (c0 + 1 < N) {{ {scalar_acc1} out[static_cast<size_t>(r) * N + c0 + 1] = {scalar_fn}(v1); }}\n\
                                     }}\n\
                                 }}\n\
                             }}\n\
                         }}\n\
                     }}\n\
                 }}{close_brace}"
            );
        }
    } else if effective_out_enc == QuantEncoding::I32
        && program.epilogue.is_empty()
        && !req.split_k_atomic_add
    {
        let out_cols_expr = if interleave_n {
            "{tile_n0 + warp_n0 + (ni & ~1) * 8 + (lane & 3) * 4 + (ni & 1), tile_n0 + warp_n0 + (ni & ~1) * 8 + (lane & 3) * 4 + (ni & 1) + 2}"
        } else {
            "{tile_n0 + warp_n0 + ni * 8 + (lane & 3) * 2, tile_n0 + warp_n0 + ni * 8 + (lane & 3) * 2 + 1}"
        };
        let store_stmt = if accumulate {
            "out[out_idx] += static_cast<int32_t>(acc[mi][ni][ri * 2 + ci]);"
        } else {
            "out[out_idx] = static_cast<int32_t>(acc[mi][ni][ri * 2 + ci]);"
        };
        let _ = writeln!(
            out,
            "\n    // Exact 32-bit integer epilogue stores (zero FP32 rounding loss for INT8xINT8->INT32 MMA).\n\
             if (warp < kActiveWarps) {{\n\
                 #pragma unroll\n\
                 for (int mi = 0; mi < kSubM; ++mi) {{\n\
                     const int out_rows[2] = {out_rows_expr};\n\
                     #pragma unroll\n\
                     for (int ni = 0; ni < kSubN; ++ni) {{\n\
                         const int out_cols[2] = {out_cols_expr};\n\
                         #pragma unroll\n\
                         for (int ri = 0; ri < 2; ++ri) {{\n\
                             #pragma unroll\n\
                             for (int ci = 0; ci < 2; ++ci) {{\n\
                                 const int r = out_rows[ri];\n\
                                 const int c = out_cols[ci];\n\
                                 if (r < M && c < N) {{\n\
                                     const size_t out_idx = static_cast<size_t>(r) * N + c;\n\
                                     {store_stmt}\n\
                                 }}\n\
                             }}\n\
                         }}\n\
                     }}\n\
                 }}\n\
             }}{close_brace}"
        );
    } else {
        let acc_add = if accumulate {
            format!("val += {};", cuda_to_f32(effective_out_enc, "out[out_idx]"))
        } else {
            String::new()
        };
        let out_cols_expr = if interleave_n {
            "{tile_n0 + warp_n0 + (ni & ~1) * 8 + (lane & 3) * 4 + (ni & 1), tile_n0 + warp_n0 + (ni & ~1) * 8 + (lane & 3) * 4 + (ni & 1) + 2}"
        } else {
            "{tile_n0 + warp_n0 + ni * 8 + (lane & 3) * 2, tile_n0 + warp_n0 + ni * 8 + (lane & 3) * 2 + 1}"
        };
        let _ = writeln!(
            out,
            "\n    // Store all kSubM x kSubN 16x8 MMA fragment accumulators with fused epilogue.\n\
             if (warp < kActiveWarps) {{\n\
                 #pragma unroll\n\
                 for (int mi = 0; mi < kSubM; ++mi) {{\n\
                     const int out_rows[2] = {out_rows_expr};\n\
                     #pragma unroll\n\
                     for (int ni = 0; ni < kSubN; ++ni) {{\n\
                         const int out_cols[2] = {out_cols_expr};\n\
                         #pragma unroll\n\
                         for (int ri = 0; ri < 2; ++ri) {{\n\
                             #pragma unroll\n\
                             for (int ci = 0; ci < 2; ++ci) {{\n\
                                 const int r = out_rows[ri];\n\
                                 const int c = out_cols[ci];\n\
                                 if (r < M && c < N) {{\n\
                                     const int out_idx = r * N + c;\n\
                                     float val = static_cast<float>(acc[mi][ni][ri * 2 + ci]);\n\
                                     {acc_add}"
        );
        let outer_scale_expr = if scaled_ab {
            "((scale_a != nullptr ? scale_a[r] : 1.0f) * (scale_b != nullptr ? __ldg(&scale_b[c]) : 1.0f))"
        } else {
            "1.0f"
        };
        let epilogue_ctx = EpilogueContext {
            acc: "val",
            gate: "val",
            outer_scale: outer_scale_expr,
            residual_expr: "siphon_dsl::load_act_f32(residual, out_idx)",
            bias_expr: "bias[c]",
            scatter_weight: "1.0f",
            out_buf: "out",
            out_scale_buf: "nullptr",
            out_idx: "out_idx",
            default_out_enc: effective_out_enc,
            indent: "                                ",
        };
        out.push_str(&emit_cuda_epilogue(&program.epilogue, &epilogue_ctx));
        let _ = writeln!(
            out,
            "                            }}\n                        }}\n                    }}\n                }}\n            }}\n        }}{close_brace}"
        );
    }
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::fn_params_excessive_bools,
    reason = "Emits native Ada sm_89 / Blackwell sm_120a FP8 E4M3 m16n8k32 Tensor Core GEMM across NT/NN/TN/TT + accumulate."
)]
fn emit_tiled_gemm_fp8_sm89(
    out: &mut String,
    sym: &str,
    m: usize,
    n: usize,
    k: usize,
    out_enc: QuantEncoding,
    trans_a: bool,
    trans_b: bool,
    accumulate: bool,
    is_int8: bool,
    program: &KernelProgram,
    is_sm89: bool,
    pdl_enabled: bool,
    req: EpilogueRequirements,
) -> [u32; 3] {
    let sched = &program.schedule;
    let tm = (sched.tile_m.clamp(16, 128) / 16) * 16;
    let tn = (sched.tile_n.clamp(16, 128) / 8) * 8;
    let tk: u32 = match sched.tile_k {
        0..=95 => 64,
        _ => 128,
    };
    let stages = sched.stages.clamp(2, 4);
    let num_warps = (sched.block_threads / 32).max(1);
    let (warp_rows, warp_cols) = pick_cuda_warp_grid(tm / 16, tn / 8, num_warps);
    let sub_m = (tm / 16) / warp_rows;
    let sub_n = (tn / 8) / warp_cols;
    let active_warps = warp_rows * warp_cols;
    let chunks_k = tk / 16;
    let chunks_m = (tm / 16).max(1);
    let chunks_n = (tn / 16).max(1);
    let swizzle_k = swizzle_expr_for_chunks(chunks_k);
    let swizzle_m = swizzle_expr_for_chunks(chunks_m);
    let swizzle_n = swizzle_expr_for_chunks(chunks_n);
    let total_smem_bytes = (stages as usize) * ((tm + tn) as usize) * (tk as usize);
    let use_dynamic_smem = total_smem_bytes > 49_152;
    let k_steps = tk / 32;
    let ta_lit = if trans_a { "true" } else { "false" };
    let tb_lit = if trans_b { "true" } else { "false" };

    let grid_x = (n as u32).div_ceil(tn);
    let grid_y = (m as u32).div_ceil(tm);
    let grid_z = sched.split_k;

    let effective_out_enc = req.quantize_out.unwrap_or(out_enc);
    let out_ty = if req.split_k_atomic_add {
        "float"
    } else {
        effective_out_enc.cuda_storage_type()
    };

    let scaled_ab = is_int8 && req.needs_outer_scale;
    let in_ty = if is_int8 { "int8_t" } else { "uint8_t" };
    let mut params = vec![
        ptr_param(in_ty, "a", ArgRole::ActivationIn, true, pdl_enabled),
        ptr_param(in_ty, "b", ArgRole::ReadOnlyWeight, true, pdl_enabled),
        ptr_param(out_ty, "out", ArgRole::Output, false, pdl_enabled),
    ];
    if scaled_ab {
        params.push(ptr_param(
            "float",
            "scale_a",
            ArgRole::ActivationIn,
            true,
            pdl_enabled,
        ));
        params.push(ptr_param(
            "float",
            "scale_b",
            ArgRole::ReadOnlyWeight,
            true,
            pdl_enabled,
        ));
    }
    if req.needs_residual {
        params.push(ptr_param(
            "__nv_bfloat16",
            "residual",
            ArgRole::ActivationIn,
            true,
            pdl_enabled,
        ));
    }
    if req.needs_bias {
        params.push(ptr_param(
            "float",
            "bias",
            ArgRole::ReadOnlyWeight,
            true,
            pdl_enabled,
        ));
    }
    params.push("int M".to_owned());
    params.push("int N".to_owned());
    params.push("int K".to_owned());
    params.push("int pdl_active".to_owned());

    let smem_decl = if use_dynamic_smem {
        "extern __shared__ __align__(128) uint8_t dyn_smem[];\n\
         uint8_t (*smem_a)[kTileM * kTileK] = reinterpret_cast<uint8_t (*)[kTileM * kTileK]>(dyn_smem);\n\
         uint8_t (*smem_b)[kTileN * kTileK] = reinterpret_cast<uint8_t (*)[kTileN * kTileK]>(dyn_smem + kStages * kTileM * kTileK);"
    } else {
        "__shared__ alignas(128) uint8_t smem_a[kStages][kTileM * kTileK];\n\
         __shared__ alignas(128) uint8_t smem_b[kStages][kTileN * kTileK];"
    };

    let smem_carveout_note = sched
        .preferred_smem_carveout(
            &program.body,
            if is_sm89 {
                TargetArch::CudaSm89
            } else {
                TargetArch::CudaSm120a
            },
        )
        .map_or_else(String::new, |pct| {
            format!("// PREFERRED_SHARED_MEMORY_CARVEOUT = {pct}\n")
        });
    let (warp_spec_producer_warps, warp_spec_consumer_warps) = match sched.warp_spec {
        WarpSpecialize::ProducerConsumer {
            producer_warps,
            consumer_warps,
        } => (producer_warps, consumer_warps),
        WarpSpecialize::None => (0, active_warps),
    };
    let use_tma_hint = sched.load_policy == LoadPolicy::TmaBulk && !is_sm89;
    let swizzle_cta_code = match sched.l2_swizzle {
        L2Swizzle::ColGroup { group_n } => format!(
            "         const int linear_cta = static_cast<int>(blockIdx.x) * static_cast<int>(gridDim.y) + static_cast<int>(blockIdx.y);\n\
         constexpr int kGroupN = {group_n};\n\
         const int group_ctas = kGroupN * static_cast<int>(gridDim.y);\n\
         const int group_id = linear_cta / group_ctas;\n\
         const int first_n = group_id * kGroupN;\n\
         const int rem_n = static_cast<int>(gridDim.x) - first_n;\n\
         const int group_n = (rem_n < kGroupN) ? rem_n : kGroupN;\n\
         const int tile_n0 = (first_n + (linear_cta % group_n)) * kTileN;\n\
         const int tile_m0 = ((linear_cta % group_ctas) / group_n) * kTileM;"
        ),
        L2Swizzle::RowGroup { group_m } => format!(
            "         const int linear_cta = static_cast<int>(blockIdx.y) * static_cast<int>(gridDim.x) + static_cast<int>(blockIdx.x);\n\
         constexpr int kGroupM = {group_m};\n\
         const int group_ctas = kGroupM * static_cast<int>(gridDim.x);\n\
         const int group_id = linear_cta / group_ctas;\n\
         const int first_m = group_id * kGroupM;\n\
         const int rem_m = static_cast<int>(gridDim.y) - first_m;\n\
         const int group_m = (rem_m < kGroupM) ? rem_m : kGroupM;\n\
         const int tile_m0 = (first_m + (linear_cta % group_m)) * kTileM;\n\
         const int tile_n0 = ((linear_cta % group_ctas) / group_m) * kTileN;"
        ),
        L2Swizzle::None => "         const int linear_cta = static_cast<int>(blockIdx.y) * static_cast<int>(gridDim.x) + static_cast<int>(blockIdx.x);\n\
         constexpr int kGroupM = 8;\n\
         const int group_ctas = kGroupM * static_cast<int>(gridDim.x);\n\
         const int group_id = linear_cta / group_ctas;\n\
         const int first_m = group_id * kGroupM;\n\
         const int rem_m = static_cast<int>(gridDim.y) - first_m;\n\
         const int group_m = (rem_m < kGroupM) ? rem_m : kGroupM;\n\
         const int tile_m0 = (first_m + (linear_cta % group_m)) * kTileM;\n\
         const int tile_n0 = ((linear_cta % group_ctas) / group_m) * kTileN;"
            .to_owned(),
    };
    let _ = writeln!(
        out,
        "\n{smem_carveout_note}extern \"C\" __global__ {}{}\nvoid {sym}(\n    {}\n) {{",
        cluster_attr(sched, is_sm89),
        launch_bounds_attr(sched),
        params.join(",\n    ")
    );
    let lhs_swizzle_decl = if trans_a {
        format!("         auto swizzle_m = [](int r, int c8) -> int {{ return {swizzle_m}; }};\n")
    } else {
        String::new()
    };
    let rhs_swizzle_decl = if trans_b {
        String::new()
    } else {
        format!("         auto swizzle_n = [](int r, int c8) -> int {{ return {swizzle_n}; }};\n")
    };
    let _ = writeln!(
        out,
        "    constexpr int kTileM = {tm};\n\
         constexpr int kTileN = {tn};\n\
         constexpr int kTileK = {tk};\n\
         constexpr int kChunksK = {chunks_k};\n\
         constexpr int kChunksM = {chunks_m};\n\
         constexpr int kChunksN = {chunks_n};\n\
         constexpr bool kTransA = {ta_lit};\n\
         constexpr bool kTransB = {tb_lit};\n\
         constexpr int kStages = {stages};\n\
         constexpr int kBlockThreads = {};\n\
         constexpr int kSubM = {sub_m};\n\
         constexpr int kSubN = {sub_n};\n\
         constexpr int kWnGrid = {warp_cols};\n\
         constexpr int kActiveWarps = {active_warps};\n\
         constexpr int kProducerWarps = {warp_spec_producer_warps};\n\
         constexpr int kConsumerWarps = {warp_spec_consumer_warps};\n\
         constexpr bool kUseTmaBulk = {use_tma_hint};\n\
         constexpr int kDefaultM = {m};\n\
         constexpr int kDefaultN = {n};\n\
         constexpr int kDefaultK = {k};\n\
         (void)kDefaultM; (void)kDefaultN; (void)kDefaultK;\n\
         (void)kProducerWarps; (void)kConsumerWarps; (void)kUseTmaBulk;\n\
{swizzle_cta_code}\n\
         const int tid = static_cast<int>(threadIdx.x);\n\
         const int warp = tid >> 5;\n\
         const int lane = tid & 31;\n\
         auto swizzle_k = [](int r, int c8) -> int {{ return {swizzle_k}; }};\n\
{lhs_swizzle_decl}\
{rhs_swizzle_decl}\
         (void)kChunksM; (void)kChunksN; (void)kTransA; (void)kTransB;\n\
         {smem_decl}",
        sched.block_threads
    );
    if pdl_enabled {
        let _ = writeln!(out, "    if (pdl_active) {{ siphon_dsl::pdl_wait(); }}");
    } else {
        let _ = writeln!(out, "    (void)pdl_active;");
    }

    let lhs_tile_vecs = (tm * tk) / 16;
    let rhs_tile_vecs = (tn * tk) / 16;
    let use_fast = active_warps == num_warps
        && (sub_m * sub_n) <= 16
        && lhs_tile_vecs.is_multiple_of(sched.block_threads)
        && rhs_tile_vecs.is_multiple_of(sched.block_threads)
        && (!trans_a || tm.is_multiple_of(16))
        && (trans_b || (tn.is_multiple_of(16) && sub_n.is_multiple_of(2)));
    let pending = stages.saturating_sub(2);

    let use_f16_accum = !is_int8
        && sched.mma == MmaInst::CudaM16n8k32Fp8F16Accum
        && !trans_a
        && trans_b
        && !accumulate;
    let (acc_ty, acc_zero, mma_fn) = if is_int8 {
        ("int32_t", "0", "siphon_dsl::mma_int8_m16n8k32")
    } else if use_f16_accum {
        ("uint32_t", "0u", "siphon_dsl::mma_fp8_m16n8k32_f16")
    } else {
        ("float", "0.0f", "siphon_dsl::mma_fp8_m16n8k32")
    };

    if use_f16_accum {
        let _ = writeln!(
            out,
            "\n    uint32_t acc[kSubM][kSubN][2];\n\
             #pragma unroll\n\
             for (int mi = 0; mi < kSubM; ++mi) {{\n\
                 #pragma unroll\n\
                 for (int ni = 0; ni < kSubN; ++ni) {{\n\
                     acc[mi][ni][0] = 0u; acc[mi][ni][1] = 0u;\n\
                 }}\n\
             }}"
        );
    } else {
        let _ = writeln!(
            out,
            "\n    {acc_ty} acc[kSubM][kSubN][4];\n\
             #pragma unroll\n\
             for (int mi = 0; mi < kSubM; ++mi) {{\n\
                 #pragma unroll\n\
                 for (int ni = 0; ni < kSubN; ++ni) {{\n\
                     acc[mi][ni][0] = {acc_zero}; acc[mi][ni][1] = {acc_zero}; acc[mi][ni][2] = {acc_zero}; acc[mi][ni][3] = {acc_zero};\n\
                 }}\n\
             }}"
        );
    }
    let _ = writeln!(
        out,
        "    const int warp_m0 = (warp / kWnGrid) * (kSubM * 16);\n\
         const int warp_n0 = (warp % kWnGrid) * (kSubN * 8);\n\
         const int a_lane_row = lane & 15;\n\
         const int a_lane_c8 = lane >> 4;\n\
         const int b_lane_row4 = ((lane >> 4) * 8) + (lane & 7);\n\
         const int b_lane_c8 = (lane >> 3) & 1;\n\
         const int num_k_tiles = (K + kTileK - 1) / kTileK;"
    );

    if use_fast {
        let lhs_vecs_pt = lhs_tile_vecs / sched.block_threads;
        let rhs_vecs_pt = rhs_tile_vecs / sched.block_threads;
        let b_loads = if trans_b { sub_n.div_ceil(2) } else { sub_n };
        let a_cp_init = if trans_a {
            "                     const int r = v / kChunksM;\n\
                     const int c8 = v % kChunksM;\n\
                     const int sc8 = swizzle_m(r, c8);\n\
                     a_cp_smem[i] = smem_a_base + static_cast<uint32_t>((r * kChunksM + sc8) * 16);\n\
                     a_cp_ptr[i] = reinterpret_cast<const uint8_t*>(a) + static_cast<size_t>(r) * M + (tile_m0 + c8 * 16);"
        } else {
            "                     const int r = v / kChunksK;\n\
                     const int c8 = v % kChunksK;\n\
                     const int sc8 = swizzle_k(r, c8);\n\
                     a_cp_smem[i] = smem_a_base + static_cast<uint32_t>((r * kChunksK + sc8) * 16);\n\
                     a_cp_ptr[i] = reinterpret_cast<const uint8_t*>(a) + static_cast<size_t>(tile_m0 + r) * K + c8 * 16;"
        };
        let b_cp_init = if trans_b {
            "                     const int r = v / kChunksK;\n\
                     const int c8 = v % kChunksK;\n\
                     const int sc8 = swizzle_k(r, c8);\n\
                     b_cp_smem[i] = smem_b_base + static_cast<uint32_t>((r * kChunksK + sc8) * 16);\n\
                     b_cp_ptr[i] = reinterpret_cast<const uint8_t*>(b) + static_cast<size_t>(tile_n0 + r) * K + c8 * 16;"
        } else {
            "                     const int r = v / kChunksN;\n\
                     const int c8 = v % kChunksN;\n\
                     const int sc8 = swizzle_n(r, c8);\n\
                     b_cp_smem[i] = smem_b_base + static_cast<uint32_t>((r * kChunksN + sc8) * 16);\n\
                     b_cp_ptr[i] = reinterpret_cast<const uint8_t*>(b) + static_cast<size_t>(r) * N + (tile_n0 + c8 * 16);"
        };
        let a_cp_step = if trans_a {
            "static_cast<size_t>(kTileK) * M"
        } else {
            "kTileK"
        };
        let b_cp_step = if trans_b {
            "kTileK"
        } else {
            "static_cast<size_t>(kTileK) * N"
        };
        let a_ld_init = if trans_a {
            "                 uint32_t a_ld_base[kSubM];\n\
                 {\n\
                     // Zero-SHFL hardware ldmatrix.m8n8.x4.trans.shared.b16 over 32 K-rows x 16 M-cols.\n\
                     const int r_k = ((lane >> 4) * 16) + ((lane & 6) << 1) + (((lane >> 3) & 1) * 2) + (lane & 1);\n\
                     #pragma unroll\n\
                     for (int mi = 0; mi < kSubM; ++mi) {\n\
                         const int cm16 = (warp_m0 + mi * 16) >> 4;\n\
                         const int scm16 = swizzle_m(r_k, cm16);\n\
                         a_ld_base[mi] = smem_a_base + static_cast<uint32_t>((r_k * kChunksM + scm16) * 16);\n\
                     }\n\
                 }"
        } else {
            "                 uint32_t a_ld_base[kSubM];\n\
                 #pragma unroll\n\
                 for (int mi = 0; mi < kSubM; ++mi) {\n\
                     const int ar = warp_m0 + mi * 16 + a_lane_row;\n\
                     const int asc8 = swizzle_k(ar, a_lane_c8);\n\
                     a_ld_base[mi] = smem_a_base + static_cast<uint32_t>((ar * kChunksK + asc8) * 16);\n\
                 }"
        };
        let b_ld_init = if trans_b {
            let odd_b = if sub_n.is_multiple_of(2) {
                ""
            } else {
                "                 {\n\
                     const int br = warp_n0 + (kSubN - 1) * 8 + (lane & 7);\n\
                     const int bsc8 = swizzle_k(br, b_lane_c8);\n\
                     b_ld_base[kBLoads - 1] = smem_b_base + static_cast<uint32_t>((br * kChunksK + bsc8) * 16);\n\
                 }"
            };
            format!(
                "                 uint32_t b_ld_base[kBLoads];\n\
                 #pragma unroll\n\
                 for (int bi = 0; bi < kSubN / 2; ++bi) {{\n\
                     const int br = warp_n0 + bi * 16 + b_lane_row4;\n\
                     const int bsc8 = swizzle_k(br, b_lane_c8);\n\
                     b_ld_base[bi] = smem_b_base + static_cast<uint32_t>((br * kChunksK + bsc8) * 16);\n\
                 }}\n\
{odd_b}"
            )
        } else {
            "                 uint32_t b_ld_base[kSubN / 2];\n\
                 {\n\
                     // Zero-SHFL hardware ldmatrix.m8n8.x4.trans.shared.b16 over 32 K-rows x 16 N-cols.\n\
                     const int r_k = ((lane >> 4) * 16) + ((lane & 6) << 1) + (((lane >> 3) & 1) * 2) + (lane & 1);\n\
                     #pragma unroll\n\
                     for (int bi = 0; bi < kSubN / 2; ++bi) {\n\
                         const int cn16 = (warp_n0 + bi * 16) >> 4;\n\
                         const int scn16 = swizzle_n(r_k, cn16);\n\
                         b_ld_base[bi] = smem_b_base + static_cast<uint32_t>((r_k * kChunksN + scn16) * 16);\n\
                     }\n\
                 }"
            .to_owned()
        };
        let a_frag_load = if trans_a {
            "                     const uint32_t a_koff = a_soff + ks_idx * static_cast<uint32_t>(32 * kTileM);\n\
                     #pragma unroll\n\
                     for (int mi = 0; mi < kSubM; ++mi) {\n\
                         uint32_t r[4];\n\
                         siphon_dsl::ldmatrix_x4_trans_smem(r, a_ld_base[mi] + a_koff);\n\
                         fa[buf][mi][0] = siphon_dsl::prmt_b32(r[0], r[1], 0x6420u);\n\
                         fa[buf][mi][1] = siphon_dsl::prmt_b32(r[0], r[1], 0x7531u);\n\
                         fa[buf][mi][2] = siphon_dsl::prmt_b32(r[2], r[3], 0x6420u);\n\
                         fa[buf][mi][3] = siphon_dsl::prmt_b32(r[2], r[3], 0x7531u);\n\
                     }"
        } else {
            "                     #pragma unroll\n\
                     for (int mi = 0; mi < kSubM; ++mi) {\n\
                         siphon_dsl::ldmatrix_x4_smem(fa[buf][mi], (a_ld_base[mi] + a_soff) ^ (ks_idx * 32u));\n\
                     }"
        };
        let b_frag_load = if trans_b {
            let odd_b = if sub_n.is_multiple_of(2) {
                ""
            } else {
                "                     siphon_dsl::ldmatrix_x2_smem(fb[buf][kSubN - 1], (b_ld_base[kBLoads - 1] + b_soff) ^ (ks_idx * 32u));"
            };
            format!(
                "                     #pragma unroll\n\
                     for (int bi = 0; bi < kSubN / 2; ++bi) {{\n\
                         uint32_t fb4[4];\n\
                         siphon_dsl::ldmatrix_x4_smem(fb4, (b_ld_base[bi] + b_soff) ^ (ks_idx * 32u));\n\
                         fb[buf][bi * 2][0] = fb4[0]; fb[buf][bi * 2][1] = fb4[1];\n\
                         fb[buf][bi * 2 + 1][0] = fb4[2]; fb[buf][bi * 2 + 1][1] = fb4[3];\n\
                     }}\n\
{odd_b}"
            )
        } else {
            "                     const uint32_t b_koff = b_soff + ks_idx * static_cast<uint32_t>(32 * kTileN);\n\
                     #pragma unroll\n\
                     for (int bi = 0; bi < kSubN / 2; ++bi) {\n\
                         uint32_t r[4];\n\
                         siphon_dsl::ldmatrix_x4_trans_smem(r, b_ld_base[bi] + b_koff);\n\
                         fb[buf][bi * 2][0]     = siphon_dsl::prmt_b32(r[0], r[1], 0x6420u);\n\
                         fb[buf][bi * 2][1]     = siphon_dsl::prmt_b32(r[2], r[3], 0x6420u);\n\
                         fb[buf][bi * 2 + 1][0] = siphon_dsl::prmt_b32(r[0], r[1], 0x7531u);\n\
                         fb[buf][bi * 2 + 1][1] = siphon_dsl::prmt_b32(r[2], r[3], 0x7531u);\n\
                     }"
            .to_owned()
        };
        let _ = writeln!(
            out,
            "\n    // Native Ada sm_89 / Blackwell sm_120a FP8 E4M3 m16n8k32 CUTLASS-pipelined unrolled mainloop (NT/NN/TN/TT, 354 TF/s ceiling).\n\
             const bool full_m = (tile_m0 + kTileM <= M);\n\
             const bool full_n = (tile_n0 + kTileN <= N);\n\
             if (full_m && full_n && ((K % kTileK) == 0) && (!kTransA || ((M & 15) == 0)) && (kTransB || ((N & 15) == 0)) && num_k_tiles >= kStages) {{\n\
                 constexpr int kAVecsPT = {lhs_vecs_pt};\n\
                 constexpr int kBVecsPT = {rhs_vecs_pt};\n\
                 constexpr int kBLoads = {b_loads};\n\
                 (void)kBLoads;\n\
                 constexpr uint32_t kStageABytes = kTileM * kTileK;\n\
                 constexpr uint32_t kStageBBytes = kTileN * kTileK;\n\
                 const uint32_t smem_a_base = siphon_dsl::smem_addr(&smem_a[0][0]);\n\
                 const uint32_t smem_b_base = siphon_dsl::smem_addr(&smem_b[0][0]);\n\
                 uint32_t a_cp_smem[kAVecsPT];\n\
                 const uint8_t* a_cp_ptr[kAVecsPT];\n\
                 #pragma unroll\n\
                 for (int i = 0; i < kAVecsPT; ++i) {{\n\
                     const int v = tid + i * kBlockThreads;\n\
{a_cp_init}\n\
                 }}\n\
                 uint32_t b_cp_smem[kBVecsPT];\n\
                 const uint8_t* b_cp_ptr[kBVecsPT];\n\
                 #pragma unroll\n\
                 for (int i = 0; i < kBVecsPT; ++i) {{\n\
                     const int v = tid + i * kBlockThreads;\n\
{b_cp_init}\n\
                 }}\n\
{a_ld_init}\n\
{b_ld_init}\n\
                 uint32_t fa[2][kSubM][4];\n\
                 uint32_t fb[2][kSubN][2];\n\
                 auto load_frag_fast = [&](int buf, uint32_t a_soff, uint32_t b_soff, uint32_t ks_idx) {{\n\
{a_frag_load}\n\
{b_frag_load}\n\
                 }};\n\
                 auto issue_a = [&](uint32_t a_soff) {{\n\
                     #pragma unroll\n\
                     for (int i = 0; i < kAVecsPT; ++i) {{\n\
                         siphon_dsl::cp_async16_cg_smem(a_cp_smem[i] + a_soff, a_cp_ptr[i]);\n\
                         a_cp_ptr[i] += {a_cp_step};\n\
                     }}\n\
                 }};\n\
                 auto issue_b = [&](uint32_t b_soff) {{\n\
                     #pragma unroll\n\
                     for (int i = 0; i < kBVecsPT; ++i) {{\n\
                         siphon_dsl::cp_async16_cg_smem(b_cp_smem[i] + b_soff, b_cp_ptr[i]);\n\
                         b_cp_ptr[i] += {b_cp_step};\n\
                     }}\n\
                 }};\n\
                 auto run_mma = [&](int cur) {{\n\
                     #pragma unroll\n\
                     for (int mi = 0; mi < kSubM; ++mi) {{\n\
                         #pragma unroll\n\
                         for (int nj = 0; nj < kSubN; ++nj) {{\n\
                             const int ni = (mi & 1) ? (kSubN - 1 - nj) : nj;\n\
                             {mma_fn}(acc[mi][ni], fa[cur][mi][0], fa[cur][mi][1], fa[cur][mi][2], fa[cur][mi][3], fb[cur][ni][0], fb[cur][ni][1]);\n\
                         }}\n\
                     }}\n\
                 }};\n\
                 #pragma unroll\n\
                 for (uint32_t s = 0; s < kStages - 1; ++s) {{\n\
                     issue_a(s * kStageABytes);\n\
                     issue_b(s * kStageBBytes);\n\
                     siphon_dsl::cp_async_commit();\n\
                 }}\n\
                 siphon_dsl::cp_async_wait<{pending}>();\n\
                 __syncthreads();\n\
                 load_frag_fast(0, 0u, 0u, 0u);\n\
                 const int main_iters = num_k_tiles - (kStages - 1);\n\
                 int kt = 0;\n\
                 for (; kt + kStages <= main_iters; kt += kStages) {{"
        );
        for s in 0..stages {
            let w_stage = (s + stages - 1) % stages;
            let next_r = (s + 1) % stages;
            for ks in 0..k_steps {
                let cur = ks & 1;
                let nxt = (ks + 1) & 1;
                if ks == 0 {
                    let _ = writeln!(
                        out,
                        "            load_frag_fast(1, {s}u * kStageABytes, {s}u * kStageBBytes, 1u);\n\
                         issue_a({w_stage}u * kStageABytes);\n\
                         run_mma(0);"
                    );
                } else if ks + 1 < k_steps {
                    let next_ks = ks + 1;
                    let _ = writeln!(
                        out,
                        "            load_frag_fast({nxt}, {s}u * kStageABytes, {s}u * kStageBBytes, {next_ks}u);\n\
                         run_mma({cur});"
                    );
                } else {
                    let _ = writeln!(
                        out,
                        "            issue_b({w_stage}u * kStageBBytes);\n\
                         siphon_dsl::cp_async_commit();\n\
                         run_mma({cur});"
                    );
                }
            }
            let _ = writeln!(
                out,
                "            siphon_dsl::cp_async_wait<{pending}>();\n\
                 __syncthreads();\n\
                 load_frag_fast(0, {next_r}u * kStageABytes, {next_r}u * kStageBBytes, 0u);"
            );
        }
        let _ = writeln!(
            out,
            "        }}\n\
             for (; kt < main_iters; ++kt) {{\n\
                 const uint32_t s = static_cast<uint32_t>(kt % kStages);\n\
                 const uint32_t ws = static_cast<uint32_t>((kt + kStages - 1) % kStages);\n\
                 const uint32_t ns = static_cast<uint32_t>((kt + 1) % kStages);\n\
                 const uint32_t a_so = s * kStageABytes;\n\
                 const uint32_t b_so = s * kStageBBytes;"
        );
        for ks in 0..k_steps {
            let cur = ks & 1;
            let nxt = (ks + 1) & 1;
            if ks == 0 {
                let _ = writeln!(
                    out,
                    "            load_frag_fast(1, a_so, b_so, 1u);\n\
                     issue_a(ws * kStageABytes);\n\
                     run_mma(0);"
                );
            } else if ks + 1 < k_steps {
                let next_ks = ks + 1;
                let _ = writeln!(
                    out,
                    "            load_frag_fast({nxt}, a_so, b_so, {next_ks}u);\n\
                     run_mma({cur});"
                );
            } else {
                let _ = writeln!(
                    out,
                    "            issue_b(ws * kStageBBytes);\n\
                     siphon_dsl::cp_async_commit();\n\
                     run_mma({cur});"
                );
            }
        }
        let _ = writeln!(
            out,
            "            siphon_dsl::cp_async_wait<{pending}>();\n\
             __syncthreads();\n\
             load_frag_fast(0, ns * kStageABytes, ns * kStageBBytes, 0u);\n\
         }}\n\
         for (; kt < num_k_tiles; ++kt) {{\n\
             const uint32_t s = static_cast<uint32_t>(kt % kStages);\n\
             const uint32_t a_so = s * kStageABytes;\n\
             const uint32_t b_so = s * kStageBBytes;"
        );
        for ks in 0..k_steps {
            let cur = ks & 1;
            let nxt = (ks + 1) & 1;
            if ks + 1 < k_steps {
                let next_ks = ks + 1;
                let _ = writeln!(
                    out,
                    "            load_frag_fast({nxt}, a_so, b_so, {next_ks}u);\n\
                     run_mma({cur});"
                );
            } else {
                let _ = writeln!(out, "            run_mma({cur});");
            }
        }
        let _ = writeln!(
            out,
            "            if (kt + 1 < num_k_tiles) {{\n\
                     const uint32_t ns = static_cast<uint32_t>((kt + 1) % kStages);\n\
                     siphon_dsl::cp_async_wait<0>();\n\
                     __syncthreads();\n\
                     load_frag_fast(0, ns * kStageABytes, ns * kStageBBytes, 0u);\n\
                 }}\n\
             }}"
        );
        if trans_a || !trans_b {
            emit_cuda_gemm_epilogue_store_layout(
                out,
                effective_out_enc,
                accumulate,
                trans_a,
                !trans_b,
                scaled_ab,
                false,
                program,
                req,
            );
            let _ = writeln!(out, "             return;\n         }} else {{");
        } else {
            let _ = writeln!(out, "         }} else {{");
        }
    }

    let odd_b_fb = if sub_n.is_multiple_of(2) {
        ""
    } else {
        "                 {\n\
                     constexpr int ni = kSubN - 1;\n\
                     const int br = warp_n0 + ni * 8 + (lane & 7);\n\
                     const int bsc8 = swizzle_k(br, (kk >> 4) + b_lane_c8);\n\
                     siphon_dsl::ldmatrix_x2(fb_buf[ni], &smem_b[stage][(br * kChunksK + bsc8) * 16]);\n\
                 }\n"
    };
    let _ = writeln!(
        out,
        "    for (int kt = 0; kt < num_k_tiles; ++kt) {{\n\
             const int stage = kt % kStages;\n\
             const int k0 = kt * kTileK;\n\
             for (int idx = tid; idx < kTileM * kTileK; idx += kBlockThreads) {{\n\
                 const int r = idx / kTileK;\n\
                 const int c = idx % kTileK;\n\
                 const int sc8 = swizzle_k(r, c >> 4);\n\
                 smem_a[stage][(r * kChunksK + sc8) * 16 + (c & 15)] = (tile_m0 + r < M && k0 + c < K) ? static_cast<uint8_t>(a[kTransA ? (static_cast<size_t>(k0 + c) * M + (tile_m0 + r)) : (static_cast<size_t>(tile_m0 + r) * K + (k0 + c))]) : 0u;\n\
             }}\n\
             for (int idx = tid; idx < kTileN * kTileK; idx += kBlockThreads) {{\n\
                 const int r = idx / kTileK;\n\
                 const int c = idx % kTileK;\n\
                 const int sc8 = swizzle_k(r, c >> 4);\n\
                 smem_b[stage][(r * kChunksK + sc8) * 16 + (c & 15)] = (tile_n0 + r < N && k0 + c < K) ? static_cast<uint8_t>(b[kTransB ? (static_cast<size_t>(tile_n0 + r) * K + (k0 + c)) : (static_cast<size_t>(k0 + c) * N + (tile_n0 + r))]) : 0u;\n\
             }}\n\
             __syncthreads();\n\
             if (warp < kActiveWarps) {{\n\
                 #pragma unroll\n\
                 for (int kk = 0; kk < kTileK; kk += 32) {{\n\
                     uint32_t fa[kSubM][4];\n\
                     #pragma unroll\n\
                     for (int mi = 0; mi < kSubM; ++mi) {{\n\
                         const int ar = warp_m0 + mi * 16 + a_lane_row;\n\
                         const int asc8 = swizzle_k(ar, (kk >> 4) + a_lane_c8);\n\
                         siphon_dsl::ldmatrix_x4(fa[mi], &smem_a[stage][(ar * kChunksK + asc8) * 16]);\n\
                     }}\n\
                     uint32_t fb_buf[kSubN][2];\n\
                     #pragma unroll\n\
                     for (int ni = 0; ni + 1 < kSubN; ni += 2) {{\n\
                         uint32_t fb4[4];\n\
                         const int br = warp_n0 + ni * 8 + b_lane_row4;\n\
                         const int bsc8 = swizzle_k(br, (kk >> 4) + b_lane_c8);\n\
                         siphon_dsl::ldmatrix_x4(fb4, &smem_b[stage][(br * kChunksK + bsc8) * 16]);\n\
                         fb_buf[ni][0] = fb4[0]; fb_buf[ni][1] = fb4[1];\n\
                         fb_buf[ni + 1][0] = fb4[2]; fb_buf[ni + 1][1] = fb4[3];\n\
                     }}\n\
{odd_b_fb}\
                     #pragma unroll\n\
                     for (int mi = 0; mi < kSubM; ++mi) {{\n\
                         #pragma unroll\n\
                         for (int ni = 0; ni < kSubN; ++ni) {{\n\
                             {mma_fn}(acc[mi][ni], fa[mi][0], fa[mi][1], fa[mi][2], fa[mi][3], fb_buf[ni][0], fb_buf[ni][1]);\n\
                         }}\n\
                     }}\n\
                 }}\n\
             }}\n\
             __syncthreads();\n\
         }}"
    );
    if use_fast {
        let _ = writeln!(out, "    }}");
    }

    if use_f16_accum {
        emit_cuda_gemm_epilogue_store_f16_accum(out, effective_out_enc, accumulate, true);
    } else {
        emit_cuda_gemm_epilogue_store_layout(
            out,
            effective_out_enc,
            accumulate,
            false,
            false,
            scaled_ab,
            true,
            program,
            req,
        );
    }
    [grid_x, grid_y, grid_z]
}

/// Emits a high-MFU NVIDIA Turing (`sm_75`) Tensor Core GEMM (`C = A @ B^T`) using
/// register-prefetched double-buffered swizzled SMEM + `ldmatrix` + `mma.m16n8k8` (F16 F32/F16 accum)
/// or `mma.m8n8k16` (INT8 S32 accum with optional per-row/per-col scaling).
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Emits complete Turing sm_75 F16 (F32/F16 accum) and INT8 Tensor Core GEMM kernels."
)]
fn emit_tiled_gemm_turing_sm75(
    out: &mut String,
    sym: &str,
    m: usize,
    n: usize,
    k: usize,
    weight_enc: QuantEncoding,
    out_enc: QuantEncoding,
    program: &KernelProgram,
    req: EpilogueRequirements,
) -> [u32; 3] {
    let sched = &program.schedule;
    let is_int8 = weight_enc == QuantEncoding::Int8 || sched.mma == MmaInst::CudaM8n8k16Int8;
    let use_f16_accum = !is_int8 && sched.mma == MmaInst::CudaM16n8k8F16Accum;
    let scaled_ab = is_int8 && req.needs_outer_scale;
    let effective_out_enc = req.quantize_out.unwrap_or(out_enc);
    let out_ty = effective_out_enc.cuda_storage_type();

    let small_64 = sched.tile_m <= 64 && sched.tile_n <= 64;
    let tm: u32 = if small_64 { 64 } else { 128 };
    let tn: u32 = if small_64 { 64 } else { 128 };
    let tk: u32 = if is_int8 { 64 } else { 32 };
    let block_threads: u32 = if small_64 { 128 } else { 256 };
    let vecs_per_thread: u32 = 2;
    let warp_n_tiles: u32 = if small_64 { 4 } else { 8 };
    let b_ldm_count: u32 = if small_64 { 1 } else { 2 };
    let active_warps: u32 = block_threads / 32;
    let min_blocks: u32 = if small_64 || use_f16_accum { 2 } else { 1 };
    let grid_x = (n as u32).div_ceil(tn);
    let grid_y = (m as u32).div_ceil(tm);
    let grid_z = sched.split_k;

    let in_ty = if is_int8 { "int8_t" } else { "__half" };
    let mut params = vec![
        ptr_param(in_ty, "a", ArgRole::ActivationIn, true, false),
        ptr_param(in_ty, "b", ArgRole::ReadOnlyWeight, true, false),
        ptr_param(out_ty, "out", ArgRole::Output, false, false),
    ];
    if scaled_ab {
        params.push(ptr_param(
            "float",
            "scale_a",
            ArgRole::ActivationIn,
            true,
            false,
        ));
        params.push(ptr_param(
            "float",
            "scale_b",
            ArgRole::ReadOnlyWeight,
            true,
            false,
        ));
    }
    params.push("int M".to_owned());
    params.push("int N".to_owned());
    params.push("int K".to_owned());
    params.push("int pdl_active".to_owned());

    let _ = writeln!(
        out,
        "\nextern \"C\" __global__ __launch_bounds__({block_threads}, {min_blocks})\nvoid {sym}(\n    {}\n) {{",
        params.join(",\n    ")
    );
    let warp_n_stride = warp_n_tiles * 8;
    let _ = writeln!(
        out,
        "    (void)pdl_active;\n\
         constexpr int kTileM = {tm};\n\
         constexpr int kTileN = {tn};\n\
         constexpr int kTileK = {tk};\n\
         constexpr int kVecsPT = {vecs_per_thread};\n\
         constexpr int kDefaultM = {m};\n\
         constexpr int kDefaultN = {n};\n\
         constexpr int kDefaultK = {k};\n\
         (void)kDefaultM; (void)kDefaultN; (void)kDefaultK;\n\
         const int linear_cta = static_cast<int>(blockIdx.y) * static_cast<int>(gridDim.x) + static_cast<int>(blockIdx.x);\n\
         constexpr int kGroupM = 4;\n\
         const int group_ctas = kGroupM * static_cast<int>(gridDim.x);\n\
         const int group_id = linear_cta / group_ctas;\n\
         const int first_m = group_id * kGroupM;\n\
         const int rem_m = static_cast<int>(gridDim.y) - first_m;\n\
         const int group_m = (rem_m < kGroupM) ? rem_m : kGroupM;\n\
         const int tile_m0 = (first_m + (linear_cta % group_m)) * kTileM;\n\
         const int tile_n0 = ((linear_cta % group_ctas) / group_m) * kTileN;\n\
         const int tid = static_cast<int>(threadIdx.x);\n\
         const int warp = tid >> 5;\n\
         const int lane = tid & 31;\n\
         const int warp_m0 = (warp >> 1) * 32;\n\
         const int warp_n0 = (warp & 1) * {warp_n_stride};\n\
         const int num_k_tiles = (K + kTileK - 1) / kTileK;"
    );

    if is_int8 {
        let _ = writeln!(
            out,
            "    __shared__ alignas(128) uint8_t smem_a[2][kTileM * kTileK];\n\
             __shared__ alignas(128) uint8_t smem_b[2][kTileN * kTileK];\n\
             constexpr int kSubM = 4;\n\
             constexpr int kSubN = {warp_n_tiles};\n\
             constexpr int kBLdm = {b_ldm_count};\n\
             int32_t acc[kSubM][kSubN][2];\n\
             #pragma unroll\n\
             for (int mi = 0; mi < kSubM; ++mi) {{\n\
                 #pragma unroll\n\
                 for (int ni = 0; ni < kSubN; ++ni) {{\n\
                     acc[mi][ni][0] = 0; acc[mi][ni][1] = 0;\n\
                 }}\n\
             }}\n\
             const bool full_tile = (tile_m0 + kTileM <= M) && (tile_n0 + kTileN <= N) && ((K & 63) == 0);\n\
             if (full_tile && num_k_tiles > 0) {{\n\
                 int s_off[kVecsPT];\n\
                 const uint8_t* ga[kVecsPT];\n\
                 const uint8_t* gb[kVecsPT];\n\
                 #pragma unroll\n\
                 for (int i = 0; i < kVecsPT; ++i) {{\n\
                     const int v = tid + i * {block_threads};\n\
                     const int r = v >> 2;\n\
                     const int c16 = v & 3;\n\
                     s_off[i] = (r * 4 + (c16 ^ (r & 3))) * 16;\n\
                     ga[i] = reinterpret_cast<const uint8_t*>(a) + static_cast<size_t>(tile_m0 + r) * K + c16 * 16;\n\
                     gb[i] = reinterpret_cast<const uint8_t*>(b) + static_cast<size_t>(tile_n0 + r) * K + c16 * 16;\n\
                     *reinterpret_cast<uint4*>(&smem_a[0][s_off[i]]) = *reinterpret_cast<const uint4*>(ga[i]);\n\
                     *reinterpret_cast<uint4*>(&smem_b[0][s_off[i]]) = *reinterpret_cast<const uint4*>(gb[i]);\n\
                 }}\n\
                 __syncthreads();\n\
                 const int ar = warp_m0 + lane;\n\
                 const uint32_t smem_a_base = siphon_dsl::smem_addr(&smem_a[0][0]);\n\
                 const uint32_t smem_b_base = siphon_dsl::smem_addr(&smem_b[0][0]);\n\
                 const uint32_t a_ld_base = smem_a_base + static_cast<uint32_t>((ar * 4 + (ar & 3)) * 16);\n\
                 uint32_t b_ld_base[kBLdm];\n\
                 #pragma unroll\n\
                 for (int bi = 0; bi < kBLdm; ++bi) {{\n\
                     const int br = warp_n0 + bi * 32 + lane;\n\
                     b_ld_base[bi] = smem_b_base + static_cast<uint32_t>((br * 4 + (br & 3)) * 16);\n\
                 }}\n\
                 uint32_t fa[2][4];\n\
                 uint32_t fb[2][kSubN];\n\
                 auto load_frags = [&](int buf, int stage, int ks) {{\n\
                     const uint32_t a_stg = static_cast<uint32_t>(stage * (kTileM * kTileK));\n\
                     const uint32_t b_stg = static_cast<uint32_t>(stage * (kTileN * kTileK));\n\
                     const uint32_t k_xor = static_cast<uint32_t>(ks * 16);\n\
                     siphon_dsl::ldmatrix_x4_smem(fa[buf], (a_ld_base + a_stg) ^ k_xor);\n\
                     #pragma unroll\n\
                     for (int bi = 0; bi < kBLdm; ++bi) {{\n\
                         uint32_t fb4[4];\n\
                         siphon_dsl::ldmatrix_x4_smem(fb4, (b_ld_base[bi] + b_stg) ^ k_xor);\n\
                         fb[buf][bi * 4 + 0] = fb4[0]; fb[buf][bi * 4 + 1] = fb4[1];\n\
                         fb[buf][bi * 4 + 2] = fb4[2]; fb[buf][bi * 4 + 3] = fb4[3];\n\
                     }}\n\
                 }};\n\
                 auto run_mma = [&](int buf) {{\n\
                     #pragma unroll\n\
                     for (int mi = 0; mi < kSubM; ++mi) {{\n\
                         #pragma unroll\n\
                         for (int nj = 0; nj < kSubN; ++nj) {{\n\
                             const int ni = (mi & 1) ? (kSubN - 1 - nj) : nj;\n\
                             siphon_dsl::mma_int8_m8n8k16(acc[mi][ni], fa[buf][mi], fb[buf][ni]);\n\
                         }}\n\
                     }}\n\
                 }};\n\
                 load_frags(0, 0, 0);\n\
                 for (int kt = 0; kt < num_k_tiles; ++kt) {{\n\
                     const int cur = kt & 1;\n\
                     const int nxt = cur ^ 1;\n\
                     uint4 ra[kVecsPT], rb[kVecsPT];\n\
                     load_frags(1, cur, 1);\n\
                     if (kt + 1 < num_k_tiles) {{\n\
                         const size_t off = static_cast<size_t>(kt + 1) * kTileK;\n\
                         #pragma unroll\n\
                         for (int i = 0; i < kVecsPT; ++i) {{\n\
                             ra[i] = *reinterpret_cast<const uint4*>(ga[i] + off);\n\
                             rb[i] = *reinterpret_cast<const uint4*>(gb[i] + off);\n\
                         }}\n\
                     }}\n\
                     run_mma(0);\n\
                     load_frags(0, cur, 2);\n\
                     run_mma(1);\n\
                     load_frags(1, cur, 3);\n\
                     run_mma(0);\n\
                     if (kt + 1 < num_k_tiles) {{\n\
                         #pragma unroll\n\
                         for (int i = 0; i < kVecsPT; ++i) {{\n\
                             *reinterpret_cast<uint4*>(&smem_a[nxt][s_off[i]]) = ra[i];\n\
                             *reinterpret_cast<uint4*>(&smem_b[nxt][s_off[i]]) = rb[i];\n\
                         }}\n\
                         __syncthreads();\n\
                         load_frags(0, nxt, 0);\n\
                     }}\n\
                     run_mma(1);\n\
                 }}\n\
             }} else {{\n\
                 const int l_row = lane >> 2;\n\
                 const int l_w = (lane & 3) * 4;\n\
                 for (int kt = 0; kt < num_k_tiles; ++kt) {{\n\
                     const int k0 = kt * kTileK;\n\
                     for (int idx = tid; idx < kTileM * kTileK; idx += {block_threads}) {{\n\
                         const int r = idx / kTileK;\n\
                         const int c = idx % kTileK;\n\
                         const int sc = (c >> 4) ^ (r & 3);\n\
                         smem_a[0][(r * 4 + sc) * 16 + (c & 15)] = (tile_m0 + r < M && k0 + c < K) ? static_cast<uint8_t>(a[static_cast<size_t>(tile_m0 + r) * K + (k0 + c)]) : 0u;\n\
                     }}\n\
                     for (int idx = tid; idx < kTileN * kTileK; idx += {block_threads}) {{\n\
                         const int r = idx / kTileK;\n\
                         const int c = idx % kTileK;\n\
                         const int sc = (c >> 4) ^ (r & 3);\n\
                         smem_b[0][(r * 4 + sc) * 16 + (c & 15)] = (tile_n0 + r < N && k0 + c < K) ? static_cast<uint8_t>(b[static_cast<size_t>(tile_n0 + r) * K + (k0 + c)]) : 0u;\n\
                     }}\n\
                     __syncthreads();\n\
                     #pragma unroll\n\
                     for (int ks = 0; ks < 4; ++ks) {{\n\
                         uint32_t fa[kSubM];\n\
                         uint32_t fb[kSubN];\n\
                         #pragma unroll\n\
                         for (int mi = 0; mi < kSubM; ++mi) {{\n\
                             const int ar = warp_m0 + mi * 8 + l_row;\n\
                             fa[mi] = *reinterpret_cast<const uint32_t*>(&smem_a[0][(ar * 4 + (ks ^ (ar & 3))) * 16 + l_w]);\n\
                         }}\n\
                         #pragma unroll\n\
                         for (int ni = 0; ni < kSubN; ++ni) {{\n\
                             const int br = warp_n0 + ni * 8 + l_row;\n\
                             fb[ni] = *reinterpret_cast<const uint32_t*>(&smem_b[0][(br * 4 + (ks ^ (br & 3))) * 16 + l_w]);\n\
                         }}\n\
                         #pragma unroll\n\
                         for (int mi = 0; mi < kSubM; ++mi) {{\n\
                             #pragma unroll\n\
                             for (int ni = 0; ni < kSubN; ++ni) {{\n\
                                 siphon_dsl::mma_int8_m8n8k16(acc[mi][ni], fa[mi], fb[ni]);\n\
                             }}\n\
                         }}\n\
                     }}\n\
                     __syncthreads();\n\
                 }}\n\
             }}\n\
             #pragma unroll\n\
             for (int mi = 0; mi < kSubM; ++mi) {{\n\
                 const int r = tile_m0 + warp_m0 + mi * 8 + (lane >> 2);\n\
                 if (r < M) {{\n\
                     const float sa = {sa_expr};\n\
                     #pragma unroll\n\
                     for (int ni = 0; ni < kSubN; ++ni) {{\n\
                         const int c0 = tile_n0 + warp_n0 + ni * 8 + (lane & 3) * 2;\n\
                         if (c0 < N) {{\n\
                             const float sb0 = {sb0_expr};\n\
                             siphon_dsl::store_elem(out, static_cast<size_t>(r) * N + c0, static_cast<float>(acc[mi][ni][0]) * sa * sb0);\n\
                         }}\n\
                         if (c0 + 1 < N) {{\n\
                             const float sb1 = {sb1_expr};\n\
                             siphon_dsl::store_elem(out, static_cast<size_t>(r) * N + c0 + 1, static_cast<float>(acc[mi][ni][1]) * sa * sb1);\n\
                         }}\n\
                     }}\n\
                 }}\n\
             }}\n}}",
            sa_expr = if scaled_ab {
                "(scale_a != nullptr) ? scale_a[r] : 1.0f"
            } else {
                "1.0f"
            },
            sb0_expr = if scaled_ab {
                "(scale_b != nullptr) ? __ldg(&scale_b[c0]) : 1.0f"
            } else {
                "1.0f"
            },
            sb1_expr = if scaled_ab {
                "(scale_b != nullptr) ? __ldg(&scale_b[c0 + 1]) : 1.0f"
            } else {
                "1.0f"
            },
        );
    } else {
        let mma_call = if use_f16_accum {
            "siphon_dsl::mma_f16_m16n8k8_f16"
        } else {
            "siphon_dsl::mma_f16_m16n8k8_f32"
        };
        let acc_decl = if use_f16_accum {
            "uint32_t acc[kSubM][kSubN][2];\n\
             #pragma unroll\n\
             for (int mi = 0; mi < kSubM; ++mi) {\n\
                 #pragma unroll\n\
                 for (int ni = 0; ni < kSubN; ++ni) {\n\
                     acc[mi][ni][0] = 0u; acc[mi][ni][1] = 0u;\n\
                 }\n\
             }"
        } else {
            "float acc[kSubM][kSubN][4];\n\
             #pragma unroll\n\
             for (int mi = 0; mi < kSubM; ++mi) {\n\
                 #pragma unroll\n\
                 for (int ni = 0; ni < kSubN; ++ni) {\n\
                     acc[mi][ni][0] = 0.0f; acc[mi][ni][1] = 0.0f; acc[mi][ni][2] = 0.0f; acc[mi][ni][3] = 0.0f;\n\
                 }\n\
             }"
        };
        let _ = writeln!(
            out,
            "    __shared__ alignas(128) uint16_t smem_a[2][kTileM * kTileK];\n\
             __shared__ alignas(128) uint16_t smem_b[2][kTileN * kTileK];\n\
             constexpr int kSubM = 2;\n\
             constexpr int kSubN = {warp_n_tiles};\n\
             constexpr int kBLdm = {b_ldm_count};\n\
             constexpr int kActiveWarps = {active_warps};\n\
             {acc_decl}\n\
             const bool full_tile = (tile_m0 + kTileM <= M) && (tile_n0 + kTileN <= N) && ((K & 31) == 0);\n\
             if (full_tile && num_k_tiles > 0) {{\n\
                 int s_off[kVecsPT];\n\
                 const uint16_t* ga[kVecsPT];\n\
                 const uint16_t* gb[kVecsPT];\n\
                 #pragma unroll\n\
                 for (int i = 0; i < kVecsPT; ++i) {{\n\
                     const int v = tid + i * {block_threads};\n\
                     const int r = v >> 2;\n\
                     const int c8 = v & 3;\n\
                     s_off[i] = (r * 4 + (c8 ^ (r & 3))) * 8;\n\
                     ga[i] = reinterpret_cast<const uint16_t*>(a) + static_cast<size_t>(tile_m0 + r) * K + c8 * 8;\n\
                     gb[i] = reinterpret_cast<const uint16_t*>(b) + static_cast<size_t>(tile_n0 + r) * K + c8 * 8;\n\
                     *reinterpret_cast<uint4*>(&smem_a[0][s_off[i]]) = *reinterpret_cast<const uint4*>(ga[i]);\n\
                     *reinterpret_cast<uint4*>(&smem_b[0][s_off[i]]) = *reinterpret_cast<const uint4*>(gb[i]);\n\
                 }}\n\
                 __syncthreads();\n\
                 const int a_lane = lane & 15;\n\
                 const uint32_t smem_a_base = siphon_dsl::smem_addr(&smem_a[0][0]);\n\
                 const uint32_t smem_b_base = siphon_dsl::smem_addr(&smem_b[0][0]);\n\
                 uint32_t a_ld_base[kSubM];\n\
                 #pragma unroll\n\
                 for (int mi = 0; mi < kSubM; ++mi) {{\n\
                     const int ar = warp_m0 + mi * 16 + a_lane;\n\
                     a_ld_base[mi] = smem_a_base + static_cast<uint32_t>((ar * 4 + (ar & 3)) * 16);\n\
                 }}\n\
                 uint32_t b_ld_base[kBLdm];\n\
                 #pragma unroll\n\
                 for (int bi = 0; bi < kBLdm; ++bi) {{\n\
                     const int br = warp_n0 + bi * 32 + lane;\n\
                     b_ld_base[bi] = smem_b_base + static_cast<uint32_t>((br * 4 + (br & 3)) * 16);\n\
                 }}\n\
                 uint32_t fa[2][kSubM][2];\n\
                 uint32_t fb[2][kSubN];\n\
                 auto load_frags = [&](int buf, int stage, int ks) {{\n\
                     const uint32_t a_stg = static_cast<uint32_t>(stage * (kTileM * kTileK * 2));\n\
                     const uint32_t b_stg = static_cast<uint32_t>(stage * (kTileN * kTileK * 2));\n\
                     const uint32_t k_xor = static_cast<uint32_t>(ks * 16);\n\
                     #pragma unroll\n\
                     for (int mi = 0; mi < kSubM; ++mi) {{\n\
                         siphon_dsl::ldmatrix_x2_smem(fa[buf][mi], (a_ld_base[mi] + a_stg) ^ k_xor);\n\
                     }}\n\
                     #pragma unroll\n\
                     for (int bi = 0; bi < kBLdm; ++bi) {{\n\
                         uint32_t fb4[4];\n\
                         siphon_dsl::ldmatrix_x4_smem(fb4, (b_ld_base[bi] + b_stg) ^ k_xor);\n\
                         fb[buf][bi * 4 + 0] = fb4[0]; fb[buf][bi * 4 + 1] = fb4[1];\n\
                         fb[buf][bi * 4 + 2] = fb4[2]; fb[buf][bi * 4 + 3] = fb4[3];\n\
                     }}\n\
                 }};\n\
                 auto run_mma = [&](int buf) {{\n\
                     #pragma unroll\n\
                     for (int mi = 0; mi < kSubM; ++mi) {{\n\
                         #pragma unroll\n\
                         for (int nj = 0; nj < kSubN; ++nj) {{\n\
                             const int ni = (mi & 1) ? (kSubN - 1 - nj) : nj;\n\
                             {mma_call}(acc[mi][ni], fa[buf][mi][0], fa[buf][mi][1], fb[buf][ni]);\n\
                         }}\n\
                     }}\n\
                 }};\n\
                 load_frags(0, 0, 0);\n\
                 for (int kt = 0; kt < num_k_tiles; ++kt) {{\n\
                     const int cur = kt & 1;\n\
                     const int nxt = cur ^ 1;\n\
                     uint4 ra[kVecsPT], rb[kVecsPT];\n\
                     load_frags(1, cur, 1);\n\
                     if (kt + 1 < num_k_tiles) {{\n\
                         const size_t off = static_cast<size_t>(kt + 1) * kTileK;\n\
                         #pragma unroll\n\
                         for (int i = 0; i < kVecsPT; ++i) {{\n\
                             ra[i] = *reinterpret_cast<const uint4*>(ga[i] + off);\n\
                             rb[i] = *reinterpret_cast<const uint4*>(gb[i] + off);\n\
                         }}\n\
                     }}\n\
                     run_mma(0);\n\
                     load_frags(0, cur, 2);\n\
                     run_mma(1);\n\
                     load_frags(1, cur, 3);\n\
                     run_mma(0);\n\
                     if (kt + 1 < num_k_tiles) {{\n\
                         #pragma unroll\n\
                         for (int i = 0; i < kVecsPT; ++i) {{\n\
                             *reinterpret_cast<uint4*>(&smem_a[nxt][s_off[i]]) = ra[i];\n\
                             *reinterpret_cast<uint4*>(&smem_b[nxt][s_off[i]]) = rb[i];\n\
                         }}\n\
                         __syncthreads();\n\
                         load_frags(0, nxt, 0);\n\
                     }}\n\
                     run_mma(1);\n\
                 }}\n\
             }} else {{\n\
                 const int a_lane = lane & 15;\n\
                 for (int kt = 0; kt < num_k_tiles; ++kt) {{\n\
                     const int k0 = kt * kTileK;\n\
                     for (int idx = tid; idx < kTileM * kTileK; idx += {block_threads}) {{\n\
                         const int r = idx / kTileK;\n\
                         const int c = idx % kTileK;\n\
                         const int sc = (c >> 3) ^ (r & 3);\n\
                         smem_a[0][(r * 4 + sc) * 8 + (c & 7)] = (tile_m0 + r < M && k0 + c < K) ? reinterpret_cast<const uint16_t*>(a)[static_cast<size_t>(tile_m0 + r) * K + (k0 + c)] : 0u;\n\
                     }}\n\
                     for (int idx = tid; idx < kTileN * kTileK; idx += {block_threads}) {{\n\
                         const int r = idx / kTileK;\n\
                         const int c = idx % kTileK;\n\
                         const int sc = (c >> 3) ^ (r & 3);\n\
                         smem_b[0][(r * 4 + sc) * 8 + (c & 7)] = (tile_n0 + r < N && k0 + c < K) ? reinterpret_cast<const uint16_t*>(b)[static_cast<size_t>(tile_n0 + r) * K + (k0 + c)] : 0u;\n\
                     }}\n\
                     __syncthreads();\n\
                     #pragma unroll\n\
                     for (int ks = 0; ks < 4; ++ks) {{\n\
                         uint32_t fa[kSubM][2];\n\
                         uint32_t fb[kSubN];\n\
                         #pragma unroll\n\
                         for (int mi = 0; mi < kSubM; ++mi) {{\n\
                             const int ar = warp_m0 + mi * 16 + a_lane;\n\
                             siphon_dsl::ldmatrix_x2(fa[mi], &smem_a[0][(ar * 4 + (ks ^ (ar & 3))) * 8]);\n\
                         }}\n\
                         #pragma unroll\n\
                         for (int bi = 0; bi < kBLdm; ++bi) {{\n\
                             uint32_t fb4[4];\n\
                             const int br = warp_n0 + bi * 32 + lane;\n\
                             siphon_dsl::ldmatrix_x4(fb4, &smem_b[0][(br * 4 + (ks ^ (br & 3))) * 8]);\n\
                             fb[bi * 4 + 0] = fb4[0]; fb[bi * 4 + 1] = fb4[1];\n\
                             fb[bi * 4 + 2] = fb4[2]; fb[bi * 4 + 3] = fb4[3];\n\
                         }}\n\
                         #pragma unroll\n\
                         for (int mi = 0; mi < kSubM; ++mi) {{\n\
                             #pragma unroll\n\
                             for (int ni = 0; ni < kSubN; ++ni) {{\n\
                                 {mma_call}(acc[mi][ni], fa[mi][0], fa[mi][1], fb[ni]);\n\
                             }}\n\
                         }}\n\
                     }}\n\
                     __syncthreads();\n\
                 }}\n\
             }}"
        );
        if use_f16_accum {
            emit_cuda_gemm_epilogue_store_f16_accum(out, effective_out_enc, false, true);
        } else {
            emit_cuda_gemm_epilogue_store_layout(
                out,
                effective_out_enc,
                false,
                false,
                false,
                false,
                true,
                program,
                req,
            );
        }
    }
    [grid_x, grid_y, grid_z]
}

/// Emits a Hopper `sm_90a` warpgroup-asynchronous (`wgmma.mma_async`) Tensor Core GEMM
/// (`C = A @ B^T`) for BF16, F16, and FP8 E4M3 using 128B-swizzled 4-stage `cp.async` SMEM
/// (2 warpgroups = 256 threads, `128 x 128` CTA tile, `m64n128k16` / `m64n128k32`).
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Emits Hopper sm_90a WGMMA m64n128k16/k32 Tensor Core GEMM with 4-stage 128B-swizzled SMEM."
)]
fn emit_tiled_gemm_wgmma_sm90(
    out: &mut String,
    sym: &str,
    m: usize,
    n: usize,
    k: usize,
    weight_enc: QuantEncoding,
    out_enc: QuantEncoding,
    program: &KernelProgram,
    pdl_enabled: bool,
    req: EpilogueRequirements,
) -> [u32; 3] {
    let sched = &program.schedule;
    let is_fp8 = weight_enc == QuantEncoding::Fp8E4m3;
    let is_i8 = weight_enc == QuantEncoding::Int8;
    let is_8bit = is_fp8 || is_i8;
    let is_half = weight_enc == QuantEncoding::F16;
    let effective_out_enc = req.quantize_out.unwrap_or(out_enc);
    let out_ty = effective_out_enc.cuda_storage_type();

    let tm: u32 = 128;
    let tn: u32 = if sched.tile_n >= 256 { 256 } else { 128 };
    let tk: u32 = if is_8bit { 128 } else { 64 };
    let stages: u32 = sched.stages.clamp(3, 4);
    let block_threads: u32 = 256;
    let grid_x = (n as u32).div_ceil(tn);
    let grid_y = (m as u32).div_ceil(tm);
    let grid_z = sched.split_k;

    let in_ty = if is_i8 {
        "int8_t"
    } else if is_fp8 {
        "uint8_t"
    } else if is_half {
        "__half"
    } else {
        "__nv_bfloat16"
    };
    let elem_bytes: u32 = if is_8bit { 1 } else { 2 };
    let wgmma_inst = match (is_i8, is_fp8, is_half, tn) {
        (true, _, _, 256) => "wgmma.mma_async.sync.aligned.m64n256k32.s32.s8.s8",
        (true, _, _, _) => "wgmma.mma_async.sync.aligned.m64n128k32.s32.s8.s8",
        (false, true, _, 256) => "wgmma.mma_async.sync.aligned.m64n256k32.f32.e4m3.e4m3",
        (false, true, _, _) => "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3",
        (false, false, true, 256) => "wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16",
        (false, false, true, _) => "wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16",
        (false, false, false, 256) => "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16",
        (false, false, false, _) => "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16",
    };
    let wgmma_imms = if is_i8 {
        "1"
    } else if is_fp8 {
        "1, 1, 1"
    } else {
        "1, 1, 1, 0, 0"
    };
    let acc_ty = if is_i8 { "int32_t" } else { "float" };
    let acc_zero = if is_i8 { "0" } else { "0.0f" };
    let acc_constraint = if is_i8 { "\"+r\"" } else { "\"+f\"" };
    let num_acc: usize = (tn as usize) / 2;
    let b_vecs_pt: u32 = (tn * 8) / block_threads;
    let n_groups: u32 = tn / 8;

    let mut d_ops = String::new();
    let mut d_binds = String::new();
    for i in 0..num_acc {
        if i > 0 {
            d_ops.push_str(", ");
            d_binds.push_str(", ");
        }
        let _ = write!(d_ops, "%{i}");
        let _ = write!(d_binds, "{acc_constraint}(d[{i}])");
    }
    let lhs_desc_op = num_acc;
    let rhs_desc_op = num_acc + 1;

    let params = [
        ptr_param(in_ty, "a", ArgRole::ActivationIn, true, pdl_enabled),
        ptr_param(in_ty, "b", ArgRole::ReadOnlyWeight, true, pdl_enabled),
        ptr_param(out_ty, "out", ArgRole::Output, false, pdl_enabled),
        "int M".to_owned(),
        "int N".to_owned(),
        "int K".to_owned(),
        "int pdl_active".to_owned(),
    ];

    let _ = writeln!(
        out,
        "\nextern \"C\" __global__ __launch_bounds__({block_threads}, 1)\nvoid {sym}(\n    {}\n) {{",
        params.join(",\n    ")
    );
    let _ = writeln!(
        out,
        "    constexpr int kTileM = {tm};\n\
         constexpr int kTileN = {tn};\n\
         constexpr int kTileK = {tk};\n\
         constexpr int kRowBytes = 128;\n\
         constexpr int kStages = {stages};\n\
         constexpr int kStageBytesA = kTileM * kRowBytes;\n\
         constexpr int kStageBytesB = kTileN * kRowBytes;\n\
         constexpr int kDefaultM = {m};\n\
         constexpr int kDefaultN = {n};\n\
         constexpr int kDefaultK = {k};\n\
         (void)kDefaultM; (void)kDefaultN; (void)kDefaultK;\n\
         const int linear_cta = static_cast<int>(blockIdx.y) * static_cast<int>(gridDim.x) + static_cast<int>(blockIdx.x);\n\
         constexpr int kGroupM = 8;\n\
         const int group_ctas = kGroupM * static_cast<int>(gridDim.x);\n\
         const int group_id = linear_cta / group_ctas;\n\
         const int first_m = group_id * kGroupM;\n\
         const int rem_m = static_cast<int>(gridDim.y) - first_m;\n\
         const int group_m = (rem_m < kGroupM) ? rem_m : kGroupM;\n\
         const int tile_m0 = (first_m + (linear_cta % group_m)) * kTileM;\n\
         const int tile_n0 = ((linear_cta % group_ctas) / group_m) * kTileN;\n\
         const int tid = static_cast<int>(threadIdx.x);\n\
         const int warp = tid >> 5;\n\
         const int wg = warp >> 2;\n\
         const int wg_warp = warp & 3;\n\
         const int lane = tid & 31;\n\
         extern __shared__ __align__(128) uint8_t dyn_smem[];\n\
         const uint32_t smem_a_base = siphon_dsl::smem_addr(dyn_smem);\n\
         const uint32_t smem_b_base = smem_a_base + static_cast<uint32_t>(kStages * kStageBytesA);"
    );
    if pdl_enabled {
        let _ = writeln!(out, "    if (pdl_active) {{ siphon_dsl::pdl_wait(); }}");
    } else {
        let _ = writeln!(out, "    (void)pdl_active;");
    }
    let _ = writeln!(
        out,
        "    {acc_ty} d[{num_acc}];\n\
         #pragma unroll\n\
         for (int i = 0; i < {num_acc}; ++i) d[i] = {acc_zero};\n\
         const int num_k_tiles = (K + kTileK - 1) / kTileK;\n\
         const size_t k_row_stride_bytes = static_cast<size_t>(K) * {elem_bytes}u;\n\
         const size_t row32_stride = k_row_stride_bytes * 32u;\n\
         const int r0_ld = tid >> 3;\n\
         const int c16_ld = tid & 7;\n\
         const uint32_t off0_ld = static_cast<uint32_t>((r0_ld * 8 + (c16_ld ^ (r0_ld & 7))) * 16);\n\
         const uint8_t* const a_base_ld = reinterpret_cast<const uint8_t*>(a) + static_cast<size_t>(tile_m0 + r0_ld) * k_row_stride_bytes + c16_ld * 16;\n\
         const uint8_t* const b_base_ld = reinterpret_cast<const uint8_t*>(b) + static_cast<size_t>(tile_n0 + r0_ld) * k_row_stride_bytes + c16_ld * 16;\n\
         const bool full_tile = (tile_m0 + kTileM <= M) && (tile_n0 + kTileN <= N) && ((K % kTileK) == 0);\n\
         auto issue_stage = [&](int stage, int kt) {{\n\
             const uint32_t sa_stg = smem_a_base + static_cast<uint32_t>(stage * kStageBytesA) + off0_ld;\n\
             const uint32_t sb_stg = smem_b_base + static_cast<uint32_t>(stage * kStageBytesB) + off0_ld;\n\
             const size_t k_byte_off = static_cast<size_t>(kt) * kRowBytes;\n\
             if (full_tile) {{\n\
                 const uint8_t* ap = a_base_ld + k_byte_off;\n\
                 const uint8_t* bp = b_base_ld + k_byte_off;\n\
                 #pragma unroll\n\
                 for (int i = 0; i < 4; ++i) {{\n\
                     siphon_dsl::cp_async16_cg_smem(sa_stg + static_cast<uint32_t>(i * 4096), ap + i * row32_stride);\n\
                 }}\n\
                 #pragma unroll\n\
                 for (int i = 0; i < {b_vecs_pt}; ++i) {{\n\
                     siphon_dsl::cp_async16_cg_smem(sb_stg + static_cast<uint32_t>(i * 4096), bp + i * row32_stride);\n\
                 }}\n\
             }} else {{\n\
                 const int k0 = kt * kTileK;\n\
                 const int c_elem = c16_ld * (16 / {elem_bytes});\n\
                 #pragma unroll\n\
                 for (int i = 0; i < 4; ++i) {{\n\
                     const int r = r0_ld + i * 32;\n\
                     const uint32_t off = off0_ld + static_cast<uint32_t>(i * 4096);\n\
                     if (tile_m0 + r < M && k0 + c_elem + (16 / {elem_bytes}) <= K) {{\n\
                         siphon_dsl::cp_async16_cg_smem(smem_a_base + static_cast<uint32_t>(stage * kStageBytesA) + off, reinterpret_cast<const uint8_t*>(a) + static_cast<size_t>(tile_m0 + r) * k_row_stride_bytes + k_byte_off + c16_ld * 16);\n\
                     }} else {{\n\
                         uint8_t* dst = dyn_smem + static_cast<size_t>(stage) * kStageBytesA + off;\n\
                         for (int b_i = 0; b_i < 16; ++b_i) {{\n\
                             const int ge = k0 * {elem_bytes} + c16_ld * 16 + b_i;\n\
                             dst[b_i] = (tile_m0 + r < M && ge < K * {elem_bytes}) ? reinterpret_cast<const uint8_t*>(a)[static_cast<size_t>(tile_m0 + r) * k_row_stride_bytes + ge] : 0u;\n\
                         }}\n\
                     }}\n\
                 }}\n\
                 #pragma unroll\n\
                 for (int i = 0; i < {b_vecs_pt}; ++i) {{\n\
                     const int r = r0_ld + i * 32;\n\
                     const uint32_t off = off0_ld + static_cast<uint32_t>(i * 4096);\n\
                     if (tile_n0 + r < N && k0 + c_elem + (16 / {elem_bytes}) <= K) {{\n\
                         siphon_dsl::cp_async16_cg_smem(smem_b_base + static_cast<uint32_t>(stage * kStageBytesB) + off, reinterpret_cast<const uint8_t*>(b) + static_cast<size_t>(tile_n0 + r) * k_row_stride_bytes + k_byte_off + c16_ld * 16);\n\
                     }} else {{\n\
                         uint8_t* dst = dyn_smem + static_cast<size_t>(kStages) * kStageBytesA + static_cast<size_t>(stage) * kStageBytesB + off;\n\
                         for (int b_i = 0; b_i < 16; ++b_i) {{\n\
                             const int ge = k0 * {elem_bytes} + c16_ld * 16 + b_i;\n\
                             dst[b_i] = (tile_n0 + r < N && ge < K * {elem_bytes}) ? reinterpret_cast<const uint8_t*>(b)[static_cast<size_t>(tile_n0 + r) * k_row_stride_bytes + ge] : 0u;\n\
                         }}\n\
                     }}\n\
                 }}\n\
             }}\n\
             siphon_dsl::cp_async_commit();\n\
         }};\n\
         constexpr int kPreload = 2;\n\
         const int preload = (num_k_tiles < kPreload) ? num_k_tiles : kPreload;\n\
         for (int p = 0; p < preload; ++p) {{\n\
             issue_stage(p, p);\n\
         }}\n\
         for (int kt = 0; kt < num_k_tiles; ++kt) {{\n\
             const int stage = kt % kStages;\n\
             if (kt + kPreload < num_k_tiles) {{\n\
                 siphon_dsl::cp_async_wait<1>();\n\
             }} else {{\n\
                 siphon_dsl::cp_async_wait<0>();\n\
             }}\n\
             __syncthreads();\n\
             if (kt + kPreload < num_k_tiles) {{\n\
                 issue_stage((kt + kPreload) % kStages, kt + kPreload);\n\
             }}\n\
             const uint32_t a_wg_smem = smem_a_base + static_cast<uint32_t>(stage * kStageBytesA + wg * (64 * kRowBytes));\n\
             const uint32_t b_smem = smem_b_base + static_cast<uint32_t>(stage * kStageBytesB);\n\
             const uint64_t desc_a0 = siphon_dsl::make_wgmma_desc_sw128(a_wg_smem, 1024u);\n\
             const uint64_t desc_b0 = siphon_dsl::make_wgmma_desc_sw128(b_smem, 1024u);\n\
             siphon_dsl::wgmma_fence();\n\
         #if SIPHON_HAS_WGMMA\n\
             #pragma unroll\n\
             for (int ks = 0; ks < 4; ++ks) {{\n\
                 const uint64_t da = desc_a0 + static_cast<uint64_t>(ks * 2);\n\
                 const uint64_t db = desc_b0 + static_cast<uint64_t>(ks * 2);\n\
                 asm volatile(\n\
                     \"{wgmma_inst} {{{d_ops}}}, %{lhs_desc_op}, %{rhs_desc_op}, {wgmma_imms};\\n\"\n\
                     : {d_binds}\n\
                     : \"l\"(da), \"l\"(db));\n\
             }}\n\
         #else\n\
             (void)desc_a0; (void)desc_b0;\n\
         #endif\n\
             siphon_dsl::wgmma_commit_group();\n\
             siphon_dsl::wgmma_wait_group<1>();\n\
         }}\n\
         siphon_dsl::wgmma_wait_group<0>();\n\
         const int r0 = tile_m0 + wg * 64 + wg_warp * 16 + (lane >> 2);\n\
         const int r1 = r0 + 8;\n\
         #pragma unroll\n\
         for (int ni = 0; ni < {n_groups}; ++ni) {{\n\
             const int c0 = tile_n0 + ni * 8 + (lane & 3) * 2;\n\
             if (r0 < M && c0 < N) siphon_dsl::store_elem(out, static_cast<size_t>(r0) * N + c0, static_cast<float>(d[ni * 4 + 0]));\n\
             if (r0 < M && c0 + 1 < N) siphon_dsl::store_elem(out, static_cast<size_t>(r0) * N + c0 + 1, static_cast<float>(d[ni * 4 + 1]));\n\
             if (r1 < M && c0 < N) siphon_dsl::store_elem(out, static_cast<size_t>(r1) * N + c0, static_cast<float>(d[ni * 4 + 2]));\n\
             if (r1 < M && c0 + 1 < N) siphon_dsl::store_elem(out, static_cast<size_t>(r1) * N + c0 + 1, static_cast<float>(d[ni * 4 + 3]));\n\
         }}\n}}"
    );
    [grid_x, grid_y, grid_z]
}

/// Emits a 1x32 OCP MXFP8 block-scaled Tensor Core GEMM (`C (+)= A @ B^T`) using native
/// Blackwell `sm_120a` `mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32`
/// with exact Ada `sm_89` FP8 Tensor Core fallback.
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Emits Blackwell mxf8f6f4 block-scaled m16n8k32 Tensor Core GEMM with Ada sm_89 fallback."
)]
fn emit_tiled_gemm_mxf8(
    out: &mut String,
    sym: &str,
    m: usize,
    n: usize,
    k: usize,
    out_enc: QuantEncoding,
    accumulate: bool,
    program: &KernelProgram,
    is_sm89: bool,
    pdl_enabled: bool,
    req: EpilogueRequirements,
) -> [u32; 3] {
    let sched = &program.schedule;
    let tm = (sched.tile_m.clamp(16, 128) / 16) * 16;
    let tn = (sched.tile_n.clamp(16, 128) / 8) * 8;
    let tk: u32 = if sched.tile_k >= 128 { 128 } else { 64 };
    let num_warps = (sched.block_threads / 32).max(1);
    let (warp_rows, warp_cols) = pick_cuda_warp_grid(tm / 16, tn / 8, num_warps);
    let sub_m = (tm / 16) / warp_rows;
    let sub_n = (tn / 8) / warp_cols;
    let active_warps = warp_rows * warp_cols;
    let k_scales_tile = tk / 32;
    let chunks_k = tk / 16;
    let swizzle_k = swizzle_expr_for_chunks(chunks_k);
    let k_steps = tk / 32;
    let effective_out_enc = req.quantize_out.unwrap_or(out_enc);
    let out_ty = effective_out_enc.cuda_storage_type();
    let grid_x = (n as u32).div_ceil(tn);
    let grid_y = (m as u32).div_ceil(tm);
    let accum_lit = if accumulate { "true" } else { "false" };

    let params = vec![
        ptr_param("uint8_t", "a", ArgRole::ActivationIn, true, pdl_enabled),
        ptr_param(
            "uint8_t",
            "a_scales",
            ArgRole::ActivationIn,
            true,
            pdl_enabled,
        ),
        ptr_param("uint8_t", "b", ArgRole::ReadOnlyWeight, true, pdl_enabled),
        ptr_param(
            "uint8_t",
            "b_scales",
            ArgRole::ReadOnlyWeight,
            true,
            pdl_enabled,
        ),
        ptr_param(out_ty, "c", ArgRole::Output, false, pdl_enabled),
        "int M".to_owned(),
        "int N".to_owned(),
        "int K".to_owned(),
        "int pdl_active".to_owned(),
    ];

    let c_load = cuda_to_f32(effective_out_enc, "c[out_idx]");
    let c_store = cuda_from_f32(effective_out_enc, "val");

    let _ = writeln!(
        out,
        "\n// 1x32 OCP MXFP8 Block-Scaled Tiled GEMM (C (+)= A @ B^T, Tm={tm}, Tn={tn}, Tk={tk}).\n\
         // Native Blackwell sm_120a kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32 + exact sm_89 fallback.\n\
         // Dispatch grid: [ceil(N / {tn}), ceil(M / {tm}), 1], block: [{}, 1, 1].\n\
         extern \"C\" __global__ {}{}\n\
         void {sym}(\n    {}\n) {{\n\
             constexpr int kTileM = {tm};\n\
             constexpr int kTileN = {tn};\n\
             constexpr int kTileK = {tk};\n\
             constexpr int kTileKScales = {k_scales_tile};\n\
             constexpr int kChunksK = {chunks_k};\n\
             constexpr int kKSteps = {k_steps};\n\
             constexpr int kWmGrid = {warp_rows};\n\
             constexpr int kWnGrid = {warp_cols};\n\
             constexpr int kSubM = {sub_m};\n\
             constexpr int kSubN = {sub_n};\n\
             constexpr int kActiveWarps = {active_warps};\n\
             constexpr bool kAccumulate = {accum_lit};\n\
             (void)sizeof(int[{m}]); (void)sizeof(int[{n}]); (void)sizeof(int[{k}]); (void)kWmGrid;\n\
             const int tile_n0 = static_cast<int>(blockIdx.x) * kTileN;\n\
             const int tile_m0 = static_cast<int>(blockIdx.y) * kTileM;\n\
             const int tid = static_cast<int>(threadIdx.x);\n\
             const int warp = tid >> 5;\n\
             const int lane = tid & 31;\n\
             const int k_scales = K >> 5;\n\
             auto swizzle_k = [](int r, int c8) -> int {{ return {swizzle_k}; }};\n\
             __shared__ alignas(128) uint8_t smem_a[kTileM * kTileK];\n\
             __shared__ alignas(128) uint8_t smem_b[kTileN * kTileK];\n\
             __shared__ alignas(16) uint8_t smem_sa[kTileM * kTileKScales];\n\
             __shared__ alignas(16) uint8_t smem_sb[kTileN * kTileKScales];",
        sched.block_threads,
        cluster_attr(sched, is_sm89),
        launch_bounds_attr(sched),
        params.join(",\n    ")
    );
    if pdl_enabled {
        let _ = writeln!(out, "    if (pdl_active) {{ siphon_dsl::pdl_wait(); }}");
    } else {
        let _ = writeln!(out, "    (void)pdl_active;");
    }
    let _ = writeln!(
        out,
        "    const uint32_t smem_a_base = siphon_dsl::smem_addr(smem_a);\n\
             const uint32_t smem_b_base = siphon_dsl::smem_addr(smem_b);\n\
             float acc[kSubM][kSubN][4];\n\
             #pragma unroll\n\
             for (int mi = 0; mi < kSubM; ++mi) {{\n\
                 #pragma unroll\n\
                 for (int ni = 0; ni < kSubN; ++ni) {{\n\
                     acc[mi][ni][0] = 0.0f; acc[mi][ni][1] = 0.0f; acc[mi][ni][2] = 0.0f; acc[mi][ni][3] = 0.0f;\n\
                 }}\n\
             }}\n\
             const int warp_m0 = (warp / kWnGrid) * (kSubM * 16);\n\
             const int warp_n0 = (warp % kWnGrid) * (kSubN * 8);\n\
             const int a_lane_row = lane & 15;\n\
             const int a_lane_c8 = lane >> 4;\n\
             const int b_lane_row = lane & 7;\n\
             const int b_lane_c8 = (lane >> 3) & 1;\n\
             const int a_sc_lane_row = (lane >> 2) + ((lane & 1) * 8);\n\
             const int b_sc_lane_row = lane >> 2;\n\
             for (int k0 = 0; k0 < K; k0 += kTileK) {{\n\
                 for (int v = tid; v < (kTileM * kTileK) / 16; v += static_cast<int>(blockDim.x)) {{\n\
                     const int r = v / kChunksK;\n\
                     const int c8 = v % kChunksK;\n\
                     const int sc8 = swizzle_k(r, c8);\n\
                     const int gm = tile_m0 + r;\n\
                     const int gk = k0 + c8 * 16;\n\
                     if (gm < M && gk + 16 <= K) {{\n\
                         siphon_dsl::cp_async16_cg_smem(smem_a_base + static_cast<uint32_t>((r * kChunksK + sc8) * 16), a + static_cast<size_t>(gm) * K + gk);\n\
                     }} else {{\n\
                         *reinterpret_cast<uint4*>(&smem_a[(r * kChunksK + sc8) * 16]) = make_uint4(0, 0, 0, 0);\n\
                     }}\n\
                 }}\n\
                 for (int v = tid; v < (kTileN * kTileK) / 16; v += static_cast<int>(blockDim.x)) {{\n\
                     const int r = v / kChunksK;\n\
                     const int c8 = v % kChunksK;\n\
                     const int sc8 = swizzle_k(r, c8);\n\
                     const int gn = tile_n0 + r;\n\
                     const int gk = k0 + c8 * 16;\n\
                     if (gn < N && gk + 16 <= K) {{\n\
                         siphon_dsl::cp_async16_cg_smem(smem_b_base + static_cast<uint32_t>((r * kChunksK + sc8) * 16), b + static_cast<size_t>(gn) * K + gk);\n\
                     }} else {{\n\
                         *reinterpret_cast<uint4*>(&smem_b[(r * kChunksK + sc8) * 16]) = make_uint4(0, 0, 0, 0);\n\
                     }}\n\
                 }}\n\
                 for (int idx = tid; idx < kTileM * kTileKScales; idx += static_cast<int>(blockDim.x)) {{\n\
                     const int r = idx / kTileKScales;\n\
                     const int ks = idx % kTileKScales;\n\
                     const int gm = tile_m0 + r;\n\
                     const int gs = (k0 >> 5) + ks;\n\
                     smem_sa[idx] = (gm < M && gs < k_scales && a_scales != nullptr) ? a_scales[static_cast<size_t>(gm) * k_scales + gs] : 127u;\n\
                 }}\n\
                 for (int idx = tid; idx < kTileN * kTileKScales; idx += static_cast<int>(blockDim.x)) {{\n\
                     const int r = idx / kTileKScales;\n\
                     const int ks = idx % kTileKScales;\n\
                     const int gn = tile_n0 + r;\n\
                     const int gs = (k0 >> 5) + ks;\n\
                     smem_sb[idx] = (gn < N && gs < k_scales && b_scales != nullptr) ? b_scales[static_cast<size_t>(gn) * k_scales + gs] : 127u;\n\
                 }}\n\
                 siphon_dsl::cp_async_commit();\n\
                 siphon_dsl::cp_async_wait<0>();\n\
                 __syncthreads();\n\
                 if (warp < kActiveWarps) {{\n\
                     #pragma unroll\n\
                     for (int ks = 0; ks < kKSteps; ++ks) {{\n\
                         uint32_t fa[kSubM][4];\n\
                         uint32_t sa[kSubM];\n\
                         #pragma unroll\n\
                         for (int mi = 0; mi < kSubM; ++mi) {{\n\
                             const int ar = warp_m0 + mi * 16 + a_lane_row;\n\
                             const int ac8 = ks * 2 + a_lane_c8;\n\
                             const int asc8 = swizzle_k(ar, ac8);\n\
                             siphon_dsl::ldmatrix_x4_smem(fa[mi], smem_a_base + static_cast<uint32_t>((ar * kChunksK + asc8) * 16));\n\
                             sa[mi] = static_cast<uint32_t>(smem_sa[(warp_m0 + mi * 16 + a_sc_lane_row) * kTileKScales + ks]);\n\
                         }}\n\
                         #pragma unroll\n\
                         for (int ni = 0; ni < kSubN; ++ni) {{\n\
                             const int br = warp_n0 + ni * 8 + b_lane_row;\n\
                             const int bc8 = ks * 2 + b_lane_c8;\n\
                             const int bsc8 = swizzle_k(br, bc8);\n\
                             uint32_t fb[2];\n\
                             siphon_dsl::ldmatrix_x2_smem(fb, smem_b_base + static_cast<uint32_t>((br * kChunksK + bsc8) * 16));\n\
                             const uint32_t sb = static_cast<uint32_t>(smem_sb[(warp_n0 + ni * 8 + b_sc_lane_row) * kTileKScales + ks]);\n\
                             #pragma unroll\n\
                             for (int mi = 0; mi < kSubM; ++mi) {{\n\
                                 siphon_dsl::mma_mxf8_m16n8k32(acc[mi][ni], fa[mi], fb[0], fb[1], sa[mi], sb);\n\
                             }}\n\
                         }}\n\
                     }}\n\
                 }}\n\
                 __syncthreads();\n\
             }}\n\
             if (warp < kActiveWarps) {{\n\
                 const int r0_off = lane >> 2;\n\
                 const int c0_off = (lane & 3) * 2;\n\
                 #pragma unroll\n\
                 for (int mi = 0; mi < kSubM; ++mi) {{\n\
                     #pragma unroll\n\
                     for (int ni = 0; ni < kSubN; ++ni) {{\n\
                         const int gm0 = tile_m0 + warp_m0 + mi * 16 + r0_off;\n\
                         const int gm1 = gm0 + 8;\n\
                         const int gn0 = tile_n0 + warp_n0 + ni * 8 + c0_off;\n\
                         const int rows_c[2] = {{gm0, gm1}};\n\
                         #pragma unroll\n\
                         for (int ri = 0; ri < 2; ++ri) {{\n\
                             const int gr = rows_c[ri];\n\
                             if (gr < M) {{\n\
                                 #pragma unroll\n\
                                 for (int ci = 0; ci < 2; ++ci) {{\n\
                                     const int gc = gn0 + ci;\n\
                                     if (gc < N) {{\n\
                                         const size_t out_idx = static_cast<size_t>(gr) * N + gc;\n\
                                         float val = acc[mi][ni][ri * 2 + ci];\n\
                                         if (kAccumulate) val += {c_load};\n\
                                         c[out_idx] = {c_store};\n\
                                     }}\n\
                                 }}\n\
                             }}\n\
                         }}\n\
                     }}\n\
                 }}\n\
             }}\n\
         }}"
    );
    [grid_x, grid_y, 1]
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::similar_names,
    reason = "Emits Blackwell mxf4nvf4 block-scaled m16n8k64 Tensor Core GEMM with CUTLASS-pipelined unrolled cp.async + ldmatrix and sm_89 fallback."
)]
fn emit_tiled_gemm_mxf4nvf4(
    out: &mut String,
    sym: &str,
    m: usize,
    n: usize,
    k: usize,
    out_enc: QuantEncoding,
    program: &KernelProgram,
    is_sm89: bool,
    pdl_enabled: bool,
    req: EpilogueRequirements,
) -> [u32; 3] {
    let sched = &program.schedule;
    let tm = (sched.tile_m.clamp(16, 256) / 16) * 16;
    let tn = (sched.tile_n.clamp(16, 256) / 8) * 8;
    let tk: u32 = if sched.tile_k >= 192 { 256 } else { 128 };
    let stages = sched.stages.clamp(2, 5);
    let num_warps = (sched.block_threads / 32).max(1);
    let (warp_rows, warp_cols) = pick_cuda_warp_grid(tm / 16, tn / 8, num_warps);
    let sub_m = (tm / 16) / warp_rows;
    let sub_n = (tn / 8) / warp_cols;
    let active_warps = warp_rows * warp_cols;
    let k_bytes_tile = tk / 2;
    let k_scales_tile = tk / 16;
    let chunks_k = k_bytes_tile / 16;
    let swizzle_k = swizzle_expr_for_chunks(chunks_k);
    let k_steps = tk / 64;
    let stage_a_bytes = tm * k_bytes_tile;
    let stage_b_bytes = tn * k_bytes_tile;
    let stage_sa_bytes = (tm * k_scales_tile).div_ceil(128) * 128;
    let stage_sb_bytes = (tn * k_scales_tile).div_ceil(128) * 128;
    let total_smem_bytes = (stages as usize)
        * ((stage_a_bytes + stage_b_bytes + stage_sa_bytes + stage_sb_bytes) as usize);
    let use_dynamic_smem = total_smem_bytes > 49_152;

    let grid_x = (n as u32).div_ceil(tn);
    let grid_y = (m as u32).div_ceil(tm);
    let grid_z = sched.split_k;

    let effective_out_enc = req.quantize_out.unwrap_or(out_enc);
    let out_ty = if req.split_k_atomic_add {
        "float"
    } else {
        effective_out_enc.cuda_storage_type()
    };

    let mut params = vec![
        ptr_param("uint8_t", "a", ArgRole::ActivationIn, true, pdl_enabled),
        ptr_param(
            "uint8_t",
            "a_scales",
            ArgRole::ActivationIn,
            true,
            pdl_enabled,
        ),
        ptr_param("uint8_t", "b", ArgRole::ReadOnlyWeight, true, pdl_enabled),
        ptr_param(
            "uint8_t",
            "b_scales",
            ArgRole::ReadOnlyWeight,
            true,
            pdl_enabled,
        ),
        ptr_param(
            "float",
            "global_scale",
            ArgRole::ReadOnlyWeight,
            true,
            pdl_enabled,
        ),
        ptr_param(out_ty, "out", ArgRole::Output, false, pdl_enabled),
    ];
    if req.needs_residual {
        params.push(ptr_param(
            "__nv_bfloat16",
            "residual",
            ArgRole::ActivationIn,
            true,
            pdl_enabled,
        ));
    }
    if req.needs_bias {
        params.push(ptr_param(
            "float",
            "bias",
            ArgRole::ReadOnlyWeight,
            true,
            pdl_enabled,
        ));
    }
    params.push("int M".to_owned());
    params.push("int N".to_owned());
    params.push("int K".to_owned());
    params.push("int pdl_active".to_owned());

    let smem_decl = if use_dynamic_smem {
        "extern __shared__ __align__(128) uint8_t dyn_smem[];\n\
         uint8_t (*smem_a)[kStageABytes] = reinterpret_cast<uint8_t (*)[kStageABytes]>(dyn_smem);\n\
         uint8_t (*smem_b)[kStageBBytes] = reinterpret_cast<uint8_t (*)[kStageBBytes]>(dyn_smem + kStages * kStageABytes);\n\
         uint8_t (*smem_sa)[kStageSaBytes] = reinterpret_cast<uint8_t (*)[kStageSaBytes]>(dyn_smem + kStages * (kStageABytes + kStageBBytes));\n\
         uint8_t (*smem_sb)[kStageSbBytes] = reinterpret_cast<uint8_t (*)[kStageSbBytes]>(dyn_smem + kStages * (kStageABytes + kStageBBytes + kStageSaBytes));"
            .to_owned()
    } else {
        "__shared__ alignas(128) uint8_t smem_a[kStages][kStageABytes];\n\
         __shared__ alignas(128) uint8_t smem_b[kStages][kStageBBytes];\n\
         __shared__ alignas(128) uint8_t smem_sa[kStages][kStageSaBytes];\n\
         __shared__ alignas(128) uint8_t smem_sb[kStages][kStageSbBytes];"
            .to_owned()
    };

    let lb_attr = if use_dynamic_smem {
        format!("__launch_bounds__({}, 1)", sched.block_threads)
    } else {
        launch_bounds_attr(sched)
    };
    let _ = writeln!(
        out,
        "\nextern \"C\" __global__ {}{lb_attr}\nvoid {sym}(\n    {}\n) {{",
        cluster_attr(sched, is_sm89),
        params.join(",\n    ")
    );
    let _ = writeln!(
        out,
        "    constexpr int kTileM = {tm};\n\
         constexpr int kTileN = {tn};\n\
         constexpr int kTileK = {tk};\n\
         constexpr int kTileKBytes = {k_bytes_tile};\n\
         constexpr int kTileKScales = {k_scales_tile};\n\
         constexpr int kChunksK = {chunks_k};\n\
         constexpr int kStages = {stages};\n\
         constexpr int kBlockThreads = {};\n\
         constexpr int kSubM = {sub_m};\n\
         constexpr int kSubN = {sub_n};\n\
         constexpr int kWnGrid = {warp_cols};\n\
         constexpr int kActiveWarps = {active_warps};\n\
         constexpr uint32_t kStageABytes = {stage_a_bytes}u;\n\
         constexpr uint32_t kStageBBytes = {stage_b_bytes}u;\n\
         constexpr uint32_t kStageSaBytes = {stage_sa_bytes}u;\n\
         constexpr uint32_t kStageSbBytes = {stage_sb_bytes}u;\n\
         constexpr int kDefaultM = {m};\n\
         constexpr int kDefaultN = {n};\n\
         constexpr int kDefaultK = {k};\n\
         (void)kDefaultM; (void)kDefaultN; (void)kDefaultK;\n\
         const int linear_cta = static_cast<int>(blockIdx.y) * static_cast<int>(gridDim.x) + static_cast<int>(blockIdx.x);\n\
         constexpr int kGroupM = 8;\n\
         const int group_ctas = kGroupM * static_cast<int>(gridDim.x);\n\
         const int group_id = linear_cta / group_ctas;\n\
         const int first_m = group_id * kGroupM;\n\
         const int rem_m = static_cast<int>(gridDim.y) - first_m;\n\
         const int group_m = (rem_m < kGroupM) ? rem_m : kGroupM;\n\
         const int tile_m0 = (first_m + (linear_cta % group_m)) * kTileM;\n\
         const int tile_n0 = ((linear_cta % group_ctas) / group_m) * kTileN;\n\
         const int tid = static_cast<int>(threadIdx.x);\n\
         const int warp = tid >> 5;\n\
         const int lane = tid & 31;\n\
         const int k_bytes = K >> 1;\n\
         const int k_scales = K >> 4;\n\
         auto swizzle_k = [](int r, int c8) -> int {{ return {swizzle_k}; }};\n\
         {smem_decl}",
        sched.block_threads
    );

    if pdl_enabled {
        let _ = writeln!(out, "    if (pdl_active) {{ siphon_dsl::pdl_wait(); }}");
    } else {
        let _ = writeln!(out, "    (void)pdl_active;");
    }

    let lhs_tile_vecs = stage_a_bytes / 16;
    let rhs_tile_vecs = stage_b_bytes / 16;
    let use_fast = !is_sm89
        && active_warps == num_warps
        && ((sub_m * sub_n) <= 8 || (use_dynamic_smem && (sub_m * sub_n) <= 16))
        && lhs_tile_vecs.is_multiple_of(sched.block_threads)
        && rhs_tile_vecs.is_multiple_of(sched.block_threads)
        && sched.block_threads.is_multiple_of(chunks_k * 8);
    let pending = stages.saturating_sub(2);

    let _ = writeln!(
        out,
        "\n    float acc[kSubM][kSubN][4];\n\
         #pragma unroll\n\
         for (int mi = 0; mi < kSubM; ++mi) {{\n\
             #pragma unroll\n\
             for (int ni = 0; ni < kSubN; ++ni) {{\n\
                 acc[mi][ni][0] = 0.0f; acc[mi][ni][1] = 0.0f; acc[mi][ni][2] = 0.0f; acc[mi][ni][3] = 0.0f;\n\
             }}\n\
         }}\n\
         const int warp_m0 = (warp / kWnGrid) * (kSubM * 16);\n\
         const int warp_n0 = (warp % kWnGrid) * (kSubN * 8);\n\
         const int a_lane_row = lane & 15;\n\
         const int a_lane_c8 = lane >> 4;\n\
         const int b_lane_row4 = ((lane >> 4) * 8) + (lane & 7);\n\
         const int b_lane_c8 = (lane >> 3) & 1;\n\
         const int a_sc_lane_row = (lane >> 2) + ((lane & 1) * 8);\n\
         const int b_sc_lane_row = lane >> 2;\n\
         const int num_k_tiles = (K + kTileK - 1) / kTileK;"
    );

    if use_fast {
        let lhs_vecs_pt = lhs_tile_vecs / sched.block_threads;
        let rhs_vecs_pt = rhs_tile_vecs / sched.block_threads;
        let row_step = sched.block_threads / chunks_k;
        let b_loads = sub_n.div_ceil(2);
        let sc_cp_fn = if k_scales_tile == 16 {
            "siphon_dsl::cp_async16_cg_smem"
        } else {
            "siphon_dsl::cp_async8_ca_smem"
        };
        let odd_b_init = if sub_n.is_multiple_of(2) {
            ""
        } else {
            "                 {\n\
                     const int br = warp_n0 + (kSubN - 1) * 8 + (lane & 7);\n\
                     const int bsc8 = swizzle_k(br, b_lane_c8);\n\
                     b_ld_base[kBLoads - 1] = smem_b_base + static_cast<uint32_t>((br * kChunksK + bsc8) * 16);\n\
                 }\n"
        };
        let odd_b_load = if sub_n.is_multiple_of(2) {
            ""
        } else {
            "                     siphon_dsl::ldmatrix_x2_smem(fb[buf][kSubN - 1], (b_ld_base[kBLoads - 1] + b_soff) ^ (ks_idx * 32u));\n"
        };
        let _ = writeln!(
            out,
            "\n    // Native Blackwell sm_120a NVFP4 mxf4nvf4 m16n8k64 CUTLASS-pipelined unrolled mainloop (838 TF/s ceiling).\n\
             const bool full_m = (tile_m0 + kTileM <= M);\n\
             const bool full_n = (tile_n0 + kTileN <= N);\n\
             if (full_m && full_n && ((K % kTileK) == 0) && num_k_tiles >= kStages && a_scales != nullptr && b_scales != nullptr) {{\n\
                 constexpr int kAVecsPT = {lhs_vecs_pt};\n\
                 constexpr int kBVecsPT = {rhs_vecs_pt};\n\
                 constexpr int kRowStep = {row_step};\n\
                 constexpr uint32_t kRowStepSmemBytes = static_cast<uint32_t>(kRowStep * kTileKBytes);\n\
                 constexpr int kBLoads = {b_loads};\n\
                 const uint32_t smem_a_base = siphon_dsl::smem_addr(&smem_a[0][0]);\n\
                 const uint32_t smem_b_base = siphon_dsl::smem_addr(&smem_b[0][0]);\n\
                 const uint32_t smem_sa_base = siphon_dsl::smem_addr(&smem_sa[0][0]);\n\
                 const uint32_t smem_sb_base = siphon_dsl::smem_addr(&smem_sb[0][0]);\n\
                 const int cp_r0 = tid / kChunksK;\n\
                 const int cp_c8 = tid % kChunksK;\n\
                 const int cp_sc8 = swizzle_k(cp_r0, cp_c8);\n\
                 const uint32_t cp_off0 = static_cast<uint32_t>((cp_r0 * kChunksK + cp_sc8) * 16);\n\
                 const uint32_t a_cp_smem0 = smem_a_base + cp_off0;\n\
                 const uint32_t b_cp_smem0 = smem_b_base + cp_off0;\n\
                 const int row_step_gmem = kRowStep * k_bytes;\n\
                 const uint8_t* a_cp_ptr0 = a + static_cast<size_t>(tile_m0 + cp_r0) * k_bytes + cp_c8 * 16;\n\
                 const uint8_t* b_cp_ptr0 = b + static_cast<size_t>(tile_n0 + cp_r0) * k_bytes + cp_c8 * 16;\n\
                 const bool sa_active = (tid < kTileM);\n\
                 const uint32_t sa_cp_smem = smem_sa_base + static_cast<uint32_t>(tid * kTileKScales);\n\
                 const uint8_t* sa_cp_ptr = a_scales + static_cast<size_t>(tile_m0 + (sa_active ? tid : 0)) * k_scales;\n\
                 const bool sb_active = (tid < kTileN);\n\
                 const uint32_t sb_cp_smem = smem_sb_base + static_cast<uint32_t>(tid * kTileKScales);\n\
                 const uint8_t* sb_cp_ptr = b_scales + static_cast<size_t>(tile_n0 + (sb_active ? tid : 0)) * k_scales;\n\
                 const uint32_t sa_ld_base = smem_sa_base + static_cast<uint32_t>((warp_m0 + a_sc_lane_row) * kTileKScales);\n\
                 const uint32_t sb_ld_base = smem_sb_base + static_cast<uint32_t>((warp_n0 + b_sc_lane_row) * kTileKScales);\n\
                 uint32_t a_ld_base[kSubM];\n\
                 #pragma unroll\n\
                 for (int mi = 0; mi < kSubM; ++mi) {{\n\
                     const int ar = warp_m0 + mi * 16 + a_lane_row;\n\
                     const int asc8 = swizzle_k(ar, a_lane_c8);\n\
                     a_ld_base[mi] = smem_a_base + static_cast<uint32_t>((ar * kChunksK + asc8) * 16);\n\
                 }}\n\
                 uint32_t b_ld_base[kBLoads];\n\
                 #pragma unroll\n\
                 for (int bi = 0; bi < kSubN / 2; ++bi) {{\n\
                     const int br = warp_n0 + bi * 16 + b_lane_row4;\n\
                     const int bsc8 = swizzle_k(br, b_lane_c8);\n\
                     b_ld_base[bi] = smem_b_base + static_cast<uint32_t>((br * kChunksK + bsc8) * 16);\n\
                 }}\n\
{odd_b_init}\
                 uint32_t fa[2][kSubM][4];\n\
                 uint32_t fb[2][kSubN][2];\n\
                 auto load_frag_fast = [&](int buf, uint32_t stage_idx, uint32_t ks_idx) {{\n\
                     const uint32_t a_soff = stage_idx * kStageABytes;\n\
                     const uint32_t b_soff = stage_idx * kStageBBytes;\n\
                     #pragma unroll\n\
                     for (int mi = 0; mi < kSubM; ++mi) {{\n\
                         siphon_dsl::ldmatrix_x4_smem(fa[buf][mi], (a_ld_base[mi] + a_soff) ^ (ks_idx * 32u));\n\
                     }}\n\
                     #pragma unroll\n\
                     for (int bi = 0; bi < kSubN / 2; ++bi) {{\n\
                         uint32_t fb4[4];\n\
                         siphon_dsl::ldmatrix_x4_smem(fb4, (b_ld_base[bi] + b_soff) ^ (ks_idx * 32u));\n\
                         fb[buf][bi * 2][0] = fb4[0]; fb[buf][bi * 2][1] = fb4[1];\n\
                         fb[buf][bi * 2 + 1][0] = fb4[2]; fb[buf][bi * 2 + 1][1] = fb4[3];\n\
                     }}\n\
{odd_b_load}\
                 }};\n\
                 auto issue_a = [&](uint32_t stage_idx) {{\n\
                     const uint32_t a_soff = a_cp_smem0 + stage_idx * kStageABytes;\n\
                     #pragma unroll\n\
                     for (int i = 0; i < kAVecsPT; ++i) {{\n\
                         siphon_dsl::cp_async16_cg_smem(a_soff + static_cast<uint32_t>(i) * kRowStepSmemBytes, a_cp_ptr0 + static_cast<size_t>(i) * row_step_gmem);\n\
                     }}\n\
                     a_cp_ptr0 += kTileKBytes;\n\
                     if (sa_active) {{\n\
                         {sc_cp_fn}(sa_cp_smem + stage_idx * kStageSaBytes, sa_cp_ptr);\n\
                         sa_cp_ptr += kTileKScales;\n\
                     }}\n\
                 }};\n\
                 auto issue_b = [&](uint32_t stage_idx) {{\n\
                     const uint32_t b_soff = b_cp_smem0 + stage_idx * kStageBBytes;\n\
                     #pragma unroll\n\
                     for (int i = 0; i < kBVecsPT; ++i) {{\n\
                         siphon_dsl::cp_async16_cg_smem(b_soff + static_cast<uint32_t>(i) * kRowStepSmemBytes, b_cp_ptr0 + static_cast<size_t>(i) * row_step_gmem);\n\
                     }}\n\
                     b_cp_ptr0 += kTileKBytes;\n\
                     if (sb_active) {{\n\
                         {sc_cp_fn}(sb_cp_smem + stage_idx * kStageSbBytes, sb_cp_ptr);\n\
                         sb_cp_ptr += kTileKScales;\n\
                     }}\n\
                 }};\n\
                 auto run_mma = [&](int cur, uint32_t stage_idx, uint32_t ks_idx) {{\n\
                     const uint32_t sa_s = sa_ld_base + stage_idx * kStageSaBytes + ks_idx * 4u;\n\
                     const uint32_t sb_s = sb_ld_base + stage_idx * kStageSbBytes + ks_idx * 4u;\n\
                     uint32_t fsb[kSubN];\n\
                     #pragma unroll\n\
                     for (int ni = 0; ni < kSubN; ++ni) {{\n\
                         fsb[ni] = siphon_dsl::lds_u32_smem(sb_s + static_cast<uint32_t>(ni * 8 * kTileKScales));\n\
                     }}\n\
                     #pragma unroll\n\
                     for (int mi = 0; mi < kSubM; ++mi) {{\n\
                         const uint32_t fsa_m = siphon_dsl::lds_u32_smem(sa_s + static_cast<uint32_t>(mi * 16 * kTileKScales));\n\
                         #pragma unroll\n\
                         for (int nj = 0; nj < kSubN; ++nj) {{\n\
                             const int ni = (mi & 1) ? (kSubN - 1 - nj) : nj;\n\
                             siphon_dsl::mma_mxf4nvf4_m16n8k64(acc[mi][ni], fa[cur][mi], fb[cur][ni][0], fb[cur][ni][1], fsa_m, fsb[ni]);\n\
                         }}\n\
                     }}\n\
                 }};\n\
                 #pragma unroll\n\
                 for (uint32_t s = 0; s < kStages - 1; ++s) {{\n\
                     issue_a(s);\n\
                     issue_b(s);\n\
                     siphon_dsl::cp_async_commit();\n\
                 }}\n\
                 siphon_dsl::cp_async_wait<{pending}>();\n\
                 __syncthreads();\n\
                 load_frag_fast(0, 0u, 0u);\n\
                 const int main_iters = num_k_tiles - (kStages - 1);\n\
                 int kt = 0;\n\
                 for (; kt + kStages <= main_iters; kt += kStages) {{"
        );
        for s in 0..stages {
            let w_stage = (s + stages - 1) % stages;
            let next_r = (s + 1) % stages;
            for ks in 0..k_steps {
                let cur = ks & 1;
                let nxt = (ks + 1) & 1;
                if ks == 0 {
                    let _ = writeln!(
                        out,
                        "            load_frag_fast(1, {s}u, 1u);\n\
                         issue_a({w_stage}u);\n\
                         run_mma(0, {s}u, 0u);"
                    );
                } else if ks + 1 < k_steps {
                    let next_ks = ks + 1;
                    let _ = writeln!(
                        out,
                        "            load_frag_fast({nxt}, {s}u, {next_ks}u);\n\
                         run_mma({cur}, {s}u, {ks}u);"
                    );
                } else {
                    let _ = writeln!(
                        out,
                        "            issue_b({w_stage}u);\n\
                         siphon_dsl::cp_async_commit();\n\
                         run_mma({cur}, {s}u, {ks}u);"
                    );
                }
            }
            let _ = writeln!(
                out,
                "            siphon_dsl::cp_async_wait<{pending}>();\n\
                 __syncthreads();\n\
                 load_frag_fast(0, {next_r}u, 0u);"
            );
        }
        let _ = writeln!(
            out,
            "        }}\n\
             for (; kt < main_iters; ++kt) {{\n\
                 const uint32_t s = static_cast<uint32_t>(kt % kStages);\n\
                 const uint32_t ws = static_cast<uint32_t>((kt + kStages - 1) % kStages);\n\
                 const uint32_t ns = static_cast<uint32_t>((kt + 1) % kStages);"
        );
        for ks in 0..k_steps {
            let cur = ks & 1;
            let nxt = (ks + 1) & 1;
            if ks == 0 {
                let _ = writeln!(
                    out,
                    "            load_frag_fast(1, s, 1u);\n\
                     issue_a(ws);\n\
                     run_mma(0, s, 0u);"
                );
            } else if ks + 1 < k_steps {
                let next_ks = ks + 1;
                let _ = writeln!(
                    out,
                    "            load_frag_fast({nxt}, s, {next_ks}u);\n\
                     run_mma({cur}, s, {ks}u);"
                );
            } else {
                let _ = writeln!(
                    out,
                    "            issue_b(ws);\n\
                     siphon_dsl::cp_async_commit();\n\
                     run_mma({cur}, s, {ks}u);"
                );
            }
        }
        let _ = writeln!(
            out,
            "            siphon_dsl::cp_async_wait<{pending}>();\n\
             __syncthreads();\n\
             load_frag_fast(0, ns, 0u);\n\
         }}\n\
         for (; kt < num_k_tiles; ++kt) {{\n\
             const uint32_t s = static_cast<uint32_t>(kt % kStages);"
        );
        for ks in 0..k_steps {
            let cur = ks & 1;
            let nxt = (ks + 1) & 1;
            if ks + 1 < k_steps {
                let next_ks = ks + 1;
                let _ = writeln!(
                    out,
                    "            load_frag_fast({nxt}, s, {next_ks}u);\n\
                     run_mma({cur}, s, {ks}u);"
                );
            } else {
                let _ = writeln!(out, "            run_mma({cur}, s, {ks}u);");
            }
        }
        let _ = writeln!(
            out,
            "            if (kt + 1 < num_k_tiles) {{\n\
                 const uint32_t ns = static_cast<uint32_t>((kt + 1) % kStages);\n\
                 siphon_dsl::cp_async_wait<0>();\n\
                 __syncthreads();\n\
                 load_frag_fast(0, ns, 0u);\n\
             }}\n\
         }}\n\
     }} else {{"
        );
    }

    let odd_b_fb = if sub_n.is_multiple_of(2) {
        ""
    } else {
        "                 {\n\
                     constexpr int ni = kSubN - 1;\n\
                     const int br = warp_n0 + ni * 8 + (lane & 7);\n\
                     const int bsc8 = swizzle_k(br, (kk >> 5) + b_lane_c8);\n\
                     siphon_dsl::ldmatrix_x2(fb_buf[ni], &smem_b[stage][(br * kChunksK + bsc8) * 16]);\n\
                 }\n"
    };
    let _ = writeln!(
        out,
        "    for (int kt = 0; kt < num_k_tiles; ++kt) {{\n\
             const int stage = kt % kStages;\n\
             const int k0 = kt * kTileK;\n\
             const int kb0 = k0 >> 1;\n\
             const int ks0 = k0 >> 4;\n\
             for (int idx = tid; idx < kTileM * kTileKBytes; idx += kBlockThreads) {{\n\
                 const int r = idx / kTileKBytes;\n\
                 const int c = idx % kTileKBytes;\n\
                 const int sc8 = swizzle_k(r, c >> 4);\n\
                 smem_a[stage][(r * kChunksK + sc8) * 16 + (c & 15)] = (tile_m0 + r < M && kb0 + c < k_bytes) ? a[static_cast<size_t>(tile_m0 + r) * k_bytes + (kb0 + c)] : 0u;\n\
             }}\n\
             for (int idx = tid; idx < kTileN * kTileKBytes; idx += kBlockThreads) {{\n\
                 const int r = idx / kTileKBytes;\n\
                 const int c = idx % kTileKBytes;\n\
                 const int sc8 = swizzle_k(r, c >> 4);\n\
                 smem_b[stage][(r * kChunksK + sc8) * 16 + (c & 15)] = (tile_n0 + r < N && kb0 + c < k_bytes) ? b[static_cast<size_t>(tile_n0 + r) * k_bytes + (kb0 + c)] : 0u;\n\
             }}\n\
             for (int idx = tid; idx < kTileM * kTileKScales; idx += kBlockThreads) {{\n\
                 const int r = idx / kTileKScales;\n\
                 const int c = idx % kTileKScales;\n\
                 smem_sa[stage][idx] = (a_scales != nullptr && tile_m0 + r < M && ks0 + c < k_scales) ? a_scales[static_cast<size_t>(tile_m0 + r) * k_scales + (ks0 + c)] : static_cast<uint8_t>(0x38u);\n\
             }}\n\
             for (int idx = tid; idx < kTileN * kTileKScales; idx += kBlockThreads) {{\n\
                 const int r = idx / kTileKScales;\n\
                 const int c = idx % kTileKScales;\n\
                 smem_sb[stage][idx] = (b_scales != nullptr && tile_n0 + r < N && ks0 + c < k_scales) ? b_scales[static_cast<size_t>(tile_n0 + r) * k_scales + (ks0 + c)] : static_cast<uint8_t>(0x38u);\n\
             }}\n\
             __syncthreads();\n\
             if (warp < kActiveWarps) {{\n\
                 const uint32_t* sa_u32 = reinterpret_cast<const uint32_t*>(smem_sa[stage]);\n\
                 const uint32_t* sb_u32 = reinterpret_cast<const uint32_t*>(smem_sb[stage]);\n\
                 constexpr int kScU32Stride = kTileKScales / 4;\n\
                 #pragma unroll\n\
                 for (int kk = 0; kk < kTileK; kk += 64) {{\n\
                     const int ks_idx = kk >> 6;\n\
                     uint32_t fa[kSubM][4];\n\
                     #pragma unroll\n\
                     for (int mi = 0; mi < kSubM; ++mi) {{\n\
                         const int ar = warp_m0 + mi * 16 + a_lane_row;\n\
                         const int asc8 = swizzle_k(ar, (kk >> 5) + a_lane_c8);\n\
                         siphon_dsl::ldmatrix_x4(fa[mi], &smem_a[stage][(ar * kChunksK + asc8) * 16]);\n\
                     }}\n\
                     uint32_t fb_buf[kSubN][2];\n\
                     #pragma unroll\n\
                     for (int ni = 0; ni + 1 < kSubN; ni += 2) {{\n\
                         uint32_t fb4[4];\n\
                         const int br = warp_n0 + ni * 8 + b_lane_row4;\n\
                         const int bsc8 = swizzle_k(br, (kk >> 5) + b_lane_c8);\n\
                         siphon_dsl::ldmatrix_x4(fb4, &smem_b[stage][(br * kChunksK + bsc8) * 16]);\n\
                         fb_buf[ni][0] = fb4[0]; fb_buf[ni][1] = fb4[1];\n\
                         fb_buf[ni + 1][0] = fb4[2]; fb_buf[ni + 1][1] = fb4[3];\n\
                     }}\n\
{odd_b_fb}\
                     #pragma unroll\n\
                     for (int mi = 0; mi < kSubM; ++mi) {{\n\
                         const uint32_t sa_w = sa_u32[(warp_m0 + mi * 16 + a_sc_lane_row) * kScU32Stride + ks_idx];\n\
                         #pragma unroll\n\
                         for (int ni = 0; ni < kSubN; ++ni) {{\n\
                             const uint32_t sb_w = sb_u32[(warp_n0 + ni * 8 + b_sc_lane_row) * kScU32Stride + ks_idx];\n\
                             siphon_dsl::mma_mxf4nvf4_m16n8k64(acc[mi][ni], fa[mi], fb_buf[ni][0], fb_buf[ni][1], sa_w, sb_w);\n\
                         }}\n\
                     }}\n\
                 }}\n\
             }}\n\
             __syncthreads();\n\
         }}"
    );
    if use_fast {
        let _ = writeln!(out, "    }}");
    }

    let _ = writeln!(
        out,
        "\n    // Store all kSubM x kSubN 16x8 block-scaled NVFP4 MMA accumulators with global_scale.\n\
         const float g_scale = (global_scale != nullptr) ? *global_scale : 1.0f;"
    );
    if program.epilogue.is_empty()
        && !req.split_k_atomic_add
        && matches!(effective_out_enc, QuantEncoding::Bf16 | QuantEncoding::F16)
    {
        let (vec_ty, pack_fn, scalar_fn) = if effective_out_enc == QuantEncoding::Bf16 {
            (
                "__nv_bfloat162",
                "__floats2bfloat162_rn",
                "__float2bfloat16_rn",
            )
        } else {
            ("__half2", "__floats2half2_rn", "__float2half_rn")
        };
        let _ = writeln!(
            out,
            "    if (warp < kActiveWarps) {{\n\
                 #pragma unroll\n\
                 for (int mi = 0; mi < kSubM; ++mi) {{\n\
                     const int out_rows[2] = {{tile_m0 + warp_m0 + mi * 16 + (lane >> 2), tile_m0 + warp_m0 + mi * 16 + (lane >> 2) + 8}};\n\
                     #pragma unroll\n\
                     for (int ni = 0; ni < kSubN; ++ni) {{\n\
                         const int c0 = tile_n0 + warp_n0 + ni * 8 + (lane & 3) * 2;\n\
                         #pragma unroll\n\
                         for (int ri = 0; ri < 2; ++ri) {{\n\
                             const int r = out_rows[ri];\n\
                             if (r < M) {{\n\
                                 const float v0 = acc[mi][ni][ri * 2] * g_scale;\n\
                                 const float v1 = acc[mi][ni][ri * 2 + 1] * g_scale;\n\
                                 if (c0 + 1 < N && ((N & 1) == 0)) {{\n\
                                     *reinterpret_cast<{vec_ty}*>(&out[static_cast<size_t>(r) * N + c0]) = {pack_fn}(v0, v1);\n\
                                 }} else {{\n\
                                     if (c0 < N) out[static_cast<size_t>(r) * N + c0] = {scalar_fn}(v0);\n\
                                     if (c0 + 1 < N) out[static_cast<size_t>(r) * N + c0 + 1] = {scalar_fn}(v1);\n\
                                 }}\n\
                             }}\n\
                         }}\n\
                     }}\n\
                 }}\n\
             }}\n}}"
        );
    } else {
        let _ = writeln!(
            out,
            "    if (warp < kActiveWarps) {{\n\
                 #pragma unroll\n\
                 for (int mi = 0; mi < kSubM; ++mi) {{\n\
                     const int out_rows[2] = {{tile_m0 + warp_m0 + mi * 16 + (lane >> 2), tile_m0 + warp_m0 + mi * 16 + (lane >> 2) + 8}};\n\
                     #pragma unroll\n\
                     for (int ni = 0; ni < kSubN; ++ni) {{\n\
                         const int out_cols[2] = {{tile_n0 + warp_n0 + ni * 8 + (lane & 3) * 2, tile_n0 + warp_n0 + ni * 8 + (lane & 3) * 2 + 1}};\n\
                         #pragma unroll\n\
                         for (int ri = 0; ri < 2; ++ri) {{\n\
                             #pragma unroll\n\
                             for (int ci = 0; ci < 2; ++ci) {{\n\
                                 const int r = out_rows[ri];\n\
                                 const int c = out_cols[ci];\n\
                                 if (r < M && c < N) {{\n\
                                     const int out_idx = r * N + c;\n\
                                     float val = acc[mi][ni][ri * 2 + ci];"
        );
        let epilogue_ctx = EpilogueContext {
            acc: "val",
            gate: "val",
            outer_scale: "g_scale",
            residual_expr: "siphon_dsl::load_act_f32(residual, out_idx)",
            bias_expr: "bias[c]",
            scatter_weight: "1.0f",
            out_buf: "out",
            out_scale_buf: "nullptr",
            out_idx: "out_idx",
            default_out_enc: effective_out_enc,
            indent: "                                ",
        };
        out.push_str(&emit_cuda_epilogue(&program.epilogue, &epilogue_ctx));
        let _ = writeln!(
            out,
            "                            }}\n                        }}\n                    }}\n                }}\n            }}\n        }}\n}}"
        );
    }

    [grid_x, grid_y, grid_z]
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::fn_params_excessive_bools,
    reason = "General transposed/accumulating CUDA tiled GEMM for training dX and dW."
)]
pub(super) fn emit_tiled_gemm_general(
    out: &mut String,
    sym: &str,
    m: usize,
    n: usize,
    k: usize,
    weight_enc: QuantEncoding,
    act_enc: QuantEncoding,
    out_enc: QuantEncoding,
    trans_a: bool,
    trans_b: bool,
    accumulate: bool,
    program: &KernelProgram,
    pdl_enabled: bool,
) -> [u32; 3] {
    let tm = 32u32;
    let tn = 32u32;
    let tk = 16u32;
    let grid_x = (n as u32).div_ceil(tn).max(1);
    let grid_y = (m as u32).div_ceil(tm).max(1);
    let threads = program.schedule.block_threads.max(128);
    let a_p = ptr_param(
        act_enc.cuda_storage_type(),
        "a",
        ArgRole::ActivationIn,
        true,
        pdl_enabled,
    );
    let b_p = ptr_param(
        weight_enc.cuda_storage_type(),
        "b",
        ArgRole::ReadOnlyWeight,
        true,
        pdl_enabled,
    );
    let c_p = ptr_param(
        out_enc.cuda_storage_type(),
        "out",
        ArgRole::Output,
        false,
        pdl_enabled,
    );
    let a_load = cuda_to_f32(act_enc, "a[a_idx]");
    let b_load = cuda_to_f32(weight_enc, "b[b_idx]");
    let c_load = cuda_to_f32(out_enc, "out[c_idx]");
    let c_store = cuda_from_f32(out_enc, "val");
    let ta_lit = if trans_a { "true" } else { "false" };
    let tb_lit = if trans_b { "true" } else { "false" };
    let acc_lit = if accumulate { "true" } else { "false" };
    let _ = writeln!(
        out,
        "\nextern \"C\" __global__ __launch_bounds__({threads}, 2)\n\
         void {sym}(\n\
             {a_p},\n\
             {b_p},\n\
             {c_p},\n\
             int M, int N, int K\n\
         ) {{\n\
             constexpr int kTileM = {tm}, kTileN = {tn}, kTileK = {tk};\n\
             constexpr bool kTransA = {ta_lit}, kTransB = {tb_lit}, kAccum = {acc_lit};\n\
             (void)sizeof(int[{m}]); (void)sizeof(int[{n}]); (void)sizeof(int[{k}]);\n\
             __shared__ float sa[kTileM][kTileK + 1];\n\
             __shared__ float sb[kTileN][kTileK + 1];\n\
             int tid = static_cast<int>(threadIdx.x);\n\
             int m0 = static_cast<int>(blockIdx.y) * kTileM;\n\
             int n0 = static_cast<int>(blockIdx.x) * kTileN;\n\
             int r_base = (tid / 16) * 4;\n\
             int c_base = (tid % 16) * 2;\n\
             float acc00 = 0.f, acc01 = 0.f, acc10 = 0.f, acc11 = 0.f;\n\
             float acc20 = 0.f, acc21 = 0.f, acc30 = 0.f, acc31 = 0.f;\n\
             for (int k0 = 0; k0 < K; k0 += kTileK) {{\n\
                 for (int idx = tid; idx < kTileM * kTileK; idx += blockDim.x) {{\n\
                     int r = idx / kTileK, c = idx % kTileK;\n\
                     int gm = m0 + r, gk = k0 + c;\n\
                     float v = 0.f;\n\
                     if (gm < M && gk < K) {{\n\
                         size_t a_idx = kTransA ? (static_cast<size_t>(gk) * M + gm) : (static_cast<size_t>(gm) * K + gk);\n\
                         v = {a_load};\n\
                     }}\n\
                     sa[r][c] = v;\n\
                 }}\n\
                 for (int idx = tid; idx < kTileN * kTileK; idx += blockDim.x) {{\n\
                     int r = idx / kTileK, c = idx % kTileK;\n\
                     int gn = n0 + r, gk = k0 + c;\n\
                     float v = 0.f;\n\
                     if (gn < N && gk < K) {{\n\
                         size_t b_idx = kTransB ? (static_cast<size_t>(gn) * K + gk) : (static_cast<size_t>(gk) * N + gn);\n\
                         v = {b_load};\n\
                     }}\n\
                     sb[r][c] = v;\n\
                 }}\n\
                 __syncthreads();\n\
                 if (r_base + 3 < kTileM && c_base + 1 < kTileN) {{\n\
                     #pragma unroll\n\
                     for (int kk = 0; kk < kTileK; ++kk) {{\n\
                         float b0 = sb[c_base + 0][kk];\n\
                         float b1 = sb[c_base + 1][kk];\n\
                         float a0 = sa[r_base + 0][kk], a1 = sa[r_base + 1][kk];\n\
                         float a2 = sa[r_base + 2][kk], a3 = sa[r_base + 3][kk];\n\
                         acc00 = fmaf(a0, b0, acc00); acc01 = fmaf(a0, b1, acc01);\n\
                         acc10 = fmaf(a1, b0, acc10); acc11 = fmaf(a1, b1, acc11);\n\
                         acc20 = fmaf(a2, b0, acc20); acc21 = fmaf(a2, b1, acc21);\n\
                         acc30 = fmaf(a3, b0, acc30); acc31 = fmaf(a3, b1, acc31);\n\
                     }}\n\
                 }}\n\
                 __syncthreads();\n\
             }}\n\
             float vals[8] = {{acc00, acc01, acc10, acc11, acc20, acc21, acc30, acc31}};\n\
             if (r_base + 3 < kTileM && c_base + 1 < kTileN) {{\n\
                 #pragma unroll\n\
                 for (int dr = 0; dr < 4; ++dr) {{\n\
                     #pragma unroll\n\
                     for (int dc = 0; dc < 2; ++dc) {{\n\
                         int gm = m0 + r_base + dr, gn = n0 + c_base + dc;\n\
                         if (gm < M && gn < N) {{\n\
                             size_t c_idx = static_cast<size_t>(gm) * N + gn;\n\
                             float val = vals[dr * 2 + dc];\n\
                             if (kAccum) val += {c_load};\n\
                             out[c_idx] = {c_store};\n\
                         }}\n\
                     }}\n\
                 }}\n\
             }}\n\
         }}"
    );
    [grid_x, grid_y, 1]
}

pub(super) fn emit_hint4xl_gemm_cuda(
    out: &mut String,
    sym: &str,
    m: usize,
    n: usize,
    k: usize,
    per_row: bool,
    out_enc: QuantEncoding,
) -> [u32; 3] {
    let out_ty = out_enc.cuda_storage_type();
    let store = cuda_store_fn(out_enc);
    let grid_x = (n as u32).div_ceil(16).max(1);
    let grid_y = (m as u32).div_ceil(16).max(1);
    let _ = writeln!(
        out,
        "\nextern \"C\" __global__ void {sym}(\n\
             const int8_t* __restrict__ a_i8, const float* __restrict__ a_scales,\n\
             const uint8_t* __restrict__ codes, const uint8_t* __restrict__ sels,\n\
             const float* __restrict__ w_scales, const int8_t* __restrict__ lut_table,\n\
             {out_ty}* __restrict__ c_out, int M, int N, int K\n\
         ) {{\n\
             (void){k}; int c = blockIdx.x * 16 + (threadIdx.x & 15); int r = blockIdx.y * 16 + (threadIdx.x >> 4);\n\
             if (r >= M || c >= N) return;\n\
             int num_hblks = K >> 8;\n\
             float acc = 0.0f;\n\
             for (int hb = 0; hb < num_hblks; ++hb) {{\n\
                 int d = 0;\n\
                 for (int sub = 0; sub < 16; ++sub) {{\n\
                     int blk = hb * 16 + sub;\n\
                     int sel = int(sels[static_cast<size_t>(c) * (K >> 4) + blk]) << 4;\n\
                     for (int j = 0; j < 8; ++j) {{\n\
                         uint8_t b = codes[static_cast<size_t>(c) * (K >> 1) + blk * 8 + j];\n\
                         d += int(a_i8[static_cast<size_t>(r) * K + blk * 16 + j * 2]) * int(lut_table[sel | (b & 15)]);\n\
                         d += int(a_i8[static_cast<size_t>(r) * K + blk * 16 + j * 2 + 1]) * int(lut_table[sel | (b >> 4)]);\n\
                     }}\n\
                 }}\n\
                 acc += float(d) * {};\n\
             }}\n\
             c_out[static_cast<size_t>(r) * N + c] = {store}(acc * w_scales[c]);\n\
         }}",
        if per_row {
            "a_scales[r]"
        } else {
            "a_scales[static_cast<size_t>(r) * num_hblks + hb]"
        }
    );
    [grid_x, grid_y, 1]
}
