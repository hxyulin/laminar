//! Zero-overhead CUDA lowering for ModelOpt NVFP4 [`TiledGemmSpec`] kernels:
//! - Blackwell `sm_120a` native W4A4 (`nvfp4 x nvfp4` -> `mma_mxf4nvf4_m16n8k64`, up to 1,070 TFLOPS)
//! - Ada/Blackwell `sm_89+` W4A8 (`fp8_e4m3 x nvfp4` -> `mma_fp8_m16n8k32_f16_zero`, 660 TFLOPS)
//! - `sm_89+` W4A16 (`bf16 x nvfp4` -> M=1 streaming GEMV, k256 Split-K small-M, 3-stage prefill)
//!   across all [`OutputFusion`] topologies (`Single`, `MultiConcat` QKVG, `DualSwiGlu`, `LmHead`).

use std::fmt::Write as _;

use crate::dsl::{
    spec::{KernelProgram, QuantEncoding},
    tiled_gemm_ir::{OutputFusion, TiledGemmSpec},
};

/// Emits a ModelOpt NVFP4 [`TiledGemmSpec`] CUDA kernel using `siphon_dsl::*` primitives.
pub(crate) fn emit_modelopt_nvfp4_cuda(
    out: &mut String,
    sym: &str,
    spec: &TiledGemmSpec,
    program: &KernelProgram,
    sig: &str,
    attrs: &str,
) -> [u32; 3] {
    let sched = &program.schedule;
    let fusion = spec.output_fusion;
    let _ = writeln!(
        out,
        "\n// Composable TiledGemm IR (ModelOpt NVFP4) | Tile: {}x{}x{} ({} stages, fusion={}) | A: {} | B: {} | C: {}",
        spec.bm,
        spec.bn,
        spec.bk,
        spec.stages,
        fusion.keyword(),
        spec.act_enc,
        spec.weight_enc,
        spec.out_enc
    );
    let _ = writeln!(
        out,
        "extern \"C\" __global__ {attrs}\nvoid {sym}(\n    {sig}\n) {{"
    );

    match (spec.act_enc, spec.bm) {
        (QuantEncoding::Nvfp4, bm) if bm >= 64 => emit_w4a4_prefill_body(out, fusion),
        (QuantEncoding::Nvfp4, _) => emit_w4a4_small_m_body(out, fusion),
        (QuantEncoding::Fp8E4m3, _) => emit_w4a8_prefill_body(out, fusion),
        (QuantEncoding::Bf16, 1) => emit_w4a16_gemv_body(out, fusion),
        (QuantEncoding::Bf16, bm) if bm >= 64 => emit_w4a16_prefill_body(out, fusion),
        _ => {
            let split_k = if sched.split_k == 2 { 2 } else { 4 };
            emit_w4a16_splitk_body(out, fusion, split_k);
        }
    }

    let _ = writeln!(out, "}}");

    if sym == "laminar_gemv_nvfp4_bf16" {
        emit_nvfp4_gemv_companions_cuda(out);
    }

    let gx = (spec.n as u32).div_ceil(spec.bn.max(1)).max(1);
    let gy = if spec.bm <= 1 {
        1
    } else {
        (spec.m as u32).div_ceil(spec.bm).max(1)
    };
    [gx, gy, 1]
}

fn emit_qkvg_mux_cuda(out: &mut String, block_n: u32, shift: u32, bx_expr: &str, set_n0: bool) {
    let mask = block_n - 1;
    let _ = writeln!(
        out,
        "    const uint32_t blk_q = (n_q + {mask}u) >> {shift}u;\n\
             const uint32_t blk_kv = (n_kv + {mask}u) >> {shift}u;\n\
             const uint8_t* w_u8;\n\
             const uint8_t* sc_u8;\n\
             __nv_bfloat16* y;\n\
             float gs2;\n\
             uint32_t n;\n\
             uint32_t local_bx;\n\
             if ({bx_expr} < blk_q) {{\n\
                 w_u8 = w_q; sc_u8 = sc_q; y = y_q; gs2 = gs2_q; n = n_q; local_bx = {bx_expr};\n\
             }} else if ({bx_expr} < blk_q + blk_kv) {{\n\
                 w_u8 = w_k; sc_u8 = sc_k; y = y_k; gs2 = gs2_k; n = n_kv; local_bx = {bx_expr} - blk_q;\n\
             }} else if ({bx_expr} < blk_q + 2u * blk_kv) {{\n\
                 w_u8 = w_v; sc_u8 = sc_v; y = y_v; gs2 = gs2_v; n = n_kv; local_bx = {bx_expr} - blk_q - blk_kv;\n\
             }} else {{\n\
                 w_u8 = w_g; sc_u8 = sc_g; y = y_g; gs2 = gs2_g; n = n_q; local_bx = {bx_expr} - blk_q - 2u * blk_kv;\n\
             }}"
    );
    if set_n0 {
        let _ = writeln!(
            out,
            "    const uint32_t n0 = local_bx * {block_n}u;\n    if (n0 >= n) return;"
        );
    }
}

fn emit_l2_swizzle_bx_by_cuda(out: &mut String) {
    let _ = writeln!(
        out,
        "    const uint32_t linear_cta = blockIdx.y * gridDim.x + blockIdx.x;\n\
             constexpr uint32_t kGroupN = 8u;\n\
             const uint32_t group_ctas = kGroupN * gridDim.y;\n\
             const uint32_t group_id = linear_cta / group_ctas;\n\
             const uint32_t first_n = group_id * kGroupN;\n\
             const uint32_t group_n = min(gridDim.x - first_n, kGroupN);\n\
             const uint32_t in_group = linear_cta - group_id * group_ctas;\n\
             const uint32_t bx = first_n + (in_group % group_n);\n\
             const uint32_t by = in_group / group_n;"
    );
}

#[expect(
    clippy::too_many_lines,
    reason = "Emits Blackwell sm_120a small-M W4A4 3-stage/2-stage cp.async + ldmatrix + mma_mxf4nvf4_m16n8k64 kernel."
)]
fn emit_w4a4_small_m_body(out: &mut String, fusion: OutputFusion) {
    let _ = writeln!(out, "#if SIPHON_HAS_BLACKWELL_FP4");
    if fusion == OutputFusion::DualSwiGlu {
        let _ = writeln!(
            out,
            "    constexpr int kBm = 16, kBn = 32, kBk = 128, kStages = 2;\n\
                 constexpr int kAValBytes = 1024, kBgValBytes = 2048, kBuValBytes = 2048;\n\
                 constexpr int kAScBytes = 128, kBgScBytes = 256, kStageBytes = 5760;\n\
                 constexpr uint32_t kScOff = kAValBytes + kBgValBytes + kBuValBytes;\n\
                 __shared__ __align__(128) uint8_t smem[kStages * kStageBytes];\n\
                 __shared__ float sh_x_outer[kBm];\n\
                 const uint32_t tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;\n\
                 const uint32_t g = lane >> 2u, t = lane & 3u;\n\
                 const uint32_t n0 = blockIdx.x * kBn, m0 = blockIdx.y * kBm;\n\
                 const uint32_t half_k = k >> 1u, n_blk = k >> 4u;\n\
                 const int stages = static_cast<int>((k + kBk - 1u) / kBk);\n\
                 if (tid < kBm) {{ const uint32_t r = m0 + tid; sh_x_outer[tid] = (r < m) ? x_outer[r] : 0.0f; }}\n\
                 const bool evict_w = (m <= 16u);\n\
                 const uint64_t policy = evict_w ? siphon_dsl::evict_first_policy() : 0ull;\n\
                 const int b_row = static_cast<int>(tid >> 2u), b_u = static_cast<int>(tid & 3u);\n\
                 const int bg_dst = kAValBytes + siphon_dsl::q_offset(b_row, b_u);\n\
                 const int bu_dst = kAValBytes + kBgValBytes + siphon_dsl::q_offset(b_row, b_u);\n\
                 const uint32_t b_row_g = n0 + static_cast<uint32_t>(b_row);\n\
                 const bool b_v = (b_row_g < n);\n\
                 const uint8_t* bg_src = w_gate + static_cast<uint64_t>(b_v ? b_row_g : 0u) * static_cast<uint64_t>(half_k) + b_u * 16;\n\
                 const uint8_t* bu_src = w_up   + static_cast<uint64_t>(b_v ? b_row_g : 0u) * static_cast<uint64_t>(half_k) + b_u * 16;\n\
                 const bool bg_sc_lane = (tid >= 64u && tid < 96u);\n\
                 const uint32_t bg_sc_r = tid - 64u, bg_sc_row = n0 + bg_sc_r;\n\
                 const bool bg_sc_v = bg_sc_lane && (bg_sc_row < n);\n\
                 const uint8_t* bg_sc_src = sc_gate + static_cast<uint64_t>(bg_sc_v ? bg_sc_row : 0u) * static_cast<uint64_t>(n_blk);\n\
                 const bool bu_sc_lane = (tid >= 96u && tid < 128u);\n\
                 const uint32_t bu_sc_r = tid - 96u, bu_sc_row = n0 + bu_sc_r;\n\
                 const bool bu_sc_v = bu_sc_lane && (bu_sc_row < n);\n\
                 const uint8_t* bu_sc_src = sc_up + static_cast<uint64_t>(bu_sc_v ? bu_sc_row : 0u) * static_cast<uint64_t>(n_blk);\n\
                 const bool a_lane = (tid < 64u);\n\
                 const int a_row = static_cast<int>(tid >> 2u), a_u = static_cast<int>(tid & 3u);\n\
                 const int a_dst = siphon_dsl::q_offset(a_row, a_u);\n\
                 const uint32_t a_row_g = m0 + static_cast<uint32_t>(a_row);\n\
                 const bool a_v = a_lane && (a_row_g < m);\n\
                 const uint8_t* a_src = x_u8 + static_cast<uint64_t>(a_v ? a_row_g : 0u) * static_cast<uint64_t>(half_k) + a_u * 16;\n\
                 const bool as_lane = (tid < 16u);\n\
                 const uint32_t as_row_g = m0 + tid;\n\
                 const bool as_v = as_lane && (as_row_g < m);\n\
                 const uint8_t* as_src = x_sc + static_cast<uint64_t>(as_v ? as_row_g : 0u) * static_cast<uint64_t>(n_blk);\n\
                 const uint32_t smem0 = siphon_dsl::smem_addr(smem);\n\
                 auto load_stage = [&](int s, int st) {{\n\
                     const uint32_t base = smem0 + static_cast<uint32_t>(st * kStageBytes);\n\
                     const int v_off = s * 64;\n\
                     const int v_rem = static_cast<int>(half_k) - (v_off + b_u * 16);\n\
                     const int v_bytes = v_rem >= 16 ? 16 : (v_rem > 0 ? v_rem : 0);\n\
                     if (evict_w) {{\n\
                         siphon_dsl::cp_async16_cg_evict_zfill(base + static_cast<uint32_t>(bg_dst), bg_src + v_off, b_v ? v_bytes : 0, policy);\n\
                         siphon_dsl::cp_async16_cg_evict_zfill(base + static_cast<uint32_t>(bu_dst), bu_src + v_off, b_v ? v_bytes : 0, policy);\n\
                     }} else {{\n\
                         siphon_dsl::cp_async16_cg_zfill(base + static_cast<uint32_t>(bg_dst), bg_src + v_off, b_v ? v_bytes : 0);\n\
                         siphon_dsl::cp_async16_cg_zfill(base + static_cast<uint32_t>(bu_dst), bu_src + v_off, b_v ? v_bytes : 0);\n\
                     }}\n\
                     if (a_lane) {{\n\
                         const int av_rem = static_cast<int>(half_k) - (v_off + a_u * 16);\n\
                         const int av_bytes = av_rem >= 16 ? 16 : (av_rem > 0 ? av_rem : 0);\n\
                         siphon_dsl::cp_async16_ca_zfill(base + static_cast<uint32_t>(a_dst), a_src + v_off, a_v ? av_bytes : 0);\n\
                     }}\n\
                     const int sc_off = s * 8;\n\
                     const int sc_rem = static_cast<int>(n_blk) - sc_off;\n\
                     const int sc_bytes = sc_rem >= 8 ? 8 : (sc_rem > 0 ? sc_rem : 0);\n\
                     if (as_lane) siphon_dsl::cp_async8_ca_zfill(base + kScOff + tid * 8u, as_src + sc_off, as_v ? sc_bytes : 0);\n\
                     if (bg_sc_lane) siphon_dsl::cp_async8_ca_zfill(base + kScOff + kAScBytes + bg_sc_r * 8u, bg_sc_src + sc_off, bg_sc_v ? sc_bytes : 0);\n\
                     if (bu_sc_lane) siphon_dsl::cp_async8_ca_zfill(base + kScOff + kAScBytes + kBgScBytes + bu_sc_r * 8u, bu_sc_src + sc_off, bu_sc_v ? sc_bytes : 0);\n\
                     siphon_dsl::cp_async_commit();\n\
                 }};\n\
                 if (stages > 0) load_stage(0, 0);\n\
                 const int a_ld_row = static_cast<int>((lane & 7u) + 8u * ((lane >> 3u) & 1u));\n\
                 const int a_ld_u_half = static_cast<int>(lane >> 4u);\n\
                 const int b_ld_row = static_cast<int>(warp * 8u + (lane & 7u));\n\
                 const int b_ld_u_half = static_cast<int>((lane >> 3u) & 1u);\n\
                 const uint32_t a_sc_idx = g + 8u * (t & 1u), b_sc_idx = warp * 8u + g;\n\
                 float acc_g[4] = {{0.0f, 0.0f, 0.0f, 0.0f}}, acc_u[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};\n\
                 for (int s = 0; s < stages; ++s) {{\n\
                     const int st = s & 1;\n\
                     if (s + 1 < stages) load_stage(s + 1, st ^ 1); else siphon_dsl::cp_async_commit();\n\
                     siphon_dsl::cp_async_wait_n<1>();\n\
                     __syncthreads();\n\
                     const uint32_t st_addr = smem0 + static_cast<uint32_t>(st * kStageBytes);\n\
                     const uint32_t a_addr = st_addr, bg_addr = st_addr + kAValBytes, bu_addr = st_addr + kAValBytes + kBgValBytes;\n\
                     const uint32_t* a_sc_u32  = reinterpret_cast<const uint32_t*>(smem + st * kStageBytes + kScOff);\n\
                     const uint32_t* bg_sc_u32 = reinterpret_cast<const uint32_t*>(smem + st * kStageBytes + kScOff + kAScBytes);\n\
                     const uint32_t* bu_sc_u32 = reinterpret_cast<const uint32_t*>(smem + st * kStageBytes + kScOff + kAScBytes + kBgScBytes);\n\
                     #pragma unroll\n\
                     for (int sub = 0; sub < 2; ++sub) {{\n\
                         uint32_t a_frag[4], bg_frag[2], bu_frag[2];\n\
                         const uint32_t b_off = static_cast<uint32_t>(siphon_dsl::q_offset(b_ld_row, 2 * sub + b_ld_u_half));\n\
                         siphon_dsl::ldmatrix_x4_smem(a_frag, a_addr + static_cast<uint32_t>(siphon_dsl::q_offset(a_ld_row, 2 * sub + a_ld_u_half)));\n\
                         siphon_dsl::ldmatrix_x2_smem(bg_frag, bg_addr + b_off);\n\
                         siphon_dsl::ldmatrix_x2_smem(bu_frag, bu_addr + b_off);\n\
                         const uint32_t sa = a_sc_u32[a_sc_idx * 2u + static_cast<uint32_t>(sub)];\n\
                         const uint32_t sbg = bg_sc_u32[b_sc_idx * 2u + static_cast<uint32_t>(sub)];\n\
                         const uint32_t sbu = bu_sc_u32[b_sc_idx * 2u + static_cast<uint32_t>(sub)];\n\
                         siphon_dsl::mma_mxf4nvf4_m16n8k64(acc_g, a_frag, bg_frag[0], bg_frag[1], sa, sbg);\n\
                         siphon_dsl::mma_mxf4nvf4_m16n8k64(acc_u, a_frag, bu_frag[0], bu_frag[1], sa, sbu);\n\
                     }}\n\
                     __syncthreads();\n\
                 }}\n\
                 const uint32_t r0 = m0 + g, r1 = m0 + g + 8u, c0 = n0 + warp * 8u + t * 2u;\n\
                 if (r0 < m) {{\n\
                     const float xo = sh_x_outer[g], sg0 = xo * gs2_gate, su0 = xo * gs2_up;\n\
                     __nv_bfloat16* yr = y + static_cast<uint64_t>(r0) * static_cast<uint64_t>(n);\n\
                     if (c0 + 0u < n) yr[c0 + 0u] = __float2bfloat16_rn(siphon_dsl::fast_silu_f32(acc_g[0] * sg0) * (acc_u[0] * su0));\n\
                     if (c0 + 1u < n) yr[c0 + 1u] = __float2bfloat16_rn(siphon_dsl::fast_silu_f32(acc_g[1] * sg0) * (acc_u[1] * su0));\n\
                 }}\n\
                 if (r1 < m) {{\n\
                     const float xo = sh_x_outer[g + 8u], sg1 = xo * gs2_gate, su1 = xo * gs2_up;\n\
                     __nv_bfloat16* yr = y + static_cast<uint64_t>(r1) * static_cast<uint64_t>(n);\n\
                     if (c0 + 0u < n) yr[c0 + 0u] = __float2bfloat16_rn(siphon_dsl::fast_silu_f32(acc_g[2] * sg1) * (acc_u[2] * su1));\n\
                     if (c0 + 1u < n) yr[c0 + 1u] = __float2bfloat16_rn(siphon_dsl::fast_silu_f32(acc_g[3] * sg1) * (acc_u[3] * su1));\n\
                 }}\n\
             #else\n\
                 (void)x_u8; (void)x_sc; (void)x_outer; (void)w_gate; (void)sc_gate; (void)w_up; (void)sc_up; (void)y;\n\
                 (void)gs2_gate; (void)gs2_up; (void)m; (void)n; (void)k;\n\
             #endif"
        );
        return;
    }

    // Single, MultiConcat (QKVG), and LmHead all share the exact 3-stage BM=16, BN=32, BK=128 hot loop.
    let n_dim = if fusion == OutputFusion::LmHead {
        "vocab"
    } else {
        "n"
    };
    let n0_expr = if fusion == OutputFusion::MultiConcat {
        emit_qkvg_mux_cuda(out, 32, 5, "blockIdx.x", false);
        "local_bx * kBn"
    } else {
        "blockIdx.x * kBn"
    };
    let _ = writeln!(
        out,
        "    constexpr int kBm = 16, kBn = 32, kBk = 128, kStages = 3;\n\
             constexpr int kAValBytes = 1024, kBValBytes = 2048, kAScBytes = 128, kStageBytes = 3456;\n\
             __shared__ __align__(128) uint8_t smem[kStages * kStageBytes];\n\
             __shared__ float sh_x_outer[kBm];\n\
             const uint32_t tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;\n\
             const uint32_t g = lane >> 2u, t = lane & 3u;\n\
             const uint32_t n0 = {n0_expr}, m0 = blockIdx.y * kBm;\n\
             const uint32_t half_k = k >> 1u, n_blk = k >> 4u;\n\
             const int stages = static_cast<int>((k + kBk - 1u) / kBk);\n\
             if (tid < kBm) {{ const uint32_t r = m0 + tid; sh_x_outer[tid] = (r < m) ? x_outer[r] : 0.0f; }}\n\
             const bool evict_w = (m <= 16u);\n\
             const uint64_t policy = evict_w ? siphon_dsl::evict_first_policy() : 0ull;\n\
             const int b_row = static_cast<int>(tid >> 2u), b_u = static_cast<int>(tid & 3u);\n\
             const int b_dst = kAValBytes + siphon_dsl::q_offset(b_row, b_u);\n\
             const uint32_t b_row_g = n0 + static_cast<uint32_t>(b_row);\n\
             const bool b_v = (b_row_g < {n_dim});\n\
             const uint8_t* b_src = w_u8 + static_cast<uint64_t>(b_v ? b_row_g : 0u) * static_cast<uint64_t>(half_k) + b_u * 16;\n\
             const bool bs_lane = (tid >= 64u && tid < 96u);\n\
             const uint32_t bs_r = tid - 64u, bs_row_g = n0 + bs_r;\n\
             const bool bs_v = bs_lane && (bs_row_g < {n_dim});\n\
             const uint8_t* bs_src = sc_u8 + static_cast<uint64_t>(bs_v ? bs_row_g : 0u) * static_cast<uint64_t>(n_blk);\n\
             const bool a_lane = (tid < 64u);\n\
             const int a_row = static_cast<int>(tid >> 2u), a_u = static_cast<int>(tid & 3u);\n\
             const int a_dst = siphon_dsl::q_offset(a_row, a_u);\n\
             const uint32_t a_row_g = m0 + static_cast<uint32_t>(a_row);\n\
             const bool a_v = a_lane && (a_row_g < m);\n\
             const uint8_t* a_src = x_u8 + static_cast<uint64_t>(a_v ? a_row_g : 0u) * static_cast<uint64_t>(half_k) + a_u * 16;\n\
             const bool as_lane = (tid < 16u);\n\
             const uint32_t as_row_g = m0 + tid;\n\
             const bool as_v = as_lane && (as_row_g < m);\n\
             const uint8_t* as_src = x_sc + static_cast<uint64_t>(as_v ? as_row_g : 0u) * static_cast<uint64_t>(n_blk);\n\
             const uint32_t smem0 = siphon_dsl::smem_addr(smem);\n\
             auto load_stage = [&](int s, int st) {{\n\
                 const uint32_t base = smem0 + static_cast<uint32_t>(st * kStageBytes);\n\
                 const int v_off = s * 64;\n\
                 const int v_rem = static_cast<int>(half_k) - (v_off + b_u * 16);\n\
                 const int v_bytes = v_rem >= 16 ? 16 : (v_rem > 0 ? v_rem : 0);\n\
                 if (evict_w) {{\n\
                     siphon_dsl::cp_async16_cg_evict_zfill(base + static_cast<uint32_t>(b_dst), b_src + v_off, b_v ? v_bytes : 0, policy);\n\
                 }} else {{\n\
                     siphon_dsl::cp_async16_cg_zfill(base + static_cast<uint32_t>(b_dst), b_src + v_off, b_v ? v_bytes : 0);\n\
                 }}\n\
                 if (a_lane) {{\n\
                     const int av_rem = static_cast<int>(half_k) - (v_off + a_u * 16);\n\
                     const int av_bytes = av_rem >= 16 ? 16 : (av_rem > 0 ? av_rem : 0);\n\
                     siphon_dsl::cp_async16_ca_zfill(base + static_cast<uint32_t>(a_dst), a_src + v_off, a_v ? av_bytes : 0);\n\
                 }}\n\
                 const int sc_off = s * 8;\n\
                 const int sc_rem = static_cast<int>(n_blk) - sc_off;\n\
                 const int sc_bytes = sc_rem >= 8 ? 8 : (sc_rem > 0 ? sc_rem : 0);\n\
                 if (as_lane) siphon_dsl::cp_async8_ca_zfill(base + kAValBytes + kBValBytes + tid * 8u, as_src + sc_off, as_v ? sc_bytes : 0);\n\
                 if (bs_lane) siphon_dsl::cp_async8_ca_zfill(base + kAValBytes + kBValBytes + kAScBytes + bs_r * 8u, bs_src + sc_off, bs_v ? sc_bytes : 0);\n\
                 siphon_dsl::cp_async_commit();\n\
             }};\n\
             if (stages > 0) load_stage(0, 0); else siphon_dsl::cp_async_commit();\n\
             if (stages > 1) load_stage(1, 1); else siphon_dsl::cp_async_commit();\n\
             const int a_ld_row = static_cast<int>((lane & 7u) + 8u * ((lane >> 3u) & 1u));\n\
             const int a_ld_u_half = static_cast<int>(lane >> 4u);\n\
             const int b_ld_row = static_cast<int>(warp * 8u + (lane & 7u));\n\
             const int b_ld_u_half = static_cast<int>((lane >> 3u) & 1u);\n\
             const uint32_t a_sc_idx = g + 8u * (t & 1u), b_sc_idx = warp * 8u + g;\n\
             float acc[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};\n\
             for (int s0 = 0; s0 < stages; s0 += kStages) {{\n\
                 #pragma unroll\n\
                 for (int st = 0; st < kStages; ++st) {{\n\
                     const int s = s0 + st;\n\
                     if (s < stages) {{\n\
                         siphon_dsl::cp_async_wait_n<kStages - 2>();\n\
                         __syncthreads();\n\
                         const int next_s = s + kStages - 1;\n\
                         if (next_s < stages) load_stage(next_s, (st + kStages - 1) % kStages); else siphon_dsl::cp_async_commit();\n\
                         const uint32_t st_addr = smem0 + static_cast<uint32_t>(st * kStageBytes);\n\
                         const uint32_t a_addr = st_addr, b_addr = st_addr + kAValBytes;\n\
                         const uint32_t* a_sc_u32 = reinterpret_cast<const uint32_t*>(smem + st * kStageBytes + kAValBytes + kBValBytes);\n\
                         const uint32_t* b_sc_u32 = reinterpret_cast<const uint32_t*>(smem + st * kStageBytes + kAValBytes + kBValBytes + kAScBytes);\n\
                         #pragma unroll\n\
                         for (int sub = 0; sub < 2; ++sub) {{\n\
                             uint32_t a_frag[4], b_frag[2];\n\
                             siphon_dsl::ldmatrix_x4_smem(a_frag, a_addr + static_cast<uint32_t>(siphon_dsl::q_offset(a_ld_row, 2 * sub + a_ld_u_half)));\n\
                             siphon_dsl::ldmatrix_x2_smem(b_frag, b_addr + static_cast<uint32_t>(siphon_dsl::q_offset(b_ld_row, 2 * sub + b_ld_u_half)));\n\
                             const uint32_t sa = a_sc_u32[a_sc_idx * 2u + static_cast<uint32_t>(sub)];\n\
                             const uint32_t sb = b_sc_u32[b_sc_idx * 2u + static_cast<uint32_t>(sub)];\n\
                             siphon_dsl::mma_mxf4nvf4_m16n8k64(acc, a_frag, b_frag[0], b_frag[1], sa, sb);\n\
                         }}\n\
                     }}\n\
                 }}\n\
             }}\n\
             const uint32_t r0 = m0 + g, r1 = m0 + g + 8u, c0 = n0 + warp * 8u + t * 2u;"
    );
    if fusion == OutputFusion::LmHead {
        let _ = writeln!(
            out,
            "    const float base_scale = gs2 * out_mul;\n\
                 if (r0 < m) {{\n\
                     const float sc0 = sh_x_outer[g] * base_scale;\n\
                     float* lr = logits + static_cast<uint64_t>(r0) * static_cast<uint64_t>(vocab);\n\
                     if (c0 + 0u < vocab) {{ float v = acc[0] * sc0; if (softcap > 0.0f) v = softcap * siphon_dsl::fast_tanh_f32(v / softcap); lr[c0 + 0u] = v; }}\n\
                     if (c0 + 1u < vocab) {{ float v = acc[1] * sc0; if (softcap > 0.0f) v = softcap * siphon_dsl::fast_tanh_f32(v / softcap); lr[c0 + 1u] = v; }}\n\
                 }}\n\
                 if (r1 < m) {{\n\
                     const float sc1 = sh_x_outer[g + 8u] * base_scale;\n\
                     float* lr = logits + static_cast<uint64_t>(r1) * static_cast<uint64_t>(vocab);\n\
                     if (c0 + 0u < vocab) {{ float v = acc[2] * sc1; if (softcap > 0.0f) v = softcap * siphon_dsl::fast_tanh_f32(v / softcap); lr[c0 + 0u] = v; }}\n\
                     if (c0 + 1u < vocab) {{ float v = acc[3] * sc1; if (softcap > 0.0f) v = softcap * siphon_dsl::fast_tanh_f32(v / softcap); lr[c0 + 1u] = v; }}\n\
                 }}\n\
             #else\n\
                 (void)x_u8; (void)x_sc; (void)x_outer; (void)w_u8; (void)sc_u8; (void)logits;\n\
                 (void)gs2; (void)out_mul; (void)softcap; (void)m; (void)vocab; (void)k;\n\
             #endif"
        );
    } else {
        let _ = writeln!(
            out,
            "    if (r0 < m) {{\n\
                     const float sc0 = sh_x_outer[g] * gs2;\n\
                     __nv_bfloat16* yr = y + static_cast<uint64_t>(r0) * static_cast<uint64_t>(n);\n\
                     if (c0 + 0u < n) yr[c0 + 0u] = __float2bfloat16_rn(acc[0] * sc0);\n\
                     if (c0 + 1u < n) yr[c0 + 1u] = __float2bfloat16_rn(acc[1] * sc0);\n\
                 }}\n\
                 if (r1 < m) {{\n\
                     const float sc1 = sh_x_outer[g + 8u] * gs2;\n\
                     __nv_bfloat16* yr = y + static_cast<uint64_t>(r1) * static_cast<uint64_t>(n);\n\
                     if (c0 + 0u < n) yr[c0 + 0u] = __float2bfloat16_rn(acc[2] * sc1);\n\
                     if (c0 + 1u < n) yr[c0 + 1u] = __float2bfloat16_rn(acc[3] * sc1);\n\
                 }}\n\
             #else"
        );
        if fusion == OutputFusion::MultiConcat {
            let _ = writeln!(
                out,
                "    (void)x_u8; (void)x_sc; (void)x_outer; (void)w_q; (void)sc_q; (void)w_k; (void)sc_k;\n\
                     (void)w_v; (void)sc_v; (void)w_g; (void)sc_g; (void)y_q; (void)y_k; (void)y_v; (void)y_g;\n\
                     (void)gs2_q; (void)gs2_k; (void)gs2_v; (void)gs2_g; (void)m; (void)n_q; (void)n_kv; (void)k;\n\
                 #endif"
            );
        } else {
            let _ = writeln!(
                out,
                "    (void)x_u8; (void)x_sc; (void)x_outer; (void)w_u8; (void)sc_u8; (void)y; (void)gs2; (void)m; (void)n; (void)k;\n\
                 #endif"
            );
        }
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "Emits Blackwell sm_120a 930-1070 TFLOPS BM=128 W4A4 prefill kernels for Single, MultiConcat, and DualSwiGlu."
)]
fn emit_w4a4_prefill_body(out: &mut String, fusion: OutputFusion) {
    let _ = writeln!(out, "#if SIPHON_HAS_BLACKWELL_FP4");
    emit_l2_swizzle_bx_by_cuda(out);
    if fusion == OutputFusion::DualSwiGlu {
        let _ = writeln!(
            out,
            "    constexpr int kBm = 128, kBn = 64, kBk = 128, kStages = 2;\n\
                 constexpr int kAValBytes = 8192, kBgValBytes = 4096, kBuValBytes = 4096;\n\
                 constexpr int kAScBytes = 1024, kBgScBytes = 512, kStageBytes = 18432;\n\
                 constexpr uint32_t kScOff = kAValBytes + kBgValBytes + kBuValBytes;\n\
                 __shared__ __align__(128) uint8_t smem[kStages * kStageBytes];\n\
                 __shared__ float sh_x_outer[kBm];\n\
                 const uint32_t tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;\n\
                 const uint32_t g = lane >> 2u, t = lane & 3u, warp_m = warp >> 2u, warp_n = warp & 3u;\n\
                 const uint32_t n0 = bx * kBn, m0 = by * kBm;\n\
                 const uint32_t half_k = k >> 1u, n_blk = k >> 4u;\n\
                 const int stages = static_cast<int>((k + kBk - 1u) / kBk);\n\
                 if (tid < kBm) {{ const uint32_t r = m0 + tid; sh_x_outer[tid] = (r < m) ? x_outer[r] : 0.0f; }}\n\
                 const uint32_t smem0 = siphon_dsl::smem_addr(smem);\n\
                 auto load_stage = [&](int s, int st) {{\n\
                     const uint32_t base = smem0 + static_cast<uint32_t>(st * kStageBytes);\n\
                     const int ld_r = static_cast<int>(tid >> 2u), ld_u = static_cast<int>(tid & 3u);\n\
                     const int v_off = s * 64 + ld_u * 16;\n\
                     const int v_rem = static_cast<int>(half_k) - v_off;\n\
                     const int v_bytes = v_rem >= 16 ? 16 : (v_rem > 0 ? v_rem : 0);\n\
                     const uint32_t ar0 = m0 + static_cast<uint32_t>(ld_r), ar1 = ar0 + 64u;\n\
                     const uint32_t dst0 = static_cast<uint32_t>(siphon_dsl::q_offset(ld_r, ld_u));\n\
                     siphon_dsl::cp_async16_ca_zfill(base + dst0, x_u8 + static_cast<uint64_t>(ar0 < m ? ar0 : 0u) * static_cast<uint64_t>(half_k) + v_off, (ar0 < m) ? v_bytes : 0);\n\
                     siphon_dsl::cp_async16_ca_zfill(base + static_cast<uint32_t>(siphon_dsl::q_offset(ld_r + 64, ld_u)), x_u8 + static_cast<uint64_t>(ar1 < m ? ar1 : 0u) * static_cast<uint64_t>(half_k) + v_off, (ar1 < m) ? v_bytes : 0);\n\
                     const uint32_t br = n0 + static_cast<uint32_t>(ld_r);\n\
                     const bool bv = (br < n);\n\
                     const uint64_t boff = static_cast<uint64_t>(bv ? br : 0u) * static_cast<uint64_t>(half_k) + v_off;\n\
                     siphon_dsl::cp_async16_cg_zfill(base + static_cast<uint32_t>(kAValBytes) + dst0, w_gate + boff, bv ? v_bytes : 0);\n\
                     siphon_dsl::cp_async16_cg_zfill(base + static_cast<uint32_t>(kAValBytes + kBgValBytes) + dst0, w_up + boff, bv ? v_bytes : 0);\n\
                     const int sc_off = s * 8;\n\
                     const int sc_rem = static_cast<int>(n_blk) - sc_off;\n\
                     const int sc_bytes = sc_rem >= 8 ? 8 : (sc_rem > 0 ? sc_rem : 0);\n\
                     const bool is_asc = (tid < 128u), is_bgsc = (tid >= 128u && tid < 192u);\n\
                     const uint32_t sc_r = is_asc ? tid : (tid & 63u);\n\
                     const uint32_t sc_row_g = is_asc ? (m0 + sc_r) : (n0 + sc_r);\n\
                     const bool sc_valid = is_asc ? (sc_row_g < m) : (sc_row_g < n);\n\
                     const uint8_t* sc_base = is_asc ? x_sc : (is_bgsc ? sc_gate : sc_up);\n\
                     siphon_dsl::cp_async8_ca_zfill(base + kScOff + tid * 8u, sc_base + static_cast<uint64_t>(sc_valid ? sc_row_g : 0u) * static_cast<uint64_t>(n_blk) + sc_off, sc_valid ? sc_bytes : 0);\n\
                     siphon_dsl::cp_async_commit();\n\
                 }};\n\
                 if (stages > 0) load_stage(0, 0); else siphon_dsl::cp_async_commit();\n\
                 const int a_ld_row_off = static_cast<int>((lane & 7u) + 8u * ((lane >> 3u) & 1u));\n\
                 const int a_ld_u_half = static_cast<int>(lane >> 4u);\n\
                 const int b_ld_row_off = static_cast<int>(lane & 7u);\n\
                 const int b_ld_u_half = static_cast<int>((lane >> 3u) & 1u);\n\
                 const uint32_t a_sc_off = g + 8u * (t & 1u);\n\
                 float acc_g[4][2][4], acc_u[4][2][4];\n\
                 #pragma unroll\n\
                 for (int mi = 0; mi < 4; ++mi) {{\n\
                     #pragma unroll\n\
                     for (int ni = 0; ni < 2; ++ni) {{\n\
                         acc_g[mi][ni][0] = 0.0f; acc_g[mi][ni][1] = 0.0f; acc_g[mi][ni][2] = 0.0f; acc_g[mi][ni][3] = 0.0f;\n\
                         acc_u[mi][ni][0] = 0.0f; acc_u[mi][ni][1] = 0.0f; acc_u[mi][ni][2] = 0.0f; acc_u[mi][ni][3] = 0.0f;\n\
                     }}\n\
                 }}\n\
                 for (int s0 = 0; s0 < stages; s0 += kStages) {{\n\
                     #pragma unroll\n\
                     for (int st = 0; st < kStages; ++st) {{\n\
                         const int s = s0 + st;\n\
                         if (s < stages) {{\n\
                             siphon_dsl::cp_async_wait_n<0>();\n\
                             __syncthreads();\n\
                             const int next_s = s + 1;\n\
                             if (next_s < stages) load_stage(next_s, st ^ 1); else siphon_dsl::cp_async_commit();\n\
                             const uint32_t st_addr = smem0 + static_cast<uint32_t>(st * kStageBytes);\n\
                             const uint32_t a_addr = st_addr, bg_addr = st_addr + kAValBytes, bu_addr = st_addr + kAValBytes + kBgValBytes;\n\
                             const uint32_t* a_sc_u32  = reinterpret_cast<const uint32_t*>(smem + st * kStageBytes + kScOff);\n\
                             const uint32_t* bg_sc_u32 = reinterpret_cast<const uint32_t*>(smem + st * kStageBytes + kScOff + kAScBytes);\n\
                             const uint32_t* bu_sc_u32 = reinterpret_cast<const uint32_t*>(smem + st * kStageBytes + kScOff + kAScBytes + kBgScBytes);\n\
                             #pragma unroll 1\n\
                             for (int sub = 0; sub < 2; ++sub) {{\n\
                                 uint32_t bg_frag[2][2], bu_frag[2][2], sbg[2], sbu[2];\n\
                                 #pragma unroll\n\
                                 for (int ni = 0; ni < 2; ++ni) {{\n\
                                     const int b_row = static_cast<int>(warp_n * 16u) + ni * 8 + b_ld_row_off;\n\
                                     const uint32_t b_smem_off = static_cast<uint32_t>(siphon_dsl::q_offset(b_row, 2 * sub + b_ld_u_half));\n\
                                     siphon_dsl::ldmatrix_x2_smem(bg_frag[ni], bg_addr + b_smem_off);\n\
                                     siphon_dsl::ldmatrix_x2_smem(bu_frag[ni], bu_addr + b_smem_off);\n\
                                     const uint32_t sc_idx = (warp_n * 16u + static_cast<uint32_t>(ni) * 8u + g) * 2u + static_cast<uint32_t>(sub);\n\
                                     sbg[ni] = bg_sc_u32[sc_idx]; sbu[ni] = bu_sc_u32[sc_idx];\n\
                                 }}\n\
                                 #pragma unroll\n\
                                 for (int mi = 0; mi < 4; ++mi) {{\n\
                                     uint32_t a_frag[4];\n\
                                     const int a_row = static_cast<int>(warp_m * 64u) + mi * 16 + a_ld_row_off;\n\
                                     siphon_dsl::ldmatrix_x4_smem(a_frag, a_addr + static_cast<uint32_t>(siphon_dsl::q_offset(a_row, 2 * sub + a_ld_u_half)));\n\
                                     const uint32_t sa = a_sc_u32[(warp_m * 64u + static_cast<uint32_t>(mi) * 16u + a_sc_off) * 2u + static_cast<uint32_t>(sub)];\n\
                                     #pragma unroll\n\
                                     for (int ni = 0; ni < 2; ++ni) {{\n\
                                         siphon_dsl::mma_mxf4nvf4_m16n8k64(acc_g[mi][ni], a_frag, bg_frag[ni][0], bg_frag[ni][1], sa, sbg[ni]);\n\
                                         siphon_dsl::mma_mxf4nvf4_m16n8k64(acc_u[mi][ni], a_frag, bu_frag[ni][0], bu_frag[ni][1], sa, sbu[ni]);\n\
                                     }}\n\
                                 }}\n\
                             }}\n\
                         }}\n\
                     }}\n\
                 }}\n\
                 siphon_dsl::cp_async_wait_n<0>();\n\
                 #pragma unroll\n\
                 for (uint32_t mi = 0u; mi < 4u; ++mi) {{\n\
                     const uint32_t r0_loc = warp_m * 64u + mi * 16u + g, r1_loc = r0_loc + 8u;\n\
                     const uint32_t r0 = m0 + r0_loc, r1 = m0 + r1_loc;\n\
                     const float xo0 = sh_x_outer[r0_loc], xo1 = sh_x_outer[r1_loc];\n\
                     const float sg0 = xo0 * gs2_gate, su0 = xo0 * gs2_up, sg1 = xo1 * gs2_gate, su1 = xo1 * gs2_up;\n\
                     if (r0 < m) {{\n\
                         __nv_bfloat16* yr0 = y + static_cast<uint64_t>(r0) * static_cast<uint64_t>(n);\n\
                         const bool aligned0 = ((n & 1u) == 0u) || ((r0 & 1u) == 0u);\n\
                         #pragma unroll\n\
                         for (uint32_t ni = 0u; ni < 2u; ++ni) {{\n\
                             const uint32_t c0 = n0 + warp_n * 16u + ni * 8u + 2u * t;\n\
                             const float v0 = siphon_dsl::fast_silu_f32(acc_g[mi][ni][0] * sg0) * (acc_u[mi][ni][0] * su0);\n\
                             const float v1 = siphon_dsl::fast_silu_f32(acc_g[mi][ni][1] * sg0) * (acc_u[mi][ni][1] * su0);\n\
                             if (aligned0 && (c0 + 1u < n)) *reinterpret_cast<uint32_t*>(yr0 + c0) = siphon_dsl::pack_bf16x2(v0, v1);\n\
                             else {{ if (c0 < n) yr0[c0] = __float2bfloat16_rn(v0); if (c0 + 1u < n) yr0[c0 + 1u] = __float2bfloat16_rn(v1); }}\n\
                         }}\n\
                     }}\n\
                     if (r1 < m) {{\n\
                         __nv_bfloat16* yr1 = y + static_cast<uint64_t>(r1) * static_cast<uint64_t>(n);\n\
                         const bool aligned1 = ((n & 1u) == 0u) || ((r1 & 1u) == 0u);\n\
                         #pragma unroll\n\
                         for (uint32_t ni = 0u; ni < 2u; ++ni) {{\n\
                             const uint32_t c0 = n0 + warp_n * 16u + ni * 8u + 2u * t;\n\
                             const float v2 = siphon_dsl::fast_silu_f32(acc_g[mi][ni][2] * sg1) * (acc_u[mi][ni][2] * su1);\n\
                             const float v3 = siphon_dsl::fast_silu_f32(acc_g[mi][ni][3] * sg1) * (acc_u[mi][ni][3] * su1);\n\
                             if (aligned1 && (c0 + 1u < n)) *reinterpret_cast<uint32_t*>(yr1 + c0) = siphon_dsl::pack_bf16x2(v2, v3);\n\
                             else {{ if (c0 < n) yr1[c0] = __float2bfloat16_rn(v2); if (c0 + 1u < n) yr1[c0 + 1u] = __float2bfloat16_rn(v3); }}\n\
                         }}\n\
                     }}\n\
                 }}\n\
             #else\n\
                 (void)x_u8; (void)x_sc; (void)x_outer; (void)w_gate; (void)sc_gate; (void)w_up; (void)sc_up; (void)y;\n\
                 (void)gs2_gate; (void)gs2_up; (void)m; (void)n; (void)k;\n\
             #endif"
        );
        return;
    }

    if fusion == OutputFusion::MultiConcat {
        emit_qkvg_mux_cuda(out, 128, 7, "bx", true);
    } else {
        let _ = writeln!(out, "    const uint32_t n0 = bx * 128u;");
    }
    let _ = writeln!(
        out,
        "    constexpr int kBm = 128, kBk = 128, kStages = 2;\n\
             constexpr int kAValBytes = 8192, kBValBytes = 8192, kAScBytes = 1024, kStageBytes = 18432;\n\
             __shared__ __align__(128) uint8_t smem[kStages * kStageBytes];\n\
             __shared__ float sh_x_outer[kBm];\n\
             const uint32_t tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;\n\
             const uint32_t g = lane >> 2u, t = lane & 3u, warp_m = warp >> 2u, warp_n = warp & 3u;\n\
             const uint32_t m0 = by * kBm, half_k = k >> 1u, n_blk = k >> 4u;\n\
             const int stages = static_cast<int>((k + kBk - 1u) / kBk);\n\
             if (tid < kBm) {{ const uint32_t r = m0 + tid; sh_x_outer[tid] = (r < m) ? x_outer[r] : 0.0f; }}\n\
             const uint32_t smem0 = siphon_dsl::smem_addr(smem);\n\
             auto load_stage = [&](int s, int st) {{\n\
                 const uint32_t base = smem0 + static_cast<uint32_t>(st * kStageBytes);\n\
                 const int ld_r0 = static_cast<int>(tid >> 2u), ld_u = static_cast<int>(tid & 3u);\n\
                 const int v_off = s * 64 + ld_u * 16;\n\
                 const int v_rem = static_cast<int>(half_k) - v_off;\n\
                 const int v_bytes = v_rem >= 16 ? 16 : (v_rem > 0 ? v_rem : 0);\n\
                 const uint32_t ar0 = m0 + static_cast<uint32_t>(ld_r0), ar1 = ar0 + 64u;\n\
                 siphon_dsl::cp_async16_ca_zfill(base + static_cast<uint32_t>(siphon_dsl::q_offset(ld_r0, ld_u)), x_u8 + static_cast<uint64_t>(ar0 < m ? ar0 : 0u) * static_cast<uint64_t>(half_k) + v_off, (ar0 < m) ? v_bytes : 0);\n\
                 siphon_dsl::cp_async16_ca_zfill(base + static_cast<uint32_t>(siphon_dsl::q_offset(ld_r0 + 64, ld_u)), x_u8 + static_cast<uint64_t>(ar1 < m ? ar1 : 0u) * static_cast<uint64_t>(half_k) + v_off, (ar1 < m) ? v_bytes : 0);\n\
                 const uint32_t br0 = n0 + static_cast<uint32_t>(ld_r0), br1 = br0 + 64u;\n\
                 siphon_dsl::cp_async16_cg_zfill(base + static_cast<uint32_t>(kAValBytes + siphon_dsl::q_offset(ld_r0, ld_u)), w_u8 + static_cast<uint64_t>(br0 < n ? br0 : 0u) * static_cast<uint64_t>(half_k) + v_off, (br0 < n) ? v_bytes : 0);\n\
                 siphon_dsl::cp_async16_cg_zfill(base + static_cast<uint32_t>(kAValBytes + siphon_dsl::q_offset(ld_r0 + 64, ld_u)), w_u8 + static_cast<uint64_t>(br1 < n ? br1 : 0u) * static_cast<uint64_t>(half_k) + v_off, (br1 < n) ? v_bytes : 0);\n\
                 const int sc_off = s * 8;\n\
                 const int sc_rem = static_cast<int>(n_blk) - sc_off;\n\
                 const int sc_bytes = sc_rem >= 8 ? 8 : (sc_rem > 0 ? sc_rem : 0);\n\
                 const bool as_lane = (tid < 128u);\n\
                 const uint32_t sc_r = tid & 127u;\n\
                 const uint32_t sc_row_g = as_lane ? (m0 + sc_r) : (n0 + sc_r);\n\
                 const bool sc_valid = as_lane ? (sc_row_g < m) : (sc_row_g < n);\n\
                 const uint8_t* sc_src = (as_lane ? x_sc : sc_u8) + static_cast<uint64_t>(sc_valid ? sc_row_g : 0u) * static_cast<uint64_t>(n_blk) + sc_off;\n\
                 siphon_dsl::cp_async8_ca_zfill(base + static_cast<uint32_t>(kAValBytes + kBValBytes) + tid * 8u, sc_src, sc_valid ? sc_bytes : 0);\n\
                 siphon_dsl::cp_async_commit();\n\
             }};\n\
             if (stages > 0) load_stage(0, 0); else siphon_dsl::cp_async_commit();\n\
             const int a_ld_row_off = static_cast<int>((lane & 7u) + 8u * ((lane >> 3u) & 1u));\n\
             const int a_ld_u_half = static_cast<int>(lane >> 4u);\n\
             const int b_ld_row_off = static_cast<int>(lane & 7u);\n\
             const int b_ld_u_half = static_cast<int>((lane >> 3u) & 1u);\n\
             const uint32_t a_sc_off = g + 8u * (t & 1u);\n\
             float acc[4][4][4];\n\
             #pragma unroll\n\
             for (int mi = 0; mi < 4; ++mi) {{\n\
                 #pragma unroll\n\
                 for (int ni = 0; ni < 4; ++ni) {{\n\
                     acc[mi][ni][0] = 0.0f; acc[mi][ni][1] = 0.0f; acc[mi][ni][2] = 0.0f; acc[mi][ni][3] = 0.0f;\n\
                 }}\n\
             }}\n\
             for (int s0 = 0; s0 < stages; s0 += kStages) {{\n\
                 #pragma unroll\n\
                 for (int st = 0; st < kStages; ++st) {{\n\
                     const int s = s0 + st;\n\
                     if (s < stages) {{\n\
                         siphon_dsl::cp_async_wait_n<0>();\n\
                         __syncthreads();\n\
                         const int next_s = s + 1;\n\
                         if (next_s < stages) load_stage(next_s, st ^ 1); else siphon_dsl::cp_async_commit();\n\
                         const uint32_t st_addr = smem0 + static_cast<uint32_t>(st * kStageBytes);\n\
                         const uint32_t a_addr = st_addr, b_addr = st_addr + kAValBytes;\n\
                         const uint32_t* a_sc_u32 = reinterpret_cast<const uint32_t*>(smem + st * kStageBytes + kAValBytes + kBValBytes);\n\
                         const uint32_t* b_sc_u32 = reinterpret_cast<const uint32_t*>(smem + st * kStageBytes + kAValBytes + kBValBytes + kAScBytes);\n\
                         #pragma unroll 1\n\
                         for (int sub = 0; sub < 2; ++sub) {{\n\
                             uint32_t b_frag[4][2], sb[4];\n\
                             #pragma unroll\n\
                             for (int ni = 0; ni < 4; ++ni) {{\n\
                                 const int b_row = static_cast<int>(warp_n * 32u) + ni * 8 + b_ld_row_off;\n\
                                 siphon_dsl::ldmatrix_x2_smem(b_frag[ni], b_addr + static_cast<uint32_t>(siphon_dsl::q_offset(b_row, 2 * sub + b_ld_u_half)));\n\
                                 sb[ni] = b_sc_u32[(warp_n * 32u + static_cast<uint32_t>(ni) * 8u + g) * 2u + static_cast<uint32_t>(sub)];\n\
                             }}\n\
                             #pragma unroll\n\
                             for (int mi = 0; mi < 4; ++mi) {{\n\
                                 uint32_t a_frag[4];\n\
                                 const int a_row = static_cast<int>(warp_m * 64u) + mi * 16 + a_ld_row_off;\n\
                                 siphon_dsl::ldmatrix_x4_smem(a_frag, a_addr + static_cast<uint32_t>(siphon_dsl::q_offset(a_row, 2 * sub + a_ld_u_half)));\n\
                                 const uint32_t sa = a_sc_u32[(warp_m * 64u + static_cast<uint32_t>(mi) * 16u + a_sc_off) * 2u + static_cast<uint32_t>(sub)];\n\
                                 #pragma unroll\n\
                                 for (int ni = 0; ni < 4; ++ni) {{\n\
                                     siphon_dsl::mma_mxf4nvf4_m16n8k64(acc[mi][ni], a_frag, b_frag[ni][0], b_frag[ni][1], sa, sb[ni]);\n\
                                 }}\n\
                             }}\n\
                         }}\n\
                     }}\n\
                 }}\n\
             }}\n\
             siphon_dsl::cp_async_wait_n<0>();\n\
             #pragma unroll\n\
             for (uint32_t mi = 0u; mi < 4u; ++mi) {{\n\
                 const uint32_t r0_loc = warp_m * 64u + mi * 16u + g, r1_loc = r0_loc + 8u;\n\
                 const uint32_t r0 = m0 + r0_loc, r1 = m0 + r1_loc;\n\
                 const float sc0 = sh_x_outer[r0_loc] * gs2, sc1 = sh_x_outer[r1_loc] * gs2;\n\
                 if (r0 < m) {{\n\
                     __nv_bfloat16* yr0 = y + static_cast<uint64_t>(r0) * static_cast<uint64_t>(n);\n\
                     const bool aligned0 = ((n & 1u) == 0u) || ((r0 & 1u) == 0u);\n\
                     #pragma unroll\n\
                     for (uint32_t ni = 0u; ni < 4u; ++ni) {{\n\
                         const uint32_t c0 = n0 + warp_n * 32u + ni * 8u + 2u * t;\n\
                         if (aligned0 && (c0 + 1u < n)) *reinterpret_cast<uint32_t*>(yr0 + c0) = siphon_dsl::pack_bf16x2(acc[mi][ni][0] * sc0, acc[mi][ni][1] * sc0);\n\
                         else {{ if (c0 < n) yr0[c0] = __float2bfloat16_rn(acc[mi][ni][0] * sc0); if (c0 + 1u < n) yr0[c0 + 1u] = __float2bfloat16_rn(acc[mi][ni][1] * sc0); }}\n\
                     }}\n\
                 }}\n\
                 if (r1 < m) {{\n\
                     __nv_bfloat16* yr1 = y + static_cast<uint64_t>(r1) * static_cast<uint64_t>(n);\n\
                     const bool aligned1 = ((n & 1u) == 0u) || ((r1 & 1u) == 0u);\n\
                     #pragma unroll\n\
                     for (uint32_t ni = 0u; ni < 4u; ++ni) {{\n\
                         const uint32_t c0 = n0 + warp_n * 32u + ni * 8u + 2u * t;\n\
                         if (aligned1 && (c0 + 1u < n)) *reinterpret_cast<uint32_t*>(yr1 + c0) = siphon_dsl::pack_bf16x2(acc[mi][ni][2] * sc1, acc[mi][ni][3] * sc1);\n\
                         else {{ if (c0 < n) yr1[c0] = __float2bfloat16_rn(acc[mi][ni][2] * sc1); if (c0 + 1u < n) yr1[c0 + 1u] = __float2bfloat16_rn(acc[mi][ni][3] * sc1); }}\n\
                     }}\n\
                 }}\n\
             }}\n\
         #else"
    );
    if fusion == OutputFusion::MultiConcat {
        let _ = writeln!(
            out,
            "    (void)x_u8; (void)x_sc; (void)x_outer; (void)w_q; (void)sc_q; (void)w_k; (void)sc_k;\n\
                 (void)w_v; (void)sc_v; (void)w_g; (void)sc_g; (void)y_q; (void)y_k; (void)y_v; (void)y_g;\n\
                 (void)gs2_q; (void)gs2_k; (void)gs2_v; (void)gs2_g; (void)m; (void)n_q; (void)n_kv; (void)k;\n\
             #endif"
        );
    } else {
        let _ = writeln!(
            out,
            "    (void)x_u8; (void)x_sc; (void)x_outer; (void)w_u8; (void)sc_u8; (void)y; (void)gs2; (void)m; (void)n; (void)k;\n\
             #endif"
        );
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "Emits Ada/Blackwell sm_89+ 660-TFLOPS W4A8 prefill GEMMs across Single, MultiConcat, and DualSwiGlu."
)]
fn emit_w4a8_prefill_body(out: &mut String, fusion: OutputFusion) {
    let _ = writeln!(out, "#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890");
    emit_l2_swizzle_bx_by_cuda(out);
    if fusion == OutputFusion::DualSwiGlu {
        let _ = writeln!(
            out,
            "    constexpr int kBm = 128, kBn = 64, kBk = 64, kStages = 2;\n\
                 constexpr int kABytes = 8192, kBgBytes = 4096, kBuBytes = 4096;\n\
                 constexpr int kBgSpairBytes = 512, kBuSpairBytes = 512;\n\
                 constexpr int kSpairOff = kABytes + kBgBytes + kBuBytes;\n\
                 constexpr int kStageBytes = kSpairOff + kBgSpairBytes + kBuSpairBytes;\n\
                 __shared__ __align__(128) uint8_t smem[kStages * kStageBytes];\n\
                 __shared__ float sh_x_scale[kBm];\n\
                 const uint32_t tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u, t = lane & 3u;\n\
                 const uint32_t warp_m = warp >> 2u, warp_n = warp & 3u;\n\
                 const uint32_t n0 = bx * kBn;\n\
                 if (n0 >= n) return;\n\
                 const uint32_t m0 = by * kBm;\n\
                 const int stages = static_cast<int>((k + kBk - 1u) / kBk);\n\
                 if (tid < kBm) {{ const uint32_t r = m0 + tid; sh_x_scale[tid] = (r < m) ? x_scale[r] : 0.0f; }}\n\
                 const uint32_t smem0 = siphon_dsl::smem_addr(smem);\n\
                 auto load_a_stage = [&](int s, int st) {{\n\
                     const uint32_t base = smem0 + static_cast<uint32_t>(st * kStageBytes);\n\
                     const int a_ld_r = static_cast<int>(tid >> 2u), a_ld_u = static_cast<int>(tid & 3u);\n\
                     const int a_off = s * kBk + a_ld_u * 16;\n\
                     const int a_rem = static_cast<int>(k) - a_off;\n\
                     const int a_bytes = (a_rem >= 16) ? 16 : (a_rem > 0 ? a_rem : 0);\n\
                     const uint32_t ar0 = m0 + static_cast<uint32_t>(a_ld_r), ar1 = ar0 + 64u;\n\
                     siphon_dsl::cp_async16_cg_zfill(base + static_cast<uint32_t>(siphon_dsl::q_offset(a_ld_r, a_ld_u)), x_fp8 + static_cast<uint64_t>(ar0 < m ? ar0 : 0u) * static_cast<uint64_t>(k) + a_off, (ar0 < m) ? a_bytes : 0);\n\
                     siphon_dsl::cp_async16_cg_zfill(base + static_cast<uint32_t>(siphon_dsl::q_offset(a_ld_r + 64, a_ld_u)), x_fp8 + static_cast<uint64_t>(ar1 < m ? ar1 : 0u) * static_cast<uint64_t>(k) + a_off, (ar1 < m) ? a_bytes : 0);\n\
                     siphon_dsl::cp_async_commit();\n\
                 }};\n\
                 if (stages > 0) {{\n\
                     load_a_stage(0, 0);\n\
                     const bool is_up = (tid >= 128u);\n\
                     const int b_unp_nr = static_cast<int>((tid & 127u) >> 1u), b_unp_hk = static_cast<int>(tid & 1u);\n\
                     uint4 wv0; uint32_t sc0;\n\
                     siphon_dsl::w4a8_load_nvfp4_pair(is_up ? w_up : w_gate, is_up ? sc_up : sc_gate, n0 + static_cast<uint32_t>(b_unp_nr), n, k, k >> 1u, k >> 4u, static_cast<uint32_t>(b_unp_hk * 32), wv0, sc0);\n\
                     siphon_dsl::w4a8_unpack_pair_to_smem(wv0, sc0, smem + (is_up ? (kABytes + kBgBytes) : kABytes), reinterpret_cast<float*>(smem + (is_up ? (kSpairOff + kBgSpairBytes) : kSpairOff)) + b_unp_hk * kBn + b_unp_nr, b_unp_nr, b_unp_hk);\n\
                     siphon_dsl::cp_async_wait_n<0>();\n\
                     __syncthreads();\n\
                 }}\n\
                 float acc_g[4][2][4], acc_u[4][2][4];\n\
                 #pragma unroll\n\
                 for (int mi = 0; mi < 4; ++mi) {{\n\
                     #pragma unroll\n\
                     for (int ni = 0; ni < 2; ++ni) {{\n\
                         acc_g[mi][ni][0] = 0.0f; acc_g[mi][ni][1] = 0.0f; acc_g[mi][ni][2] = 0.0f; acc_g[mi][ni][3] = 0.0f;\n\
                         acc_u[mi][ni][0] = 0.0f; acc_u[mi][ni][1] = 0.0f; acc_u[mi][ni][2] = 0.0f; acc_u[mi][ni][3] = 0.0f;\n\
                     }}\n\
                 }}\n\
                 for (int s = 0; s < stages; ++s) {{\n\
                     const int st = s & 1, next_s = s + 1;\n\
                     const bool has_next = (next_s < stages);\n\
                     if (has_next) load_a_stage(next_s, st ^ 1);\n\
                     const uint32_t st_addr = smem0 + static_cast<uint32_t>(st * kStageBytes);\n\
                     const int a_ld_row_off = static_cast<int>(lane & 15u), a_ld_u_half = static_cast<int>(lane >> 4u);\n\
                     const int b_ld_row_off = static_cast<int>(lane & 7u), b_ld_u_half = static_cast<int>((lane >> 3u) & 1u);\n\
                     #pragma unroll 1\n\
                     for (int hk = 0; hk < 2; ++hk) {{\n\
                         uint32_t a_frag[4][4];\n\
                         #pragma unroll\n\
                         for (int mi = 0; mi < 4; ++mi) {{\n\
                             const int a_row = static_cast<int>(warp_m * 64u) + mi * 16 + a_ld_row_off;\n\
                             siphon_dsl::ldmatrix_x4_smem(a_frag[mi], st_addr + static_cast<uint32_t>(siphon_dsl::q_offset(a_row, 2 * hk + a_ld_u_half)));\n\
                         }}\n\
                         const uint32_t sp_g_addr = st_addr + static_cast<uint32_t>(kSpairOff) + (static_cast<uint32_t>(hk) * 32u + warp_n * 8u + t) * 8u;\n\
                         #pragma unroll\n\
                         for (int ni = 0; ni < 2; ++ni) {{\n\
                             uint32_t bgf[2], buf[2];\n\
                             const int b_row = static_cast<int>(warp_n * 16u) + ni * 8 + b_ld_row_off;\n\
                             const uint32_t boff = static_cast<uint32_t>(siphon_dsl::q_offset(b_row, 2 * hk + b_ld_u_half));\n\
                             siphon_dsl::ldmatrix_x2_smem(bgf, st_addr + static_cast<uint32_t>(kABytes) + boff);\n\
                             siphon_dsl::ldmatrix_x2_smem(buf, st_addr + static_cast<uint32_t>(kABytes + kBgBytes) + boff);\n\
                             const float2 sbg = siphon_dsl::lds_float2(sp_g_addr + static_cast<uint32_t>(ni) * 32u);\n\
                             const float2 sbu = siphon_dsl::lds_float2(sp_g_addr + static_cast<uint32_t>(kBgSpairBytes + ni * 32));\n\
                             #pragma unroll\n\
                             for (int mi = 0; mi < 4; ++mi) {{\n\
                                 uint32_t hg0, hg1, hu0, hu1;\n\
                                 siphon_dsl::mma_fp8_m16n8k32_f16_zero(hg0, hg1, a_frag[mi], bgf[0], bgf[1]);\n\
                                 siphon_dsl::mma_fp8_m16n8k32_f16_zero(hu0, hu1, a_frag[mi], buf[0], buf[1]);\n\
                                 siphon_dsl::f16x4_fma_cols(acc_g[mi][ni], hg0, hg1, sbg.x, sbg.y);\n\
                                 siphon_dsl::f16x4_fma_cols(acc_u[mi][ni], hu0, hu1, sbu.x, sbu.y);\n\
                             }}\n\
                         }}\n\
                     }}\n\
                     if (has_next) {{\n\
                         const bool is_up = (tid >= 128u);\n\
                         const int b_unp_nr = static_cast<int>((tid & 127u) >> 1u), b_unp_hk = static_cast<int>(tid & 1u);\n\
                         uint4 next_wv; uint32_t next_sc;\n\
                         siphon_dsl::w4a8_load_nvfp4_pair(is_up ? w_up : w_gate, is_up ? sc_up : sc_gate, n0 + static_cast<uint32_t>(b_unp_nr), n, k, k >> 1u, k >> 4u, static_cast<uint32_t>(next_s * kBk + b_unp_hk * 32), next_wv, next_sc);\n\
                         uint8_t* next_smem = smem + (st ^ 1) * kStageBytes;\n\
                         siphon_dsl::w4a8_unpack_pair_to_smem(next_wv, next_sc, next_smem + (is_up ? (kABytes + kBgBytes) : kABytes), reinterpret_cast<float*>(next_smem + (is_up ? (kSpairOff + kBgSpairBytes) : kSpairOff)) + b_unp_hk * kBn + b_unp_nr, b_unp_nr, b_unp_hk);\n\
                         siphon_dsl::cp_async_wait_n<0>();\n\
                         __syncthreads();\n\
                     }}\n\
                 }}\n\
                 #pragma unroll\n\
                 for (uint32_t mi = 0u; mi < 4u; ++mi) {{\n\
                     const uint32_t r0_loc = warp_m * 64u + mi * 16u + (lane >> 2u), r1_loc = r0_loc + 8u;\n\
                     const uint32_t r0 = m0 + r0_loc, r1 = m0 + r1_loc;\n\
                     const float xs0 = sh_x_scale[r0_loc], xs1 = sh_x_scale[r1_loc];\n\
                     const float sg0 = xs0 * gs2_gate, su0 = xs0 * gs2_up, sg1 = xs1 * gs2_gate, su1 = xs1 * gs2_up;\n\
                     if (r0 < m) {{\n\
                         __nv_bfloat16* yr0 = y + static_cast<uint64_t>(r0) * static_cast<uint64_t>(n);\n\
                         const bool aligned0 = ((n & 1u) == 0u) || ((r0 & 1u) == 0u);\n\
                         #pragma unroll\n\
                         for (uint32_t ni = 0u; ni < 2u; ++ni) {{\n\
                             const uint32_t c0 = n0 + warp_n * 16u + ni * 8u + 2u * t;\n\
                             const float v0 = siphon_dsl::fast_silu_f32(acc_g[mi][ni][0] * sg0) * (acc_u[mi][ni][0] * su0);\n\
                             const float v1 = siphon_dsl::fast_silu_f32(acc_g[mi][ni][1] * sg0) * (acc_u[mi][ni][1] * su0);\n\
                             if (aligned0 && (c0 + 1u < n)) *reinterpret_cast<uint32_t*>(yr0 + c0) = siphon_dsl::pack_bf16x2(v0, v1);\n\
                             else {{ if (c0 < n) yr0[c0] = __float2bfloat16_rn(v0); if (c0 + 1u < n) yr0[c0 + 1u] = __float2bfloat16_rn(v1); }}\n\
                         }}\n\
                     }}\n\
                     if (r1 < m) {{\n\
                         __nv_bfloat16* yr1 = y + static_cast<uint64_t>(r1) * static_cast<uint64_t>(n);\n\
                         const bool aligned1 = ((n & 1u) == 0u) || ((r1 & 1u) == 0u);\n\
                         #pragma unroll\n\
                         for (uint32_t ni = 0u; ni < 2u; ++ni) {{\n\
                             const uint32_t c0 = n0 + warp_n * 16u + ni * 8u + 2u * t;\n\
                             const float v2 = siphon_dsl::fast_silu_f32(acc_g[mi][ni][2] * sg1) * (acc_u[mi][ni][2] * su1);\n\
                             const float v3 = siphon_dsl::fast_silu_f32(acc_g[mi][ni][3] * sg1) * (acc_u[mi][ni][3] * su1);\n\
                             if (aligned1 && (c0 + 1u < n)) *reinterpret_cast<uint32_t*>(yr1 + c0) = siphon_dsl::pack_bf16x2(v2, v3);\n\
                             else {{ if (c0 < n) yr1[c0] = __float2bfloat16_rn(v2); if (c0 + 1u < n) yr1[c0 + 1u] = __float2bfloat16_rn(v3); }}\n\
                         }}\n\
                     }}\n\
                 }}\n\
             #else\n\
                 (void)x_fp8; (void)x_scale; (void)w_gate; (void)sc_gate; (void)w_up; (void)sc_up; (void)y;\n\
                 (void)gs2_gate; (void)gs2_up; (void)m; (void)n; (void)k;\n\
             #endif"
        );
        return;
    }

    if fusion == OutputFusion::MultiConcat {
        emit_qkvg_mux_cuda(out, 128, 7, "bx", true);
    } else {
        let _ = writeln!(
            out,
            "    const uint32_t n0 = bx * 128u;\n    if (n0 >= n) return;"
        );
    }
    let _ = writeln!(
        out,
        "    constexpr int kBm = 128, kBn = 128, kBk = 64, kStages = 2;\n\
             constexpr int kABytes = 8192, kBBytes = 8192, kSpairBytes = 1024;\n\
             constexpr int kStageBytes = kABytes + kBBytes + kSpairBytes;\n\
             __shared__ __align__(128) uint8_t smem[kStages * kStageBytes];\n\
             __shared__ float sh_x_scale[kBm];\n\
             const uint32_t tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u, t = lane & 3u;\n\
             const uint32_t warp_m = warp >> 2u, warp_n = warp & 3u;\n\
             const uint32_t m0 = by * kBm;\n\
             const int stages = static_cast<int>((k + kBk - 1u) / kBk);\n\
             if (tid < kBm) {{ const uint32_t r = m0 + tid; sh_x_scale[tid] = (r < m) ? x_scale[r] : 0.0f; }}\n\
             const uint32_t smem0 = siphon_dsl::smem_addr(smem);\n\
             auto load_a_stage = [&](int s, int st) {{\n\
                 const uint32_t base = smem0 + static_cast<uint32_t>(st * kStageBytes);\n\
                 const int a_ld_r = static_cast<int>(tid >> 2u), a_ld_u = static_cast<int>(tid & 3u);\n\
                 const int a_off = s * kBk + a_ld_u * 16;\n\
                 const int a_rem = static_cast<int>(k) - a_off;\n\
                 const int a_bytes = (a_rem >= 16) ? 16 : (a_rem > 0 ? a_rem : 0);\n\
                 const uint32_t ar0 = m0 + static_cast<uint32_t>(a_ld_r), ar1 = ar0 + 64u;\n\
                 siphon_dsl::cp_async16_cg_zfill(base + static_cast<uint32_t>(siphon_dsl::q_offset(a_ld_r, a_ld_u)), x_fp8 + static_cast<uint64_t>(ar0 < m ? ar0 : 0u) * static_cast<uint64_t>(k) + a_off, (ar0 < m) ? a_bytes : 0);\n\
                 siphon_dsl::cp_async16_cg_zfill(base + static_cast<uint32_t>(siphon_dsl::q_offset(a_ld_r + 64, a_ld_u)), x_fp8 + static_cast<uint64_t>(ar1 < m ? ar1 : 0u) * static_cast<uint64_t>(k) + a_off, (ar1 < m) ? a_bytes : 0);\n\
                 siphon_dsl::cp_async_commit();\n\
             }};\n\
             if (stages > 0) {{\n\
                 load_a_stage(0, 0);\n\
                 const int b_unp_nr = static_cast<int>(tid >> 1u), b_unp_hk = static_cast<int>(tid & 1u);\n\
                 uint4 wv0; uint32_t sc0;\n\
                 siphon_dsl::w4a8_load_nvfp4_pair(w_u8, sc_u8, n0 + static_cast<uint32_t>(b_unp_nr), n, k, k >> 1u, k >> 4u, static_cast<uint32_t>(b_unp_hk * 32), wv0, sc0);\n\
                 siphon_dsl::w4a8_unpack_pair_to_smem(wv0, sc0, smem + kABytes, reinterpret_cast<float*>(smem + kABytes + kBBytes) + b_unp_hk * kBn + b_unp_nr, b_unp_nr, b_unp_hk);\n\
                 siphon_dsl::cp_async_wait_n<0>();\n\
                 __syncthreads();\n\
             }}\n\
             float acc[4][4][4];\n\
             #pragma unroll\n\
             for (int mi = 0; mi < 4; ++mi) {{\n\
                 #pragma unroll\n\
                 for (int ni = 0; ni < 4; ++ni) {{\n\
                     acc[mi][ni][0] = 0.0f; acc[mi][ni][1] = 0.0f; acc[mi][ni][2] = 0.0f; acc[mi][ni][3] = 0.0f;\n\
                 }}\n\
             }}\n\
             for (int s = 0; s < stages; ++s) {{\n\
                 const int st = s & 1, next_s = s + 1;\n\
                 const bool has_next = (next_s < stages);\n\
                 if (has_next) load_a_stage(next_s, st ^ 1);\n\
                 const uint32_t st_addr = smem0 + static_cast<uint32_t>(st * kStageBytes);\n\
                 const int a_ld_row_off = static_cast<int>(lane & 15u), a_ld_u_half = static_cast<int>(lane >> 4u);\n\
                 const int b_ld_row_off = static_cast<int>(lane & 7u), b_ld_u_half = static_cast<int>((lane >> 3u) & 1u);\n\
                 #pragma unroll 1\n\
                 for (int hk = 0; hk < 2; ++hk) {{\n\
                     uint32_t a_frag[4][4];\n\
                     #pragma unroll\n\
                     for (int mi = 0; mi < 4; ++mi) {{\n\
                         const int a_row = static_cast<int>(warp_m * 64u) + mi * 16 + a_ld_row_off;\n\
                         siphon_dsl::ldmatrix_x4_smem(a_frag[mi], st_addr + static_cast<uint32_t>(siphon_dsl::q_offset(a_row, 2 * hk + a_ld_u_half)));\n\
                     }}\n\
                     const uint32_t sp_addr = st_addr + static_cast<uint32_t>(kABytes + kBBytes) + (static_cast<uint32_t>(hk) * 64u + warp_n * 16u + t) * 8u;\n\
                     #pragma unroll\n\
                     for (int ni = 0; ni < 4; ++ni) {{\n\
                         uint32_t bf[2];\n\
                         const int b_row = static_cast<int>(warp_n * 32u) + ni * 8 + b_ld_row_off;\n\
                         siphon_dsl::ldmatrix_x2_smem(bf, st_addr + static_cast<uint32_t>(kABytes + siphon_dsl::q_offset(b_row, 2 * hk + b_ld_u_half)));\n\
                         const float2 sb = siphon_dsl::lds_float2(sp_addr + static_cast<uint32_t>(ni) * 32u);\n\
                         #pragma unroll\n\
                         for (int mi = 0; mi < 4; ++mi) {{\n\
                             uint32_t h0, h1;\n\
                             siphon_dsl::mma_fp8_m16n8k32_f16_zero(h0, h1, a_frag[mi], bf[0], bf[1]);\n\
                             siphon_dsl::f16x4_fma_cols(acc[mi][ni], h0, h1, sb.x, sb.y);\n\
                         }}\n\
                     }}\n\
                 }}\n\
                 if (has_next) {{\n\
                     const int b_unp_nr = static_cast<int>(tid >> 1u), b_unp_hk = static_cast<int>(tid & 1u);\n\
                     uint4 next_wv; uint32_t next_sc;\n\
                     siphon_dsl::w4a8_load_nvfp4_pair(w_u8, sc_u8, n0 + static_cast<uint32_t>(b_unp_nr), n, k, k >> 1u, k >> 4u, static_cast<uint32_t>(next_s * kBk + b_unp_hk * 32), next_wv, next_sc);\n\
                     uint8_t* next_smem = smem + (st ^ 1) * kStageBytes;\n\
                     siphon_dsl::w4a8_unpack_pair_to_smem(next_wv, next_sc, next_smem + kABytes, reinterpret_cast<float*>(next_smem + kABytes + kBBytes) + b_unp_hk * kBn + b_unp_nr, b_unp_nr, b_unp_hk);\n\
                     siphon_dsl::cp_async_wait_n<0>();\n\
                     __syncthreads();\n\
                 }}\n\
             }}\n\
             #pragma unroll\n\
             for (uint32_t mi = 0u; mi < 4u; ++mi) {{\n\
                 const uint32_t r0_loc = warp_m * 64u + mi * 16u + (lane >> 2u), r1_loc = r0_loc + 8u;\n\
                 const uint32_t r0 = m0 + r0_loc, r1 = m0 + r1_loc;\n\
                 const float sc0 = sh_x_scale[r0_loc] * gs2, sc1 = sh_x_scale[r1_loc] * gs2;\n\
                 if (r0 < m) {{\n\
                     __nv_bfloat16* yr0 = y + static_cast<uint64_t>(r0) * static_cast<uint64_t>(n);\n\
                     const bool aligned0 = ((n & 1u) == 0u) || ((r0 & 1u) == 0u);\n\
                     #pragma unroll\n\
                     for (uint32_t ni = 0u; ni < 4u; ++ni) {{\n\
                         const uint32_t c0 = n0 + warp_n * 32u + ni * 8u + 2u * t;\n\
                         if (aligned0 && (c0 + 1u < n)) *reinterpret_cast<uint32_t*>(yr0 + c0) = siphon_dsl::pack_bf16x2(acc[mi][ni][0] * sc0, acc[mi][ni][1] * sc0);\n\
                         else {{ if (c0 < n) yr0[c0] = __float2bfloat16_rn(acc[mi][ni][0] * sc0); if (c0 + 1u < n) yr0[c0 + 1u] = __float2bfloat16_rn(acc[mi][ni][1] * sc0); }}\n\
                     }}\n\
                 }}\n\
                 if (r1 < m) {{\n\
                     __nv_bfloat16* yr1 = y + static_cast<uint64_t>(r1) * static_cast<uint64_t>(n);\n\
                     const bool aligned1 = ((n & 1u) == 0u) || ((r1 & 1u) == 0u);\n\
                     #pragma unroll\n\
                     for (uint32_t ni = 0u; ni < 4u; ++ni) {{\n\
                         const uint32_t c0 = n0 + warp_n * 32u + ni * 8u + 2u * t;\n\
                         if (aligned1 && (c0 + 1u < n)) *reinterpret_cast<uint32_t*>(yr1 + c0) = siphon_dsl::pack_bf16x2(acc[mi][ni][2] * sc1, acc[mi][ni][3] * sc1);\n\
                         else {{ if (c0 < n) yr1[c0] = __float2bfloat16_rn(acc[mi][ni][2] * sc1); if (c0 + 1u < n) yr1[c0 + 1u] = __float2bfloat16_rn(acc[mi][ni][3] * sc1); }}\n\
                     }}\n\
                 }}\n\
             }}\n\
         #else"
    );
    if fusion == OutputFusion::MultiConcat {
        let _ = writeln!(
            out,
            "    (void)x_fp8; (void)x_scale; (void)w_q; (void)sc_q; (void)w_k; (void)sc_k;\n\
                 (void)w_v; (void)sc_v; (void)w_g; (void)sc_g; (void)y_q; (void)y_k; (void)y_v; (void)y_g;\n\
                 (void)gs2_q; (void)gs2_k; (void)gs2_v; (void)gs2_g; (void)m; (void)n_q; (void)n_kv; (void)k;\n\
             #endif"
        );
    } else {
        let _ = writeln!(
            out,
            "    (void)x_fp8; (void)x_scale; (void)w_u8; (void)sc_u8; (void)y; (void)gs2; (void)m; (void)n; (void)k;\n\
             #endif"
        );
    }
}

fn emit_w4a16_gemv_body(out: &mut String, fusion: OutputFusion) {
    if fusion == OutputFusion::DualSwiGlu {
        let _ = writeln!(
            out,
            "    const uint32_t warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;\n\
                 const uint32_t row = blockIdx.x * 4u + warp;\n\
                 if (row >= n) return;\n\
                 const uint32_t half_k = k >> 1u, n_blk = k >> 4u;\n\
                 const uint8_t* wg = w_gate + static_cast<uint64_t>(row) * static_cast<uint64_t>(half_k);\n\
                 const uint8_t* wu = w_up + static_cast<uint64_t>(row) * static_cast<uint64_t>(half_k);\n\
                 const uint8_t* sg = sc_gate + static_cast<uint64_t>(row) * static_cast<uint64_t>(n_blk);\n\
                 const uint8_t* su = sc_up + static_cast<uint64_t>(row) * static_cast<uint64_t>(n_blk);\n\
                 float acc_g = 0.0f, acc_u = 0.0f;\n\
                 if ((n_blk & 1u) == 0u) {{\n\
                     const uint32_t n_pairs = n_blk >> 1u;\n\
                     const uint4* x_u4 = reinterpret_cast<const uint4*>(x);\n\
                     const uint4* wg_u4 = reinterpret_cast<const uint4*>(wg);\n\
                     const uint4* wu_u4 = reinterpret_cast<const uint4*>(wu);\n\
                     const uint16_t* sg_u16 = reinterpret_cast<const uint16_t*>(sg);\n\
                     const uint16_t* su_u16 = reinterpret_cast<const uint16_t*>(su);\n\
                     for (uint32_t p = lane; p < n_pairs; p += 32u) {{\n\
                         const uint4 wvg = siphon_dsl::load_u4_stream(wg_u4 + p);\n\
                         const uint32_t svg = siphon_dsl::load_u16_stream(sg_u16 + p);\n\
                         const uint4 wvu = siphon_dsl::load_u4_stream(wu_u4 + p);\n\
                         const uint32_t svu = siphon_dsl::load_u16_stream(su_u16 + p);\n\
                         const uint4 x0 = x_u4[p * 4u + 0u], x1 = x_u4[p * 4u + 1u], x2 = x_u4[p * 4u + 2u], x3 = x_u4[p * 4u + 3u];\n\
                         acc_g += siphon_dsl::dot32_nvfp4_reg(x0, x1, x2, x3, wvg, svg);\n\
                         acc_u += siphon_dsl::dot32_nvfp4_reg(x0, x1, x2, x3, wvu, svu);\n\
                     }}\n\
                 }} else {{\n\
                     for (uint32_t b = lane; b < n_blk; b += 32u) {{\n\
                         acc_g += siphon_dsl::dot16_nvfp4_bf16(x + b * 16u, wg + b * 8u, sg[b]);\n\
                         acc_u += siphon_dsl::dot16_nvfp4_bf16(x + b * 16u, wu + b * 8u, su[b]);\n\
                     }}\n\
                 }}\n\
                 const float g = siphon_dsl::warp_sum_f32(acc_g) * gs2_gate;\n\
                 const float u = siphon_dsl::warp_sum_f32(acc_u) * gs2_up;\n\
                 if (lane == 0u) y[row] = __float2bfloat16_rn(siphon_dsl::fast_silu_f32(g) * u);"
        );
        return;
    }

    let bx_var = if fusion == OutputFusion::MultiConcat {
        emit_qkvg_mux_cuda(out, 8, 3, "blockIdx.x", false);
        "local_bx"
    } else {
        "blockIdx.x"
    };
    let _ = writeln!(
        out,
        "    const uint32_t warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;\n\
             const uint32_t row0 = {bx_var} * 8u + warp * 2u;\n\
             if (row0 >= n) return;\n\
             const uint32_t row1 = row0 + 1u;\n\
             const bool has1 = (row1 < n);\n\
             const uint32_t half_k = k >> 1u, n_blk = k >> 4u;\n\
             const uint8_t* w0 = w_u8 + static_cast<uint64_t>(row0) * static_cast<uint64_t>(half_k);\n\
             const uint8_t* s0 = sc_u8 + static_cast<uint64_t>(row0) * static_cast<uint64_t>(n_blk);\n\
             const uint8_t* w1 = has1 ? (w_u8 + static_cast<uint64_t>(row1) * static_cast<uint64_t>(half_k)) : w0;\n\
             const uint8_t* s1 = has1 ? (sc_u8 + static_cast<uint64_t>(row1) * static_cast<uint64_t>(n_blk)) : s0;\n\
             float acc0 = 0.0f, acc1 = 0.0f;\n\
             if ((n_blk & 1u) == 0u) {{\n\
                 const uint32_t n_pairs = n_blk >> 1u;\n\
                 const uint4* x_u4 = reinterpret_cast<const uint4*>(x);\n\
                 const uint4* w0_u4 = reinterpret_cast<const uint4*>(w0), *w1_u4 = reinterpret_cast<const uint4*>(w1);\n\
                 const uint16_t* s0_u16 = reinterpret_cast<const uint16_t*>(s0), *s1_u16 = reinterpret_cast<const uint16_t*>(s1);\n\
                 for (uint32_t p = lane; p < n_pairs; p += 32u) {{\n\
                     const uint4 wv0 = siphon_dsl::load_u4_stream(w0_u4 + p);\n\
                     const uint32_t sv0 = siphon_dsl::load_u16_stream(s0_u16 + p);\n\
                     const uint4 wv1 = siphon_dsl::load_u4_stream(w1_u4 + p);\n\
                     const uint32_t sv1 = siphon_dsl::load_u16_stream(s1_u16 + p);\n\
                     const uint4 x0 = x_u4[p * 4u + 0u], x1 = x_u4[p * 4u + 1u], x2 = x_u4[p * 4u + 2u], x3 = x_u4[p * 4u + 3u];\n\
                     acc0 += siphon_dsl::dot32_nvfp4_reg(x0, x1, x2, x3, wv0, sv0);\n\
                     acc1 += siphon_dsl::dot32_nvfp4_reg(x0, x1, x2, x3, wv1, sv1);\n\
                 }}\n\
             }} else {{\n\
                 for (uint32_t b = lane; b < n_blk; b += 32u) {{\n\
                     acc0 += siphon_dsl::dot16_nvfp4_bf16(x + b * 16u, w0 + b * 8u, s0[b]);\n\
                     if (has1) acc1 += siphon_dsl::dot16_nvfp4_bf16(x + b * 16u, w1 + b * 8u, s1[b]);\n\
                 }}\n\
             }}\n\
             acc0 = siphon_dsl::warp_sum_f32(acc0) * gs2;\n\
             acc1 = siphon_dsl::warp_sum_f32(acc1) * gs2;\n\
             if (lane == 0u) {{\n\
                 y[row0] = __float2bfloat16_rn(acc0);\n\
                 if (has1) y[row1] = __float2bfloat16_rn(acc1);\n\
             }}"
    );
}

#[expect(
    clippy::too_many_lines,
    reason = "Emits k256 2-slot Split-K hybrid coalesced-X W4A16 MMA kernels across Single, MultiConcat, DualSwiGlu, and LmHead."
)]
fn emit_w4a16_splitk_body(out: &mut String, fusion: OutputFusion, split_k: u32) {
    let warps = if split_k == 2 { 2u32 } else { 4u32 };
    let warp_shift = if warps == 2 { 1u32 } else { 2u32 };
    let warp_rem = warps - 1;

    if fusion == OutputFusion::DualSwiGlu {
        let _ = writeln!(
            out,
            "    constexpr uint32_t kSlots = 2u, kTileRows = 16u, kValVecs = 128u, kSlotVecs = 144u;\n\
                 __shared__ __align__(128) uint4 ring[{warps}u * kSlots * 2u * kSlotVecs];\n\
                 const uint32_t warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;\n\
                 const uint32_t g = lane >> 2u, t = lane & 3u;\n\
                 const uint32_t r0 = blockIdx.x * kTileRows, m0 = blockIdx.y * 16u;\n\
                 const uint32_t half_k = k >> 1u, n_blk = k >> 4u, k_stages = (k + 255u) >> 8u;\n\
                 const uint32_t stages = (k_stages > warp) ? ((k_stages - warp + {warp_rem}u) >> {warp_shift}u) : 0u;\n\
                 uint4* buf = ring + warp * kSlots * 2u * kSlotVecs;\n\
                 const uint64_t policy = siphon_dsl::evict_first_policy();\n\
                 auto val_idx = [](uint32_t r, uint32_t c) -> uint32_t {{ return r * 8u + (c ^ (r & 7u)); }};\n\
                 auto issue = [&](uint32_t i) {{\n\
                     if (i < stages) {{\n\
                         const uint32_t st = warp + i * {warps}u;\n\
                         uint4* slot_g = buf + ((i & 1u) * 2u + 0u) * kSlotVecs;\n\
                         uint4* slot_u = buf + ((i & 1u) * 2u + 1u) * kSlotVecs;\n\
                         #pragma unroll\n\
                         for (uint32_t q = 0u; q < 4u; ++q) {{\n\
                             const uint32_t idx = q * 32u + lane, r = idx >> 3u, c = idx & 7u;\n\
                             const uint32_t row = min(r0 + r, n - 1u), woff = st * 128u + c * 16u;\n\
                             const int wrem = static_cast<int>(half_k) - static_cast<int>(woff);\n\
                             const int wbytes = (wrem >= 16) ? 16 : (wrem > 0 ? wrem : 0);\n\
                             const uint64_t row_off = static_cast<uint64_t>(row) * static_cast<uint64_t>(half_k) + woff;\n\
                             if ((half_k & 15u) == 0u) {{\n\
                                 siphon_dsl::cp_async16_cg_evict_ptr_zfill(slot_g + val_idx(r, c), w_gate + row_off, wbytes, policy);\n\
                                 siphon_dsl::cp_async16_cg_evict_ptr_zfill(slot_u + val_idx(r, c), w_up + row_off, wbytes, policy);\n\
                             }} else {{\n\
                                 uint8_t* dg = reinterpret_cast<uint8_t*>(slot_g + val_idx(r, c));\n\
                                 uint8_t* du = reinterpret_cast<uint8_t*>(slot_u + val_idx(r, c));\n\
                                 #pragma unroll\n\
                                 for (int b = 0; b < 16; ++b) {{\n\
                                     dg[b] = (b < wbytes) ? w_gate[row_off + static_cast<uint64_t>(b)] : 0u;\n\
                                     du[b] = (b < wbytes) ? w_up[row_off + static_cast<uint64_t>(b)] : 0u;\n\
                                 }}\n\
                             }}\n\
                         }}\n\
                         if (lane < kTileRows) {{\n\
                             const uint32_t row = min(r0 + lane, n - 1u), soff = st * 16u;\n\
                             const int srem = static_cast<int>(n_blk) - static_cast<int>(soff);\n\
                             const int sbytes = (srem >= 16) ? 16 : (srem > 0 ? srem : 0);\n\
                             const uint64_t srow_off = static_cast<uint64_t>(row) * static_cast<uint64_t>(n_blk) + soff;\n\
                             if ((n_blk & 15u) == 0u) {{\n\
                                 siphon_dsl::cp_async16_cg_ptr_zfill(slot_g + kValVecs + lane, sc_gate + srow_off, sbytes);\n\
                                 siphon_dsl::cp_async16_cg_ptr_zfill(slot_u + kValVecs + lane, sc_up + srow_off, sbytes);\n\
                             }} else if ((n_blk & 7u) == 0u) {{\n\
                                 uint2* dg2 = reinterpret_cast<uint2*>(slot_g + kValVecs + lane);\n\
                                 uint2* du2 = reinterpret_cast<uint2*>(slot_u + kValVecs + lane);\n\
                                 dg2[0] = (sbytes >= 8) ? __ldg(reinterpret_cast<const uint2*>(sc_gate + srow_off)) : make_uint2(0u, 0u);\n\
                                 dg2[1] = (sbytes >= 16) ? __ldg(reinterpret_cast<const uint2*>(sc_gate + srow_off + 8u)) : make_uint2(0u, 0u);\n\
                                 du2[0] = (sbytes >= 8) ? __ldg(reinterpret_cast<const uint2*>(sc_up + srow_off)) : make_uint2(0u, 0u);\n\
                                 du2[1] = (sbytes >= 16) ? __ldg(reinterpret_cast<const uint2*>(sc_up + srow_off + 8u)) : make_uint2(0u, 0u);\n\
                             }} else {{\n\
                                 uint8_t* dg = reinterpret_cast<uint8_t*>(slot_g + kValVecs + lane);\n\
                                 uint8_t* du = reinterpret_cast<uint8_t*>(slot_u + kValVecs + lane);\n\
                                 #pragma unroll\n\
                                 for (int b = 0; b < 16; ++b) {{\n\
                                     dg[b] = (b < sbytes) ? sc_gate[srow_off + static_cast<uint64_t>(b)] : 0u;\n\
                                     du[b] = (b < sbytes) ? sc_up[srow_off + static_cast<uint64_t>(b)] : 0u;\n\
                                 }}\n\
                             }}\n\
                         }}\n\
                     }}\n\
                     siphon_dsl::cp_async_commit();\n\
                 }};\n\
                 issue(0u);\n\
                 const uint32_t m_row0 = m0 + g, m_row1 = m0 + g + 8u;\n\
                 const bool live0 = m_row0 < m, live1 = m_row1 < m, has_hi = (m0 + 8u < m);\n\
                 const uint4* xp0 = reinterpret_cast<const uint4*>(x + static_cast<uint64_t>(live0 ? m_row0 : 0u) * static_cast<uint64_t>(k));\n\
                 const uint4* xp1 = reinterpret_cast<const uint4*>(x + static_cast<uint64_t>(live1 ? m_row1 : 0u) * static_cast<uint64_t>(k));\n\
                 const uint32_t k_vec = k >> 3u;\n\
                 float ag0[4] = {{0.0f, 0.0f, 0.0f, 0.0f}}, ag1[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};\n\
                 float au0[4] = {{0.0f, 0.0f, 0.0f, 0.0f}}, au1[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};\n\
                 if (!has_hi) {{\n\
                     for (uint32_t i = 0u; i < stages; ++i) {{\n\
                         issue(i + 1u);\n\
                         const uint32_t st = warp + i * {warps}u;\n\
                         siphon_dsl::cp_async_wait_n<1>();\n\
                         __syncwarp();\n\
                         const uint4* sg_slot = buf + ((i & 1u) * 2u + 0u) * kSlotVecs;\n\
                         const uint4* su_slot = buf + ((i & 1u) * 2u + 1u) * kSlotVecs;\n\
                         const uint16_t* sc_g0 = reinterpret_cast<const uint16_t*>(sg_slot + kValVecs + g);\n\
                         const uint16_t* sc_g8 = reinterpret_cast<const uint16_t*>(sg_slot + kValVecs + g + 8u);\n\
                         const uint16_t* sc_u0 = reinterpret_cast<const uint16_t*>(su_slot + kValVecs + g);\n\
                         const uint16_t* sc_u8 = reinterpret_cast<const uint16_t*>(su_slot + kValVecs + g + 8u);\n\
                         #pragma unroll\n\
                         for (uint32_t j = 0u; j < 2u; ++j) {{\n\
                             const uint32_t c = 4u * j + t, xbase = (st * 256u + c * 32u) >> 3u;\n\
                             const uint4 ga = sg_slot[val_idx(g, c)], ga8 = sg_slot[val_idx(g + 8u, c)];\n\
                             const uint4 ua = su_slot[val_idx(g, c)], ua8 = su_slot[val_idx(g + 8u, c)];\n\
                             uint32_t g0, g1, g80, g81, u0, u1, u80, u81;\n\
                             siphon_dsl::e4m3x2_scale_pairs(sc_g0[c], g0, g1); siphon_dsl::e4m3x2_scale_pairs(sc_g8[c], g80, g81);\n\
                             siphon_dsl::e4m3x2_scale_pairs(sc_u0[c], u0, u1); siphon_dsl::e4m3x2_scale_pairs(sc_u8[c], u80, u81);\n\
                             const uint32_t gaw[4] = {{ga.x, ga.y, ga.z, ga.w}}, gbw[4] = {{ga8.x, ga8.y, ga8.z, ga8.w}};\n\
                             const uint32_t uaw[4] = {{ua.x, ua.y, ua.z, ua.w}}, ubw[4] = {{ua8.x, ua8.y, ua8.z, ua8.w}};\n\
                             #pragma unroll\n\
                             for (uint32_t q = 0u; q < 4u; ++q) {{\n\
                                 const uint32_t xi = xbase + q;\n\
                                 const uint4 x0 = (live0 && xi < k_vec) ? __ldg(xp0 + xi) : make_uint4(0u, 0u, 0u, 0u);\n\
                                 const uint32_t sg = (q < 2u) ? g0 : g1, sg8 = (q < 2u) ? g80 : g81;\n\
                                 const uint32_t su = (q < 2u) ? u0 : u1, su8 = (q < 2u) ? u80 : u81;\n\
                                 siphon_dsl::mma_bf16_m16n8k16(ag0, siphon_dsl::e2m1x2_to_bf16x2_scaled(gaw[q], sg), siphon_dsl::e2m1x2_to_bf16x2_scaled(gbw[q], sg8), siphon_dsl::e2m1x2_to_bf16x2_scaled(gaw[q] >> 8u, sg), siphon_dsl::e2m1x2_to_bf16x2_scaled(gbw[q] >> 8u, sg8), x0.x, x0.y);\n\
                                 siphon_dsl::mma_bf16_m16n8k16(ag0, siphon_dsl::e2m1x2_to_bf16x2_scaled(gaw[q] >> 16u, sg), siphon_dsl::e2m1x2_to_bf16x2_scaled(gbw[q] >> 16u, sg8), siphon_dsl::e2m1x2_to_bf16x2_scaled(gaw[q] >> 24u, sg), siphon_dsl::e2m1x2_to_bf16x2_scaled(gbw[q] >> 24u, sg8), x0.z, x0.w);\n\
                                 siphon_dsl::mma_bf16_m16n8k16(au0, siphon_dsl::e2m1x2_to_bf16x2_scaled(uaw[q], su), siphon_dsl::e2m1x2_to_bf16x2_scaled(ubw[q], su8), siphon_dsl::e2m1x2_to_bf16x2_scaled(uaw[q] >> 8u, su), siphon_dsl::e2m1x2_to_bf16x2_scaled(ubw[q] >> 8u, su8), x0.x, x0.y);\n\
                                 siphon_dsl::mma_bf16_m16n8k16(au0, siphon_dsl::e2m1x2_to_bf16x2_scaled(uaw[q] >> 16u, su), siphon_dsl::e2m1x2_to_bf16x2_scaled(ubw[q] >> 16u, su8), siphon_dsl::e2m1x2_to_bf16x2_scaled(uaw[q] >> 24u, su), siphon_dsl::e2m1x2_to_bf16x2_scaled(ubw[q] >> 24u, su8), x0.z, x0.w);\n\
                             }}\n\
                         }}\n\
                         __syncwarp();\n\
                     }}\n\
                     siphon_dsl::cp_async_wait_n<0>();\n\
                     __syncthreads();\n\
                     float4* red = reinterpret_cast<float4*>(ring);\n\
                     red[(warp * 2u + 0u) * 32u + lane] = make_float4(ag0[0], ag0[1], ag0[2], ag0[3]);\n\
                     red[(warp * 2u + 1u) * 32u + lane] = make_float4(au0[0], au0[1], au0[2], au0[3]);\n\
                     __syncthreads();\n\
                     if (warp != 0u) return;\n\
                     #pragma unroll\n\
                     for (uint32_t wi = 1u; wi < {warps}u; ++wi) {{\n\
                         const float4 pg = red[(wi * 2u + 0u) * 32u + lane], pu = red[(wi * 2u + 1u) * 32u + lane];\n\
                         ag0[0] += pg.x; ag0[1] += pg.y; ag0[2] += pg.z; ag0[3] += pg.w;\n\
                         au0[0] += pu.x; au0[1] += pu.y; au0[2] += pu.z; au0[3] += pu.w;\n\
                     }}\n\
                     const uint32_t row0 = r0 + g, row8 = row0 + 8u;\n\
                     #pragma unroll\n\
                     for (uint32_t e = 0u; e < 4u; ++e) {{\n\
                         const uint32_t col0 = m0 + 2u * t + (e & 1u), row = (e < 2u) ? row0 : row8;\n\
                         if (row < n && col0 < m) y[static_cast<uint64_t>(col0) * static_cast<uint64_t>(n) + row] = __float2bfloat16_rn(siphon_dsl::fast_silu_f32(ag0[e] * gs2_gate) * (au0[e] * gs2_up));\n\
                     }}\n\
                     return;\n\
                 }}\n\
             #if (defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890) || defined(MG_FORCE_SM89_F16)\n\
                 const uint32_t* xp0_u32 = reinterpret_cast<const uint32_t*>(xp0), *xp1_u32 = reinterpret_cast<const uint32_t*>(xp1);\n\
                 for (uint32_t i = 0u; i < stages; ++i) {{\n\
                     issue(i + 1u);\n\
                     const uint32_t st = warp + i * {warps}u;\n\
                     siphon_dsl::cp_async_wait_n<1>();\n\
                     __syncwarp();\n\
                     const uint4* sg_slot = buf + ((i & 1u) * 2u + 0u) * kSlotVecs;\n\
                     const uint4* su_slot = buf + ((i & 1u) * 2u + 1u) * kSlotVecs;\n\
                     siphon_dsl::sm89_m16_stage_step_dual(sg_slot, su_slot, xp0_u32, xp1_u32, st, half_k, live0, live1, g, t, ag0, ag1, au0, au1);\n\
                     __syncwarp();\n\
                 }}\n\
                 #pragma unroll\n\
                 for (uint32_t e = 0u; e < 4u; ++e) {{ ag0[e] *= 16.0f; ag1[e] *= 16.0f; au0[e] *= 16.0f; au1[e] *= 16.0f; }}\n\
             #else\n\
                 const uint32_t sel = ((t >> 1u) == 0u) ? 0x0020u : 0x0031u;\n\
                 for (uint32_t i = 0u; i < stages; ++i) {{\n\
                     issue(i + 1u);\n\
                     const uint32_t st = warp + i * {warps}u;\n\
                     siphon_dsl::cp_async_wait_n<1>();\n\
                     __syncwarp();\n\
                     const uint4* sg_slot = buf + ((i & 1u) * 2u + 0u) * kSlotVecs;\n\
                     const uint4* su_slot = buf + ((i & 1u) * 2u + 1u) * kSlotVecs;\n\
                     const uint32_t* scg0_u32 = reinterpret_cast<const uint32_t*>(sg_slot + kValVecs + g);\n\
                     const uint32_t* scg1_u32 = reinterpret_cast<const uint32_t*>(sg_slot + kValVecs + g + 8u);\n\
                     const uint32_t* scu0_u32 = reinterpret_cast<const uint32_t*>(su_slot + kValVecs + g);\n\
                     const uint32_t* scu1_u32 = reinterpret_cast<const uint32_t*>(su_slot + kValVecs + g + 8u);\n\
                     const uint32_t xbase = (st * 256u) >> 3u;\n\
                     #pragma unroll\n\
                     for (uint32_t p = 0u; p < 4u; ++p) {{\n\
                         uint32_t pg0, pg1, pu0, pu1;\n\
                         asm(\"prmt.b32 %0, %1, 0, %2;\" : \"=r\"(pg0) : \"r\"(scg0_u32[p]), \"r\"(sel));\n\
                         asm(\"prmt.b32 %0, %1, 0, %2;\" : \"=r\"(pg1) : \"r\"(scg1_u32[p]), \"r\"(sel));\n\
                         asm(\"prmt.b32 %0, %1, 0, %2;\" : \"=r\"(pu0) : \"r\"(scu0_u32[p]), \"r\"(sel));\n\
                         asm(\"prmt.b32 %0, %1, 0, %2;\" : \"=r\"(pu1) : \"r\"(scu1_u32[p]), \"r\"(sel));\n\
                         uint32_t sg0a, sg0b, sg1a, sg1b, su0a, su0b, su1a, su1b;\n\
                         siphon_dsl::e4m3x2_scale_pairs(pg0, sg0a, sg0b); siphon_dsl::e4m3x2_scale_pairs(pg1, sg1a, sg1b);\n\
                         siphon_dsl::e4m3x2_scale_pairs(pu0, su0a, su0b); siphon_dsl::e4m3x2_scale_pairs(pu1, su1a, su1b);\n\
                         #pragma unroll\n\
                         for (uint32_t sub = 0u; sub < 2u; ++sub) {{\n\
                             const uint32_t c = p * 2u + sub, xi = xbase + c * 4u + t;\n\
                             const uint4 x0 = (live0 && xi < k_vec) ? __ldg(xp0 + xi) : make_uint4(0u, 0u, 0u, 0u);\n\
                             const uint4 x1 = (live1 && xi < k_vec) ? __ldg(xp1 + xi) : make_uint4(0u, 0u, 0u, 0u);\n\
                             const uint32_t wg0 = reinterpret_cast<const uint32_t*>(sg_slot + val_idx(g, c))[t];\n\
                             const uint32_t wg8 = reinterpret_cast<const uint32_t*>(sg_slot + val_idx(g + 8u, c))[t];\n\
                             const uint32_t wu0 = reinterpret_cast<const uint32_t*>(su_slot + val_idx(g, c))[t];\n\
                             const uint32_t wu8 = reinterpret_cast<const uint32_t*>(su_slot + val_idx(g + 8u, c))[t];\n\
                             const uint32_t sg0 = (sub == 0u) ? sg0a : sg0b, sg1 = (sub == 0u) ? sg1a : sg1b;\n\
                             const uint32_t su0 = (sub == 0u) ? su0a : su0b, su1 = (sub == 0u) ? su1a : su1b;\n\
                             siphon_dsl::mma_bf16_m16n8k16(ag0, x0.x, x1.x, x0.y, x1.y, siphon_dsl::e2m1x2_to_bf16x2_scaled(wg0, sg0), siphon_dsl::e2m1x2_to_bf16x2_scaled(wg0 >> 8u, sg0));\n\
                             siphon_dsl::mma_bf16_m16n8k16(ag1, x0.x, x1.x, x0.y, x1.y, siphon_dsl::e2m1x2_to_bf16x2_scaled(wg8, sg1), siphon_dsl::e2m1x2_to_bf16x2_scaled(wg8 >> 8u, sg1));\n\
                             siphon_dsl::mma_bf16_m16n8k16(au0, x0.x, x1.x, x0.y, x1.y, siphon_dsl::e2m1x2_to_bf16x2_scaled(wu0, su0), siphon_dsl::e2m1x2_to_bf16x2_scaled(wu0 >> 8u, su0));\n\
                             siphon_dsl::mma_bf16_m16n8k16(au1, x0.x, x1.x, x0.y, x1.y, siphon_dsl::e2m1x2_to_bf16x2_scaled(wu8, su1), siphon_dsl::e2m1x2_to_bf16x2_scaled(wu8 >> 8u, su1));\n\
                             siphon_dsl::mma_bf16_m16n8k16(ag0, x0.z, x1.z, x0.w, x1.w, siphon_dsl::e2m1x2_to_bf16x2_scaled(wg0 >> 16u, sg0), siphon_dsl::e2m1x2_to_bf16x2_scaled(wg0 >> 24u, sg0));\n\
                             siphon_dsl::mma_bf16_m16n8k16(ag1, x0.z, x1.z, x0.w, x1.w, siphon_dsl::e2m1x2_to_bf16x2_scaled(wg8 >> 16u, sg1), siphon_dsl::e2m1x2_to_bf16x2_scaled(wg8 >> 24u, sg1));\n\
                             siphon_dsl::mma_bf16_m16n8k16(au0, x0.z, x1.z, x0.w, x1.w, siphon_dsl::e2m1x2_to_bf16x2_scaled(wu0 >> 16u, su0), siphon_dsl::e2m1x2_to_bf16x2_scaled(wu0 >> 24u, su0));\n\
                             siphon_dsl::mma_bf16_m16n8k16(au1, x0.z, x1.z, x0.w, x1.w, siphon_dsl::e2m1x2_to_bf16x2_scaled(wu8 >> 16u, su1), siphon_dsl::e2m1x2_to_bf16x2_scaled(wu8 >> 24u, su1));\n\
                         }}\n\
                     }}\n\
                     __syncwarp();\n\
                 }}\n\
             #endif\n\
                 siphon_dsl::cp_async_wait_n<0>();\n\
                 __syncthreads();\n\
                 float4* red = reinterpret_cast<float4*>(ring);\n\
                 red[(warp * 4u + 0u) * 32u + lane] = make_float4(ag0[0], ag0[1], ag0[2], ag0[3]);\n\
                 red[(warp * 4u + 1u) * 32u + lane] = make_float4(ag1[0], ag1[1], ag1[2], ag1[3]);\n\
                 red[(warp * 4u + 2u) * 32u + lane] = make_float4(au0[0], au0[1], au0[2], au0[3]);\n\
                 red[(warp * 4u + 3u) * 32u + lane] = make_float4(au1[0], au1[1], au1[2], au1[3]);\n\
                 __syncthreads();\n\
                 if (warp != 0u) return;\n\
                 #pragma unroll\n\
                 for (uint32_t wi = 1u; wi < {warps}u; ++wi) {{\n\
                     const float4 pg0 = red[(wi * 4u + 0u) * 32u + lane], pg1 = red[(wi * 4u + 1u) * 32u + lane];\n\
                     const float4 pu0 = red[(wi * 4u + 2u) * 32u + lane], pu1 = red[(wi * 4u + 3u) * 32u + lane];\n\
                     ag0[0] += pg0.x; ag0[1] += pg0.y; ag0[2] += pg0.z; ag0[3] += pg0.w;\n\
                     ag1[0] += pg1.x; ag1[1] += pg1.y; ag1[2] += pg1.z; ag1[3] += pg1.w;\n\
                     au0[0] += pu0.x; au0[1] += pu0.y; au0[2] += pu0.z; au0[3] += pu0.w;\n\
                     au1[0] += pu1.x; au1[1] += pu1.y; au1[2] += pu1.z; au1[3] += pu1.w;\n\
                 }}\n\
                 const uint32_t col0 = r0 + 2u * t, col1 = r0 + 8u + 2u * t;\n\
                 if (live0) {{\n\
                     __nv_bfloat16* yr0 = y + static_cast<uint64_t>(m_row0) * static_cast<uint64_t>(n);\n\
                     const bool aligned0 = ((n & 1u) == 0u) || ((m_row0 & 1u) == 0u);\n\
                     const float g00 = siphon_dsl::fast_silu_f32(ag0[0] * gs2_gate) * (au0[0] * gs2_up);\n\
                     const float g01 = siphon_dsl::fast_silu_f32(ag0[1] * gs2_gate) * (au0[1] * gs2_up);\n\
                     const float g10 = siphon_dsl::fast_silu_f32(ag1[0] * gs2_gate) * (au1[0] * gs2_up);\n\
                     const float g11 = siphon_dsl::fast_silu_f32(ag1[1] * gs2_gate) * (au1[1] * gs2_up);\n\
                     if (aligned0 && (col0 + 1u < n)) *reinterpret_cast<uint32_t*>(yr0 + col0) = siphon_dsl::pack_bf16x2(g00, g01);\n\
                     else {{ if (col0 < n) yr0[col0] = __float2bfloat16_rn(g00); if (col0 + 1u < n) yr0[col0 + 1u] = __float2bfloat16_rn(g01); }}\n\
                     if (aligned0 && (col1 + 1u < n)) *reinterpret_cast<uint32_t*>(yr0 + col1) = siphon_dsl::pack_bf16x2(g10, g11);\n\
                     else {{ if (col1 < n) yr0[col1] = __float2bfloat16_rn(g10); if (col1 + 1u < n) yr0[col1 + 1u] = __float2bfloat16_rn(g11); }}\n\
                 }}\n\
                 if (live1) {{\n\
                     __nv_bfloat16* yr1 = y + static_cast<uint64_t>(m_row1) * static_cast<uint64_t>(n);\n\
                     const bool aligned1 = ((n & 1u) == 0u) || ((m_row1 & 1u) == 0u);\n\
                     const float g02 = siphon_dsl::fast_silu_f32(ag0[2] * gs2_gate) * (au0[2] * gs2_up);\n\
                     const float g03 = siphon_dsl::fast_silu_f32(ag0[3] * gs2_gate) * (au0[3] * gs2_up);\n\
                     const float g12 = siphon_dsl::fast_silu_f32(ag1[2] * gs2_gate) * (au1[2] * gs2_up);\n\
                     const float g13 = siphon_dsl::fast_silu_f32(ag1[3] * gs2_gate) * (au1[3] * gs2_up);\n\
                     if (aligned1 && (col0 + 1u < n)) *reinterpret_cast<uint32_t*>(yr1 + col0) = siphon_dsl::pack_bf16x2(g02, g03);\n\
                     else {{ if (col0 < n) yr1[col0] = __float2bfloat16_rn(g02); if (col0 + 1u < n) yr1[col0 + 1u] = __float2bfloat16_rn(g03); }}\n\
                     if (aligned1 && (col1 + 1u < n)) *reinterpret_cast<uint32_t*>(yr1 + col1) = siphon_dsl::pack_bf16x2(g12, g13);\n\
                     else {{ if (col1 < n) yr1[col1] = __float2bfloat16_rn(g12); if (col1 + 1u < n) yr1[col1 + 1u] = __float2bfloat16_rn(g13); }}\n\
                 }}"
        );
        return;
    }

    let n_dim = if fusion == OutputFusion::LmHead {
        "vocab"
    } else {
        "n"
    };
    if fusion == OutputFusion::LmHead {
        let _ = writeln!(
            out,
            "    const uint32_t tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;\n\
                 const uint32_t half_k = k >> 1u, n_blk = k >> 4u;\n\
                 if (m == 1u) {{\n\
                     const uint32_t row0 = blockIdx.x * 8u + warp * 2u;\n\
                     if (row0 >= vocab) return;\n\
                     const uint32_t row1 = row0 + 1u;\n\
                     const bool has1 = (row1 < vocab);\n\
                     const uint8_t* w0 = w_u8 + static_cast<uint64_t>(row0) * static_cast<uint64_t>(half_k);\n\
                     const uint8_t* s0 = sc_u8 + static_cast<uint64_t>(row0) * static_cast<uint64_t>(n_blk);\n\
                     const uint8_t* w1 = has1 ? (w_u8 + static_cast<uint64_t>(row1) * static_cast<uint64_t>(half_k)) : w0;\n\
                     const uint8_t* s1 = has1 ? (sc_u8 + static_cast<uint64_t>(row1) * static_cast<uint64_t>(n_blk)) : s0;\n\
                     float acc0 = 0.0f, acc1 = 0.0f;\n\
                     if ((n_blk & 1u) == 0u) {{\n\
                         const uint32_t n_pairs = n_blk >> 1u;\n\
                         const uint4* x_u4 = reinterpret_cast<const uint4*>(x);\n\
                         const uint4* w0_u4 = reinterpret_cast<const uint4*>(w0), *w1_u4 = reinterpret_cast<const uint4*>(w1);\n\
                         const uint16_t* s0_u16 = reinterpret_cast<const uint16_t*>(s0), *s1_u16 = reinterpret_cast<const uint16_t*>(s1);\n\
                         for (uint32_t p = lane; p < n_pairs; p += 32u) {{\n\
                             const uint4 wv0 = siphon_dsl::load_u4_stream(w0_u4 + p);\n\
                             const uint32_t sv0 = siphon_dsl::load_u16_stream(s0_u16 + p);\n\
                             const uint4 wv1 = siphon_dsl::load_u4_stream(w1_u4 + p);\n\
                             const uint32_t sv1 = siphon_dsl::load_u16_stream(s1_u16 + p);\n\
                             const uint4 x0 = x_u4[p * 4u + 0u], x1 = x_u4[p * 4u + 1u], x2 = x_u4[p * 4u + 2u], x3 = x_u4[p * 4u + 3u];\n\
                             acc0 += siphon_dsl::dot32_nvfp4_reg(x0, x1, x2, x3, wv0, sv0);\n\
                             acc1 += siphon_dsl::dot32_nvfp4_reg(x0, x1, x2, x3, wv1, sv1);\n\
                         }}\n\
                     }} else {{\n\
                         for (uint32_t b = lane; b < n_blk; b += 32u) {{\n\
                             acc0 += siphon_dsl::dot16_nvfp4_bf16(x + b * 16u, w0 + b * 8u, s0[b]);\n\
                             if (has1) acc1 += siphon_dsl::dot16_nvfp4_bf16(x + b * 16u, w1 + b * 8u, s1[b]);\n\
                         }}\n\
                     }}\n\
                     const float scale = gs2 * out_mul;\n\
                     acc0 = siphon_dsl::warp_sum_f32(acc0) * scale;\n\
                     acc1 = siphon_dsl::warp_sum_f32(acc1) * scale;\n\
                     if (softcap > 0.0f) {{\n\
                         acc0 = softcap * siphon_dsl::fast_tanh_f32(acc0 / softcap);\n\
                         acc1 = softcap * siphon_dsl::fast_tanh_f32(acc1 / softcap);\n\
                     }}\n\
                     if (lane == 0u) {{ logits[row0] = acc0; if (has1) logits[row1] = acc1; }}\n\
                     return;\n\
                 }}"
        );
    }

    let _ = writeln!(
        out,
        "    constexpr uint32_t kSlots = 2u, kTileRows = 16u, kValVecs = 128u, kSlotVecs = 144u;"
    );
    if fusion == OutputFusion::MultiConcat {
        emit_qkvg_mux_cuda(out, 16, 4, "blockIdx.x", false);
        let _ = writeln!(
            out,
            "    const uint32_t r0 = local_bx * kTileRows;\n    if (r0 >= n) return;"
        );
    } else {
        let _ = writeln!(out, "    const uint32_t r0 = blockIdx.x * kTileRows;");
    }
    if fusion != OutputFusion::LmHead {
        let _ = writeln!(
            out,
            "    const uint32_t warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;\n\
                 const uint32_t half_k = k >> 1u, n_blk = k >> 4u;"
        );
    }
    let _ = writeln!(
        out,
        "    __shared__ __align__(128) uint4 ring[{warps}u * kSlots * kSlotVecs];\n\
             const uint32_t g = lane >> 2u, t = lane & 3u, m0 = blockIdx.y * 16u;\n\
             const uint32_t k_stages = (k + 255u) >> 8u;\n\
             const uint32_t stages = (k_stages > warp) ? ((k_stages - warp + {warp_rem}u) >> {warp_shift}u) : 0u;\n\
             uint4* buf = ring + warp * kSlots * kSlotVecs;\n\
             const uint64_t policy = siphon_dsl::evict_first_policy();\n\
             auto val_idx = [](uint32_t r, uint32_t c) -> uint32_t {{ return r * 8u + (c ^ (r & 7u)); }};\n\
             auto issue = [&](uint32_t i) {{\n\
                 if (i < stages) {{\n\
                     const uint32_t st = warp + i * {warps}u;\n\
                     uint4* slot = buf + (i & 1u) * kSlotVecs;\n\
                     #pragma unroll\n\
                     for (uint32_t q = 0u; q < 4u; ++q) {{\n\
                         const uint32_t idx = q * 32u + lane, r = idx >> 3u, c = idx & 7u;\n\
                         const uint32_t row = min(r0 + r, {n_dim} - 1u), woff = st * 128u + c * 16u;\n\
                         const int wrem = static_cast<int>(half_k) - static_cast<int>(woff);\n\
                         const int wbytes = (wrem >= 16) ? 16 : (wrem > 0 ? wrem : 0);\n\
                         const uint8_t* w_src = w_u8 + static_cast<uint64_t>(row) * static_cast<uint64_t>(half_k) + woff;\n\
                         if ((half_k & 15u) == 0u) {{\n\
                             siphon_dsl::cp_async16_cg_evict_ptr_zfill(slot + val_idx(r, c), w_src, wbytes, policy);\n\
                         }} else {{\n\
                             uint8_t* dst_w = reinterpret_cast<uint8_t*>(slot + val_idx(r, c));\n\
                             #pragma unroll\n\
                             for (int b = 0; b < 16; ++b) dst_w[b] = (b < wbytes) ? w_src[b] : 0u;\n\
                         }}\n\
                     }}\n\
                     if (lane < kTileRows) {{\n\
                         const uint32_t row = min(r0 + lane, {n_dim} - 1u), soff = st * 16u;\n\
                         const int srem = static_cast<int>(n_blk) - static_cast<int>(soff);\n\
                         const int sbytes = (srem >= 16) ? 16 : (srem > 0 ? srem : 0);\n\
                         const uint8_t* sc_src = sc_u8 + static_cast<uint64_t>(row) * static_cast<uint64_t>(n_blk) + soff;\n\
                         if ((n_blk & 15u) == 0u) {{\n\
                             siphon_dsl::cp_async16_cg_ptr_zfill(slot + kValVecs + lane, sc_src, sbytes);\n\
                         }} else if ((n_blk & 7u) == 0u) {{\n\
                             uint2* dst2 = reinterpret_cast<uint2*>(slot + kValVecs + lane);\n\
                             dst2[0] = (sbytes >= 8) ? __ldg(reinterpret_cast<const uint2*>(sc_src)) : make_uint2(0u, 0u);\n\
                             dst2[1] = (sbytes >= 16) ? __ldg(reinterpret_cast<const uint2*>(sc_src + 8u)) : make_uint2(0u, 0u);\n\
                         }} else {{\n\
                             uint8_t* dst_sc = reinterpret_cast<uint8_t*>(slot + kValVecs + lane);\n\
                             #pragma unroll\n\
                             for (int b = 0; b < 16; ++b) dst_sc[b] = (b < sbytes) ? sc_src[b] : 0u;\n\
                         }}\n\
                     }}\n\
                 }}\n\
                 siphon_dsl::cp_async_commit();\n\
             }};\n\
             issue(0u);\n\
             const uint32_t m_row0 = m0 + g, m_row1 = m0 + g + 8u;\n\
             const bool live0 = m_row0 < m, live1 = m_row1 < m, has_hi = (m0 + 8u < m);\n\
             const uint4* xp0 = reinterpret_cast<const uint4*>(x + static_cast<uint64_t>(live0 ? m_row0 : 0u) * static_cast<uint64_t>(k));\n\
             const uint4* xp1 = reinterpret_cast<const uint4*>(x + static_cast<uint64_t>(live1 ? m_row1 : 0u) * static_cast<uint64_t>(k));\n\
             const uint32_t k_vec = k >> 3u;\n\
             float acc0[4] = {{0.0f, 0.0f, 0.0f, 0.0f}}, acc1[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};\n\
             if (!has_hi) {{\n\
                 for (uint32_t i = 0u; i < stages; ++i) {{\n\
                     issue(i + 1u);\n\
                     const uint32_t st = warp + i * {warps}u;\n\
                     siphon_dsl::cp_async_wait_n<1>();\n\
                     __syncwarp();\n\
                     const uint4* slot = buf + (i & 1u) * kSlotVecs;\n\
                     const uint16_t* sc_g = reinterpret_cast<const uint16_t*>(slot + kValVecs + g);\n\
                     const uint16_t* sc_g8 = reinterpret_cast<const uint16_t*>(slot + kValVecs + g + 8u);\n\
                     #pragma unroll\n\
                     for (uint32_t j = 0u; j < 2u; ++j) {{\n\
                         const uint32_t c = 4u * j + t, xbase = (st * 256u + c * 32u) >> 3u;\n\
                         const uint4 a = slot[val_idx(g, c)], a8 = slot[val_idx(g + 8u, c)];\n\
                         uint32_t sg0, sg1, sg8_0, sg8_1;\n\
                         siphon_dsl::e4m3x2_scale_pairs(sc_g[c], sg0, sg1); siphon_dsl::e4m3x2_scale_pairs(sc_g8[c], sg8_0, sg8_1);\n\
                         const uint32_t aw[4] = {{a.x, a.y, a.z, a.w}}, bw[4] = {{a8.x, a8.y, a8.z, a8.w}};\n\
                         #pragma unroll\n\
                         for (uint32_t q = 0u; q < 4u; ++q) {{\n\
                             const uint32_t xi = xbase + q;\n\
                             const uint4 x0 = (live0 && xi < k_vec) ? __ldg(xp0 + xi) : make_uint4(0u, 0u, 0u, 0u);\n\
                             const uint32_t sg = (q < 2u) ? sg0 : sg1, sg8 = (q < 2u) ? sg8_0 : sg8_1;\n\
                             siphon_dsl::mma_bf16_m16n8k16(acc0, siphon_dsl::e2m1x2_to_bf16x2_scaled(aw[q], sg), siphon_dsl::e2m1x2_to_bf16x2_scaled(bw[q], sg8), siphon_dsl::e2m1x2_to_bf16x2_scaled(aw[q] >> 8u, sg), siphon_dsl::e2m1x2_to_bf16x2_scaled(bw[q] >> 8u, sg8), x0.x, x0.y);\n\
                             siphon_dsl::mma_bf16_m16n8k16(acc0, siphon_dsl::e2m1x2_to_bf16x2_scaled(aw[q] >> 16u, sg), siphon_dsl::e2m1x2_to_bf16x2_scaled(bw[q] >> 16u, sg8), siphon_dsl::e2m1x2_to_bf16x2_scaled(aw[q] >> 24u, sg), siphon_dsl::e2m1x2_to_bf16x2_scaled(bw[q] >> 24u, sg8), x0.z, x0.w);\n\
                         }}\n\
                     }}\n\
                     __syncwarp();\n\
                 }}\n\
                 siphon_dsl::cp_async_wait_n<0>();\n\
                 __syncthreads();\n\
                 float4* red = reinterpret_cast<float4*>(ring);\n\
                 red[warp * 32u + lane] = make_float4(acc0[0], acc0[1], acc0[2], acc0[3]);\n\
                 __syncthreads();\n\
                 if (warp != 0u) return;\n\
                 #pragma unroll\n\
                 for (uint32_t wi = 1u; wi < {warps}u; ++wi) {{\n\
                     const float4 p0 = red[wi * 32u + lane];\n\
                     acc0[0] += p0.x; acc0[1] += p0.y; acc0[2] += p0.z; acc0[3] += p0.w;\n\
                 }}\n\
                 const uint32_t row0 = r0 + g, row8 = row0 + 8u;"
    );
    if fusion == OutputFusion::LmHead {
        let _ = writeln!(
            out,
            "        const float scale = gs2 * out_mul;\n\
                     #pragma unroll\n\
                     for (uint32_t e = 0u; e < 4u; ++e) {{\n\
                         const uint32_t col0 = m0 + 2u * t + (e & 1u), row = (e < 2u) ? row0 : row8;\n\
                         if (row < vocab && col0 < m) {{\n\
                             float v = acc0[e] * scale;\n\
                             if (softcap > 0.0f) v = softcap * siphon_dsl::fast_tanh_f32(v / softcap);\n\
                             logits[static_cast<uint64_t>(col0) * static_cast<uint64_t>(vocab) + row] = v;\n\
                         }}\n\
                     }}\n\
                     return;\n\
                 }}"
        );
    } else {
        let _ = writeln!(
            out,
            "        #pragma unroll\n\
                     for (uint32_t e = 0u; e < 4u; ++e) {{\n\
                         const uint32_t col0 = m0 + 2u * t + (e & 1u), row = (e < 2u) ? row0 : row8;\n\
                         if (row < n && col0 < m) y[static_cast<uint64_t>(col0) * static_cast<uint64_t>(n) + row] = __float2bfloat16_rn(gs2 * acc0[e]);\n\
                     }}\n\
                     return;\n\
                 }}"
        );
    }

    let _ = writeln!(
        out,
        "#if (defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890) || defined(MG_FORCE_SM89_F16)\n\
             const uint32_t* xp0_u32 = reinterpret_cast<const uint32_t*>(xp0), *xp1_u32 = reinterpret_cast<const uint32_t*>(xp1);\n\
             for (uint32_t i = 0u; i < stages; ++i) {{\n\
                 issue(i + 1u);\n\
                 const uint32_t st = warp + i * {warps}u;\n\
                 siphon_dsl::cp_async_wait_n<1>();\n\
                 __syncwarp();\n\
                 const uint4* slot = buf + (i & 1u) * kSlotVecs;\n\
                 siphon_dsl::sm89_m16_stage_step(slot, xp0_u32, xp1_u32, st, half_k, live0, live1, g, t, acc0, acc1);\n\
                 __syncwarp();\n\
             }}\n\
             #pragma unroll\n\
             for (uint32_t e = 0u; e < 4u; ++e) {{ acc0[e] *= 16.0f; acc1[e] *= 16.0f; }}\n\
         #else\n\
             const uint32_t sel = ((t >> 1u) == 0u) ? 0x0020u : 0x0031u;\n\
             for (uint32_t i = 0u; i < stages; ++i) {{\n\
                 issue(i + 1u);\n\
                 const uint32_t st = warp + i * {warps}u;\n\
                 siphon_dsl::cp_async_wait_n<1>();\n\
                 __syncwarp();\n\
                 const uint4* slot = buf + (i & 1u) * kSlotVecs;\n\
                 const uint32_t* sc0_u32 = reinterpret_cast<const uint32_t*>(slot + kValVecs + g);\n\
                 const uint32_t* sc1_u32 = reinterpret_cast<const uint32_t*>(slot + kValVecs + g + 8u);\n\
                 const uint32_t xbase = (st * 256u) >> 3u;\n\
                 #pragma unroll\n\
                 for (uint32_t p = 0u; p < 4u; ++p) {{\n\
                     uint32_t p0, p1;\n\
                     asm(\"prmt.b32 %0, %1, 0, %2;\" : \"=r\"(p0) : \"r\"(sc0_u32[p]), \"r\"(sel));\n\
                     asm(\"prmt.b32 %0, %1, 0, %2;\" : \"=r\"(p1) : \"r\"(sc1_u32[p]), \"r\"(sel));\n\
                     uint32_t s0_a, s0_b, s1_a, s1_b;\n\
                     siphon_dsl::e4m3x2_scale_pairs(p0, s0_a, s0_b); siphon_dsl::e4m3x2_scale_pairs(p1, s1_a, s1_b);\n\
                     #pragma unroll\n\
                     for (uint32_t sub = 0u; sub < 2u; ++sub) {{\n\
                         const uint32_t c = p * 2u + sub, xi = xbase + c * 4u + t;\n\
                         const uint4 x0 = (live0 && xi < k_vec) ? __ldg(xp0 + xi) : make_uint4(0u, 0u, 0u, 0u);\n\
                         const uint4 x1 = (live1 && xi < k_vec) ? __ldg(xp1 + xi) : make_uint4(0u, 0u, 0u, 0u);\n\
                         const uint32_t w0 = reinterpret_cast<const uint32_t*>(slot + val_idx(g, c))[t];\n\
                         const uint32_t w8 = reinterpret_cast<const uint32_t*>(slot + val_idx(g + 8u, c))[t];\n\
                         const uint32_t sc0 = (sub == 0u) ? s0_a : s0_b, sc1 = (sub == 0u) ? s1_a : s1_b;\n\
                         siphon_dsl::mma_bf16_m16n8k16(acc0, x0.x, x1.x, x0.y, x1.y, siphon_dsl::e2m1x2_to_bf16x2_scaled(w0, sc0), siphon_dsl::e2m1x2_to_bf16x2_scaled(w0 >> 8u, sc0));\n\
                         siphon_dsl::mma_bf16_m16n8k16(acc1, x0.x, x1.x, x0.y, x1.y, siphon_dsl::e2m1x2_to_bf16x2_scaled(w8, sc1), siphon_dsl::e2m1x2_to_bf16x2_scaled(w8 >> 8u, sc1));\n\
                         siphon_dsl::mma_bf16_m16n8k16(acc0, x0.z, x1.z, x0.w, x1.w, siphon_dsl::e2m1x2_to_bf16x2_scaled(w0 >> 16u, sc0), siphon_dsl::e2m1x2_to_bf16x2_scaled(w0 >> 24u, sc0));\n\
                         siphon_dsl::mma_bf16_m16n8k16(acc1, x0.z, x1.z, x0.w, x1.w, siphon_dsl::e2m1x2_to_bf16x2_scaled(w8 >> 16u, sc1), siphon_dsl::e2m1x2_to_bf16x2_scaled(w8 >> 24u, sc1));\n\
                     }}\n\
                 }}\n\
                 __syncwarp();\n\
             }}\n\
         #endif\n\
             siphon_dsl::cp_async_wait_n<0>();\n\
             __syncthreads();\n\
             float4* red = reinterpret_cast<float4*>(ring);\n\
             red[(warp * 2u + 0u) * 32u + lane] = make_float4(acc0[0], acc0[1], acc0[2], acc0[3]);\n\
             red[(warp * 2u + 1u) * 32u + lane] = make_float4(acc1[0], acc1[1], acc1[2], acc1[3]);\n\
             __syncthreads();\n\
             if (warp != 0u) return;\n\
             #pragma unroll\n\
             for (uint32_t wi = 1u; wi < {warps}u; ++wi) {{\n\
                 const float4 p0 = red[(wi * 2u + 0u) * 32u + lane], p1 = red[(wi * 2u + 1u) * 32u + lane];\n\
                 acc0[0] += p0.x; acc0[1] += p0.y; acc0[2] += p0.z; acc0[3] += p0.w;\n\
                 acc1[0] += p1.x; acc1[1] += p1.y; acc1[2] += p1.z; acc1[3] += p1.w;\n\
             }}\n\
             const uint32_t col0 = r0 + 2u * t, col1 = r0 + 8u + 2u * t;"
    );
    if fusion == OutputFusion::LmHead {
        let _ = writeln!(
            out,
            "    const float scale = gs2 * out_mul;\n\
                 auto fin = [&](float v) -> float {{\n\
                     v *= scale;\n\
                     if (softcap > 0.0f) v = softcap * siphon_dsl::fast_tanh_f32(v / softcap);\n\
                     return v;\n\
                 }};\n\
                 if (live0) {{\n\
                     float* lr0 = logits + static_cast<uint64_t>(m_row0) * static_cast<uint64_t>(vocab);\n\
                     const bool aligned0 = ((vocab & 1u) == 0u) || ((m_row0 & 1u) == 0u);\n\
                     if (aligned0 && (col0 + 1u < vocab)) *reinterpret_cast<float2*>(lr0 + col0) = make_float2(fin(acc0[0]), fin(acc0[1]));\n\
                     else {{ if (col0 < vocab) lr0[col0] = fin(acc0[0]); if (col0 + 1u < vocab) lr0[col0 + 1u] = fin(acc0[1]); }}\n\
                     if (aligned0 && (col1 + 1u < vocab)) *reinterpret_cast<float2*>(lr0 + col1) = make_float2(fin(acc1[0]), fin(acc1[1]));\n\
                     else {{ if (col1 < vocab) lr0[col1] = fin(acc1[0]); if (col1 + 1u < vocab) lr0[col1 + 1u] = fin(acc1[1]); }}\n\
                 }}\n\
                 if (live1) {{\n\
                     float* lr1 = logits + static_cast<uint64_t>(m_row1) * static_cast<uint64_t>(vocab);\n\
                     const bool aligned1 = ((vocab & 1u) == 0u) || ((m_row1 & 1u) == 0u);\n\
                     if (aligned1 && (col0 + 1u < vocab)) *reinterpret_cast<float2*>(lr1 + col0) = make_float2(fin(acc0[2]), fin(acc0[3]));\n\
                     else {{ if (col0 < vocab) lr1[col0] = fin(acc0[2]); if (col0 + 1u < vocab) lr1[col0 + 1u] = fin(acc0[3]); }}\n\
                     if (aligned1 && (col1 + 1u < vocab)) *reinterpret_cast<float2*>(lr1 + col1) = make_float2(fin(acc1[2]), fin(acc1[3]));\n\
                     else {{ if (col1 < vocab) lr1[col1] = fin(acc1[2]); if (col1 + 1u < vocab) lr1[col1 + 1u] = fin(acc1[3]); }}\n\
                 }}"
        );
    } else {
        let _ = writeln!(
            out,
            "    if (live0) {{\n\
                     __nv_bfloat16* yr0 = y + static_cast<uint64_t>(m_row0) * static_cast<uint64_t>(n);\n\
                     const bool aligned0 = ((n & 1u) == 0u) || ((m_row0 & 1u) == 0u);\n\
                     if (aligned0 && (col0 + 1u < n)) *reinterpret_cast<uint32_t*>(yr0 + col0) = siphon_dsl::pack_bf16x2(gs2 * acc0[0], gs2 * acc0[1]);\n\
                     else {{ if (col0 < n) yr0[col0] = __float2bfloat16_rn(gs2 * acc0[0]); if (col0 + 1u < n) yr0[col0 + 1u] = __float2bfloat16_rn(gs2 * acc0[1]); }}\n\
                     if (aligned0 && (col1 + 1u < n)) *reinterpret_cast<uint32_t*>(yr0 + col1) = siphon_dsl::pack_bf16x2(gs2 * acc1[0], gs2 * acc1[1]);\n\
                     else {{ if (col1 < n) yr0[col1] = __float2bfloat16_rn(gs2 * acc1[0]); if (col1 + 1u < n) yr0[col1 + 1u] = __float2bfloat16_rn(gs2 * acc1[1]); }}\n\
                 }}\n\
                 if (live1) {{\n\
                     __nv_bfloat16* yr1 = y + static_cast<uint64_t>(m_row1) * static_cast<uint64_t>(n);\n\
                     const bool aligned1 = ((n & 1u) == 0u) || ((m_row1 & 1u) == 0u);\n\
                     if (aligned1 && (col0 + 1u < n)) *reinterpret_cast<uint32_t*>(yr1 + col0) = siphon_dsl::pack_bf16x2(gs2 * acc0[2], gs2 * acc0[3]);\n\
                     else {{ if (col0 < n) yr1[col0] = __float2bfloat16_rn(gs2 * acc0[2]); if (col0 + 1u < n) yr1[col0 + 1u] = __float2bfloat16_rn(gs2 * acc0[3]); }}\n\
                     if (aligned1 && (col1 + 1u < n)) *reinterpret_cast<uint32_t*>(yr1 + col1) = siphon_dsl::pack_bf16x2(gs2 * acc1[2], gs2 * acc1[3]);\n\
                     else {{ if (col1 < n) yr1[col1] = __float2bfloat16_rn(gs2 * acc1[2]); if (col1 + 1u < n) yr1[col1 + 1u] = __float2bfloat16_rn(gs2 * acc1[3]); }}\n\
                 }}"
        );
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "Emits 3-stage cp.async BM=64 BN=64 BK=64 W4A16 prefill kernels for Single, MultiConcat, and DualSwiGlu."
)]
fn emit_w4a16_prefill_body(out: &mut String, fusion: OutputFusion) {
    emit_l2_swizzle_bx_by_cuda(out);
    if fusion == OutputFusion::DualSwiGlu {
        let _ = writeln!(
            out,
            "    constexpr uint32_t kBm = 64u, kBn = 64u, kBk = 64u, kStages = 3u;\n\
                 constexpr uint32_t kXBytes = 8192u, kWBytes = 2048u, kScBytes = 256u, kStageBytes = 12800u;\n\
                 constexpr uint32_t kWgOff = kXBytes, kWuOff = kXBytes + kWBytes, kScOff = kXBytes + 2u * kWBytes;\n\
                 __shared__ __align__(128) uint8_t smem[kStages * kStageBytes];\n\
                 const uint32_t tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;\n\
                 const uint32_t g = lane >> 2u, t = lane & 3u, warp_n = warp >> 1u, warp_m = warp & 1u;\n\
                 const uint32_t n0 = bx * kBn, m0 = by * kBm;\n\
                 const uint32_t half_k = k >> 1u, n_blk = k >> 4u, stages = (k + kBk - 1u) / kBk;\n\
                 const uint32_t smem0 = siphon_dsl::smem_addr(smem);\n\
                 const bool w_is_up = (tid >= 128u);\n\
                 const uint32_t w_tid = tid & 127u, w_ld_r = w_tid >> 1u, w_ld_c = w_tid & 1u;\n\
                 const uint32_t w_ld_row_g = n0 + w_ld_r;\n\
                 const bool w_valid = (w_ld_row_g < n);\n\
                 const uint32_t w_ld_dst = (w_is_up ? kWuOff : kWgOff) + (w_ld_r * 2u + (w_ld_c ^ ((w_ld_r >> 2u) & 1u))) * 16u;\n\
                 const uint8_t* w_src = (w_is_up ? w_up : w_gate) + static_cast<uint64_t>(w_valid ? w_ld_row_g : 0u) * static_cast<uint64_t>(half_k) + w_ld_c * 16u;\n\
                 const bool sc_lane = (tid < 128u), sc_is_up = (tid >= 64u);\n\
                 const uint32_t sc_r = tid & 63u, sc_row_g = n0 + sc_r;\n\
                 const bool sc_valid = sc_lane && (sc_row_g < n);\n\
                 const uint8_t* sc_src = (sc_is_up ? sc_up : sc_gate) + static_cast<uint64_t>(sc_valid ? sc_row_g : 0u) * static_cast<uint64_t>(n_blk);\n\
                 auto load_stage = [&](uint32_t s, uint32_t st) {{\n\
                     const uint32_t base = smem0 + st * kStageBytes, k0 = s * kBk;\n\
                     #pragma unroll\n\
                     for (uint32_t q = 0u; q < 2u; ++q) {{\n\
                         const uint32_t idx = q * 256u + tid, xr = idx >> 3u, xc = idx & 7u;\n\
                         const uint32_t xm_g = m0 + xr, xk_g = k0 + xc * 8u;\n\
                         const int xrem = (xm_g < m) ? (static_cast<int>(k) - static_cast<int>(xk_g)) * 2 : 0;\n\
                         const int xbytes = (xrem >= 16) ? 16 : (xrem > 0 ? xrem : 0);\n\
                         const uint32_t xdst = base + (xr * 8u + (xc ^ (xr & 7u))) * 16u;\n\
                         const __nv_bfloat16* xsrc = x + static_cast<uint64_t>(xm_g < m ? xm_g : 0u) * static_cast<uint64_t>(k) + (xk_g < k ? xk_g : 0u);\n\
                         siphon_dsl::cp_async16_ca_zfill(xdst, xsrc, xbytes);\n\
                     }}\n\
                     const uint32_t w_off = s * 32u;\n\
                     const int wrem = static_cast<int>(half_k) - static_cast<int>(w_off + w_ld_c * 16u);\n\
                     const int wbytes = (wrem >= 16) ? 16 : (wrem > 0 ? wrem : 0);\n\
                     const int wb = w_valid ? wbytes : 0;\n\
                     if ((half_k & 15u) == 0u) {{\n\
                         siphon_dsl::cp_async16_cg_zfill(base + w_ld_dst, w_src + w_off, wb);\n\
                     }} else {{\n\
                         uint8_t* dst_w = smem + st * kStageBytes + w_ld_dst;\n\
                         #pragma unroll\n\
                         for (int b = 0; b < 16; ++b) dst_w[b] = (b < wb) ? w_src[w_off + static_cast<uint32_t>(b)] : 0u;\n\
                     }}\n\
                     if (sc_lane) {{\n\
                         const uint32_t sc_off = s * 4u;\n\
                         const int srem = static_cast<int>(n_blk) - static_cast<int>(sc_off);\n\
                         const int sbytes = (srem >= 4) ? 4 : (srem > 0 ? srem : 0);\n\
                         const int sb = sc_valid ? sbytes : 0;\n\
                         if ((n_blk & 3u) == 0u) {{\n\
                             siphon_dsl::cp_async4_ca_zfill(base + kScOff + tid * 4u, sc_src + sc_off, sb);\n\
                         }} else {{\n\
                             uint8_t* dst_s = smem + st * kStageBytes + kScOff + tid * 4u;\n\
                             #pragma unroll\n\
                             for (int b = 0; b < 4; ++b) dst_s[b] = (b < sb) ? sc_src[sc_off + static_cast<uint32_t>(b)] : 0u;\n\
                         }}\n\
                     }}\n\
                     siphon_dsl::cp_async_commit();\n\
                 }};\n\
                 if (stages > 0u) load_stage(0u, 0u); else siphon_dsl::cp_async_commit();\n\
                 if (stages > 1u) load_stage(1u, 1u); else siphon_dsl::cp_async_commit();\n\
                 float acc_g[4][4], acc_u[4][4];\n\
                 #pragma unroll\n\
                 for (uint32_t mi = 0u; mi < 4u; ++mi) {{\n\
                     acc_g[mi][0] = 0.0f; acc_g[mi][1] = 0.0f; acc_g[mi][2] = 0.0f; acc_g[mi][3] = 0.0f;\n\
                     acc_u[mi][0] = 0.0f; acc_u[mi][1] = 0.0f; acc_u[mi][2] = 0.0f; acc_u[mi][3] = 0.0f;\n\
                 }}\n\
                 const uint32_t x_ld_r_off = lane & 7u, x_ld_c_half = (lane >> 3u) & 1u;\n\
                 const uint32_t wr0 = warp_n * 16u + g, wr1 = wr0 + 8u;\n\
                 for (uint32_t s0 = 0u; s0 < stages; s0 += kStages) {{\n\
                     #pragma unroll\n\
                     for (uint32_t st = 0u; st < kStages; ++st) {{\n\
                         const uint32_t s = s0 + st;\n\
                         if (s < stages) {{\n\
                             siphon_dsl::cp_async_wait_n<kStages - 2>();\n\
                             __syncthreads();\n\
                             const uint32_t next_s = s + kStages - 1u;\n\
                             if (next_s < stages) load_stage(next_s, (st + kStages - 1u) % kStages); else siphon_dsl::cp_async_commit();\n\
                             const uint32_t x_base = smem0 + st * kStageBytes;\n\
                             const uint8_t* wg_smem = smem + st * kStageBytes + kWgOff;\n\
                             const uint8_t* wu_smem = smem + st * kStageBytes + kWuOff;\n\
                             const uint32_t* scg_u32 = reinterpret_cast<const uint32_t*>(smem + st * kStageBytes + kScOff);\n\
                             const uint32_t* scu_u32 = reinterpret_cast<const uint32_t*>(smem + st * kStageBytes + kScOff + kScBytes);\n\
                             uint32_t sg0[4], sg1[4], su0[4], su1[4];\n\
                             const uint32_t scg0_w = scg_u32[wr0], scg1_w = scg_u32[wr1];\n\
                             const uint32_t scu0_w = scu_u32[wr0], scu1_w = scu_u32[wr1];\n\
                             siphon_dsl::e4m3x2_scale_pairs(scg0_w & 0xffffu, sg0[0], sg0[1]); siphon_dsl::e4m3x2_scale_pairs(scg0_w >> 16u, sg0[2], sg0[3]);\n\
                             siphon_dsl::e4m3x2_scale_pairs(scg1_w & 0xffffu, sg1[0], sg1[1]); siphon_dsl::e4m3x2_scale_pairs(scg1_w >> 16u, sg1[2], sg1[3]);\n\
                             siphon_dsl::e4m3x2_scale_pairs(scu0_w & 0xffffu, su0[0], su0[1]); siphon_dsl::e4m3x2_scale_pairs(scu0_w >> 16u, su0[2], su0[3]);\n\
                             siphon_dsl::e4m3x2_scale_pairs(scu1_w & 0xffffu, su1[0], su1[1]); siphon_dsl::e4m3x2_scale_pairs(scu1_w >> 16u, su1[2], su1[3]);\n\
                             #pragma unroll\n\
                             for (uint32_t ks = 0u; ks < 4u; ++ks) {{\n\
                                 uint32_t xf[4][2];\n\
                                 #pragma unroll\n\
                                 for (uint32_t mi = 0u; mi < 4u; ++mi) {{\n\
                                     const uint32_t xr = warp_m * 32u + mi * 8u + x_ld_r_off;\n\
                                     const uint32_t xc = (2u * ks + x_ld_c_half) ^ (xr & 7u);\n\
                                     siphon_dsl::ldmatrix_x2_smem(xf[mi], x_base + (xr * 8u + xc) * 16u);\n\
                                 }}\n\
                                 const uint32_t c_u4 = ks >> 1u, b_sub = (ks & 1u) * 8u, swiz = c_u4 ^ ((wr0 >> 2u) & 1u);\n\
                                 const uint32_t w_off0 = (wr0 * 2u + swiz) * 16u + b_sub, w_off1 = (wr1 * 2u + swiz) * 16u + b_sub;\n\
                                 {{\n\
                                     const uint8_t* p0 = wg_smem + w_off0, *p1 = wg_smem + w_off1;\n\
                                     const uint32_t a0 = siphon_dsl::e2m1x2_to_bf16x2_scaled(p0[t], sg0[ks]);\n\
                                     const uint32_t a1 = siphon_dsl::e2m1x2_to_bf16x2_scaled(p1[t], sg1[ks]);\n\
                                     const uint32_t a2 = siphon_dsl::e2m1x2_to_bf16x2_scaled(p0[t + 4u], sg0[ks]);\n\
                                     const uint32_t a3 = siphon_dsl::e2m1x2_to_bf16x2_scaled(p1[t + 4u], sg1[ks]);\n\
                                     #pragma unroll\n\
                                     for (uint32_t mi = 0u; mi < 4u; ++mi) siphon_dsl::mma_bf16_m16n8k16(acc_g[mi], a0, a1, a2, a3, xf[mi][0], xf[mi][1]);\n\
                                 }}\n\
                                 {{\n\
                                     const uint8_t* p0 = wu_smem + w_off0, *p1 = wu_smem + w_off1;\n\
                                     const uint32_t a0 = siphon_dsl::e2m1x2_to_bf16x2_scaled(p0[t], su0[ks]);\n\
                                     const uint32_t a1 = siphon_dsl::e2m1x2_to_bf16x2_scaled(p1[t], su1[ks]);\n\
                                     const uint32_t a2 = siphon_dsl::e2m1x2_to_bf16x2_scaled(p0[t + 4u], su0[ks]);\n\
                                     const uint32_t a3 = siphon_dsl::e2m1x2_to_bf16x2_scaled(p1[t + 4u], su1[ks]);\n\
                                     #pragma unroll\n\
                                     for (uint32_t mi = 0u; mi < 4u; ++mi) siphon_dsl::mma_bf16_m16n8k16(acc_u[mi], a0, a1, a2, a3, xf[mi][0], xf[mi][1]);\n\
                                 }}\n\
                             }}\n\
                         }}\n\
                     }}\n\
                 }}\n\
                 siphon_dsl::cp_async_wait_n<0>();\n\
                 __syncthreads();\n\
                 __nv_bfloat16* s_out = reinterpret_cast<__nv_bfloat16*>(smem);\n\
                 #pragma unroll\n\
                 for (uint32_t mi = 0u; mi < 4u; ++mi) {{\n\
                     const uint32_t m_loc0 = warp_m * 32u + mi * 8u + 2u * t, m_loc1 = m_loc0 + 1u;\n\
                     s_out[m_loc0 * 64u + wr0] = __float2bfloat16_rn(siphon_dsl::fast_silu_f32(acc_g[mi][0] * gs2_gate) * (acc_u[mi][0] * gs2_up));\n\
                     s_out[m_loc1 * 64u + wr0] = __float2bfloat16_rn(siphon_dsl::fast_silu_f32(acc_g[mi][1] * gs2_gate) * (acc_u[mi][1] * gs2_up));\n\
                     s_out[m_loc0 * 64u + wr1] = __float2bfloat16_rn(siphon_dsl::fast_silu_f32(acc_g[mi][2] * gs2_gate) * (acc_u[mi][2] * gs2_up));\n\
                     s_out[m_loc1 * 64u + wr1] = __float2bfloat16_rn(siphon_dsl::fast_silu_f32(acc_g[mi][3] * gs2_gate) * (acc_u[mi][3] * gs2_up));\n\
                 }}\n\
                 __syncthreads();\n\
                 const uint4* s_out4 = reinterpret_cast<const uint4*>(s_out);\n\
                 const bool aligned_n = ((n & 7u) == 0u);\n\
                 #pragma unroll\n\
                 for (uint32_t q = 0u; q < 2u; ++q) {{\n\
                     const uint32_t idx = q * 256u + tid, mr = idx >> 3u, nc = idx & 7u;\n\
                     const uint32_t gm = m0 + mr, gn = n0 + nc * 8u;\n\
                     if (gm < m) {{\n\
                         if (aligned_n && gn + 8u <= n) *reinterpret_cast<uint4*>(y + static_cast<uint64_t>(gm) * static_cast<uint64_t>(n) + gn) = s_out4[idx];\n\
                         else {{ for (uint32_t j = 0u; j < 8u; ++j) if (gn + j < n) y[static_cast<uint64_t>(gm) * static_cast<uint64_t>(n) + gn + j] = s_out[mr * 64u + nc * 8u + j]; }}\n\
                     }}\n\
                 }}"
        );
        return;
    }

    if fusion == OutputFusion::MultiConcat {
        emit_qkvg_mux_cuda(out, 64, 6, "bx", true);
    } else {
        let _ = writeln!(out, "    const uint32_t n0 = bx * 64u;");
    }
    let _ = writeln!(
        out,
        "    constexpr uint32_t kBm = 64u, kBk = 64u, kStages = 3u;\n\
             constexpr uint32_t kXBytes = 8192u, kWBytes = 2048u, kStageBytes = 10496u;\n\
             __shared__ __align__(128) uint8_t smem[kStages * kStageBytes];\n\
             const uint32_t tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;\n\
             const uint32_t g = lane >> 2u, t = lane & 3u, warp_n = warp >> 1u, warp_m = warp & 1u;\n\
             const uint32_t m0 = by * kBm, half_k = k >> 1u, n_blk = k >> 4u, stages = (k + kBk - 1u) / kBk;\n\
             const uint32_t smem0 = siphon_dsl::smem_addr(smem);\n\
             const uint32_t w_ld_r = tid >> 1u, w_ld_c = tid & 1u, w_ld_row_g = n0 + w_ld_r;\n\
             const bool w_valid = (w_ld_row_g < n);\n\
             const uint32_t w_ld_dst = kXBytes + (w_ld_r * 2u + (w_ld_c ^ ((w_ld_r >> 2u) & 1u))) * 16u;\n\
             const uint8_t* w_src = w_u8 + static_cast<uint64_t>(w_valid ? w_ld_row_g : 0u) * static_cast<uint64_t>(half_k) + w_ld_c * 16u;\n\
             const bool sc_lane = (tid < 64u);\n\
             const uint32_t sc_row_g = n0 + tid;\n\
             const bool sc_valid = sc_lane && (sc_row_g < n);\n\
             const uint8_t* sc_src = sc_u8 + static_cast<uint64_t>(sc_valid ? sc_row_g : 0u) * static_cast<uint64_t>(n_blk);\n\
             auto load_stage = [&](uint32_t s, uint32_t st) {{\n\
                 const uint32_t base = smem0 + st * kStageBytes, k0 = s * kBk;\n\
                 #pragma unroll\n\
                 for (uint32_t q = 0u; q < 4u; ++q) {{\n\
                     const uint32_t idx = q * 128u + tid, xr = idx >> 3u, xc = idx & 7u;\n\
                     const uint32_t xm_g = m0 + xr, xk_g = k0 + xc * 8u;\n\
                     const int xrem = (xm_g < m) ? (static_cast<int>(k) - static_cast<int>(xk_g)) * 2 : 0;\n\
                     const int xbytes = (xrem >= 16) ? 16 : (xrem > 0 ? xrem : 0);\n\
                     const uint32_t xdst = base + (xr * 8u + (xc ^ (xr & 7u))) * 16u;\n\
                     const __nv_bfloat16* xsrc = x + static_cast<uint64_t>(xm_g < m ? xm_g : 0u) * static_cast<uint64_t>(k) + (xk_g < k ? xk_g : 0u);\n\
                     siphon_dsl::cp_async16_ca_zfill(xdst, xsrc, xbytes);\n\
                 }}\n\
                 const uint32_t w_off = s * 32u;\n\
                 const int wrem = static_cast<int>(half_k) - static_cast<int>(w_off + w_ld_c * 16u);\n\
                 const int wbytes = (wrem >= 16) ? 16 : (wrem > 0 ? wrem : 0);\n\
                 const int wb = w_valid ? wbytes : 0;\n\
                 if ((half_k & 15u) == 0u) {{\n\
                     siphon_dsl::cp_async16_cg_zfill(base + w_ld_dst, w_src + w_off, wb);\n\
                 }} else {{\n\
                     uint8_t* dst_w = smem + st * kStageBytes + w_ld_dst;\n\
                     #pragma unroll\n\
                     for (int b = 0; b < 16; ++b) dst_w[b] = (b < wb) ? w_src[w_off + static_cast<uint32_t>(b)] : 0u;\n\
                 }}\n\
                 if (sc_lane) {{\n\
                     const uint32_t sc_off = s * 4u;\n\
                     const int srem = static_cast<int>(n_blk) - static_cast<int>(sc_off);\n\
                     const int sbytes = (srem >= 4) ? 4 : (srem > 0 ? srem : 0);\n\
                     const int sb = sc_valid ? sbytes : 0;\n\
                     if ((n_blk & 3u) == 0u) {{\n\
                         siphon_dsl::cp_async4_ca_zfill(base + kXBytes + kWBytes + tid * 4u, sc_src + sc_off, sb);\n\
                     }} else {{\n\
                         uint8_t* dst_s = smem + st * kStageBytes + kXBytes + kWBytes + tid * 4u;\n\
                         #pragma unroll\n\
                         for (int b = 0; b < 4; ++b) dst_s[b] = (b < sb) ? sc_src[sc_off + static_cast<uint32_t>(b)] : 0u;\n\
                     }}\n\
                 }}\n\
                 siphon_dsl::cp_async_commit();\n\
             }};\n\
             if (stages > 0u) load_stage(0u, 0u); else siphon_dsl::cp_async_commit();\n\
             if (stages > 1u) load_stage(1u, 1u); else siphon_dsl::cp_async_commit();\n\
             float acc[2][4][4];\n\
             #pragma unroll\n\
             for (uint32_t ni = 0u; ni < 2u; ++ni) {{\n\
                 #pragma unroll\n\
                 for (uint32_t mi = 0u; mi < 4u; ++mi) {{\n\
                     acc[ni][mi][0] = 0.0f; acc[ni][mi][1] = 0.0f; acc[ni][mi][2] = 0.0f; acc[ni][mi][3] = 0.0f;\n\
                 }}\n\
             }}\n\
             const uint32_t x_ld_r_off = lane & 7u, x_ld_c_half = (lane >> 3u) & 1u;\n\
             for (uint32_t s0 = 0u; s0 < stages; s0 += kStages) {{\n\
                 #pragma unroll\n\
                 for (uint32_t st = 0u; st < kStages; ++st) {{\n\
                     const uint32_t s = s0 + st;\n\
                     if (s < stages) {{\n\
                         siphon_dsl::cp_async_wait_n<kStages - 2>();\n\
                         __syncthreads();\n\
                         const uint32_t next_s = s + kStages - 1u;\n\
                         if (next_s < stages) load_stage(next_s, (st + kStages - 1u) % kStages); else siphon_dsl::cp_async_commit();\n\
                         const uint32_t x_base = smem0 + st * kStageBytes;\n\
                         const uint8_t* w_smem = smem + st * kStageBytes + kXBytes;\n\
                         const uint32_t* sc_u32 = reinterpret_cast<const uint32_t*>(smem + st * kStageBytes + kXBytes + kWBytes);\n\
                         uint32_t s0_n[2][4], s1_n[2][4];\n\
                         #pragma unroll\n\
                         for (uint32_t ni = 0u; ni < 2u; ++ni) {{\n\
                             const uint32_t wr0 = warp_n * 32u + ni * 16u + g;\n\
                             const uint32_t sc0_w = sc_u32[wr0], sc1_w = sc_u32[wr0 + 8u];\n\
                             siphon_dsl::e4m3x2_scale_pairs(sc0_w & 0xffffu, s0_n[ni][0], s0_n[ni][1]);\n\
                             siphon_dsl::e4m3x2_scale_pairs(sc0_w >> 16u,    s0_n[ni][2], s0_n[ni][3]);\n\
                             siphon_dsl::e4m3x2_scale_pairs(sc1_w & 0xffffu, s1_n[ni][0], s1_n[ni][1]);\n\
                             siphon_dsl::e4m3x2_scale_pairs(sc1_w >> 16u,    s1_n[ni][2], s1_n[ni][3]);\n\
                         }}\n\
                         #pragma unroll\n\
                         for (uint32_t ks = 0u; ks < 4u; ++ks) {{\n\
                             uint32_t xf[4][2];\n\
                             #pragma unroll\n\
                             for (uint32_t mi = 0u; mi < 4u; ++mi) {{\n\
                                 const uint32_t xr = warp_m * 32u + mi * 8u + x_ld_r_off;\n\
                                 const uint32_t xc = (2u * ks + x_ld_c_half) ^ (xr & 7u);\n\
                                 siphon_dsl::ldmatrix_x2_smem(xf[mi], x_base + (xr * 8u + xc) * 16u);\n\
                             }}\n\
                             const uint32_t c_u4 = ks >> 1u, b_sub = (ks & 1u) * 8u;\n\
                             #pragma unroll\n\
                             for (uint32_t ni = 0u; ni < 2u; ++ni) {{\n\
                                 const uint32_t wr0 = warp_n * 32u + ni * 16u + g, wr1 = wr0 + 8u;\n\
                                 const uint32_t swiz = c_u4 ^ ((wr0 >> 2u) & 1u);\n\
                                 const uint8_t* p0 = w_smem + (wr0 * 2u + swiz) * 16u + b_sub;\n\
                                 const uint8_t* p1 = w_smem + (wr1 * 2u + swiz) * 16u + b_sub;\n\
                                 const uint32_t sc0 = s0_n[ni][ks], sc1 = s1_n[ni][ks];\n\
                                 const uint32_t a0 = siphon_dsl::e2m1x2_to_bf16x2_scaled(p0[t], sc0);\n\
                                 const uint32_t a1 = siphon_dsl::e2m1x2_to_bf16x2_scaled(p1[t], sc1);\n\
                                 const uint32_t a2 = siphon_dsl::e2m1x2_to_bf16x2_scaled(p0[t + 4u], sc0);\n\
                                 const uint32_t a3 = siphon_dsl::e2m1x2_to_bf16x2_scaled(p1[t + 4u], sc1);\n\
                                 #pragma unroll\n\
                                 for (uint32_t mi = 0u; mi < 4u; ++mi) siphon_dsl::mma_bf16_m16n8k16(acc[ni][mi], a0, a1, a2, a3, xf[mi][0], xf[mi][1]);\n\
                             }}\n\
                         }}\n\
                     }}\n\
                 }}\n\
             }}\n\
             siphon_dsl::cp_async_wait_n<0>();\n\
             __syncthreads();\n\
             __nv_bfloat16* s_out = reinterpret_cast<__nv_bfloat16*>(smem);\n\
             #pragma unroll\n\
             for (uint32_t ni = 0u; ni < 2u; ++ni) {{\n\
                 const uint32_t n_loc0 = warp_n * 32u + ni * 16u + g, n_loc1 = n_loc0 + 8u;\n\
                 #pragma unroll\n\
                 for (uint32_t mi = 0u; mi < 4u; ++mi) {{\n\
                     const uint32_t m_loc0 = warp_m * 32u + mi * 8u + 2u * t, m_loc1 = m_loc0 + 1u;\n\
                     s_out[m_loc0 * 64u + n_loc0] = __float2bfloat16_rn(gs2 * acc[ni][mi][0]);\n\
                     s_out[m_loc1 * 64u + n_loc0] = __float2bfloat16_rn(gs2 * acc[ni][mi][1]);\n\
                     s_out[m_loc0 * 64u + n_loc1] = __float2bfloat16_rn(gs2 * acc[ni][mi][2]);\n\
                     s_out[m_loc1 * 64u + n_loc1] = __float2bfloat16_rn(gs2 * acc[ni][mi][3]);\n\
                 }}\n\
             }}\n\
             __syncthreads();\n\
             const uint4* s_out4 = reinterpret_cast<const uint4*>(s_out);\n\
             const bool aligned_n = ((n & 7u) == 0u);\n\
             #pragma unroll\n\
             for (uint32_t q = 0u; q < 4u; ++q) {{\n\
                 const uint32_t idx = q * 128u + tid, mr = idx >> 3u, nc = idx & 7u;\n\
                 const uint32_t gm = m0 + mr, gn = n0 + nc * 8u;\n\
                 if (gm < m) {{\n\
                     if (aligned_n && gn + 8u <= n) *reinterpret_cast<uint4*>(y + static_cast<uint64_t>(gm) * static_cast<uint64_t>(n) + gn) = s_out4[idx];\n\
                     else {{ for (uint32_t j = 0u; j < 8u; ++j) if (gn + j < n) y[static_cast<uint64_t>(gm) * static_cast<uint64_t>(n) + gn + j] = s_out[mr * 64u + nc * 8u + j]; }}\n\
                 }}\n\
             }}"
    );
}

/// Emits zero-spill B=1 NVFP4 GEMV companion kernels alongside `laminar_gemv_nvfp4_bf16`:
/// 1. `laminar_gemv_nvfp4_add_bf16`: residual-accumulating GEMV (`y[r] = bf16(y[r] + bf16(dot))`)
/// 2. `laminar_gemv_nvfp4_gate_up_clipped_swiglu_bf16`: fused gate+up+clipped-SwiGLU (reads `x` once)
/// 3. `laminar_gemv_nvfp4_grouped4_bf16`: up to 4 independent NVFP4 GEMVs in one launch (saturates all SMs)
#[expect(
    clippy::too_many_lines,
    reason = "Three compact zero-spill B=1 NVFP4 GEMV fusion companions sharing dot32_nvfp4_reg."
)]
fn emit_nvfp4_gemv_companions_cuda(out: &mut String) {
    let _ = writeln!(
        out,
        "\n// Fused B=1 NVFP4 W4A16 GEMV + BF16 residual add (bit-exact with gemv + add_inplace)\n\
         extern \"C\" __global__ __launch_bounds__(128, 6)\n\
         void laminar_gemv_nvfp4_add_bf16(\n\
             const __nv_bfloat16* __restrict__ x,\n\
             const uint8_t* __restrict__ w_u8,\n\
             const uint8_t* __restrict__ sc_u8,\n\
             __nv_bfloat16* __restrict__ y,\n\
             float gs2,\n\
             uint32_t n,\n\
             uint32_t k\n\
         ) {{\n\
             const uint32_t warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;\n\
             const uint32_t row0 = blockIdx.x * 8u + warp * 2u;\n\
             if (row0 >= n) return;\n\
             const uint32_t row1 = row0 + 1u;\n\
             const bool has1 = (row1 < n);\n\
             const uint32_t half_k = k >> 1u, n_blk = k >> 4u;\n\
             const uint8_t* w0 = w_u8 + static_cast<uint64_t>(row0) * static_cast<uint64_t>(half_k);\n\
             const uint8_t* s0 = sc_u8 + static_cast<uint64_t>(row0) * static_cast<uint64_t>(n_blk);\n\
             const uint8_t* w1 = has1 ? (w_u8 + static_cast<uint64_t>(row1) * static_cast<uint64_t>(half_k)) : w0;\n\
             const uint8_t* s1 = has1 ? (sc_u8 + static_cast<uint64_t>(row1) * static_cast<uint64_t>(n_blk)) : s0;\n\
             float acc0 = 0.0f, acc1 = 0.0f;\n\
             if ((n_blk & 1u) == 0u) {{\n\
                 const uint32_t n_pairs = n_blk >> 1u;\n\
                 const uint4* x_u4 = reinterpret_cast<const uint4*>(x);\n\
                 const uint4* w0_u4 = reinterpret_cast<const uint4*>(w0), *w1_u4 = reinterpret_cast<const uint4*>(w1);\n\
                 const uint16_t* s0_u16 = reinterpret_cast<const uint16_t*>(s0), *s1_u16 = reinterpret_cast<const uint16_t*>(s1);\n\
                 for (uint32_t p = lane; p < n_pairs; p += 32u) {{\n\
                     const uint4 wv0 = siphon_dsl::load_u4_stream(w0_u4 + p);\n\
                     const uint32_t sv0 = siphon_dsl::load_u16_stream(s0_u16 + p);\n\
                     const uint4 wv1 = siphon_dsl::load_u4_stream(w1_u4 + p);\n\
                     const uint32_t sv1 = siphon_dsl::load_u16_stream(s1_u16 + p);\n\
                     const uint4 x0 = x_u4[p * 4u + 0u], x1 = x_u4[p * 4u + 1u], x2 = x_u4[p * 4u + 2u], x3 = x_u4[p * 4u + 3u];\n\
                     acc0 += siphon_dsl::dot32_nvfp4_reg(x0, x1, x2, x3, wv0, sv0);\n\
                     acc1 += siphon_dsl::dot32_nvfp4_reg(x0, x1, x2, x3, wv1, sv1);\n\
                 }}\n\
             }} else {{\n\
                 for (uint32_t b = lane; b < n_blk; b += 32u) {{\n\
                     acc0 += siphon_dsl::dot16_nvfp4_bf16(x + b * 16u, w0 + b * 8u, s0[b]);\n\
                     if (has1) acc1 += siphon_dsl::dot16_nvfp4_bf16(x + b * 16u, w1 + b * 8u, s1[b]);\n\
                 }}\n\
             }}\n\
             acc0 = siphon_dsl::warp_sum_f32(acc0) * gs2;\n\
             acc1 = siphon_dsl::warp_sum_f32(acc1) * gs2;\n\
             if (lane == 0u) {{\n\
                 const float d0 = __bfloat162float(__float2bfloat16_rn(acc0));\n\
                 y[row0] = __float2bfloat16_rn(__bfloat162float(y[row0]) + d0);\n\
                 if (has1) {{\n\
                     const float d1 = __bfloat162float(__float2bfloat16_rn(acc1));\n\
                     y[row1] = __float2bfloat16_rn(__bfloat162float(y[row1]) + d1);\n\
                 }}\n\
             }}\n\
         }}\n\
         \n\
         // Fused B=1 NVFP4 W4A16 Gate+Up+Clipped-SwiGLU (bit-exact with separate gate + up + clipped_swiglu)\n\
         extern \"C\" __global__ __launch_bounds__(128, 6)\n\
         void laminar_gemv_nvfp4_gate_up_clipped_swiglu_bf16(\n\
             const __nv_bfloat16* __restrict__ x,\n\
             const uint8_t* __restrict__ w_gate,\n\
             const uint8_t* __restrict__ sc_gate,\n\
             const uint8_t* __restrict__ w_up,\n\
             const uint8_t* __restrict__ sc_up,\n\
             __nv_bfloat16* __restrict__ y,\n\
             float gs2_gate,\n\
             float gs2_up,\n\
             float swiglu_limit,\n\
             uint32_t n,\n\
             uint32_t k\n\
         ) {{\n\
             const uint32_t warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;\n\
             const uint32_t row = blockIdx.x * 4u + warp;\n\
             if (row >= n) return;\n\
             const uint32_t half_k = k >> 1u, n_blk = k >> 4u;\n\
             const uint8_t* wg = w_gate + static_cast<uint64_t>(row) * static_cast<uint64_t>(half_k);\n\
             const uint8_t* wu = w_up + static_cast<uint64_t>(row) * static_cast<uint64_t>(half_k);\n\
             const uint8_t* sg = sc_gate + static_cast<uint64_t>(row) * static_cast<uint64_t>(n_blk);\n\
             const uint8_t* su = sc_up + static_cast<uint64_t>(row) * static_cast<uint64_t>(n_blk);\n\
             float acc_g = 0.0f, acc_u = 0.0f;\n\
             if ((n_blk & 1u) == 0u) {{\n\
                 const uint32_t n_pairs = n_blk >> 1u;\n\
                 const uint4* x_u4 = reinterpret_cast<const uint4*>(x);\n\
                 const uint4* wg_u4 = reinterpret_cast<const uint4*>(wg);\n\
                 const uint4* wu_u4 = reinterpret_cast<const uint4*>(wu);\n\
                 const uint16_t* sg_u16 = reinterpret_cast<const uint16_t*>(sg);\n\
                 const uint16_t* su_u16 = reinterpret_cast<const uint16_t*>(su);\n\
                 for (uint32_t p = lane; p < n_pairs; p += 32u) {{\n\
                     const uint4 wvg = siphon_dsl::load_u4_stream(wg_u4 + p);\n\
                     const uint32_t svg = siphon_dsl::load_u16_stream(sg_u16 + p);\n\
                     const uint4 wvu = siphon_dsl::load_u4_stream(wu_u4 + p);\n\
                     const uint32_t svu = siphon_dsl::load_u16_stream(su_u16 + p);\n\
                     const uint4 x0 = x_u4[p * 4u + 0u], x1 = x_u4[p * 4u + 1u], x2 = x_u4[p * 4u + 2u], x3 = x_u4[p * 4u + 3u];\n\
                     acc_g += siphon_dsl::dot32_nvfp4_reg(x0, x1, x2, x3, wvg, svg);\n\
                     acc_u += siphon_dsl::dot32_nvfp4_reg(x0, x1, x2, x3, wvu, svu);\n\
                 }}\n\
             }} else {{\n\
                 for (uint32_t b = lane; b < n_blk; b += 32u) {{\n\
                     acc_g += siphon_dsl::dot16_nvfp4_bf16(x + b * 16u, wg + b * 8u, sg[b]);\n\
                     acc_u += siphon_dsl::dot16_nvfp4_bf16(x + b * 16u, wu + b * 8u, su[b]);\n\
                 }}\n\
             }}\n\
             float g = __bfloat162float(__float2bfloat16_rn(siphon_dsl::warp_sum_f32(acc_g) * gs2_gate));\n\
             float u = __bfloat162float(__float2bfloat16_rn(siphon_dsl::warp_sum_f32(acc_u) * gs2_up));\n\
             if (lane == 0u) {{\n\
                 const float lim = (swiglu_limit > 0.0f) ? swiglu_limit : 1.0e30f;\n\
                 g = fminf(fmaxf(g, -lim), lim);\n\
                 u = fminf(fmaxf(u, -lim), lim);\n\
                 y[row] = __float2bfloat16_rn((g / (1.0f + expf(-g))) * u);\n\
             }}\n\
         }}\n\
         \n\
         // Grouped B=1 NVFP4 W4A16 GEMV (up to 4 independent groups in 1 launch -> saturates all SMs!)\n\
         // Grid: ((n_per_group + 7)/8, n_groups, 1), Block: (128, 1, 1).\n\
         extern \"C\" __global__ __launch_bounds__(128, 6)\n\
         void laminar_gemv_nvfp4_grouped4_bf16(\n\
             const __nv_bfloat16* __restrict__ x_base,\n\
             __nv_bfloat16* __restrict__ y_base,\n\
             const uint8_t* __restrict__ w0_in, const uint8_t* __restrict__ s0_in, float gs2_0,\n\
             const uint8_t* __restrict__ w1_in, const uint8_t* __restrict__ s1_in, float gs2_1,\n\
             const uint8_t* __restrict__ w2_in, const uint8_t* __restrict__ s2_in, float gs2_2,\n\
             const uint8_t* __restrict__ w3_in, const uint8_t* __restrict__ s3_in, float gs2_3,\n\
             uint32_t n_groups,\n\
             uint32_t n,\n\
             uint32_t k\n\
         ) {{\n\
             const uint32_t g = blockIdx.y;\n\
             if (g >= n_groups) return;\n\
             const uint32_t warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;\n\
             const uint32_t row0 = blockIdx.x * 8u + warp * 2u;\n\
             if (row0 >= n) return;\n\
             const uint32_t row1 = row0 + 1u;\n\
             const bool has1 = (row1 < n);\n\
             const uint8_t* w_u8 = (g == 0u) ? w0_in : (g == 1u) ? w1_in : (g == 2u) ? w2_in : w3_in;\n\
             const uint8_t* sc_u8 = (g == 0u) ? s0_in : (g == 1u) ? s1_in : (g == 2u) ? s2_in : s3_in;\n\
             const float gs2 = (g == 0u) ? gs2_0 : (g == 1u) ? gs2_1 : (g == 2u) ? gs2_2 : gs2_3;\n\
             const __nv_bfloat16* x = x_base + static_cast<uint64_t>(g) * static_cast<uint64_t>(k);\n\
             __nv_bfloat16* y = y_base + static_cast<uint64_t>(g) * static_cast<uint64_t>(n);\n\
             const uint32_t half_k = k >> 1u, n_blk = k >> 4u;\n\
             const uint8_t* w0 = w_u8 + static_cast<uint64_t>(row0) * static_cast<uint64_t>(half_k);\n\
             const uint8_t* s0 = sc_u8 + static_cast<uint64_t>(row0) * static_cast<uint64_t>(n_blk);\n\
             const uint8_t* w1 = has1 ? (w_u8 + static_cast<uint64_t>(row1) * static_cast<uint64_t>(half_k)) : w0;\n\
             const uint8_t* s1 = has1 ? (sc_u8 + static_cast<uint64_t>(row1) * static_cast<uint64_t>(n_blk)) : s0;\n\
             float acc0 = 0.0f, acc1 = 0.0f;\n\
             if ((n_blk & 1u) == 0u) {{\n\
                 const uint32_t n_pairs = n_blk >> 1u;\n\
                 const uint4* x_u4 = reinterpret_cast<const uint4*>(x);\n\
                 const uint4* w0_u4 = reinterpret_cast<const uint4*>(w0), *w1_u4 = reinterpret_cast<const uint4*>(w1);\n\
                 const uint16_t* s0_u16 = reinterpret_cast<const uint16_t*>(s0), *s1_u16 = reinterpret_cast<const uint16_t*>(s1);\n\
                 for (uint32_t p = lane; p < n_pairs; p += 32u) {{\n\
                     const uint4 wv0 = siphon_dsl::load_u4_stream(w0_u4 + p);\n\
                     const uint32_t sv0 = siphon_dsl::load_u16_stream(s0_u16 + p);\n\
                     const uint4 wv1 = siphon_dsl::load_u4_stream(w1_u4 + p);\n\
                     const uint32_t sv1 = siphon_dsl::load_u16_stream(s1_u16 + p);\n\
                     const uint4 x0 = x_u4[p * 4u + 0u], x1 = x_u4[p * 4u + 1u], x2 = x_u4[p * 4u + 2u], x3 = x_u4[p * 4u + 3u];\n\
                     acc0 += siphon_dsl::dot32_nvfp4_reg(x0, x1, x2, x3, wv0, sv0);\n\
                     acc1 += siphon_dsl::dot32_nvfp4_reg(x0, x1, x2, x3, wv1, sv1);\n\
                 }}\n\
             }} else {{\n\
                 for (uint32_t b = lane; b < n_blk; b += 32u) {{\n\
                     acc0 += siphon_dsl::dot16_nvfp4_bf16(x + b * 16u, w0 + b * 8u, s0[b]);\n\
                     if (has1) acc1 += siphon_dsl::dot16_nvfp4_bf16(x + b * 16u, w1 + b * 8u, s1[b]);\n\
                 }}\n\
             }}\n\
             acc0 = siphon_dsl::warp_sum_f32(acc0) * gs2;\n\
             acc1 = siphon_dsl::warp_sum_f32(acc1) * gs2;\n\
             if (lane == 0u) {{\n\
                 y[row0] = __float2bfloat16_rn(acc0);\n\
                 if (has1) y[row1] = __float2bfloat16_rn(acc1);\n\
             }}\n\
         }}\n\
         \n\
         // Fused M=2..=16 NVFP4 W4A16 GEMM + BF16 residual add (reads weights once across up to 16 tokens)\n\
         // Grid: (ceil(n/4), ceil(m/16), 1), Block: (128, 1, 1).\n\
         extern \"C\" __global__ __launch_bounds__(128, 4)\n\
         void laminar_gemm_nvfp4_add_t16_bf16(\n\
             const __nv_bfloat16* __restrict__ x,\n\
             const uint8_t* __restrict__ w_u8,\n\
             const uint8_t* __restrict__ sc_u8,\n\
             __nv_bfloat16* __restrict__ y,\n\
             float gs2,\n\
             uint32_t m,\n\
             uint32_t n,\n\
             uint32_t k\n\
         ) {{\n\
             const uint32_t warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;\n\
             const uint32_t row = blockIdx.x * 4u + warp;\n\
             const uint32_t m0 = blockIdx.y * 16u;\n\
             if (row >= n || m0 >= m) return;\n\
             const uint32_t n_tok = (m - m0 < 16u) ? (m - m0) : 16u;\n\
             const uint32_t half_k = k >> 1u, n_blk = k >> 4u, k8 = k >> 3u;\n\
             const uint8_t* wr = w_u8 + static_cast<uint64_t>(row) * static_cast<uint64_t>(half_k);\n\
             const uint8_t* sr = sc_u8 + static_cast<uint64_t>(row) * static_cast<uint64_t>(n_blk);\n\
             const uint4* xb = reinterpret_cast<const uint4*>(x + static_cast<uint64_t>(m0) * static_cast<uint64_t>(k));\n\
             float acc[16];\n\
             #pragma unroll\n\
             for (int t = 0; t < 16; ++t) acc[t] = 0.0f;\n\
             if ((n_blk & 1u) == 0u) {{\n\
                 const uint32_t n_pairs = n_blk >> 1u;\n\
                 const uint4* w_u4 = reinterpret_cast<const uint4*>(wr);\n\
                 const uint16_t* s_u16 = reinterpret_cast<const uint16_t*>(sr);\n\
                 for (uint32_t p = lane; p < n_pairs; p += 32u) {{\n\
                     const uint4 wv = siphon_dsl::load_u4_stream(w_u4 + p);\n\
                     const uint32_t sv = siphon_dsl::load_u16_stream(s_u16 + p);\n\
                     #pragma unroll\n\
                     for (uint32_t t = 0u; t < 16u; ++t) {{\n\
                         if (t < n_tok) {{\n\
                             const uint4* xt = xb + static_cast<uint64_t>(t) * k8 + p * 4u;\n\
                             acc[t] += siphon_dsl::dot32_nvfp4_reg(xt[0], xt[1], xt[2], xt[3], wv, sv);\n\
                         }}\n\
                     }}\n\
                 }}\n\
             }} else {{\n\
                 for (uint32_t b = lane; b < n_blk; b += 32u) {{\n\
                     const uint8_t sc = sr[b];\n\
                     const uint8_t* wb = wr + b * 8u;\n\
                     for (uint32_t t = 0u; t < n_tok; ++t) {{\n\
                         acc[t] += siphon_dsl::dot16_nvfp4_bf16(x + static_cast<uint64_t>(m0 + t) * k + b * 16u, wb, sc);\n\
                     }}\n\
                 }}\n\
             }}\n\
             #pragma unroll\n\
             for (uint32_t t = 0u; t < 16u; ++t) {{\n\
                 if (t < n_tok) {{\n\
                     const float v = siphon_dsl::warp_sum_f32(acc[t]) * gs2;\n\
                     if (lane == 0u) {{\n\
                         const uint64_t yi = static_cast<uint64_t>(m0 + t) * static_cast<uint64_t>(n) + row;\n\
                         const float d = __bfloat162float(__float2bfloat16_rn(v));\n\
                         y[yi] = __float2bfloat16_rn(__bfloat162float(y[yi]) + d);\n\
                     }}\n\
                 }}\n\
             }}\n\
         }}\n\
         \n\
         // Fused M=2..=16 NVFP4 W4A16 Gate+Up+Clipped-SwiGLU (T_TILE=8: reads gate+up+x once per 8 tokens)\n\
         // Grid: (ceil(n/4), ceil(m/8), 1), Block: (128, 1, 1).\n\
         extern \"C\" __global__ __launch_bounds__(128, 4)\n\
         void laminar_gemm_nvfp4_gate_up_clipped_swiglu_t8_bf16(\n\
             const __nv_bfloat16* __restrict__ x,\n\
             const uint8_t* __restrict__ w_gate,\n\
             const uint8_t* __restrict__ sc_gate,\n\
             const uint8_t* __restrict__ w_up,\n\
             const uint8_t* __restrict__ sc_up,\n\
             __nv_bfloat16* __restrict__ y,\n\
             float gs2_gate,\n\
             float gs2_up,\n\
             float swiglu_limit,\n\
             uint32_t m,\n\
             uint32_t n,\n\
             uint32_t k\n\
         ) {{\n\
             const uint32_t warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;\n\
             const uint32_t row = blockIdx.x * 4u + warp;\n\
             const uint32_t m0 = blockIdx.y * 8u;\n\
             if (row >= n || m0 >= m) return;\n\
             const uint32_t n_tok = (m - m0 < 8u) ? (m - m0) : 8u;\n\
             const uint32_t half_k = k >> 1u, n_blk = k >> 4u, k8 = k >> 3u;\n\
             const uint8_t* wg = w_gate + static_cast<uint64_t>(row) * static_cast<uint64_t>(half_k);\n\
             const uint8_t* wu = w_up + static_cast<uint64_t>(row) * static_cast<uint64_t>(half_k);\n\
             const uint8_t* sg = sc_gate + static_cast<uint64_t>(row) * static_cast<uint64_t>(n_blk);\n\
             const uint8_t* su = sc_up + static_cast<uint64_t>(row) * static_cast<uint64_t>(n_blk);\n\
             const uint4* xb = reinterpret_cast<const uint4*>(x + static_cast<uint64_t>(m0) * static_cast<uint64_t>(k));\n\
             float acc_g[8], acc_u[8];\n\
             #pragma unroll\n\
             for (int t = 0; t < 8; ++t) {{ acc_g[t] = 0.0f; acc_u[t] = 0.0f; }}\n\
             if ((n_blk & 1u) == 0u) {{\n\
                 const uint32_t n_pairs = n_blk >> 1u;\n\
                 const uint4* wg_u4 = reinterpret_cast<const uint4*>(wg);\n\
                 const uint4* wu_u4 = reinterpret_cast<const uint4*>(wu);\n\
                 const uint16_t* sg_u16 = reinterpret_cast<const uint16_t*>(sg);\n\
                 const uint16_t* su_u16 = reinterpret_cast<const uint16_t*>(su);\n\
                 for (uint32_t p = lane; p < n_pairs; p += 32u) {{\n\
                     const uint4 wvg = siphon_dsl::load_u4_stream(wg_u4 + p);\n\
                     const uint32_t svg = siphon_dsl::load_u16_stream(sg_u16 + p);\n\
                     const uint4 wvu = siphon_dsl::load_u4_stream(wu_u4 + p);\n\
                     const uint32_t svu = siphon_dsl::load_u16_stream(su_u16 + p);\n\
                     #pragma unroll\n\
                     for (uint32_t t = 0u; t < 8u; ++t) {{\n\
                         if (t < n_tok) {{\n\
                             const uint4* xt = xb + static_cast<uint64_t>(t) * k8 + p * 4u;\n\
                             const uint4 x0 = xt[0], x1 = xt[1], x2 = xt[2], x3 = xt[3];\n\
                             acc_g[t] += siphon_dsl::dot32_nvfp4_reg(x0, x1, x2, x3, wvg, svg);\n\
                             acc_u[t] += siphon_dsl::dot32_nvfp4_reg(x0, x1, x2, x3, wvu, svu);\n\
                         }}\n\
                     }}\n\
                 }}\n\
             }} else {{\n\
                 for (uint32_t b = lane; b < n_blk; b += 32u) {{\n\
                     for (uint32_t t = 0u; t < n_tok; ++t) {{\n\
                         const __nv_bfloat16* xt = x + static_cast<uint64_t>(m0 + t) * k + b * 16u;\n\
                         acc_g[t] += siphon_dsl::dot16_nvfp4_bf16(xt, wg + b * 8u, sg[b]);\n\
                         acc_u[t] += siphon_dsl::dot16_nvfp4_bf16(xt, wu + b * 8u, su[b]);\n\
                     }}\n\
                 }}\n\
             }}\n\
             const float lim = (swiglu_limit > 0.0f) ? swiglu_limit : 1.0e30f;\n\
             #pragma unroll\n\
             for (uint32_t t = 0u; t < 8u; ++t) {{\n\
                 if (t < n_tok) {{\n\
                     float g = __bfloat162float(__float2bfloat16_rn(siphon_dsl::warp_sum_f32(acc_g[t]) * gs2_gate));\n\
                     float u = __bfloat162float(__float2bfloat16_rn(siphon_dsl::warp_sum_f32(acc_u[t]) * gs2_up));\n\
                     if (lane == 0u) {{\n\
                         g = fminf(fmaxf(g, -lim), lim);\n\
                         u = fminf(fmaxf(u, -lim), lim);\n\
                         y[static_cast<uint64_t>(m0 + t) * static_cast<uint64_t>(n) + row] = __float2bfloat16_rn((g / (1.0f + expf(-g))) * u);\n\
                     }}\n\
                 }}\n\
             }}\n\
         }}\n\
         \n\
         // Grouped M=2..=16 NVFP4 W4A16 GEMM (up to 4 independent wo_a groups in 1 launch, T_TILE=16!)\n\
         // Input x_base layout: [m, n_groups * k] (row-major tokens x all groups); output y_base: [m, n_groups * n].\n\
         // Grid: (ceil(n/4), n_groups, ceil(m/16)), Block: (128, 1, 1).\n\
         extern \"C\" __global__ __launch_bounds__(128, 4)\n\
         void laminar_gemm_nvfp4_grouped4_t16_bf16(\n\
             const __nv_bfloat16* __restrict__ x_base,\n\
             __nv_bfloat16* __restrict__ y_base,\n\
             const uint8_t* __restrict__ w0_in, const uint8_t* __restrict__ s0_in, float gs2_0,\n\
             const uint8_t* __restrict__ w1_in, const uint8_t* __restrict__ s1_in, float gs2_1,\n\
             const uint8_t* __restrict__ w2_in, const uint8_t* __restrict__ s2_in, float gs2_2,\n\
             const uint8_t* __restrict__ w3_in, const uint8_t* __restrict__ s3_in, float gs2_3,\n\
             uint32_t m,\n\
             uint32_t n_groups,\n\
             uint32_t total_groups,\n\
             uint32_t n,\n\
             uint32_t k\n\
         ) {{\n\
             const uint32_t g = blockIdx.y;\n\
             const uint32_t m0 = blockIdx.z * 16u;\n\
             if (g >= n_groups || m0 >= m) return;\n\
             const uint32_t warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;\n\
             const uint32_t row = blockIdx.x * 4u + warp;\n\
             if (row >= n) return;\n\
             const uint32_t n_tok = (m - m0 < 16u) ? (m - m0) : 16u;\n\
             const uint8_t* w_u8 = (g == 0u) ? w0_in : (g == 1u) ? w1_in : (g == 2u) ? w2_in : w3_in;\n\
             const uint8_t* sc_u8 = (g == 0u) ? s0_in : (g == 1u) ? s1_in : (g == 2u) ? s2_in : s3_in;\n\
             const float gs2 = (g == 0u) ? gs2_0 : (g == 1u) ? gs2_1 : (g == 2u) ? gs2_2 : gs2_3;\n\
             const uint32_t half_k = k >> 1u, n_blk = k >> 4u;\n\
             const uint64_t x_row_stride = static_cast<uint64_t>(total_groups) * static_cast<uint64_t>(k);\n\
             const uint64_t y_row_stride = static_cast<uint64_t>(total_groups) * static_cast<uint64_t>(n);\n\
             const uint64_t x_g_off = static_cast<uint64_t>(g) * static_cast<uint64_t>(k);\n\
             const uint64_t y_g_off = static_cast<uint64_t>(g) * static_cast<uint64_t>(n) + row;\n\
             const uint8_t* wr = w_u8 + static_cast<uint64_t>(row) * static_cast<uint64_t>(half_k);\n\
             const uint8_t* sr = sc_u8 + static_cast<uint64_t>(row) * static_cast<uint64_t>(n_blk);\n\
             float acc[16];\n\
             #pragma unroll\n\
             for (int t = 0; t < 16; ++t) acc[t] = 0.0f;\n\
             if ((n_blk & 1u) == 0u) {{\n\
                 const uint32_t n_pairs = n_blk >> 1u;\n\
                 const uint4* w_u4 = reinterpret_cast<const uint4*>(wr);\n\
                 const uint16_t* s_u16 = reinterpret_cast<const uint16_t*>(sr);\n\
                 for (uint32_t p = lane; p < n_pairs; p += 32u) {{\n\
                     const uint4 wv = siphon_dsl::load_u4_stream(w_u4 + p);\n\
                     const uint32_t sv = siphon_dsl::load_u16_stream(s_u16 + p);\n\
                     #pragma unroll\n\
                     for (uint32_t t = 0u; t < 16u; ++t) {{\n\
                         if (t < n_tok) {{\n\
                             const uint4* xt = reinterpret_cast<const uint4*>(x_base + static_cast<uint64_t>(m0 + t) * x_row_stride + x_g_off) + p * 4u;\n\
                             acc[t] += siphon_dsl::dot32_nvfp4_reg(xt[0], xt[1], xt[2], xt[3], wv, sv);\n\
                         }}\n\
                     }}\n\
                 }}\n\
             }} else {{\n\
                 for (uint32_t b = lane; b < n_blk; b += 32u) {{\n\
                     const uint8_t sc = sr[b];\n\
                     const uint8_t* wb = wr + b * 8u;\n\
                     for (uint32_t t = 0u; t < n_tok; ++t) {{\n\
                         acc[t] += siphon_dsl::dot16_nvfp4_bf16(x_base + static_cast<uint64_t>(m0 + t) * x_row_stride + x_g_off + b * 16u, wb, sc);\n\
                     }}\n\
                 }}\n\
             }}\n\
             #pragma unroll\n\
             for (uint32_t t = 0u; t < 16u; ++t) {{\n\
                 if (t < n_tok) {{\n\
                     const float v = siphon_dsl::warp_sum_f32(acc[t]) * gs2;\n\
                     if (lane == 0u) y_base[static_cast<uint64_t>(m0 + t) * y_row_stride + y_g_off] = __float2bfloat16_rn(v);\n\
                 }}\n\
             }}\n\
         }}"
    );
}
