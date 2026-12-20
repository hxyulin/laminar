//! Zero-spill CUDA C++ lowering for [`crate::dsl::utility_ir::UtilitySpec`].

use std::fmt::Write as _;

use crate::dsl::{
    schedule::{ReduceScope, TileSchedule},
    spec::{ArgRole, KernelProgram, QuantEncoding},
    tile_ir::TileParam,
    utility_ir::{UtilityOp, UtilitySpec},
};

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

/// Emits a [`UtilitySpec`] as a CUDA `__global__` kernel into `out`.
///
/// Returns the default launch grid `[gx, gy, gz]`.
#[expect(
    clippy::too_many_lines,
    reason = "Emits exact zero-spill CUDA kernels for EmbedQuant, Argmax, QuantActNvfp4, and QuantActFp8E4m3."
)]
pub fn emit_utility_desc_cuda(
    out: &mut String,
    sym: &str,
    spec: &UtilitySpec,
    program: &KernelProgram,
    is_sm89: bool,
    pdl_enabled: bool,
) -> [u32; 3] {
    let params = spec.full_cuda_params();
    let sig = format_cuda_signature(&params, pdl_enabled);
    let attrs = attrs_for(&program.schedule, is_sm89);

    match spec.op {
        UtilityOp::EmbedQuant
        | UtilityOp::Argmax
        | UtilityOp::QuantActNvfp4
        | UtilityOp::QuantActFp8E4m3
        | UtilityOp::AttnResMix
        | UtilityOp::MhcMix
        | UtilityOp::Conv1dShort
        | UtilityOp::DeltaRuleStep
        | UtilityOp::MhcSinkhorn
        | UtilityOp::MhcPre
        | UtilityOp::MhcPost
        | UtilityOp::GatedStreamInject
        | UtilityOp::QuantPackNvfp4B16 => unreachable!("lowered by BlockIr"),
        UtilityOp::GemmFp8B32Ue8m0 => {
            let opt_attrs = {
                let min_b = program.schedule.occupancy.min_blocks_per_sm.max(8);
                format!("__launch_bounds__(128, {min_b})")
            };
            let _ = writeln!(
                out,
                "\n// Composable Utility IR (Block-32x32 FP8 E4M3 + UE8M0 W8A16 GEMV/GEMM, uint4 streaming + SMEM-shared x for T_TILE=8)\n\
                 extern \"C\" __global__ {opt_attrs} void {sym}(\n\
                     {sig}\n\
                 ) {{\n\
                     const uint32_t t_base = blockIdx.y * 8u;\n\
                     if (t_base >= m) return;\n\
                     const uint32_t tid = threadIdx.x;\n\
                     const uint32_t warp_id = tid >> 5u;\n\
                     const uint32_t lane = tid & 31u;\n\
                     const uint32_t out_n = blockIdx.x * 4u + warp_id;\n\
                     const bool n_ok = (out_n < n);\n\
                     const uint32_t n_tok = (m - t_base < 8u) ? (m - t_base) : 8u;\n\
                     const uint64_t k_u64 = static_cast<uint64_t>(k);\n\
                     const uint64_t n_u64 = static_cast<uint64_t>(n);\n\
                     const uint32_t safe_n = n_ok ? out_n : 0u;\n\
                     const uint8_t* w_row = w + static_cast<uint64_t>(safe_n) * k_u64;\n\
                     const uint8_t* s_row = scale + static_cast<uint64_t>(safe_n >> 5u) * static_cast<uint64_t>(s_stride);\n\
                     const __nv_bfloat16* x_base = x + static_cast<uint64_t>(t_base) * k_u64;\n\
                     __nv_bfloat16* y_base = y + static_cast<uint64_t>(t_base) * n_u64 + safe_n;\n\
                     const uint32_t n_blk_k = (k + 31u) >> 5u;\n\
                     auto ld_w_u4 = [](const uint8_t* p) -> uint4 {{\n\
                         uint4 v;\n\
                         asm volatile(\"ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {{%0, %1, %2, %3}}, [%4];\"\n\
                                      : \"=r\"(v.x), \"=r\"(v.y), \"=r\"(v.z), \"=r\"(v.w)\n\
                                      : \"l\"(p));\n\
                         return v;\n\
                     }};\n\
                     auto ld_s_u8 = [](const uint8_t* p) -> uint8_t {{\n\
                         uint32_t v;\n\
                         asm volatile(\"ld.global.nc.u8 %0, [%1];\" : \"=r\"(v) : \"l\"(p));\n\
                         return static_cast<uint8_t>(v);\n\
                     }};\n\
                     if (n_tok == 1u) {{\n\
                         if (!n_ok) return;\n\
                         auto dot16_m1 = [](uint4 wv, const __nv_bfloat16* xp) -> float {{\n\
                             const uint4 x0 = *reinterpret_cast<const uint4*>(xp);\n\
                             const uint4 x1 = *reinterpret_cast<const uint4*>(xp + 8u);\n\
                             const float2 f0 = siphon_dsl::e4m3x2_to_float2(wv.x & 0xffffu);\n\
                             const float2 f1 = siphon_dsl::e4m3x2_to_float2(wv.x >> 16u);\n\
                             float a0 = siphon_dsl::bf16_lo(x0.x) * f0.x;\n\
                             float a1 = siphon_dsl::bf16_hi(x0.x) * f0.y;\n\
                             float a2 = siphon_dsl::bf16_lo(x0.y) * f1.x;\n\
                             float a3 = siphon_dsl::bf16_hi(x0.y) * f1.y;\n\
                             const float2 f2 = siphon_dsl::e4m3x2_to_float2(wv.y & 0xffffu);\n\
                             const float2 f3 = siphon_dsl::e4m3x2_to_float2(wv.y >> 16u);\n\
                             a0 = fmaf(siphon_dsl::bf16_lo(x0.z), f2.x, a0);\n\
                             a1 = fmaf(siphon_dsl::bf16_hi(x0.z), f2.y, a1);\n\
                             a2 = fmaf(siphon_dsl::bf16_lo(x0.w), f3.x, a2);\n\
                             a3 = fmaf(siphon_dsl::bf16_hi(x0.w), f3.y, a3);\n\
                             const float2 f4 = siphon_dsl::e4m3x2_to_float2(wv.z & 0xffffu);\n\
                             const float2 f5 = siphon_dsl::e4m3x2_to_float2(wv.z >> 16u);\n\
                             a0 = fmaf(siphon_dsl::bf16_lo(x1.x), f4.x, a0);\n\
                             a1 = fmaf(siphon_dsl::bf16_hi(x1.x), f4.y, a1);\n\
                             a2 = fmaf(siphon_dsl::bf16_lo(x1.y), f5.x, a2);\n\
                             a3 = fmaf(siphon_dsl::bf16_hi(x1.y), f5.y, a3);\n\
                             const float2 f6 = siphon_dsl::e4m3x2_to_float2(wv.w & 0xffffu);\n\
                             const float2 f7 = siphon_dsl::e4m3x2_to_float2(wv.w >> 16u);\n\
                             a0 = fmaf(siphon_dsl::bf16_lo(x1.z), f6.x, a0);\n\
                             a1 = fmaf(siphon_dsl::bf16_hi(x1.z), f6.y, a1);\n\
                             a2 = fmaf(siphon_dsl::bf16_lo(x1.w), f7.x, a2);\n\
                             a3 = fmaf(siphon_dsl::bf16_hi(x1.w), f7.y, a3);\n\
                             return (a0 + a1) + (a2 + a3);\n\
                         }};\n\
                         float acc0 = 0.0f;\n\
                         if ((k & 31u) == 0u) {{\n\
                             const uint32_t lane_blk = lane >> 1u;\n\
                             const uint32_t lane_col = lane << 4u;\n\
                             uint32_t bk = 0u;\n\
                             for (; bk + 32u <= n_blk_k; bk += 32u) {{\n\
                                 const uint32_t col0 = (bk << 5u) + lane_col;\n\
                                 const uint32_t col1 = col0 + 512u;\n\
                                 const uint4 wv0 = ld_w_u4(w_row + col0);\n\
                                 const uint8_t sb0 = ld_s_u8(s_row + bk + lane_blk);\n\
                                 const uint4 wv1 = ld_w_u4(w_row + col1);\n\
                                 const uint8_t sb1 = ld_s_u8(s_row + bk + 16u + lane_blk);\n\
                                 acc0 = fmaf(dot16_m1(wv0, x_base + col0), siphon_dsl::ue8m0_to_f32(sb0), acc0);\n\
                                 acc0 = fmaf(dot16_m1(wv1, x_base + col1), siphon_dsl::ue8m0_to_f32(sb1), acc0);\n\
                             }}\n\
                             for (; bk + 16u <= n_blk_k; bk += 16u) {{\n\
                                 const uint32_t col0 = (bk << 5u) + lane_col;\n\
                                 const uint4 wv0 = ld_w_u4(w_row + col0);\n\
                                 const float sc0 = siphon_dsl::ue8m0_to_f32(ld_s_u8(s_row + bk + lane_blk));\n\
                                 acc0 = fmaf(dot16_m1(wv0, x_base + col0), sc0, acc0);\n\
                             }}\n\
                             for (; bk < n_blk_k; ++bk) {{\n\
                                 const uint32_t col = (bk << 5u) + lane;\n\
                                 const float sc = siphon_dsl::ue8m0_to_f32(ld_s_u8(s_row + bk));\n\
                                 acc0 = fmaf(__bfloat162float(x_base[col]) * siphon_dsl::e4m3_to_f32(w_row[col]), sc, acc0);\n\
                             }}\n\
                         }} else {{\n\
                             for (uint32_t bk = 0u; bk < n_blk_k; ++bk) {{\n\
                                 const uint32_t col = (bk << 5u) + lane;\n\
                                 if (col < k) {{\n\
                                     const float sc = siphon_dsl::ue8m0_to_f32(ld_s_u8(s_row + bk));\n\
                                     acc0 = fmaf(__bfloat162float(x_base[col]) * siphon_dsl::e4m3_to_f32(w_row[col]), sc, acc0);\n\
                                 }}\n\
                             }}\n\
                         }}\n\
                         acc0 = siphon_dsl::warp_sum_f32(acc0);\n\
                         if (lane == 0u) y_base[0] = __float2bfloat16_rn(acc0);\n\
                         return;\n\
                     }}\n\
                     __shared__ uint4 s_x[8][72];\n\
                     float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;\n\
                     float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;\n\
                     auto dot8_smem = [](const float w0, const float w1, const float w2, const float w3,\n\
                                         const float w4, const float w5, const float w6, const float w7,\n\
                                         const uint4 xv, float acc) -> float {{\n\
                         float p0 = siphon_dsl::bf16_lo(xv.x) * w0;\n\
                         float p1 = siphon_dsl::bf16_hi(xv.x) * w1;\n\
                         p0 = fmaf(siphon_dsl::bf16_lo(xv.y), w2, p0);\n\
                         p1 = fmaf(siphon_dsl::bf16_hi(xv.y), w3, p1);\n\
                         p0 = fmaf(siphon_dsl::bf16_lo(xv.z), w4, p0);\n\
                         p1 = fmaf(siphon_dsl::bf16_hi(xv.z), w5, p1);\n\
                         p0 = fmaf(siphon_dsl::bf16_lo(xv.w), w6, p0);\n\
                         p1 = fmaf(siphon_dsl::bf16_hi(xv.w), w7, p1);\n\
                         return acc + (p0 + p1);\n\
                     }};\n\
                     const uint32_t s_idx0 = (lane << 1u) + (lane >> 2u);\n\
                     const uint32_t s_idx1 = s_idx0 + 1u;\n\
                     auto accum_half_smem = [&](uint32_t wd0, uint32_t wd1, float sc, uint32_t s_col) {{\n\
                         const float2 f0 = siphon_dsl::e4m3x2_to_float2(wd0 & 0xffffu);\n\
                         const float2 f1 = siphon_dsl::e4m3x2_to_float2(wd0 >> 16u);\n\
                         const float2 f2 = siphon_dsl::e4m3x2_to_float2(wd1 & 0xffffu);\n\
                         const float2 f3 = siphon_dsl::e4m3x2_to_float2(wd1 >> 16u);\n\
                         const float w0 = f0.x * sc, w1 = f0.y * sc, w2 = f1.x * sc, w3 = f1.y * sc;\n\
                         const float w4 = f2.x * sc, w5 = f2.y * sc, w6 = f3.x * sc, w7 = f3.y * sc;\n\
                         acc0 = dot8_smem(w0, w1, w2, w3, w4, w5, w6, w7, s_x[0][s_col], acc0);\n\
                         acc1 = dot8_smem(w0, w1, w2, w3, w4, w5, w6, w7, s_x[1][s_col], acc1);\n\
                         if (n_tok == 8u) {{\n\
                             acc2 = dot8_smem(w0, w1, w2, w3, w4, w5, w6, w7, s_x[2][s_col], acc2);\n\
                             acc3 = dot8_smem(w0, w1, w2, w3, w4, w5, w6, w7, s_x[3][s_col], acc3);\n\
                             acc4 = dot8_smem(w0, w1, w2, w3, w4, w5, w6, w7, s_x[4][s_col], acc4);\n\
                             acc5 = dot8_smem(w0, w1, w2, w3, w4, w5, w6, w7, s_x[5][s_col], acc5);\n\
                             acc6 = dot8_smem(w0, w1, w2, w3, w4, w5, w6, w7, s_x[6][s_col], acc6);\n\
                             acc7 = dot8_smem(w0, w1, w2, w3, w4, w5, w6, w7, s_x[7][s_col], acc7);\n\
                         }} else {{\n\
                             if (n_tok >= 3u) acc2 = dot8_smem(w0, w1, w2, w3, w4, w5, w6, w7, s_x[2][s_col], acc2);\n\
                             if (n_tok >= 4u) acc3 = dot8_smem(w0, w1, w2, w3, w4, w5, w6, w7, s_x[3][s_col], acc3);\n\
                             if (n_tok >= 5u) acc4 = dot8_smem(w0, w1, w2, w3, w4, w5, w6, w7, s_x[4][s_col], acc4);\n\
                             if (n_tok >= 6u) acc5 = dot8_smem(w0, w1, w2, w3, w4, w5, w6, w7, s_x[5][s_col], acc5);\n\
                             if (n_tok >= 7u) acc6 = dot8_smem(w0, w1, w2, w3, w4, w5, w6, w7, s_x[6][s_col], acc6);\n\
                         }}\n\
                     }};\n\
                     auto accum_scalar = [&](uint32_t col, float ws) {{\n\
                         const __nv_bfloat16* xp = x_base + col;\n\
                         acc0 = fmaf(__bfloat162float(xp[0]), ws, acc0);\n\
                         acc1 = fmaf(__bfloat162float(xp[k_u64]), ws, acc1);\n\
                         if (n_tok >= 3u) acc2 = fmaf(__bfloat162float(xp[2ull * k_u64]), ws, acc2);\n\
                         if (n_tok >= 4u) acc3 = fmaf(__bfloat162float(xp[3ull * k_u64]), ws, acc3);\n\
                         if (n_tok >= 5u) acc4 = fmaf(__bfloat162float(xp[4ull * k_u64]), ws, acc4);\n\
                         if (n_tok >= 6u) acc5 = fmaf(__bfloat162float(xp[5ull * k_u64]), ws, acc5);\n\
                         if (n_tok >= 7u) acc6 = fmaf(__bfloat162float(xp[6ull * k_u64]), ws, acc6);\n\
                         if (n_tok >= 8u) acc7 = fmaf(__bfloat162float(xp[7ull * k_u64]), ws, acc7);\n\
                     }};\n\
                     if ((k & 31u) == 0u) {{\n\
                         const uint32_t lane_blk = lane >> 1u;\n\
                         const uint32_t lane_col = lane << 4u;\n\
                         const uint32_t total_u4 = n_tok << 6u;\n\
                         uint32_t bk = 0u;\n\
                         for (; bk + 16u <= n_blk_k; bk += 16u) {{\n\
                             const uint32_t bk_col = bk << 5u;\n\
                             uint4 wv = make_uint4(0u, 0u, 0u, 0u);\n\
                             uint8_t sb = 127u;\n\
                             if (n_ok) {{\n\
                                 wv = ld_w_u4(w_row + bk_col + lane_col);\n\
                                 sb = ld_s_u8(s_row + bk + lane_blk);\n\
                             }}\n\
                             for (uint32_t idx = tid; idx < total_u4; idx += 128u) {{\n\
                                 const uint32_t ti = idx >> 6u;\n\
                                 const uint32_t c = idx & 63u;\n\
                                 s_x[ti][c + (c >> 3u)] = *reinterpret_cast<const uint4*>(x_base + static_cast<uint64_t>(ti) * k_u64 + bk_col + (c << 3u));\n\
                             }}\n\
                             __syncthreads();\n\
                             if (n_ok) {{\n\
                                 const float sc = siphon_dsl::ue8m0_to_f32(sb);\n\
                                 accum_half_smem(wv.x, wv.y, sc, s_idx0);\n\
                                 accum_half_smem(wv.z, wv.w, sc, s_idx1);\n\
                             }}\n\
                             __syncthreads();\n\
                         }}\n\
                         if (n_ok) {{\n\
                             for (; bk < n_blk_k; ++bk) {{\n\
                                 const uint32_t col = (bk << 5u) + lane;\n\
                                 const float ws = siphon_dsl::e4m3_to_f32(w_row[col]) * siphon_dsl::ue8m0_to_f32(ld_s_u8(s_row + bk));\n\
                                 accum_scalar(col, ws);\n\
                             }}\n\
                         }}\n\
                     }} else if (n_ok) {{\n\
                         for (uint32_t bk = 0u; bk < n_blk_k; ++bk) {{\n\
                             const uint32_t col = (bk << 5u) + lane;\n\
                             if (col < k) {{\n\
                                 const float ws = siphon_dsl::e4m3_to_f32(w_row[col]) * siphon_dsl::ue8m0_to_f32(ld_s_u8(s_row + bk));\n\
                                 accum_scalar(col, ws);\n\
                             }}\n\
                         }}\n\
                     }}\n\
                     if (!n_ok) return;\n\
                     acc0 = siphon_dsl::warp_sum_f32(acc0);\n\
                     acc1 = siphon_dsl::warp_sum_f32(acc1);\n\
                     if (n_tok >= 3u) acc2 = siphon_dsl::warp_sum_f32(acc2);\n\
                     if (n_tok >= 4u) acc3 = siphon_dsl::warp_sum_f32(acc3);\n\
                     if (n_tok >= 5u) acc4 = siphon_dsl::warp_sum_f32(acc4);\n\
                     if (n_tok >= 6u) acc5 = siphon_dsl::warp_sum_f32(acc5);\n\
                     if (n_tok >= 7u) acc6 = siphon_dsl::warp_sum_f32(acc6);\n\
                     if (n_tok >= 8u) acc7 = siphon_dsl::warp_sum_f32(acc7);\n\
                     if (lane == 0u) {{\n\
                         y_base[0] = __float2bfloat16_rn(acc0);\n\
                         y_base[n_u64] = __float2bfloat16_rn(acc1);\n\
                         if (n_tok >= 3u) y_base[2ull * n_u64] = __float2bfloat16_rn(acc2);\n\
                         if (n_tok >= 4u) y_base[3ull * n_u64] = __float2bfloat16_rn(acc3);\n\
                         if (n_tok >= 5u) y_base[4ull * n_u64] = __float2bfloat16_rn(acc4);\n\
                         if (n_tok >= 6u) y_base[5ull * n_u64] = __float2bfloat16_rn(acc5);\n\
                         if (n_tok >= 7u) y_base[6ull * n_u64] = __float2bfloat16_rn(acc6);\n\
                         if (n_tok >= 8u) y_base[7ull * n_u64] = __float2bfloat16_rn(acc7);\n\
                     }}\n\
                 }}"
            );
            [1, 1, 1]
        }
        UtilityOp::QuantActInt8 => {
            let _ = writeln!(
                out,
                "\n// Composable Utility IR (per-row symmetric INT8 activation quantizer)\n\
                 extern \"C\" __global__ {attrs} void {sym}(\n\
                     {sig}\n\
                 ) {{\n\
                     const int warp = static_cast<int>(threadIdx.x) >> 5;\n\
                     const int lane = static_cast<int>(threadIdx.x) & 31;\n\
                     const int row = static_cast<int>(blockIdx.x) * 8 + warp;\n\
                     if (row >= rows) return;\n\
                     const int vec8 = k >> 3;\n\
                     const uint4* src_u4 = reinterpret_cast<const uint4*>(src) + static_cast<uint64_t>(row) * vec8;\n\
                     uint2* dst_u2 = reinterpret_cast<uint2*>(dst_q) + static_cast<uint64_t>(row) * vec8;\n\
                     float amax = 0.0f;\n\
                     for (int idx = lane; idx < vec8; idx += 32) {{\n\
                         const uint4 v = src_u4[idx];\n\
                         amax = fmaxf(amax, fabsf(siphon_dsl::bf16_lo(v.x)));\n\
                         amax = fmaxf(amax, fabsf(siphon_dsl::bf16_hi(v.x)));\n\
                         amax = fmaxf(amax, fabsf(siphon_dsl::bf16_lo(v.y)));\n\
                         amax = fmaxf(amax, fabsf(siphon_dsl::bf16_hi(v.y)));\n\
                         amax = fmaxf(amax, fabsf(siphon_dsl::bf16_lo(v.z)));\n\
                         amax = fmaxf(amax, fabsf(siphon_dsl::bf16_hi(v.z)));\n\
                         amax = fmaxf(amax, fabsf(siphon_dsl::bf16_lo(v.w)));\n\
                         amax = fmaxf(amax, fabsf(siphon_dsl::bf16_hi(v.w)));\n\
                     }}\n\
                     amax = siphon_dsl::warp_max_f32(amax);\n\
                     const float scale = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;\n\
                     const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;\n\
                     if (lane == 0) dst_scale[row] = scale;\n\
                     auto quant4 = [](uint32_t b01, uint32_t b23, float inv_s) -> uint32_t {{\n\
                         int q0 = max(-127, min(127, __float2int_rn(siphon_dsl::bf16_lo(b01) * inv_s)));\n\
                         int q1 = max(-127, min(127, __float2int_rn(siphon_dsl::bf16_hi(b01) * inv_s)));\n\
                         int q2 = max(-127, min(127, __float2int_rn(siphon_dsl::bf16_lo(b23) * inv_s)));\n\
                         int q3 = max(-127, min(127, __float2int_rn(siphon_dsl::bf16_hi(b23) * inv_s)));\n\
                         return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0))) |\n\
                                (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) << 8u) |\n\
                                (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q2))) << 16u) |\n\
                                (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q3))) << 24u);\n\
                     }};\n\
                     for (int idx = lane; idx < vec8; idx += 32) {{\n\
                         const uint4 v = src_u4[idx];\n\
                         dst_u2[idx] = make_uint2(quant4(v.x, v.y, inv), quant4(v.z, v.w, inv));\n\
                     }}\n\
                 }}"
            );
            [1, 1, 1]
        }
        UtilityOp::EmbedWideInit => {
            let _ = writeln!(
                out,
                "\n// Composable Utility IR (wide residual stream embedding initialization)\n\
                 extern \"C\" __global__ {attrs} void {sym}(\n\
                     {sig}\n\
                 ) {{\n\
                     const uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;\n\
                     const uint32_t row = blockIdx.y;\n\
                     if (col >= dim || row >= num_tokens) return;\n\
                     const uint32_t tok = token_ids[row];\n\
                     const float val = __bfloat162float(embed_table[static_cast<uint64_t>(tok) * static_cast<uint64_t>(dim) + col]);\n\
                     const uint64_t base = static_cast<uint64_t>(row) * static_cast<uint64_t>(num_streams) * static_cast<uint64_t>(dim) + col;\n\
                     for (uint32_t s = 0u; s < num_streams; ++s) {{\n\
                         streams[base + static_cast<uint64_t>(s) * static_cast<uint64_t>(dim)] = val;\n\
                     }}\n\
                 }}"
            );
            [12, 1, 1]
        }
        UtilityOp::GemvFp8 => {
            let has_rows = params
                .iter()
                .any(|p| matches!(p, TileParam::Scalar { name, .. } if name == "rows"));
            if has_rows {
                let helper_sym = format!("{sym}_rows_impl");
                let _ = writeln!(
                    out,
                    "\ntemplate <int R>\n\
                     __device__ __forceinline__ void {helper_sym}(\n\
                         const uint8_t* __restrict__ w, const float* __restrict__ scale,\n\
                         const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ out, int n, int k\n\
                     ) {{\n\
                         const int warp = static_cast<int>(threadIdx.x) >> 5;\n\
                         const int lane = static_cast<int>(threadIdx.x) & 31;\n\
                         const int warps_per_block = static_cast<int>(blockDim.x) >> 5;\n\
                         const int row = static_cast<int>(blockIdx.x) * warps_per_block + warp;\n\
                         if (row >= n) return;\n\
                         const uint4* w_row = reinterpret_cast<const uint4*>(w + static_cast<uint64_t>(row) * k);\n\
                         const int vec16 = k >> 4;\n\
                         const int k_vec8 = k >> 3;\n\
                         const uint4* x_v4 = reinterpret_cast<const uint4*>(x);\n\
                         float acc[R];\n\
                         #pragma unroll\n\
                         for (int r = 0; r < R; ++r) acc[r] = 0.0f;\n\
                         for (int v = lane; v < vec16; v += 32) {{\n\
                             const uint4 wv = w_row[v];\n\
                             const float2 w00 = siphon_dsl::e4m3x2_to_float2(wv.x & 0xffffu);\n\
                             const float2 w01 = siphon_dsl::e4m3x2_to_float2(wv.x >> 16);\n\
                             const float2 w10 = siphon_dsl::e4m3x2_to_float2(wv.y & 0xffffu);\n\
                             const float2 w11 = siphon_dsl::e4m3x2_to_float2(wv.y >> 16);\n\
                             const float2 w20 = siphon_dsl::e4m3x2_to_float2(wv.z & 0xffffu);\n\
                             const float2 w21 = siphon_dsl::e4m3x2_to_float2(wv.z >> 16);\n\
                             const float2 w30 = siphon_dsl::e4m3x2_to_float2(wv.w & 0xffffu);\n\
                             const float2 w31 = siphon_dsl::e4m3x2_to_float2(wv.w >> 16);\n\
                             #pragma unroll\n\
                             for (int r = 0; r < R; ++r) {{\n\
                                 const uint4 xa = __ldg(&x_v4[r * k_vec8 + v * 2]);\n\
                                 const uint4 xb = __ldg(&x_v4[r * k_vec8 + v * 2 + 1]);\n\
                                 float a = acc[r];\n\
                                 a = fmaf(siphon_dsl::bf16_lo(xa.x), w00.x, a); a = fmaf(siphon_dsl::bf16_hi(xa.x), w00.y, a);\n\
                                 a = fmaf(siphon_dsl::bf16_lo(xa.y), w01.x, a); a = fmaf(siphon_dsl::bf16_hi(xa.y), w01.y, a);\n\
                                 a = fmaf(siphon_dsl::bf16_lo(xa.z), w10.x, a); a = fmaf(siphon_dsl::bf16_hi(xa.z), w10.y, a);\n\
                                 a = fmaf(siphon_dsl::bf16_lo(xa.w), w11.x, a); a = fmaf(siphon_dsl::bf16_hi(xa.w), w11.y, a);\n\
                                 a = fmaf(siphon_dsl::bf16_lo(xb.x), w20.x, a); a = fmaf(siphon_dsl::bf16_hi(xb.x), w20.y, a);\n\
                                 a = fmaf(siphon_dsl::bf16_lo(xb.y), w21.x, a); a = fmaf(siphon_dsl::bf16_hi(xb.y), w21.y, a);\n\
                                 a = fmaf(siphon_dsl::bf16_lo(xb.z), w30.x, a); a = fmaf(siphon_dsl::bf16_hi(xb.z), w30.y, a);\n\
                                 a = fmaf(siphon_dsl::bf16_lo(xb.w), w31.x, a); a = fmaf(siphon_dsl::bf16_hi(xb.w), w31.y, a);\n\
                                 acc[r] = a;\n\
                             }}\n\
                         }}\n\
                         const float sc = scale[row];\n\
                         #pragma unroll\n\
                         for (int r = 0; r < R; ++r) {{\n\
                             const float val = siphon_dsl::warp_sum_f32(acc[r]) * sc;\n\
                             if (lane == 0) out[static_cast<uint64_t>(r) * n + row] = siphon_dsl::f32_to_bf16(val);\n\
                         }}\n\
                     }}\n\n\
                     // Composable Utility IR (small-batch 1..=8 FP8 E4M3 GEMV)\n\
                     extern \"C\" __global__ {attrs} void {sym}(\n\
                         {sig}\n\
                     ) {{\n\
                         switch (rows) {{\n\
                             case 1: {helper_sym}<1>(w, scale, x, out, n, k); break;\n\
                             case 2: {helper_sym}<2>(w, scale, x, out, n, k); break;\n\
                             case 3: {helper_sym}<3>(w, scale, x, out, n, k); break;\n\
                             case 4: {helper_sym}<4>(w, scale, x, out, n, k); break;\n\
                             case 5: {helper_sym}<5>(w, scale, x, out, n, k); break;\n\
                             case 6: {helper_sym}<6>(w, scale, x, out, n, k); break;\n\
                             case 7: {helper_sym}<7>(w, scale, x, out, n, k); break;\n\
                             case 8: {helper_sym}<8>(w, scale, x, out, n, k); break;\n\
                             default: break;\n\
                         }}\n\
                     }}"
                );
            } else {
                let _ = writeln!(
                    out,
                    "\n// Composable Utility IR (SMEM-staged per-row FP8 E4M3 GEMV)\n\
                     extern \"C\" __global__ {attrs} void {sym}(\n\
                         {sig}\n\
                     ) {{\n\
                         extern __shared__ uint32_t sx[];\n\
                         const int warp = static_cast<int>(threadIdx.x) >> 5;\n\
                         const int lane = static_cast<int>(threadIdx.x) & 31;\n\
                         const int warps_per_block = static_cast<int>(blockDim.x) >> 5;\n\
                         const int k_vec8 = k >> 3;\n\
                         const uint4* x_v4 = reinterpret_cast<const uint4*>(x);\n\
                         uint4* sx_v4 = reinterpret_cast<uint4*>(sx);\n\
                         for (int i = threadIdx.x; i < k_vec8; i += blockDim.x) sx_v4[i] = x_v4[i];\n\
                         __syncthreads();\n\
                         const int vec16 = k >> 4;\n\
                         if (rows_per_warp == 4) {{\n\
                             const int row0 = (static_cast<int>(blockIdx.x) * warps_per_block + warp) * 4;\n\
                             if (row0 >= n) return;\n\
                             const int valid = min(4, n - row0);\n\
                             const uint4* w0 = reinterpret_cast<const uint4*>(w + static_cast<uint64_t>(row0) * k);\n\
                             const uint4* w1 = valid > 1 ? (w0 + vec16) : w0;\n\
                             const uint4* w2 = valid > 2 ? (w0 + 2 * vec16) : w0;\n\
                             const uint4* w3 = valid > 3 ? (w0 + 3 * vec16) : w0;\n\
                             float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;\n\
                             for (int v = lane; v < vec16; v += 32) {{\n\
                                 const uint32_t* xp = &sx[v * 8];\n\
                                 const float x0 = siphon_dsl::bf16_lo(xp[0]), x1 = siphon_dsl::bf16_hi(xp[0]);\n\
                                 const float x2 = siphon_dsl::bf16_lo(xp[1]), x3 = siphon_dsl::bf16_hi(xp[1]);\n\
                                 const float x4 = siphon_dsl::bf16_lo(xp[2]), x5 = siphon_dsl::bf16_hi(xp[2]);\n\
                                 const float x6 = siphon_dsl::bf16_lo(xp[3]), x7 = siphon_dsl::bf16_hi(xp[3]);\n\
                                 const float x8 = siphon_dsl::bf16_lo(xp[4]), x9 = siphon_dsl::bf16_hi(xp[4]);\n\
                                 const float xa = siphon_dsl::bf16_lo(xp[5]), xb = siphon_dsl::bf16_hi(xp[5]);\n\
                                 const float xc = siphon_dsl::bf16_lo(xp[6]), xd = siphon_dsl::bf16_hi(xp[6]);\n\
                                 const float xe = siphon_dsl::bf16_lo(xp[7]), xf = siphon_dsl::bf16_hi(xp[7]);\n\
                                 auto dot16 = [&](const uint4 wv, float acc) -> float {{\n\
                                     float2 f0 = siphon_dsl::e4m3x2_to_float2(wv.x & 0xffffu);\n\
                                     float2 f1 = siphon_dsl::e4m3x2_to_float2(wv.x >> 16);\n\
                                     acc = fmaf(x0, f0.x, acc); acc = fmaf(x1, f0.y, acc);\n\
                                     acc = fmaf(x2, f1.x, acc); acc = fmaf(x3, f1.y, acc);\n\
                                     f0 = siphon_dsl::e4m3x2_to_float2(wv.y & 0xffffu);\n\
                                     f1 = siphon_dsl::e4m3x2_to_float2(wv.y >> 16);\n\
                                     acc = fmaf(x4, f0.x, acc); acc = fmaf(x5, f0.y, acc);\n\
                                     acc = fmaf(x6, f1.x, acc); acc = fmaf(x7, f1.y, acc);\n\
                                     f0 = siphon_dsl::e4m3x2_to_float2(wv.z & 0xffffu);\n\
                                     f1 = siphon_dsl::e4m3x2_to_float2(wv.z >> 16);\n\
                                     acc = fmaf(x8, f0.x, acc); acc = fmaf(x9, f0.y, acc);\n\
                                     acc = fmaf(xa, f1.x, acc); acc = fmaf(xb, f1.y, acc);\n\
                                     f0 = siphon_dsl::e4m3x2_to_float2(wv.w & 0xffffu);\n\
                                     f1 = siphon_dsl::e4m3x2_to_float2(wv.w >> 16);\n\
                                     acc = fmaf(xc, f0.x, acc); acc = fmaf(xd, f0.y, acc);\n\
                                     acc = fmaf(xe, f1.x, acc); acc = fmaf(xf, f1.y, acc);\n\
                                     return acc;\n\
                                 }};\n\
                                 a0 = dot16(w0[v], a0); a1 = dot16(w1[v], a1);\n\
                                 a2 = dot16(w2[v], a2); a3 = dot16(w3[v], a3);\n\
                             }}\n\
                             a0 = siphon_dsl::warp_sum_f32(a0) * scale[row0];\n\
                             a1 = siphon_dsl::warp_sum_f32(a1) * scale[min(row0 + 1, n - 1)];\n\
                             a2 = siphon_dsl::warp_sum_f32(a2) * scale[min(row0 + 2, n - 1)];\n\
                             a3 = siphon_dsl::warp_sum_f32(a3) * scale[min(row0 + 3, n - 1)];\n\
                             if (lane == 0) {{\n\
                                 out[row0] = siphon_dsl::f32_to_bf16(a0);\n\
                                 if (valid > 1) out[row0 + 1] = siphon_dsl::f32_to_bf16(a1);\n\
                                 if (valid > 2) out[row0 + 2] = siphon_dsl::f32_to_bf16(a2);\n\
                                 if (valid > 3) out[row0 + 3] = siphon_dsl::f32_to_bf16(a3);\n\
                             }}\n\
                             return;\n\
                         }}\n\
                         const int row = static_cast<int>(blockIdx.x) * warps_per_block + warp;\n\
                         if (row >= n) return;\n\
                         const uint4* w_row = reinterpret_cast<const uint4*>(w + static_cast<uint64_t>(row) * k);\n\
                         float acc = 0.0f;\n\
                         for (int v = lane; v < vec16; v += 32) {{\n\
                             const uint4 wv = w_row[v];\n\
                             const uint32_t* xp = &sx[v * 8];\n\
                             const uint32_t words[4] = {{wv.x, wv.y, wv.z, wv.w}};\n\
                             #pragma unroll\n\
                             for (int j = 0; j < 4; ++j) {{\n\
                                 const float2 f0 = siphon_dsl::e4m3x2_to_float2(words[j] & 0xffffu);\n\
                                 const float2 f1 = siphon_dsl::e4m3x2_to_float2(words[j] >> 16);\n\
                                 acc = fmaf(siphon_dsl::bf16_lo(xp[j * 2]), f0.x, acc);\n\
                                 acc = fmaf(siphon_dsl::bf16_hi(xp[j * 2]), f0.y, acc);\n\
                                 acc = fmaf(siphon_dsl::bf16_lo(xp[j * 2 + 1]), f1.x, acc);\n\
                                 acc = fmaf(siphon_dsl::bf16_hi(xp[j * 2 + 1]), f1.y, acc);\n\
                             }}\n\
                         }}\n\
                         acc = siphon_dsl::warp_sum_f32(acc) * scale[row];\n\
                         if (lane == 0) out[row] = siphon_dsl::f32_to_bf16(acc);\n\
                     }}"
                );
            }
            [1, 1, 1]
        }
        UtilityOp::LinearInt8Dp4a => {
            let is_argmax = params
                .iter()
                .any(|p| matches!(p, TileParam::Scalar { name, .. } if name == "vocab"));
            let is_multi_row = params
                .iter()
                .any(|p| matches!(p, TileParam::Buffer { name, .. } if name == "x_q"));
            let dp4a_helpers = "    auto warp_sum_i32 = [](int32_t v) -> int32_t {\n\
                     #pragma unroll\n\
                     for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);\n\
                     return v;\n\
                 };\n\
                 auto ld_cs_u4 = [](const void* p) -> uint4 {\n\
                     uint4 v;\n\
                     asm volatile(\"ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];\" : \"=r\"(v.x), \"=r\"(v.y), \"=r\"(v.z), \"=r\"(v.w) : \"l\"(p));\n\
                     return v;\n\
                 };\n\
                 auto dot16_dp4a = [](uint4 wv, uint4 xv, int32_t acc) -> int32_t {\n\
                     acc = __dp4a(static_cast<int>(wv.x), static_cast<int>(xv.x), acc);\n\
                     acc = __dp4a(static_cast<int>(wv.y), static_cast<int>(xv.y), acc);\n\
                     acc = __dp4a(static_cast<int>(wv.z), static_cast<int>(xv.z), acc);\n\
                     acc = __dp4a(static_cast<int>(wv.w), static_cast<int>(xv.w), acc);\n\
                     return acc;\n\
                 };\n";
            let quant_x_helper = "    auto quantize_x_1row_to_smem = [&](const __nv_bfloat16* x_in, int8_t* x_q_out, float* wb, int kk) -> float {\n\
                     const int tid_q = static_cast<int>(threadIdx.x);\n\
                     const int warp_q = tid_q >> 5, lane_q = tid_q & 31;\n\
                     const int vec8 = kk >> 3;\n\
                     const uint4* x_u4 = reinterpret_cast<const uint4*>(x_in);\n\
                     float amax = 0.0f;\n\
                     for (int idx = tid_q; idx < vec8; idx += 256) {\n\
                         const uint4 v = x_u4[idx];\n\
                         amax = fmaxf(amax, fabsf(siphon_dsl::bf16_lo(v.x))); amax = fmaxf(amax, fabsf(siphon_dsl::bf16_hi(v.x)));\n\
                         amax = fmaxf(amax, fabsf(siphon_dsl::bf16_lo(v.y))); amax = fmaxf(amax, fabsf(siphon_dsl::bf16_hi(v.y)));\n\
                         amax = fmaxf(amax, fabsf(siphon_dsl::bf16_lo(v.z))); amax = fmaxf(amax, fabsf(siphon_dsl::bf16_hi(v.z)));\n\
                         amax = fmaxf(amax, fabsf(siphon_dsl::bf16_lo(v.w))); amax = fmaxf(amax, fabsf(siphon_dsl::bf16_hi(v.w)));\n\
                     }\n\
                     amax = siphon_dsl::warp_max_f32(amax);\n\
                     if (lane_q == 0) wb[warp_q] = amax;\n\
                     __syncthreads();\n\
                     if (warp_q == 0) {\n\
                         float m = (lane_q < 8) ? wb[lane_q] : 0.0f;\n\
                         m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 4));\n\
                         m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));\n\
                         m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));\n\
                         if (lane_q == 0) wb[0] = m;\n\
                     }\n\
                     __syncthreads();\n\
                     const float gmax = wb[0];\n\
                     const float scale = (gmax > 0.0f) ? (gmax / 127.0f) : 1.0f;\n\
                     const float inv = (gmax > 0.0f) ? (127.0f / gmax) : 0.0f;\n\
                     auto quant4 = [](uint32_t b01, uint32_t b23, float inv_s) -> uint32_t {\n\
                         int q0 = max(-127, min(127, __float2int_rn(siphon_dsl::bf16_lo(b01) * inv_s)));\n\
                         int q1 = max(-127, min(127, __float2int_rn(siphon_dsl::bf16_hi(b01) * inv_s)));\n\
                         int q2 = max(-127, min(127, __float2int_rn(siphon_dsl::bf16_lo(b23) * inv_s)));\n\
                         int q3 = max(-127, min(127, __float2int_rn(siphon_dsl::bf16_hi(b23) * inv_s)));\n\
                         return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0))) |\n\
                                (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) << 8u) |\n\
                                (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q2))) << 16u) |\n\
                                (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q3))) << 24u);\n\
                     };\n\
                     uint2* dst_u2 = reinterpret_cast<uint2*>(x_q_out);\n\
                     for (int idx = tid_q; idx < vec8; idx += 256) {\n\
                         const uint4 v = x_u4[idx];\n\
                         dst_u2[idx] = make_uint2(quant4(v.x, v.y, inv), quant4(v.z, v.w, inv));\n\
                     }\n\
                     __syncthreads();\n\
                     return scale;\n\
                 };\n";
            if is_argmax {
                let _ = writeln!(
                    out,
                    "\n// Composable Utility IR (fused B=1 K=2048 INT8 dp4a LM-head + tile argmax)\n\
                     extern \"C\" __global__ {attrs} void {sym}(\n\
                         {sig}\n\
                     ) {{\n\
                     {dp4a_helpers}\
                     {quant_x_helper}\
                         __shared__ int8_t smem_x_q[2048];\n\
                         __shared__ float warp_buf[8];\n\
                         __shared__ float smem_max[8];\n\
                         __shared__ int32_t smem_idx[8];\n\
                         const float x_scale = quantize_x_1row_to_smem(x, smem_x_q, warp_buf, 2048);\n\
                         const int warp = static_cast<int>(threadIdx.x) >> 5;\n\
                         const int lane = static_cast<int>(threadIdx.x) & 31;\n\
                         const int r0 = static_cast<int>(blockIdx.x) * 16 + warp * 2;\n\
                         const int r1 = r0 + 1;\n\
                         const bool v0 = (r0 < vocab), v1 = (r1 < vocab);\n\
                         float best_v = -3.402823466e38f;\n\
                         int32_t best_i = vocab;\n\
                         if (v0) {{\n\
                             const int8_t* w_row0 = w + static_cast<uint64_t>(r0) * 2048;\n\
                             const int8_t* w_row1 = v1 ? (w + static_cast<uint64_t>(r1) * 2048) : w_row0;\n\
                             int32_t acc0 = 0, acc1 = 0;\n\
                             const uint4* xq_u4 = reinterpret_cast<const uint4*>(smem_x_q);\n\
                             #pragma unroll\n\
                             for (int it = 0; it < 4; ++it) {{\n\
                                 const int idx = it * 32 + lane;\n\
                                 const uint4 xv = xq_u4[idx];\n\
                                 acc0 = dot16_dp4a(ld_cs_u4(w_row0 + (idx << 4)), xv, acc0);\n\
                                 if (v1) acc1 = dot16_dp4a(ld_cs_u4(w_row1 + (idx << 4)), xv, acc1);\n\
                             }}\n\
                             acc0 = warp_sum_i32(acc0);\n\
                             if (v1) acc1 = warp_sum_i32(acc1);\n\
                             if (lane == 0) {{\n\
                                 best_v = static_cast<float>(acc0) * (x_scale * w_scale[r0]);\n\
                                 best_i = r0;\n\
                                 if (v1) {{\n\
                                     const float val1 = static_cast<float>(acc1) * (x_scale * w_scale[r1]);\n\
                                     if (val1 > best_v) {{ best_v = val1; best_i = r1; }}\n\
                                 }}\n\
                             }}\n\
                         }}\n\
                         if (lane == 0) {{ smem_max[warp] = best_v; smem_idx[warp] = best_i; }}\n\
                         __syncthreads();\n\
                         if (warp == 0) {{\n\
                             float v = (lane < 8) ? smem_max[lane] : -3.402823466e38f;\n\
                             int32_t id = (lane < 8) ? smem_idx[lane] : vocab;\n\
                             #pragma unroll\n\
                             for (int off = 4; off >= 1; off >>= 1) {{\n\
                                 const float ov = __shfl_xor_sync(0xffffffffu, v, off);\n\
                                 const int32_t oi = __shfl_xor_sync(0xffffffffu, id, off);\n\
                                 if (ov > v || (ov == v && oi < id)) {{ v = ov; id = oi; }}\n\
                             }}\n\
                             if (lane == 0) {{ partial_vals[blockIdx.x] = v; partial_idxs[blockIdx.x] = id; }}\n\
                         }}\n\
                     }}"
                );
            } else if is_multi_row {
                let _ = writeln!(
                    out,
                    "\n// Composable Utility IR (multi-segment multi-row INT8 dp4a GEMV)\n\
                     extern \"C\" __global__ {attrs} void {sym}(\n\
                         {sig}\n\
                     ) {{\n\
                     {dp4a_helpers}\
                         int cta = static_cast<int>(blockIdx.x);\n\
                         int n_rows = n0; uint64_t w_addr = w0, s_addr = s0, o_addr = o0;\n\
                         int b0_cnt = (n0 + 7) >> 3;\n\
                         if (cta >= b0_cnt && num_segs > 1) {{\n\
                             cta -= b0_cnt; n_rows = n1; w_addr = w1; s_addr = s1; o_addr = o1;\n\
                             int b1_cnt = (n1 + 7) >> 3;\n\
                             if (cta >= b1_cnt && num_segs > 2) {{\n\
                                 cta -= b1_cnt; n_rows = n2; w_addr = w2; s_addr = s2; o_addr = o2;\n\
                                 int b2_cnt = (n2 + 7) >> 3;\n\
                                 if (cta >= b2_cnt && num_segs > 3) {{ cta -= b2_cnt; n_rows = n3; w_addr = w3; s_addr = s3; o_addr = o3; }}\n\
                             }}\n\
                         }}\n\
                         const int warp = static_cast<int>(threadIdx.x) >> 5;\n\
                         const int lane = static_cast<int>(threadIdx.x) & 31;\n\
                         const int row = cta * 8 + warp;\n\
                         if (row >= n_rows) return;\n\
                         const int8_t* __restrict__ w_row = reinterpret_cast<const int8_t*>(w_addr) + static_cast<uint64_t>(row) * k;\n\
                         const float w_sc = reinterpret_cast<const float*>(s_addr)[row];\n\
                         __nv_bfloat16* __restrict__ o_base = reinterpret_cast<__nv_bfloat16*>(o_addr);\n\
                         const int vec16 = k >> 4;\n\
                         for (int b0 = 0; b0 < m; b0 += 8) {{\n\
                             const int sub = min(8, m - b0);\n\
                             int32_t acc[8] = {{0, 0, 0, 0, 0, 0, 0, 0}};\n\
                             for (int idx = lane; idx < vec16; idx += 32) {{\n\
                                 const uint4 wv = ld_cs_u4(w_row + (idx << 4));\n\
                                 #pragma unroll\n\
                                 for (int b = 0; b < 8; ++b) {{\n\
                                     if (b < sub) {{\n\
                                         const uint4 xv = *reinterpret_cast<const uint4*>(x_q + static_cast<uint64_t>(b0 + b) * k + (idx << 4));\n\
                                         acc[b] = dot16_dp4a(wv, xv, acc[b]);\n\
                                     }}\n\
                                 }}\n\
                             }}\n\
                             #pragma unroll\n\
                             for (int b = 0; b < 8; ++b) {{\n\
                                 if (b < sub) {{\n\
                                     const int32_t sum = warp_sum_i32(acc[b]);\n\
                                     if (lane == 0) {{\n\
                                         const int bi = b0 + b;\n\
                                         o_base[static_cast<uint64_t>(bi) * n_rows + row] = __float2bfloat16_rn(static_cast<float>(sum) * (x_scale[bi] * w_sc));\n\
                                     }}\n\
                                 }}\n\
                             }}\n\
                         }}\n\
                     }}"
                );
            } else {
                let _ = writeln!(
                    out,
                    "\n// Composable Utility IR (multi-segment B=1 INT8 dp4a GEMV with fused SMEM quant)\n\
                     extern \"C\" __global__ {attrs} void {sym}(\n\
                         {sig}\n\
                     ) {{\n\
                     {dp4a_helpers}\
                     {quant_x_helper}\
                         extern __shared__ int8_t smem_x_q[];\n\
                         __shared__ float warp_buf[8];\n\
                         int cta = static_cast<int>(blockIdx.x);\n\
                         int n_rows = n0; uint64_t w_addr = w0, s_addr = s0, o_addr = o0;\n\
                         int b0 = (n0 + 15) >> 4;\n\
                         if (cta >= b0 && num_segs > 1) {{\n\
                             cta -= b0; n_rows = n1; w_addr = w1; s_addr = s1; o_addr = o1;\n\
                             int b1 = (n1 + 15) >> 4;\n\
                             if (cta >= b1 && num_segs > 2) {{\n\
                                 cta -= b1; n_rows = n2; w_addr = w2; s_addr = s2; o_addr = o2;\n\
                                 int b2 = (n2 + 15) >> 4;\n\
                                 if (cta >= b2 && num_segs > 3) {{ cta -= b2; n_rows = n3; w_addr = w3; s_addr = s3; o_addr = o3; }}\n\
                             }}\n\
                         }}\n\
                         const int8_t* __restrict__ w_base = reinterpret_cast<const int8_t*>(w_addr);\n\
                         const float* __restrict__ s_base = reinterpret_cast<const float*>(s_addr);\n\
                         __nv_bfloat16* __restrict__ o_base = reinterpret_cast<__nv_bfloat16*>(o_addr);\n\
                         const float x_scale = quantize_x_1row_to_smem(x, smem_x_q, warp_buf, k);\n\
                         const int warp = static_cast<int>(threadIdx.x) >> 5;\n\
                         const int lane = static_cast<int>(threadIdx.x) & 31;\n\
                         const int r0 = cta * 16 + warp * 2, r1 = r0 + 1;\n\
                         const bool v0 = (r0 < n_rows), v1 = (r1 < n_rows);\n\
                         if (!v0) return;\n\
                         const int8_t* w_row0 = w_base + static_cast<uint64_t>(r0) * k;\n\
                         const int8_t* w_row1 = v1 ? (w_base + static_cast<uint64_t>(r1) * k) : w_row0;\n\
                         int32_t acc0 = 0, acc1 = 0;\n\
                         const int vec16 = k >> 4;\n\
                         const uint4* xq_u4 = reinterpret_cast<const uint4*>(smem_x_q);\n\
                         for (int idx = lane; idx < vec16; idx += 32) {{\n\
                             const uint4 xv = xq_u4[idx];\n\
                             acc0 = dot16_dp4a(ld_cs_u4(w_row0 + (idx << 4)), xv, acc0);\n\
                             if (v1) acc1 = dot16_dp4a(ld_cs_u4(w_row1 + (idx << 4)), xv, acc1);\n\
                         }}\n\
                         acc0 = warp_sum_i32(acc0);\n\
                         if (v1) acc1 = warp_sum_i32(acc1);\n\
                         if (lane == 0) {{\n\
                             o_base[r0] = __float2bfloat16_rn(static_cast<float>(acc0) * (x_scale * s_base[r0]));\n\
                             if (v1) o_base[r1] = __float2bfloat16_rn(static_cast<float>(acc1) * (x_scale * s_base[r1]));\n\
                         }}\n\
                     }}"
                );
            }
            [1, 1, 1]
        }
        UtilityOp::Mamba2Conv1dSilu => {
            let _ = writeln!(
                out,
                "\n// Composable Utility IR (Mamba-2 multi-token strided causal depthwise Conv1D + SiLU)\n\
                 extern \"C\" __global__ {attrs} void {sym}(\n\
                     {sig}\n\
                 ) {{\n\
                     const uint32_t c = blockIdx.x * 256u + threadIdx.x;\n\
                     if (c >= channels || n_toks == 0u || kernel_size == 0u) return;\n\
                     const float bias = (has_bias != 0u) ? conv_b[c] : 0.0f;\n\
                     if (kernel_size == 4u) {{\n\
                         const uint64_t st_base = static_cast<uint64_t>(c) * 3ull;\n\
                         const uint64_t w_base = static_cast<uint64_t>(c) * 4ull;\n\
                         float s0 = conv_state[st_base + 0ull];\n\
                         float s1 = conv_state[st_base + 1ull];\n\
                         float s2 = conv_state[st_base + 2ull];\n\
                         const float w0 = conv_w[w_base + 0ull];\n\
                         const float w1 = conv_w[w_base + 1ull];\n\
                         const float w2 = conv_w[w_base + 2ull];\n\
                         const float w3 = conv_w[w_base + 3ull];\n\
                         for (uint32_t t = 0u; t < n_toks; ++t) {{\n\
                             const float x_t = __bfloat162float(x_in[static_cast<uint64_t>(t) * in_stride + in_offset + c]);\n\
                             float acc = fmaf(x_t, w3, bias);\n\
                             acc = fmaf(s2, w2, acc);\n\
                             acc = fmaf(s1, w1, acc);\n\
                             acc = fmaf(s0, w0, acc);\n\
                             s0 = s1; s1 = s2; s2 = x_t;\n\
                             out_y[static_cast<uint64_t>(t) * channels + c] = __float2bfloat16_rn(siphon_dsl::fast_silu_f32(acc));\n\
                         }}\n\
                         conv_state[st_base + 0ull] = s0;\n\
                         conv_state[st_base + 1ull] = s1;\n\
                         conv_state[st_base + 2ull] = s2;\n\
                     }} else {{\n\
                         const uint32_t state_len = kernel_size - 1u;\n\
                         const uint64_t st_base = static_cast<uint64_t>(c) * state_len;\n\
                         const uint64_t w_base = static_cast<uint64_t>(c) * kernel_size;\n\
                         for (uint32_t t = 0u; t < n_toks; ++t) {{\n\
                             const float x_t = __bfloat162float(x_in[static_cast<uint64_t>(t) * in_stride + in_offset + c]);\n\
                             float acc = bias;\n\
                             for (uint32_t k = 0u; k < state_len; ++k) {{\n\
                                 acc = fmaf(conv_state[st_base + k], conv_w[w_base + k], acc);\n\
                             }}\n\
                             acc = fmaf(x_t, conv_w[w_base + state_len], acc);\n\
                             if (state_len > 0u) {{\n\
                                 for (uint32_t k = 0u; k + 1u < state_len; ++k) {{\n\
                                     conv_state[st_base + k] = conv_state[st_base + k + 1u];\n\
                                 }}\n\
                                 conv_state[st_base + state_len - 1u] = x_t;\n\
                             }}\n\
                             out_y[static_cast<uint64_t>(t) * channels + c] = __float2bfloat16_rn(siphon_dsl::fast_silu_f32(acc));\n\
                         }}\n\
                     }}\n\
                 }}"
            );
            [24, 1, 1]
        }
        UtilityOp::Mamba2SsdScan => {
            let _ = writeln!(
                out,
                "\n// Composable Utility IR (Mamba-2 multi-token grouped SSD state-space scan)\n\
                 extern \"C\" __global__ {attrs} void {sym}(\n\
                     {sig}\n\
                 ) {{\n\
                     const uint32_t warp = threadIdx.x >> 5u;\n\
                     const uint32_t lane = threadIdx.x & 31u;\n\
                     const uint32_t p = blockIdx.x * 4u + warp;\n\
                     const uint32_t h = blockIdx.y;\n\
                     if (h >= n_heads || p >= head_dim || n_toks == 0u || d_state == 0u || n_groups == 0u) return;\n\
                     const uint32_t heads_per_group = n_heads / n_groups;\n\
                     const uint32_t g = h / heads_per_group;\n\
                     const uint32_t d_inner = n_heads * head_dim;\n\
                     const uint32_t ng_ds = n_groups * d_state;\n\
                     const uint32_t x_bc_stride = d_inner + 2u * ng_ds;\n\
                     const float bias_h = dt_bias[h];\n\
                     const float aneg_h = a_neg[h];\n\
                     const float dskip_h = d_skip[h];\n\
                     const uint64_t st_base = (static_cast<uint64_t>(h) * head_dim + p) * d_state;\n\
                     if (d_state == 128u) {{\n\
                         float st0 = ssm_state[st_base + lane];\n\
                         float st1 = ssm_state[st_base + lane + 32u];\n\
                         float st2 = ssm_state[st_base + lane + 64u];\n\
                         float st3 = ssm_state[st_base + lane + 96u];\n\
                         for (uint32_t t = 0u; t < n_toks; ++t) {{\n\
                             const float raw = __bfloat162float(dt_in[static_cast<uint64_t>(t) * dt_stride + dt_offset + h]) + bias_h;\n\
                             const float sp = (raw > 20.0f) ? raw : ((raw < -20.0f) ? __expf(raw) : __logf(1.0f + __expf(raw)));\n\
                             const float dt = fminf(fmaxf(sp, dt_min), dt_max);\n\
                             const float dA = __expf(dt * aneg_h);\n\
                             const uint64_t xbc_row = static_cast<uint64_t>(t) * x_bc_stride;\n\
                             const float x_val = __bfloat162float(x_bc[xbc_row + static_cast<uint64_t>(h) * head_dim + p]);\n\
                             const float dtx = dt * x_val;\n\
                             const uint64_t b_base = xbc_row + d_inner + static_cast<uint64_t>(g) * 128ull;\n\
                             const uint64_t c_base = b_base + ng_ds;\n\
                             st0 = fmaf(st0, dA, dtx * __bfloat162float(x_bc[b_base + lane]));\n\
                             st1 = fmaf(st1, dA, dtx * __bfloat162float(x_bc[b_base + lane + 32u]));\n\
                             st2 = fmaf(st2, dA, dtx * __bfloat162float(x_bc[b_base + lane + 64u]));\n\
                             st3 = fmaf(st3, dA, dtx * __bfloat162float(x_bc[b_base + lane + 96u]));\n\
                             float dot_p = st0 * __bfloat162float(x_bc[c_base + lane]);\n\
                             dot_p = fmaf(st1, __bfloat162float(x_bc[c_base + lane + 32u]), dot_p);\n\
                             dot_p = fmaf(st2, __bfloat162float(x_bc[c_base + lane + 64u]), dot_p);\n\
                             dot_p = fmaf(st3, __bfloat162float(x_bc[c_base + lane + 96u]), dot_p);\n\
                             const float sum_y = siphon_dsl::warp_sum_f32(dot_p);\n\
                             if (lane == 0u) {{\n\
                                 y_out[static_cast<uint64_t>(t) * d_inner + static_cast<uint64_t>(h) * head_dim + p] = __float2bfloat16_rn(fmaf(dskip_h, x_val, sum_y));\n\
                             }}\n\
                         }}\n\
                         ssm_state[st_base + lane] = st0;\n\
                         ssm_state[st_base + lane + 32u] = st1;\n\
                         ssm_state[st_base + lane + 64u] = st2;\n\
                         ssm_state[st_base + lane + 96u] = st3;\n\
                     }} else {{\n\
                         for (uint32_t t = 0u; t < n_toks; ++t) {{\n\
                             const float raw = __bfloat162float(dt_in[static_cast<uint64_t>(t) * dt_stride + dt_offset + h]) + bias_h;\n\
                             const float sp = (raw > 20.0f) ? raw : ((raw < -20.0f) ? __expf(raw) : __logf(1.0f + __expf(raw)));\n\
                             const float dt = fminf(fmaxf(sp, dt_min), dt_max);\n\
                             const float dA = __expf(dt * aneg_h);\n\
                             const uint64_t xbc_row = static_cast<uint64_t>(t) * x_bc_stride;\n\
                             const float x_val = __bfloat162float(x_bc[xbc_row + static_cast<uint64_t>(h) * head_dim + p]);\n\
                             const float dtx = dt * x_val;\n\
                             const uint64_t b_base = xbc_row + d_inner + static_cast<uint64_t>(g) * d_state;\n\
                             const uint64_t c_base = b_base + ng_ds;\n\
                             float dot_p = 0.0f;\n\
                             for (uint32_t s = lane; s < d_state; s += 32u) {{\n\
                                 const float ns = fmaf(ssm_state[st_base + s], dA, dtx * __bfloat162float(x_bc[b_base + s]));\n\
                                 ssm_state[st_base + s] = ns;\n\
                                 dot_p = fmaf(ns, __bfloat162float(x_bc[c_base + s]), dot_p);\n\
                             }}\n\
                             const float sum_y = siphon_dsl::warp_sum_f32(dot_p);\n\
                             if (lane == 0u) {{\n\
                                 y_out[static_cast<uint64_t>(t) * d_inner + static_cast<uint64_t>(h) * head_dim + p] = __float2bfloat16_rn(fmaf(dskip_h, x_val, sum_y));\n\
                             }}\n\
                         }}\n\
                     }}\n\
                 }}"
            );
            [16, 64, 1]
        }
        UtilityOp::MambaRmsnormGated => {
            let _ = writeln!(
                out,
                "\n// Composable Utility IR (Mamba-2 gated per-group RMSNorm, norm_before_gate = false)\n\
                 extern \"C\" __global__ {attrs} void {sym}(\n\
                     {sig}\n\
                 ) {{\n\
                     const uint32_t g = blockIdx.x;\n\
                     const uint32_t t = blockIdx.y;\n\
                     const uint32_t tid = threadIdx.x;\n\
                     if (g >= n_groups || t >= n_toks || group_size == 0u) return;\n\
                     __shared__ float s_red[8];\n\
                     const uint32_t d_inner = n_groups * group_size;\n\
                     const uint64_t y_base = static_cast<uint64_t>(t) * d_inner + static_cast<uint64_t>(g) * group_size;\n\
                     const uint64_t z_base = static_cast<uint64_t>(t) * gate_stride + gate_offset + static_cast<uint64_t>(g) * group_size;\n\
                     const uint64_t w_base = static_cast<uint64_t>(g) * group_size;\n\
                     float ss = 0.0f;\n\
                     for (uint32_t i = tid; i < group_size; i += 256u) {{\n\
                         const float gv = __bfloat162float(y[y_base + i]) * siphon_dsl::fast_silu_f32(__bfloat162float(z_in[z_base + i]));\n\
                         ss = fmaf(gv, gv, ss);\n\
                     }}\n\
                     ss = siphon_dsl::warp_sum_f32(ss);\n\
                     if ((tid & 31u) == 0u) s_red[tid >> 5u] = ss;\n\
                     __syncthreads();\n\
                     float total_ss = 0.0f;\n\
                     #pragma unroll\n\
                     for (uint32_t w_i = 0u; w_i < 8u; ++w_i) total_ss += s_red[w_i];\n\
                     const float inv_rms = rsqrtf(total_ss / static_cast<float>(group_size) + eps);\n\
                     for (uint32_t i = tid; i < group_size; i += 256u) {{\n\
                         const float gv = __bfloat162float(y[y_base + i]) * siphon_dsl::fast_silu_f32(__bfloat162float(z_in[z_base + i]));\n\
                         out_y[y_base + i] = __float2bfloat16_rn(gv * inv_rms * w[w_base + i]);\n\
                     }}\n\
                 }}"
            );
            [8, 1, 1]
        }
        UtilityOp::TopkF32I32 => {
            let _ = writeln!(
                out,
                "\n// Composable Utility IR (zero-host-sync GPU top-K selection, K <= 512, sorted ascending by index)\n\
                 extern \"C\" __global__ {attrs} void {sym}(\n\
                     {sig}\n\
                 ) {{\n\
                     const uint32_t row = blockIdx.x;\n\
                     const uint32_t tid = threadIdx.x;\n\
                     if (row >= n_rows || top_k == 0u) return;\n\
                     const uint32_t k_cap = (top_k <= 512u) ? top_k : 512u;\n\
                     const float* row_scores = scores + static_cast<uint64_t>(row) * static_cast<uint64_t>(score_stride);\n\
                     int* row_out = topk_out + static_cast<uint64_t>(row) * static_cast<uint64_t>(top_k);\n\
                     __shared__ uint32_t s_hist[2048];\n\
                     __shared__ uint32_t s_cand_id[512];\n\
                     __shared__ uint32_t s_tie_cnt[256];\n\
                     __shared__ uint32_t s_meta[16];\n\
                     for (uint32_t i = tid; i < 2048u; i += 256u) s_hist[i] = 0u;\n\
                     if (tid < 16u) s_meta[tid] = 0u;\n\
                     __syncthreads();\n\
                     uint32_t local_valid = 0u;\n\
                     for (uint32_t i = tid; i < len; i += 256u) {{\n\
                         float v = row_scores[i];\n\
                         if (isfinite(v)) {{\n\
                             if (v == 0.0f) v = 0.0f;\n\
                             local_valid += 1u;\n\
                             const uint32_t key = siphon_dsl::float_to_ordered_u32(v);\n\
                             atomicAdd(&s_hist[key >> 21u], 1u);\n\
                         }}\n\
                     }}\n\
                     s_tie_cnt[tid] = local_valid;\n\
                     __syncthreads();\n\
                     if (tid == 0u) {{\n\
                         uint32_t tot_v = 0u;\n\
                         for (uint32_t i = 0u; i < 256u; ++i) tot_v += s_tie_cnt[i];\n\
                         s_meta[12] = tot_v;\n\
                     }}\n\
                     __syncthreads();\n\
                     const uint32_t valid_count = s_meta[12];\n\
                     if (valid_count == 0u) {{\n\
                         for (uint32_t j = tid; j < top_k; j += 256u) row_out[j] = -1;\n\
                         return;\n\
                     }}\n\
                     s_cand_id[tid] = 0xffffffffu;\n\
                     s_cand_id[tid + 256u] = 0xffffffffu;\n\
                     __syncthreads();\n\
                     uint32_t keep = (valid_count < k_cap) ? valid_count : k_cap;\n\
                     if (valid_count <= k_cap) {{\n\
                         for (uint32_t i = tid; i < len; i += 256u) {{\n\
                             const float v = row_scores[i];\n\
                             if (isfinite(v)) {{\n\
                                 const uint32_t pos = atomicAdd(&s_meta[3], 1u);\n\
                                 if (pos < 512u) s_cand_id[pos] = i;\n\
                             }}\n\
                         }}\n\
                         __syncthreads();\n\
                     }} else {{\n\
                         if (tid == 0u) {{\n\
                             uint32_t cum = 0u, b1 = 0u;\n\
                             for (int b = 2047; b >= 0; --b) {{\n\
                                 const uint32_t c = s_hist[b];\n\
                                 if (cum + c >= k_cap) {{ b1 = static_cast<uint32_t>(b); break; }}\n\
                                 cum += c;\n\
                             }}\n\
                             s_meta[0] = b1;\n\
                             s_meta[1] = cum;\n\
                         }}\n\
                         __syncthreads();\n\
                         const uint32_t b1 = s_meta[0];\n\
                         for (uint32_t i = tid; i < 2048u; i += 256u) s_hist[i] = 0u;\n\
                         __syncthreads();\n\
                         for (uint32_t i = tid; i < len; i += 256u) {{\n\
                             float v = row_scores[i];\n\
                             if (isfinite(v)) {{\n\
                                 if (v == 0.0f) v = 0.0f;\n\
                                 const uint32_t key = siphon_dsl::float_to_ordered_u32(v);\n\
                                 if ((key >> 21u) == b1) atomicAdd(&s_hist[(key >> 10u) & 2047u], 1u);\n\
                             }}\n\
                         }}\n\
                         __syncthreads();\n\
                         if (tid == 0u) {{\n\
                             uint32_t cum = s_meta[1], b2 = 0u;\n\
                             for (int b = 2047; b >= 0; --b) {{\n\
                                 const uint32_t c = s_hist[b];\n\
                                 if (cum + c >= k_cap) {{ b2 = static_cast<uint32_t>(b); break; }}\n\
                                 cum += c;\n\
                             }}\n\
                             s_meta[5] = (b1 << 11u) | b2;\n\
                             s_meta[6] = cum;\n\
                         }}\n\
                         __syncthreads();\n\
                         const uint32_t p2 = s_meta[5];\n\
                         for (uint32_t i = tid; i < 1024u; i += 256u) s_hist[i] = 0u;\n\
                         __syncthreads();\n\
                         for (uint32_t i = tid; i < len; i += 256u) {{\n\
                             float v = row_scores[i];\n\
                             if (isfinite(v)) {{\n\
                                 if (v == 0.0f) v = 0.0f;\n\
                                 const uint32_t key = siphon_dsl::float_to_ordered_u32(v);\n\
                                 if ((key >> 10u) == p2) atomicAdd(&s_hist[key & 1023u], 1u);\n\
                             }}\n\
                         }}\n\
                         __syncthreads();\n\
                         if (tid == 0u) {{\n\
                             uint32_t cum = s_meta[6], b3 = 0u;\n\
                             for (int b = 1023; b >= 0; --b) {{\n\
                                 const uint32_t c = s_hist[b];\n\
                                 if (cum + c >= k_cap) {{ b3 = static_cast<uint32_t>(b); break; }}\n\
                                 cum += c;\n\
                             }}\n\
                             s_meta[8] = (p2 << 10u) | b3;\n\
                             s_meta[9] = cum;\n\
                             s_meta[3] = 0u;\n\
                         }}\n\
                         __syncthreads();\n\
                         const uint32_t kth_key = s_meta[8];\n\
                         const uint32_t strict_above = s_meta[9];\n\
                         const uint32_t tie_need = k_cap - strict_above;\n\
                         const uint32_t chunk = (len + 255u) >> 8u;\n\
                         const uint32_t lo = tid * chunk;\n\
                         const uint32_t hi = (lo + chunk < len) ? (lo + chunk) : len;\n\
                         uint32_t local_ties = 0u;\n\
                         for (uint32_t i = lo; i < hi; ++i) {{\n\
                             float v = row_scores[i];\n\
                             if (isfinite(v)) {{\n\
                                 if (v == 0.0f) v = 0.0f;\n\
                                 const uint32_t key = siphon_dsl::float_to_ordered_u32(v);\n\
                                 if (key > kth_key) {{\n\
                                     const uint32_t pos = atomicAdd(&s_meta[3], 1u);\n\
                                     if (pos < strict_above) s_cand_id[pos] = i;\n\
                                 }} else if (key == kth_key) {{\n\
                                     local_ties += 1u;\n\
                                 }}\n\
                             }}\n\
                         }}\n\
                         s_tie_cnt[tid] = local_ties;\n\
                         __syncthreads();\n\
                         if (tid == 0u) {{\n\
                             uint32_t pref = 0u;\n\
                             #pragma unroll 1\n\
                             for (uint32_t i = 0u; i < 256u; ++i) {{\n\
                                 const uint32_t c = s_tie_cnt[i];\n\
                                 s_hist[i] = pref;\n\
                                 pref += c;\n\
                             }}\n\
                         }}\n\
                         __syncthreads();\n\
                         uint32_t tie_off = s_hist[tid];\n\
                         if (local_ties > 0u && tie_off < tie_need) {{\n\
                             for (uint32_t i = lo; i < hi && tie_off < tie_need; ++i) {{\n\
                                 float v = row_scores[i];\n\
                                 if (isfinite(v)) {{\n\
                                     if (v == 0.0f) v = 0.0f;\n\
                                     if (siphon_dsl::float_to_ordered_u32(v) == kth_key) {{\n\
                                         s_cand_id[strict_above + tie_off] = i;\n\
                                         tie_off += 1u;\n\
                                     }}\n\
                                 }}\n\
                             }}\n\
                         }}\n\
                         __syncthreads();\n\
                     }}\n\
                     for (uint32_t ks = 2u; ks <= 512u; ks <<= 1u) {{\n\
                         for (uint32_t js = ks >> 1u; js > 0u; js >>= 1u) {{\n\
                             for (uint32_t idx = tid; idx < 512u; idx += 256u) {{\n\
                                 const uint32_t ixj = idx ^ js;\n\
                                 if (ixj > idx) {{\n\
                                     const uint32_t a = s_cand_id[idx];\n\
                                     const uint32_t b = s_cand_id[ixj];\n\
                                     const bool asc = ((idx & ks) == 0u);\n\
                                     if ((asc && a > b) || (!asc && a < b)) {{\n\
                                         s_cand_id[idx] = b;\n\
                                         s_cand_id[ixj] = a;\n\
                                     }}\n\
                                 }}\n\
                             }}\n\
                             __syncthreads();\n\
                         }}\n\
                     }}\n\
                     for (uint32_t j = tid; j < top_k; j += 256u) {{\n\
                         row_out[j] = (j < keep) ? (static_cast<int>(s_cand_id[j]) + index_offset) : -1;\n\
                     }}\n\
                 }}"
            );
            [1, 1, 1]
        }
        UtilityOp::GemvInt8RowwiseF32 => {
            let opt_attrs = {
                let min_b = program.schedule.occupancy.min_blocks_per_sm.max(10);
                format!("__launch_bounds__(128, {min_b})")
            };
            let _ = writeln!(
                out,
                "\n// Composable Utility IR (row-wise symmetric INT8 weight x BF16 activations -> FP32 logits, zero-I2F PRMT+HADD2 + uint4 streaming)\n\
                 extern \"C\" __global__ {opt_attrs} void {sym}(\n\
                     {sig}\n\
                 ) {{\n\
                     const uint32_t warp_id = threadIdx.x >> 5u;\n\
                     const uint32_t lane = threadIdx.x & 31u;\n\
                     const uint32_t out_n = blockIdx.x * 4u + warp_id;\n\
                     const uint32_t t_base = blockIdx.y * 4u;\n\
                     if (out_n >= n || t_base >= m) return;\n\
                     const uint32_t tc = (m - t_base < 4u) ? (m - t_base) : 4u;\n\
                     const uint64_t k_u64 = static_cast<uint64_t>(k);\n\
                     const int8_t* w_row = w_q + static_cast<uint64_t>(out_n) * k_u64;\n\
                     const __nv_bfloat16* x0 = x + static_cast<uint64_t>(t_base) * k_u64;\n\
                     float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;\n\
                     if ((k & 15u) == 0u) {{\n\
                         const uint32_t n_vec = k >> 4u;\n\
                         const __half2 h_bias = __float2half2_rn(-1152.0f);\n\
                         auto ld_w_u4 = [](const int8_t* p) -> uint4 {{\n\
                             uint4 v;\n\
                             asm volatile(\"ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {{%0, %1, %2, %3}}, [%4];\"\n\
                                          : \"=r\"(v.x), \"=r\"(v.y), \"=r\"(v.z), \"=r\"(v.w)\n\
                                          : \"l\"(p));\n\
                             return v;\n\
                         }};\n\
                         auto i8x4_to_f2x2 = [h_bias](uint32_t wd, float2& f01, float2& f23) {{\n\
                             const uint32_t u = wd ^ 0x80808080u;\n\
                             const uint32_t h01 = __byte_perm(u, 0x00006400u, 0x5150u);\n\
                             const uint32_t h23 = __byte_perm(u, 0x00006400u, 0x5352u);\n\
                             f01 = __half22float2(__hadd2(*reinterpret_cast<const __half2*>(&h01), h_bias));\n\
                             f23 = __half22float2(__hadd2(*reinterpret_cast<const __half2*>(&h23), h_bias));\n\
                         }};\n\
                         if (tc == 1u) {{\n\
                             auto dot16_m1 = [&](uint4 wv, const __nv_bfloat16* xp) -> float {{\n\
                                 const uint4 a0 = *reinterpret_cast<const uint4*>(xp);\n\
                                 const uint4 a1 = *reinterpret_cast<const uint4*>(xp + 8u);\n\
                                 float2 f0, f1, f2, f3;\n\
                                 i8x4_to_f2x2(wv.x, f0, f1);\n\
                                 float s0 = f0.x * siphon_dsl::bf16_lo(a0.x);\n\
                                 float s1 = f0.y * siphon_dsl::bf16_hi(a0.x);\n\
                                 float s2 = f1.x * siphon_dsl::bf16_lo(a0.y);\n\
                                 float s3 = f1.y * siphon_dsl::bf16_hi(a0.y);\n\
                                 i8x4_to_f2x2(wv.y, f2, f3);\n\
                                 s0 = fmaf(f2.x, siphon_dsl::bf16_lo(a0.z), s0);\n\
                                 s1 = fmaf(f2.y, siphon_dsl::bf16_hi(a0.z), s1);\n\
                                 s2 = fmaf(f3.x, siphon_dsl::bf16_lo(a0.w), s2);\n\
                                 s3 = fmaf(f3.y, siphon_dsl::bf16_hi(a0.w), s3);\n\
                                 i8x4_to_f2x2(wv.z, f0, f1);\n\
                                 s0 = fmaf(f0.x, siphon_dsl::bf16_lo(a1.x), s0);\n\
                                 s1 = fmaf(f0.y, siphon_dsl::bf16_hi(a1.x), s1);\n\
                                 s2 = fmaf(f1.x, siphon_dsl::bf16_lo(a1.y), s2);\n\
                                 s3 = fmaf(f1.y, siphon_dsl::bf16_hi(a1.y), s3);\n\
                                 i8x4_to_f2x2(wv.w, f2, f3);\n\
                                 s0 = fmaf(f2.x, siphon_dsl::bf16_lo(a1.z), s0);\n\
                                 s1 = fmaf(f2.y, siphon_dsl::bf16_hi(a1.z), s1);\n\
                                 s2 = fmaf(f3.x, siphon_dsl::bf16_lo(a1.w), s2);\n\
                                 s3 = fmaf(f3.y, siphon_dsl::bf16_hi(a1.w), s3);\n\
                                 return (s0 + s1) + (s2 + s3);\n\
                             }};\n\
                             uint32_t v = lane;\n\
                             for (; v + 32u < n_vec; v += 64u) {{\n\
                                 const uint64_t off0 = static_cast<uint64_t>(v) << 4u;\n\
                                 const uint64_t off1 = off0 + 512ull;\n\
                                 const uint4 wv0 = ld_w_u4(w_row + off0);\n\
                                 const uint4 wv1 = ld_w_u4(w_row + off1);\n\
                                 acc0 += dot16_m1(wv0, x0 + off0);\n\
                                 acc0 += dot16_m1(wv1, x0 + off1);\n\
                             }}\n\
                             if (v < n_vec) {{\n\
                                 const uint64_t off = static_cast<uint64_t>(v) << 4u;\n\
                                 acc0 += dot16_m1(ld_w_u4(w_row + off), x0 + off);\n\
                             }}\n\
                         }} else {{\n\
                             auto dot8_u4 = [](const float2 f0, const float2 f1, const float2 f2, const float2 f3,\n\
                                               const __nv_bfloat16* xp, float acc) -> float {{\n\
                                 const uint4 xv = *reinterpret_cast<const uint4*>(xp);\n\
                                 acc = fmaf(f0.x, siphon_dsl::bf16_lo(xv.x), acc);\n\
                                 acc = fmaf(f0.y, siphon_dsl::bf16_hi(xv.x), acc);\n\
                                 acc = fmaf(f1.x, siphon_dsl::bf16_lo(xv.y), acc);\n\
                                 acc = fmaf(f1.y, siphon_dsl::bf16_hi(xv.y), acc);\n\
                                 acc = fmaf(f2.x, siphon_dsl::bf16_lo(xv.z), acc);\n\
                                 acc = fmaf(f2.y, siphon_dsl::bf16_hi(xv.z), acc);\n\
                                 acc = fmaf(f3.x, siphon_dsl::bf16_lo(xv.w), acc);\n\
                                 acc = fmaf(f3.y, siphon_dsl::bf16_hi(xv.w), acc);\n\
                                 return acc;\n\
                             }};\n\
                             auto accum_half = [&](uint32_t wd0, uint32_t wd1, const __nv_bfloat16* xp) {{\n\
                                 float2 f0, f1, f2, f3;\n\
                                 i8x4_to_f2x2(wd0, f0, f1);\n\
                                 i8x4_to_f2x2(wd1, f2, f3);\n\
                                 acc0 = dot8_u4(f0, f1, f2, f3, xp, acc0);\n\
                                 acc1 = dot8_u4(f0, f1, f2, f3, xp + k_u64, acc1);\n\
                                 if (tc >= 3u) acc2 = dot8_u4(f0, f1, f2, f3, xp + 2ull * k_u64, acc2);\n\
                                 if (tc >= 4u) acc3 = dot8_u4(f0, f1, f2, f3, xp + 3ull * k_u64, acc3);\n\
                             }};\n\
                             for (uint32_t v = lane; v < n_vec; v += 32u) {{\n\
                                 const uint64_t off = static_cast<uint64_t>(v) << 4u;\n\
                                 const uint4 wv = ld_w_u4(w_row + off);\n\
                                 accum_half(wv.x, wv.y, x0 + off);\n\
                                 accum_half(wv.z, wv.w, x0 + off + 8u);\n\
                             }}\n\
                         }}\n\
                     }} else {{\n\
                         for (uint32_t c = lane; c < k; c += 32u) {{\n\
                             const float wf = static_cast<float>(w_row[c]);\n\
                             const __nv_bfloat16* xp = x0 + c;\n\
                             acc0 = fmaf(wf, __bfloat162float(xp[0]), acc0);\n\
                             if (tc >= 2u) acc1 = fmaf(wf, __bfloat162float(xp[k_u64]), acc1);\n\
                             if (tc >= 3u) acc2 = fmaf(wf, __bfloat162float(xp[2ull * k_u64]), acc2);\n\
                             if (tc >= 4u) acc3 = fmaf(wf, __bfloat162float(xp[3ull * k_u64]), acc3);\n\
                         }}\n\
                     }}\n\
                     const float sc = w_scale[out_n] * out_mul;\n\
                     acc0 = siphon_dsl::warp_sum_f32(acc0) * sc;\n\
                     if (tc >= 2u) acc1 = siphon_dsl::warp_sum_f32(acc1) * sc;\n\
                     if (tc >= 3u) acc2 = siphon_dsl::warp_sum_f32(acc2) * sc;\n\
                     if (tc >= 4u) acc3 = siphon_dsl::warp_sum_f32(acc3) * sc;\n\
                     if (lane == 0u) {{\n\
                         if (softcap > 0.0f) {{\n\
                             const float inv_sc = 1.0f / softcap;\n\
                             acc0 = softcap * siphon_dsl::fast_tanh_f32(acc0 * inv_sc);\n\
                             if (tc >= 2u) acc1 = softcap * siphon_dsl::fast_tanh_f32(acc1 * inv_sc);\n\
                             if (tc >= 3u) acc2 = softcap * siphon_dsl::fast_tanh_f32(acc2 * inv_sc);\n\
                             if (tc >= 4u) acc3 = softcap * siphon_dsl::fast_tanh_f32(acc3 * inv_sc);\n\
                         }}\n\
                         y[static_cast<uint64_t>(t_base) * static_cast<uint64_t>(n) + out_n] = acc0;\n\
                         if (tc >= 2u) y[static_cast<uint64_t>(t_base + 1u) * static_cast<uint64_t>(n) + out_n] = acc1;\n\
                         if (tc >= 3u) y[static_cast<uint64_t>(t_base + 2u) * static_cast<uint64_t>(n) + out_n] = acc2;\n\
                         if (tc >= 4u) y[static_cast<uint64_t>(t_base + 3u) * static_cast<uint64_t>(n) + out_n] = acc3;\n\
                     }}\n\
                 }}"
            );
            [1, 1, 1]
        }
        UtilityOp::QuantNvfp4ToAbsvq4d256 => {
            let _ = writeln!(
                out,
                "\n// Composable Utility IR (GPU NVFP4 -> AbsVQ-4D-256 quantizer: H_256 FWHT + GRID=9, CD=2)\n\
                 extern \"C\" __global__ {attrs} void {sym}(\n\
                     {sig}\n\
                 ) {{\n\
                     __shared__ float s_cb[256][4];\n\
                     __shared__ float s_hn2[256];\n\
                     const uint32_t tid = threadIdx.x;\n\
                     for (uint32_t i = tid; i < 256u; i += 128u) {{\n\
                         const uint32_t raw = *reinterpret_cast<const uint32_t*>(cb_u8 + i * 4u);\n\
                         const float c0 = static_cast<float>(raw & 0xffu);\n\
                         const float c1 = static_cast<float>((raw >> 8u) & 0xffu);\n\
                         const float c2 = static_cast<float>((raw >> 16u) & 0xffu);\n\
                         const float c3 = static_cast<float>(raw >> 24u);\n\
                         s_cb[i][0] = c0; s_cb[i][1] = c1; s_cb[i][2] = c2; s_cb[i][3] = c3;\n\
                         s_hn2[i] = 0.5f * (c0 * c0 + c1 * c1 + c2 * c2 + c3 * c3);\n\
                     }}\n\
                     __syncthreads();\n\
                     const uint32_t warp_id = tid >> 5u;\n\
                     const uint32_t lane = tid & 31u;\n\
                     const uint32_t n_chunks_row = k >> 8u;\n\
                     const uint64_t total_chunks = static_cast<uint64_t>(rows) * static_cast<uint64_t>(n_chunks_row);\n\
                     const uint64_t chunk_id = static_cast<uint64_t>(blockIdx.x) * 4ull + warp_id;\n\
                     if (chunk_id >= total_chunks || n_chunks_row == 0u) return;\n\
                     const uint32_t row = static_cast<uint32_t>(chunk_id / n_chunks_row);\n\
                     const uint32_t ch = static_cast<uint32_t>(chunk_id % n_chunks_row);\n\
                     const uint32_t exp_idx = (rows_per_expert > 0u) ? (row / rows_per_expert) : 0u;\n\
                     const float gs2 = gs2_per_expert[exp_idx];\n\
                     const uint32_t c0 = (ch << 8u) + (lane << 3u);\n\
                     const uint32_t b16 = c0 >> 4u;\n\
                     const float nv_sc = siphon_dsl::e4m3_to_f32(w_s[static_cast<uint64_t>(row) * static_cast<uint64_t>(k >> 4u) + b16]) * gs2;\n\
                     const uint32_t q4 = *reinterpret_cast<const uint32_t*>(w_q + static_cast<uint64_t>(row) * static_cast<uint64_t>(k >> 1u) + (c0 >> 1u));\n\
                     const float2 p0 = siphon_dsl::e2m1x2_to_float2(q4 & 0xffu);\n\
                     const float2 p1 = siphon_dsl::e2m1x2_to_float2((q4 >> 8u) & 0xffu);\n\
                     const float2 p2 = siphon_dsl::e2m1x2_to_float2((q4 >> 16u) & 0xffu);\n\
                     const float2 p3 = siphon_dsl::e2m1x2_to_float2(q4 >> 24u);\n\
                     float v0 = p0.x * nv_sc, v1 = p0.y * nv_sc, v2 = p1.x * nv_sc, v3 = p1.y * nv_sc;\n\
                     float v4 = p2.x * nv_sc, v5 = p2.y * nv_sc, v6 = p3.x * nv_sc, v7 = p3.y * nv_sc;\n\
                     {{ float t; t = v0 - v1; v0 = v0 + v1; v1 = t; t = v2 - v3; v2 = v2 + v3; v3 = t; t = v4 - v5; v4 = v4 + v5; v5 = t; t = v6 - v7; v6 = v6 + v7; v7 = t; }}\n\
                     {{ float a0 = v0, a1 = v1, b0 = v2, b1 = v3; v0 = a0 + b0; v1 = a1 + b1; v2 = a0 - b0; v3 = a1 - b1; }}\n\
                     {{ float a0 = v4, a1 = v5, b0 = v6, b1 = v7; v4 = a0 + b0; v5 = a1 + b1; v6 = a0 - b0; v7 = a1 - b1; }}\n\
                     {{ float t; t = v0 - v4; v0 = v0 + v4; v4 = t; t = v1 - v5; v1 = v1 + v5; v5 = t; t = v2 - v6; v2 = v2 + v6; v6 = t; t = v3 - v7; v3 = v3 + v7; v7 = t; }}\n\
                     #pragma unroll\n\
                     for (uint32_t bit = 1u; bit <= 16u; bit <<= 1u) {{\n\
                         const bool lower = ((lane & bit) == 0u);\n\
                         float o0 = __shfl_xor_sync(0xffffffffu, v0, static_cast<int>(bit)); v0 = lower ? (v0 + o0) : (o0 - v0);\n\
                         float o1 = __shfl_xor_sync(0xffffffffu, v1, static_cast<int>(bit)); v1 = lower ? (v1 + o1) : (o1 - v1);\n\
                         float o2 = __shfl_xor_sync(0xffffffffu, v2, static_cast<int>(bit)); v2 = lower ? (v2 + o2) : (o2 - v2);\n\
                         float o3 = __shfl_xor_sync(0xffffffffu, v3, static_cast<int>(bit)); v3 = lower ? (v3 + o3) : (o3 - v3);\n\
                         float o4 = __shfl_xor_sync(0xffffffffu, v4, static_cast<int>(bit)); v4 = lower ? (v4 + o4) : (o4 - v4);\n\
                         float o5 = __shfl_xor_sync(0xffffffffu, v5, static_cast<int>(bit)); v5 = lower ? (v5 + o5) : (o5 - v5);\n\
                         float o6 = __shfl_xor_sync(0xffffffffu, v6, static_cast<int>(bit)); v6 = lower ? (v6 + o6) : (o6 - v6);\n\
                         float o7 = __shfl_xor_sync(0xffffffffu, v7, static_cast<int>(bit)); v7 = lower ? (v7 + o7) : (o7 - v7);\n\
                     }}\n\
                     v0 *= 0.0625f; v1 *= 0.0625f; v2 *= 0.0625f; v3 *= 0.0625f;\n\
                     v4 *= 0.0625f; v5 *= 0.0625f; v6 *= 0.0625f; v7 *= 0.0625f;\n\
                     const uint32_t sgn = ((v0 < 0.0f) ? 1u : 0u) | ((v1 < 0.0f) ? 2u : 0u) | ((v2 < 0.0f) ? 4u : 0u) | ((v3 < 0.0f) ? 8u : 0u)\n\
                         | ((v4 < 0.0f) ? 16u : 0u) | ((v5 < 0.0f) ? 32u : 0u) | ((v6 < 0.0f) ? 64u : 0u) | ((v7 < 0.0f) ? 128u : 0u);\n\
                     const float a0 = fabsf(v0), a1 = fabsf(v1), a2 = fabsf(v2), a3 = fabsf(v3);\n\
                     const float a4 = fabsf(v4), a5 = fabsf(v5), a6 = fabsf(v6), a7 = fabsf(v7);\n\
                     const uint32_t group_lanes = 1u << (group_shift - 3u);\n\
                     float g_ss = a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3 + a4 * a4 + a5 * a5 + a6 * a6 + a7 * a7;\n\
                     for (uint32_t off = 1u; off < group_lanes; off <<= 1u) g_ss += __shfl_xor_sync(0xffffffffu, g_ss, static_cast<int>(off));\n\
                     const float rms = fmaxf(sqrtf(g_ss / static_cast<float>(1u << group_shift)), 1e-8f);\n\
                     static constexpr float kGrid9[9] = {{0.82f, 0.88f, 0.93f, 0.97f, 1.00f, 1.03f, 1.07f, 1.13f, 1.20f}};\n\
                     uint32_t best_i0 = 0u, best_i1 = 0u;\n\
                     __half best_sh = __float2half_rn(rms);\n\
                     float best_err = 3.402823466e38f;\n\
                     for (int gi = 0; gi < 9; ++gi) {{\n\
                         float s = rms * kGrid9[gi];\n\
                         uint32_t ci0 = 0u, ci1 = 0u;\n\
                         for (int cd = 0; cd < 2; ++cd) {{\n\
                             const float inv_s64 = (s > 1e-12f) ? (64.0f / s) : 0.0f;\n\
                             const float u0 = a0 * inv_s64, u1 = a1 * inv_s64, u2 = a2 * inv_s64, u3 = a3 * inv_s64;\n\
                             const float u4 = a4 * inv_s64, u5 = a5 * inv_s64, u6 = a6 * inv_s64, u7 = a7 * inv_s64;\n\
                             float bs0 = -3.402823466e38f, bs1 = -3.402823466e38f;\n\
                             uint32_t bi0 = 0u, bi1 = 0u;\n\
                             for (uint32_t idx = 0u; idx < 256u; ++idx) {{\n\
                                 const float cb0 = s_cb[idx][0], cb1 = s_cb[idx][1], cb2 = s_cb[idx][2], cb3 = s_cb[idx][3];\n\
                                 const float hn = s_hn2[idx];\n\
                                 const float sc0 = fmaf(u3, cb3, fmaf(u2, cb2, fmaf(u1, cb1, u0 * cb0))) - hn;\n\
                                 if (sc0 > bs0) {{ bs0 = sc0; bi0 = idx; }}\n\
                                 const float sc1 = fmaf(u7, cb3, fmaf(u6, cb2, fmaf(u5, cb1, u4 * cb0))) - hn;\n\
                                 if (sc1 > bs1) {{ bs1 = sc1; bi1 = idx; }}\n\
                             }}\n\
                             ci0 = bi0; ci1 = bi1;\n\
                             const float q00 = s_cb[ci0][0], q01 = s_cb[ci0][1], q02 = s_cb[ci0][2], q03 = s_cb[ci0][3];\n\
                             const float q10 = s_cb[ci1][0], q11 = s_cb[ci1][1], q12 = s_cb[ci1][2], q13 = s_cb[ci1][3];\n\
                             float num = a0 * q00 + a1 * q01 + a2 * q02 + a3 * q03 + a4 * q10 + a5 * q11 + a6 * q12 + a7 * q13;\n\
                             float den = q00 * q00 + q01 * q01 + q02 * q02 + q03 * q03 + q10 * q10 + q11 * q11 + q12 * q12 + q13 * q13;\n\
                             for (uint32_t off = 1u; off < group_lanes; off <<= 1u) {{\n\
                                 num += __shfl_xor_sync(0xffffffffu, num, static_cast<int>(off));\n\
                                 den += __shfl_xor_sync(0xffffffffu, den, static_cast<int>(off));\n\
                             }}\n\
                             const float opt_s = (den > 1e-12f) ? ((num / den) * 64.0f) : rms;\n\
                             s = __half2float(__float2half_rn(opt_s));\n\
                         }}\n\
                         const float s64 = s * 0.015625f;\n\
                         const float d0 = a0 - s_cb[ci0][0] * s64, d1 = a1 - s_cb[ci0][1] * s64;\n\
                         const float d2 = a2 - s_cb[ci0][2] * s64, d3 = a3 - s_cb[ci0][3] * s64;\n\
                         const float d4 = a4 - s_cb[ci1][0] * s64, d5 = a5 - s_cb[ci1][1] * s64;\n\
                         const float d6 = a6 - s_cb[ci1][2] * s64, d7 = a7 - s_cb[ci1][3] * s64;\n\
                         float err = d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3 + d4 * d4 + d5 * d5 + d6 * d6 + d7 * d7;\n\
                         for (uint32_t off = 1u; off < group_lanes; off <<= 1u) err += __shfl_xor_sync(0xffffffffu, err, static_cast<int>(off));\n\
                         if (err < best_err) {{ best_err = err; best_sh = __float2half_rn(s); best_i0 = ci0; best_i1 = ci1; }}\n\
                     }}\n\
                     uint8_t* dst_ch = codes_out + chunk_id * 96ull;\n\
                     dst_ch[lane * 2u] = static_cast<uint8_t>(best_i0);\n\
                     dst_ch[lane * 2u + 1u] = static_cast<uint8_t>(best_i1);\n\
                     dst_ch[64u + lane] = static_cast<uint8_t>(sgn);\n\
                     if ((lane & (group_lanes - 1u)) == 0u) {{\n\
                         scales_out[static_cast<uint64_t>(row) * static_cast<uint64_t>(k >> group_shift) + (c0 >> group_shift)] = best_sh;\n\
                     }}\n\
                 }}"
            );
            [1, 1, 1]
        }
        UtilityOp::QuantNvfp4ToAbsvq4096 | UtilityOp::QuantNvfp4ToAbsvq8d256 => {
            let is_4096 = matches!(spec.op, UtilityOp::QuantNvfp4ToAbsvq4096);
            let cb_k: u32 = if is_4096 { 4096 } else { 256 };
            let label = if is_4096 {
                "AbsVQ-8D-4096"
            } else {
                "AbsVQ-8D-256"
            };
            let pack_code = if is_4096 {
                "                     const uint32_t partner_b = __shfl_xor_sync(0xffffffffu, best_idx, 1);\n\
                     uint8_t* dst_ch = codes_out + chunk_id * 80ull;\n\
                     if ((lane & 1u) == 0u) {\n\
                         const uint32_t po = (lane >> 1u) * 3u;\n\
                         dst_ch[po] = static_cast<uint8_t>(best_idx & 0xffu);\n\
                         dst_ch[po + 1u] = static_cast<uint8_t>(((best_idx >> 8u) & 0x0fu) | ((partner_b & 0x0fu) << 4u));\n\
                         dst_ch[po + 2u] = static_cast<uint8_t>((partner_b >> 4u) & 0xffu);\n\
                     }\n\
                     dst_ch[48u + lane] = static_cast<uint8_t>(sgn);\n"
            } else {
                "                     uint8_t* dst_ch = codes_out + chunk_id * 64ull;\n\
                     dst_ch[lane * 2u] = static_cast<uint8_t>(best_idx & 0xffu);\n\
                     dst_ch[lane * 2u + 1u] = static_cast<uint8_t>(sgn);\n"
            };
            let _ = writeln!(
                out,
                "\n// Composable Utility IR (GPU NVFP4 -> {label} quantizer: H_256 FWHT + L1 CB + SMEM nhn2 + m16n8k8 FP16 TC + branchless PRMT/IMNMX 9-grid batched GRID=9, CD=2)\n\
                 extern \"C\" __global__ {attrs} void {sym}(\n\
                     {sig}\n\
                 ) {{\n\
                     __shared__ alignas(4) __half s_nhn2[{cb_k}];\n\
                     const uint32_t tid = threadIdx.x;\n\
                     const uint2* cb_u2 = reinterpret_cast<const uint2*>(cb_u8);\n\
                     for (uint32_t i = tid; i < {cb_k}u; i += 128u) {{\n\
                         const uint2 cv = __ldg(cb_u2 + i);\n\
                         const float c0 = static_cast<float>(cv.x & 0xffu);\n\
                         const float c1 = static_cast<float>((cv.x >> 8u) & 0xffu);\n\
                         const float c2 = static_cast<float>((cv.x >> 16u) & 0xffu);\n\
                         const float c3 = static_cast<float>(cv.x >> 24u);\n\
                         const float c4 = static_cast<float>(cv.y & 0xffu);\n\
                         const float c5 = static_cast<float>((cv.y >> 8u) & 0xffu);\n\
                         const float c6 = static_cast<float>((cv.y >> 16u) & 0xffu);\n\
                         const float c7 = static_cast<float>(cv.y >> 24u);\n\
                         const float n2 = c0 * c0 + c1 * c1 + c2 * c2 + c3 * c3 + c4 * c4 + c5 * c5 + c6 * c6 + c7 * c7;\n\
                         s_nhn2[i] = __float2half_rn(1.0f - n2 * 0.0001220703125f);\n\
                     }}\n\
                     __syncthreads();\n\
                     const uint32_t warp_id = tid >> 5u;\n\
                     const uint32_t lane = tid & 31u;\n\
                     const uint32_t n_chunks_row = k >> 8u;\n\
                     const uint64_t total_chunks = static_cast<uint64_t>(rows) * static_cast<uint64_t>(n_chunks_row);\n\
                     const uint64_t chunk_id = static_cast<uint64_t>(blockIdx.x) * 4ull + warp_id;\n\
                     if (chunk_id >= total_chunks || n_chunks_row == 0u) return;\n\
                     const uint32_t row = static_cast<uint32_t>(chunk_id / n_chunks_row);\n\
                     const uint32_t ch = static_cast<uint32_t>(chunk_id % n_chunks_row);\n\
                     const uint32_t exp_idx = (rows_per_expert > 0u) ? (row / rows_per_expert) : 0u;\n\
                     const float gs2 = gs2_per_expert[exp_idx];\n\
                     const uint32_t c0 = (ch << 8u) + (lane << 3u);\n\
                     const uint32_t b16 = c0 >> 4u;\n\
                     const float nv_sc = siphon_dsl::e4m3_to_f32(w_s[static_cast<uint64_t>(row) * static_cast<uint64_t>(k >> 4u) + b16]) * gs2;\n\
                     const uint32_t q4 = *reinterpret_cast<const uint32_t*>(w_q + static_cast<uint64_t>(row) * static_cast<uint64_t>(k >> 1u) + (c0 >> 1u));\n\
                     const float2 p0 = siphon_dsl::e2m1x2_to_float2(q4 & 0xffu);\n\
                     const float2 p1 = siphon_dsl::e2m1x2_to_float2((q4 >> 8u) & 0xffu);\n\
                     const float2 p2 = siphon_dsl::e2m1x2_to_float2((q4 >> 16u) & 0xffu);\n\
                     const float2 p3 = siphon_dsl::e2m1x2_to_float2(q4 >> 24u);\n\
                     float v0 = p0.x * nv_sc, v1 = p0.y * nv_sc, v2 = p1.x * nv_sc, v3 = p1.y * nv_sc;\n\
                     float v4 = p2.x * nv_sc, v5 = p2.y * nv_sc, v6 = p3.x * nv_sc, v7 = p3.y * nv_sc;\n\
                     {{ float t; t = v0 - v1; v0 = v0 + v1; v1 = t; t = v2 - v3; v2 = v2 + v3; v3 = t; t = v4 - v5; v4 = v4 + v5; v5 = t; t = v6 - v7; v6 = v6 + v7; v7 = t; }}\n\
                     {{ float a0 = v0, a1 = v1, b0 = v2, b1 = v3; v0 = a0 + b0; v1 = a1 + b1; v2 = a0 - b0; v3 = a1 - b1; }}\n\
                     {{ float a0 = v4, a1 = v5, b0 = v6, b1 = v7; v4 = a0 + b0; v5 = a1 + b1; v6 = a0 - b0; v7 = a1 - b1; }}\n\
                     {{ float t; t = v0 - v4; v0 = v0 + v4; v4 = t; t = v1 - v5; v1 = v1 + v5; v5 = t; t = v2 - v6; v2 = v2 + v6; v6 = t; t = v3 - v7; v3 = v3 + v7; v7 = t; }}\n\
                     #pragma unroll\n\
                     for (uint32_t bit = 1u; bit <= 16u; bit <<= 1u) {{\n\
                         const bool lower = ((lane & bit) == 0u);\n\
                         float o0 = __shfl_xor_sync(0xffffffffu, v0, static_cast<int>(bit)); v0 = lower ? (v0 + o0) : (o0 - v0);\n\
                         float o1 = __shfl_xor_sync(0xffffffffu, v1, static_cast<int>(bit)); v1 = lower ? (v1 + o1) : (o1 - v1);\n\
                         float o2 = __shfl_xor_sync(0xffffffffu, v2, static_cast<int>(bit)); v2 = lower ? (v2 + o2) : (o2 - v2);\n\
                         float o3 = __shfl_xor_sync(0xffffffffu, v3, static_cast<int>(bit)); v3 = lower ? (v3 + o3) : (o3 - v3);\n\
                         float o4 = __shfl_xor_sync(0xffffffffu, v4, static_cast<int>(bit)); v4 = lower ? (v4 + o4) : (o4 - v4);\n\
                         float o5 = __shfl_xor_sync(0xffffffffu, v5, static_cast<int>(bit)); v5 = lower ? (v5 + o5) : (o5 - v5);\n\
                         float o6 = __shfl_xor_sync(0xffffffffu, v6, static_cast<int>(bit)); v6 = lower ? (v6 + o6) : (o6 - v6);\n\
                         float o7 = __shfl_xor_sync(0xffffffffu, v7, static_cast<int>(bit)); v7 = lower ? (v7 + o7) : (o7 - v7);\n\
                     }}\n\
                     v0 *= 0.0625f; v1 *= 0.0625f; v2 *= 0.0625f; v3 *= 0.0625f;\n\
                     v4 *= 0.0625f; v5 *= 0.0625f; v6 *= 0.0625f; v7 *= 0.0625f;\n\
                     const uint32_t sgn = ((v0 < 0.0f) ? 1u : 0u) | ((v1 < 0.0f) ? 2u : 0u) | ((v2 < 0.0f) ? 4u : 0u) | ((v3 < 0.0f) ? 8u : 0u)\n\
                         | ((v4 < 0.0f) ? 16u : 0u) | ((v5 < 0.0f) ? 32u : 0u) | ((v6 < 0.0f) ? 64u : 0u) | ((v7 < 0.0f) ? 128u : 0u);\n\
                     const float a0 = fabsf(v0), a1 = fabsf(v1), a2 = fabsf(v2), a3 = fabsf(v3);\n\
                     const float a4 = fabsf(v4), a5 = fabsf(v5), a6 = fabsf(v6), a7 = fabsf(v7);\n\
                     const uint32_t group_lanes = 1u << (group_shift - 3u);\n\
                     float g_ss = a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3 + a4 * a4 + a5 * a5 + a6 * a6 + a7 * a7;\n\
                     for (uint32_t off = 1u; off < group_lanes; off <<= 1u) g_ss += __shfl_xor_sync(0xffffffffu, g_ss, static_cast<int>(off));\n\
                     const float rms = fmaxf(sqrtf(g_ss / static_cast<float>(1u << group_shift)), 1e-8f);\n\
                     const float inv_rms = 1.0f / rms;\n\
                     const __half2 h01_t = __floats2half2_rn(a0 * inv_rms, a1 * inv_rms);\n\
                     const __half2 h23_t = __floats2half2_rn(a2 * inv_rms, a3 * inv_rms);\n\
                     const __half2 h45_t = __floats2half2_rn(a4 * inv_rms, a5 * inv_rms);\n\
                     const __half2 h67_t = __floats2half2_rn(a6 * inv_rms, a7 * inv_rms);\n\
                     const uint32_t my_h01 = *reinterpret_cast<const uint32_t*>(&h01_t);\n\
                     const uint32_t my_h23 = *reinterpret_cast<const uint32_t*>(&h23_t);\n\
                     const uint32_t my_h45 = *reinterpret_cast<const uint32_t*>(&h45_t);\n\
                     const uint32_t my_h67 = *reinterpret_cast<const uint32_t*>(&h67_t);\n\
                     const uint32_t gid = lane >> 2u;\n\
                     const uint32_t tig = lane & 3u;\n\
                     static constexpr float kInvGrid9[9] = {{1.0f / 0.82f, 1.0f / 0.88f, 1.0f / 0.93f, 1.0f / 0.97f, 1.0f, 1.0f / 1.03f, 1.0f / 1.07f, 1.0f / 1.13f, 1.0f / 1.20f}};\n\
                     float my_alpha[9];\n\
                     #pragma unroll\n\
                     for (int g = 0; g < 9; ++g) my_alpha[g] = kInvGrid9[g];\n\
                     const uint16_t* cb_u16 = reinterpret_cast<const uint16_t*>(cb_u8);\n\
                     const __half2* s_nhn2_h2 = reinterpret_cast<const __half2*>(s_nhn2);\n\
                     const uint32_t c16_u32 = 0x4C004C00u;\n\
                     const __half2 c16_h2 = *reinterpret_cast<const __half2*>(&c16_u32);\n\
                     uint32_t best_idx = 0u;\n\
                     __half best_sh = __float2half_rn(rms);\n\
                     float best_err = 3.402823466e38f;\n\
                     for (int cd = 0; cd < 2; ++cd) {{\n\
                         uint32_t my_idx[9];\n\
                         #pragma unroll\n\
                         for (int g = 0; g < 9; ++g) my_idx[g] = 0u;\n\
                         for (uint32_t half = 0u; half < 2u; ++half) {{\n\
                             const uint32_t src_r0 = (half << 4u) + gid;\n\
                             const uint32_t src_r1 = src_r0 + 8u;\n\
                             const uint32_t r0_p0 = __shfl_sync(0xffffffffu, my_h01, static_cast<int>(src_r0));\n\
                             const uint32_t r0_p1 = __shfl_sync(0xffffffffu, my_h23, static_cast<int>(src_r0));\n\
                             const uint32_t r0_p2 = __shfl_sync(0xffffffffu, my_h45, static_cast<int>(src_r0));\n\
                             const uint32_t r0_p3 = __shfl_sync(0xffffffffu, my_h67, static_cast<int>(src_r0));\n\
                             const uint32_t a_r0 = (tig == 0u) ? r0_p0 : ((tig == 1u) ? r0_p1 : ((tig == 2u) ? r0_p2 : r0_p3));\n\
                             const uint32_t r1_p0 = __shfl_sync(0xffffffffu, my_h01, static_cast<int>(src_r1));\n\
                             const uint32_t r1_p1 = __shfl_sync(0xffffffffu, my_h23, static_cast<int>(src_r1));\n\
                             const uint32_t r1_p2 = __shfl_sync(0xffffffffu, my_h45, static_cast<int>(src_r1));\n\
                             const uint32_t r1_p3 = __shfl_sync(0xffffffffu, my_h67, static_cast<int>(src_r1));\n\
                             const uint32_t a_r1 = (tig == 0u) ? r1_p0 : ((tig == 1u) ? r1_p1 : ((tig == 2u) ? r1_p2 : r1_p3));\n\
                             __half2 inv0_h2[9], inv1_h2[9];\n\
                             int32_t bk_r0[9], bk_r1[9];\n\
                             #pragma unroll\n\
                             for (int g = 0; g < 9; ++g) {{\n\
                                 inv0_h2[g] = __half2half2(__float2half_rn(__shfl_sync(0xffffffffu, my_alpha[g], static_cast<int>(src_r0))));\n\
                                 inv1_h2[g] = __half2half2(__float2half_rn(__shfl_sync(0xffffffffu, my_alpha[g], static_cast<int>(src_r1))));\n\
                                 bk_r0[g] = static_cast<int32_t>(0x80000000u);\n\
                                 bk_r1[g] = static_cast<int32_t>(0x80000000u);\n\
                             }}\n\
                             for (uint32_t k_base = 0u; k_base < {cb_k}u; k_base += 16u) {{\n\
                                 const uint32_t b0_raw = __byte_perm(static_cast<uint32_t>(__ldg(cb_u16 + (k_base + gid) * 4u + tig)), 0x00004C4Cu, 0x5140u);\n\
                                 const uint32_t b1_raw = __byte_perm(static_cast<uint32_t>(__ldg(cb_u16 + (k_base + 8u + gid) * 4u + tig)), 0x00004C4Cu, 0x5140u);\n\
                                 const __half2 b0_h2 = __hsub2(*reinterpret_cast<const __half2*>(&b0_raw), c16_h2);\n\
                                 const __half2 b1_h2 = __hsub2(*reinterpret_cast<const __half2*>(&b1_raw), c16_h2);\n\
                                 const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&b0_h2);\n\
                                 const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&b1_h2);\n\
                                 uint32_t d0_au, d1_au, d0_bu, d1_bu;\n\
                                 asm volatile(\"mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {{%0, %1}}, {{%2, %3}}, {{%4}}, {{%5, %6}};\" : \"=r\"(d0_au), \"=r\"(d1_au) : \"r\"(a_r0), \"r\"(a_r1), \"r\"(b0), \"r\"(0u), \"r\"(0u));\n\
                                 asm volatile(\"mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {{%0, %1}}, {{%2, %3}}, {{%4}}, {{%5, %6}};\" : \"=r\"(d0_bu), \"=r\"(d1_bu) : \"r\"(a_r0), \"r\"(a_r1), \"r\"(b1), \"r\"(0u), \"r\"(0u));\n\
                                 const __half2 d0_a = *reinterpret_cast<const __half2*>(&d0_au);\n\
                                 const __half2 d1_a = *reinterpret_cast<const __half2*>(&d1_au);\n\
                                 const __half2 d0_b = *reinterpret_cast<const __half2*>(&d0_bu);\n\
                                 const __half2 d1_b = *reinterpret_cast<const __half2*>(&d1_bu);\n\
                                 const __half2 nh01 = s_nhn2_h2[(k_base >> 1u) + tig];\n\
                                 const __half2 nh23 = s_nhn2_h2[((k_base + 8u) >> 1u) + tig];\n\
                                 const uint32_t i0_inv = (k_base + (tig << 1u)) ^ 0xffffu;\n\
                                 const uint32_t i1_inv = (k_base + (tig << 1u) + 1u) ^ 0xffffu;\n\
                                 const uint32_t i2_inv = (k_base + 8u + (tig << 1u)) ^ 0xffffu;\n\
                                 const uint32_t i3_inv = (k_base + 9u + (tig << 1u)) ^ 0xffffu;\n\
                                 #pragma unroll\n\
                                 for (int g = 0; g < 9; ++g) {{\n\
                                     const __half2 sc01 = __hfma2(inv0_h2[g], d0_a, nh01);\n\
                                     const __half2 sc23 = __hfma2(inv0_h2[g], d0_b, nh23);\n\
                                     const uint32_t sc01_u = *reinterpret_cast<const uint32_t*>(&sc01);\n\
                                     const uint32_t sc23_u = *reinterpret_cast<const uint32_t*>(&sc23);\n\
                                     bk_r0[g] = max(bk_r0[g], static_cast<int32_t>(__byte_perm(i0_inv, sc01_u, 0x5410u)));\n\
                                     bk_r0[g] = max(bk_r0[g], static_cast<int32_t>(__byte_perm(i1_inv, sc01_u, 0x7610u)));\n\
                                     bk_r0[g] = max(bk_r0[g], static_cast<int32_t>(__byte_perm(i2_inv, sc23_u, 0x5410u)));\n\
                                     bk_r0[g] = max(bk_r0[g], static_cast<int32_t>(__byte_perm(i3_inv, sc23_u, 0x7610u)));\n\
                                     const __half2 tc01 = __hfma2(inv1_h2[g], d1_a, nh01);\n\
                                     const __half2 tc23 = __hfma2(inv1_h2[g], d1_b, nh23);\n\
                                     const uint32_t tc01_u = *reinterpret_cast<const uint32_t*>(&tc01);\n\
                                     const uint32_t tc23_u = *reinterpret_cast<const uint32_t*>(&tc23);\n\
                                     bk_r1[g] = max(bk_r1[g], static_cast<int32_t>(__byte_perm(i0_inv, tc01_u, 0x5410u)));\n\
                                     bk_r1[g] = max(bk_r1[g], static_cast<int32_t>(__byte_perm(i1_inv, tc01_u, 0x7610u)));\n\
                                     bk_r1[g] = max(bk_r1[g], static_cast<int32_t>(__byte_perm(i2_inv, tc23_u, 0x5410u)));\n\
                                     bk_r1[g] = max(bk_r1[g], static_cast<int32_t>(__byte_perm(i3_inv, tc23_u, 0x7610u)));\n\
                                 }}\n\
                             }}\n\
                             const bool in_half = ((lane >> 4u) == half);\n\
                             const int src_gid_lane = static_cast<int>((lane & 7u) << 2u);\n\
                             #pragma unroll\n\
                             for (int g = 0; g < 9; ++g) {{\n\
                                 int32_t k0 = bk_r0[g];\n\
                                 int32_t k1 = bk_r1[g];\n\
                                 k0 = max(k0, __shfl_xor_sync(0xffffffffu, k0, 1));\n\
                                 k0 = max(k0, __shfl_xor_sync(0xffffffffu, k0, 2));\n\
                                 k1 = max(k1, __shfl_xor_sync(0xffffffffu, k1, 1));\n\
                                 k1 = max(k1, __shfl_xor_sync(0xffffffffu, k1, 2));\n\
                                 uint32_t ri0 = (static_cast<uint32_t>(k0) & 0xffffu) ^ 0xffffu;\n\
                                 uint32_t ri1 = (static_cast<uint32_t>(k1) & 0xffffu) ^ 0xffffu;\n\
                                 if (ri0 >= {cb_k}u) ri0 = 0u;\n\
                                 if (ri1 >= {cb_k}u) ri1 = 0u;\n\
                                 const uint32_t got0 = __shfl_sync(0xffffffffu, ri0, src_gid_lane);\n\
                                 const uint32_t got1 = __shfl_sync(0xffffffffu, ri1, src_gid_lane);\n\
                                 if (in_half) my_idx[g] = ((lane & 8u) == 0u) ? got0 : got1;\n\
                             }}\n\
                         }}\n\
                         #pragma unroll\n\
                         for (int g = 0; g < 9; ++g) {{\n\
                             const uint2 cv = __ldg(cb_u2 + my_idx[g]);\n\
                             const float q0 = static_cast<float>(cv.x & 0xffu), q1 = static_cast<float>((cv.x >> 8u) & 0xffu);\n\
                             const float q2 = static_cast<float>((cv.x >> 16u) & 0xffu), q3 = static_cast<float>(cv.x >> 24u);\n\
                             const float q4 = static_cast<float>(cv.y & 0xffu), q5 = static_cast<float>((cv.y >> 8u) & 0xffu);\n\
                             const float q6 = static_cast<float>((cv.y >> 16u) & 0xffu), q7 = static_cast<float>(cv.y >> 24u);\n\
                             float num = a0 * q0 + a1 * q1 + a2 * q2 + a3 * q3 + a4 * q4 + a5 * q5 + a6 * q6 + a7 * q7;\n\
                             float den = q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3 + q4 * q4 + q5 * q5 + q6 * q6 + q7 * q7;\n\
                             for (uint32_t off = 1u; off < group_lanes; off <<= 1u) {{\n\
                                 num += __shfl_xor_sync(0xffffffffu, num, static_cast<int>(off));\n\
                                 den += __shfl_xor_sync(0xffffffffu, den, static_cast<int>(off));\n\
                             }}\n\
                             const float opt_s = (den > 1e-12f) ? ((num / den) * 64.0f) : rms;\n\
                             const float s_new = __half2float(__float2half_rn(opt_s));\n\
                             if (cd == 0) {{\n\
                                 my_alpha[g] = (s_new > 1e-12f) ? fminf(rms / s_new, 256.0f) : 0.0f;\n\
                             }} else {{\n\
                                 const float s64 = s_new * 0.015625f;\n\
                                 const float d0 = a0 - q0 * s64, d1 = a1 - q1 * s64, d2 = a2 - q2 * s64, d3 = a3 - q3 * s64;\n\
                                 const float d4 = a4 - q4 * s64, d5 = a5 - q5 * s64, d6 = a6 - q6 * s64, d7 = a7 - q7 * s64;\n\
                                 float err = d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3 + d4 * d4 + d5 * d5 + d6 * d6 + d7 * d7;\n\
                                 for (uint32_t off = 1u; off < group_lanes; off <<= 1u) err += __shfl_xor_sync(0xffffffffu, err, static_cast<int>(off));\n\
                                 if (err < best_err) {{ best_err = err; best_sh = __float2half_rn(s_new); best_idx = my_idx[g]; }}\n\
                             }}\n\
                         }}\n\
                     }}\n\
{pack_code}\
                     if ((lane & (group_lanes - 1u)) == 0u) {{\n\
                         scales_out[static_cast<uint64_t>(row) * static_cast<uint64_t>(k >> group_shift) + (c0 >> group_shift)] = best_sh;\n\
                     }}\n\
                 }}"
            );
            [1, 1, 1]
        }
        UtilityOp::QuantNvfp4ToAbsvq8d16 => {
            let _ = writeln!(
                out,
                "\n// Composable Utility IR (GPU NVFP4 -> AbsVQ-8D-16 quantizer: H_256 FWHT + SMEM + 9-grid batched GRID=9, CD=2)\n\
                 extern \"C\" __global__ {attrs} void {sym}(\n\
                     {sig}\n\
                 ) {{\n\
                     __shared__ float s_cb[16][8];\n\
                     __shared__ float s_hn2[16];\n\
                     const uint32_t tid = threadIdx.x;\n\
                     if (tid < 16u) {{\n\
                         const uint2 cv = *reinterpret_cast<const uint2*>(cb_u8 + tid * 8u);\n\
                         const float c0 = static_cast<float>(cv.x & 0xffu);\n\
                         const float c1 = static_cast<float>((cv.x >> 8u) & 0xffu);\n\
                         const float c2 = static_cast<float>((cv.x >> 16u) & 0xffu);\n\
                         const float c3 = static_cast<float>(cv.x >> 24u);\n\
                         const float c4 = static_cast<float>(cv.y & 0xffu);\n\
                         const float c5 = static_cast<float>((cv.y >> 8u) & 0xffu);\n\
                         const float c6 = static_cast<float>((cv.y >> 16u) & 0xffu);\n\
                         const float c7 = static_cast<float>(cv.y >> 24u);\n\
                         s_cb[tid][0] = c0; s_cb[tid][1] = c1; s_cb[tid][2] = c2; s_cb[tid][3] = c3;\n\
                         s_cb[tid][4] = c4; s_cb[tid][5] = c5; s_cb[tid][6] = c6; s_cb[tid][7] = c7;\n\
                         s_hn2[tid] = 0.5f * (c0 * c0 + c1 * c1 + c2 * c2 + c3 * c3 + c4 * c4 + c5 * c5 + c6 * c6 + c7 * c7);\n\
                     }}\n\
                     __syncthreads();\n\
                     const uint32_t warp_id = tid >> 5u;\n\
                     const uint32_t lane = tid & 31u;\n\
                     const uint32_t n_chunks_row = k >> 8u;\n\
                     const uint64_t total_chunks = static_cast<uint64_t>(rows) * static_cast<uint64_t>(n_chunks_row);\n\
                     const uint64_t chunk_id = static_cast<uint64_t>(blockIdx.x) * 4ull + warp_id;\n\
                     if (chunk_id >= total_chunks || n_chunks_row == 0u) return;\n\
                     const uint32_t row = static_cast<uint32_t>(chunk_id / n_chunks_row);\n\
                     const uint32_t ch = static_cast<uint32_t>(chunk_id % n_chunks_row);\n\
                     const uint32_t exp_idx = (rows_per_expert > 0u) ? (row / rows_per_expert) : 0u;\n\
                     const float gs2 = gs2_per_expert[exp_idx];\n\
                     const uint32_t c0 = (ch << 8u) + (lane << 3u);\n\
                     const uint32_t b16 = c0 >> 4u;\n\
                     const float nv_sc = siphon_dsl::e4m3_to_f32(w_s[static_cast<uint64_t>(row) * static_cast<uint64_t>(k >> 4u) + b16]) * gs2;\n\
                     const uint32_t q4 = *reinterpret_cast<const uint32_t*>(w_q + static_cast<uint64_t>(row) * static_cast<uint64_t>(k >> 1u) + (c0 >> 1u));\n\
                     const float2 p0 = siphon_dsl::e2m1x2_to_float2(q4 & 0xffu);\n\
                     const float2 p1 = siphon_dsl::e2m1x2_to_float2((q4 >> 8u) & 0xffu);\n\
                     const float2 p2 = siphon_dsl::e2m1x2_to_float2((q4 >> 16u) & 0xffu);\n\
                     const float2 p3 = siphon_dsl::e2m1x2_to_float2(q4 >> 24u);\n\
                     float v0 = p0.x * nv_sc, v1 = p0.y * nv_sc, v2 = p1.x * nv_sc, v3 = p1.y * nv_sc;\n\
                     float v4 = p2.x * nv_sc, v5 = p2.y * nv_sc, v6 = p3.x * nv_sc, v7 = p3.y * nv_sc;\n\
                     {{ float t; t = v0 - v1; v0 = v0 + v1; v1 = t; t = v2 - v3; v2 = v2 + v3; v3 = t; t = v4 - v5; v4 = v4 + v5; v5 = t; t = v6 - v7; v6 = v6 + v7; v7 = t; }}\n\
                     {{ float a0 = v0, a1 = v1, b0 = v2, b1 = v3; v0 = a0 + b0; v1 = a1 + b1; v2 = a0 - b0; v3 = a1 - b1; }}\n\
                     {{ float a0 = v4, a1 = v5, b0 = v6, b1 = v7; v4 = a0 + b0; v5 = a1 + b1; v6 = a0 - b0; v7 = a1 - b1; }}\n\
                     {{ float t; t = v0 - v4; v0 = v0 + v4; v4 = t; t = v1 - v5; v1 = v1 + v5; v5 = t; t = v2 - v6; v2 = v2 + v6; v6 = t; t = v3 - v7; v3 = v3 + v7; v7 = t; }}\n\
                     #pragma unroll\n\
                     for (uint32_t bit = 1u; bit <= 16u; bit <<= 1u) {{\n\
                         const bool lower = ((lane & bit) == 0u);\n\
                         float o0 = __shfl_xor_sync(0xffffffffu, v0, static_cast<int>(bit)); v0 = lower ? (v0 + o0) : (o0 - v0);\n\
                         float o1 = __shfl_xor_sync(0xffffffffu, v1, static_cast<int>(bit)); v1 = lower ? (v1 + o1) : (o1 - v1);\n\
                         float o2 = __shfl_xor_sync(0xffffffffu, v2, static_cast<int>(bit)); v2 = lower ? (v2 + o2) : (o2 - v2);\n\
                         float o3 = __shfl_xor_sync(0xffffffffu, v3, static_cast<int>(bit)); v3 = lower ? (v3 + o3) : (o3 - v3);\n\
                         float o4 = __shfl_xor_sync(0xffffffffu, v4, static_cast<int>(bit)); v4 = lower ? (v4 + o4) : (o4 - v4);\n\
                         float o5 = __shfl_xor_sync(0xffffffffu, v5, static_cast<int>(bit)); v5 = lower ? (v5 + o5) : (o5 - v5);\n\
                         float o6 = __shfl_xor_sync(0xffffffffu, v6, static_cast<int>(bit)); v6 = lower ? (v6 + o6) : (o6 - v6);\n\
                         float o7 = __shfl_xor_sync(0xffffffffu, v7, static_cast<int>(bit)); v7 = lower ? (v7 + o7) : (o7 - v7);\n\
                     }}\n\
                     v0 *= 0.0625f; v1 *= 0.0625f; v2 *= 0.0625f; v3 *= 0.0625f;\n\
                     v4 *= 0.0625f; v5 *= 0.0625f; v6 *= 0.0625f; v7 *= 0.0625f;\n\
                     const uint32_t sgn = ((v0 < 0.0f) ? 1u : 0u) | ((v1 < 0.0f) ? 2u : 0u) | ((v2 < 0.0f) ? 4u : 0u) | ((v3 < 0.0f) ? 8u : 0u)\n\
                         | ((v4 < 0.0f) ? 16u : 0u) | ((v5 < 0.0f) ? 32u : 0u) | ((v6 < 0.0f) ? 64u : 0u) | ((v7 < 0.0f) ? 128u : 0u);\n\
                     const float a0 = fabsf(v0), a1 = fabsf(v1), a2 = fabsf(v2), a3 = fabsf(v3);\n\
                     const float a4 = fabsf(v4), a5 = fabsf(v5), a6 = fabsf(v6), a7 = fabsf(v7);\n\
                     const uint32_t group_lanes = 1u << (group_shift - 3u);\n\
                     float g_ss = a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3 + a4 * a4 + a5 * a5 + a6 * a6 + a7 * a7;\n\
                     for (uint32_t off = 1u; off < group_lanes; off <<= 1u) g_ss += __shfl_xor_sync(0xffffffffu, g_ss, static_cast<int>(off));\n\
                     const float rms = fmaxf(sqrtf(g_ss / static_cast<float>(1u << group_shift)), 1e-8f);\n\
                     static constexpr float kGrid9[9] = {{0.82f, 0.88f, 0.93f, 0.97f, 1.00f, 1.03f, 1.07f, 1.13f, 1.20f}};\n\
                     float dots[16];\n\
                     #pragma unroll\n\
                     for (uint32_t idx = 0u; idx < 16u; ++idx) {{\n\
                         dots[idx] = fmaf(a7, s_cb[idx][7], fmaf(a6, s_cb[idx][6], fmaf(a5, s_cb[idx][5], fmaf(a4, s_cb[idx][4], fmaf(a3, s_cb[idx][3], fmaf(a2, s_cb[idx][2], fmaf(a1, s_cb[idx][1], a0 * s_cb[idx][0])))))));\n\
                     }}\n\
                     uint32_t best_idx = 0u;\n\
                     __half best_sh = __float2half_rn(rms);\n\
                     float best_err = 3.402823466e38f;\n\
                     for (int gi = 0; gi < 9; ++gi) {{\n\
                         float s = rms * kGrid9[gi];\n\
                         uint32_t ci = 0u;\n\
                         for (int cd = 0; cd < 2; ++cd) {{\n\
                             const float inv_s64 = (s > 1e-12f) ? (64.0f / s) : 0.0f;\n\
                             float bs = -3.402823466e38f;\n\
                             uint32_t bi = 0u;\n\
                             #pragma unroll\n\
                             for (uint32_t idx = 0u; idx < 16u; ++idx) {{\n\
                                 const float sc = fmaf(inv_s64, dots[idx], -s_hn2[idx]);\n\
                                 if (sc > bs) {{ bs = sc; bi = idx; }}\n\
                             }}\n\
                             ci = bi;\n\
                             const float q0 = s_cb[ci][0], q1 = s_cb[ci][1], q2 = s_cb[ci][2], q3 = s_cb[ci][3];\n\
                             const float q4 = s_cb[ci][4], q5 = s_cb[ci][5], q6 = s_cb[ci][6], q7 = s_cb[ci][7];\n\
                             float num = a0 * q0 + a1 * q1 + a2 * q2 + a3 * q3 + a4 * q4 + a5 * q5 + a6 * q6 + a7 * q7;\n\
                             float den = q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3 + q4 * q4 + q5 * q5 + q6 * q6 + q7 * q7;\n\
                             for (uint32_t off = 1u; off < group_lanes; off <<= 1u) {{\n\
                                 num += __shfl_xor_sync(0xffffffffu, num, static_cast<int>(off));\n\
                                 den += __shfl_xor_sync(0xffffffffu, den, static_cast<int>(off));\n\
                             }}\n\
                             const float opt_s = (den > 1e-12f) ? ((num / den) * 64.0f) : rms;\n\
                             s = __half2float(__float2half_rn(opt_s));\n\
                         }}\n\
                         const float s64 = s * 0.015625f;\n\
                         const float d0 = a0 - s_cb[ci][0] * s64, d1 = a1 - s_cb[ci][1] * s64;\n\
                         const float d2 = a2 - s_cb[ci][2] * s64, d3 = a3 - s_cb[ci][3] * s64;\n\
                         const float d4 = a4 - s_cb[ci][4] * s64, d5 = a5 - s_cb[ci][5] * s64;\n\
                         const float d6 = a6 - s_cb[ci][6] * s64, d7 = a7 - s_cb[ci][7] * s64;\n\
                         float err = d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3 + d4 * d4 + d5 * d5 + d6 * d6 + d7 * d7;\n\
                         for (uint32_t off = 1u; off < group_lanes; off <<= 1u) err += __shfl_xor_sync(0xffffffffu, err, static_cast<int>(off));\n\
                         if (err < best_err) {{ best_err = err; best_sh = __float2half_rn(s); best_idx = ci; }}\n\
                     }}\n\
                     const uint32_t partner_b = __shfl_xor_sync(0xffffffffu, best_idx, 1);\n\
                     uint8_t* dst_ch = codes_out + chunk_id * 48ull;\n\
                     if ((lane & 1u) == 0u) {{\n\
                         dst_ch[lane >> 1u] = static_cast<uint8_t>((best_idx & 0x0fu) | ((partner_b & 0x0fu) << 4u));\n\
                     }}\n\
                     dst_ch[16u + lane] = static_cast<uint8_t>(sgn);\n\
                     if ((lane & (group_lanes - 1u)) == 0u) {{\n\
                         scales_out[static_cast<uint64_t>(row) * static_cast<uint64_t>(k >> group_shift) + (c0 >> group_shift)] = best_sh;\n\
                     }}\n\
                 }}"
            );
            [1, 1, 1]
        }
    }
}
