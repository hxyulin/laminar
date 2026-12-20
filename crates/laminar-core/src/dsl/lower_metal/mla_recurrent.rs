//! MLA decode, GDN/SSM recurrence, causal Conv1D, and RoPE/QK-norm KV-write Metal MSL codegen.

use std::fmt::Write as _;

use crate::dsl::{
    epilogue::EpilogueContext, epilogue::EpilogueRequirements, epilogue::emit_metal_epilogue,
    spec::KernelProgram, spec::QuantEncoding,
};

use super::{
    attention::{emit_msl_kv_vec_decode, emit_msl_kv_vec_load},
    msl_load_fn, msl_store_expr,
};

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Passes unpacked KernelBody::MlaDecode fields directly for MSL codegen."
)]
pub(super) fn emit_mla_decode(
    out: &mut String,
    sym: &str,
    kv_lora_rank: usize,
    qk_rope_head_dim: usize,
    v_head_dim: usize,
    num_q_heads: usize,
    kv_enc: QuantEncoding,
    split_kv: usize,
    program: &KernelProgram,
    req: EpilogueRequirements,
) -> [u32; 3] {
    let kv_ty = kv_enc.metal_storage_type();
    let kv_load = msl_load_fn(kv_enc);
    let threads = program.schedule.block_threads;
    let threads_usize = threads as usize;
    let num_warps = (threads_usize / 32).max(1);
    let elems_r = kv_lora_rank / 32;
    let elems_pe = qk_rope_head_dim / 32;
    let elem_bytes = match kv_enc {
        QuantEncoding::Fp8E4m3 | QuantEncoding::Mxfp8 => 1usize,
        QuantEncoding::Bf16 | QuantEncoding::F16 => 2usize,
        QuantEncoding::F32 => 4usize,
        _ => 0usize,
    };
    let fast_shape = kv_lora_rank.is_multiple_of(256)
        && qk_rope_head_dim.is_multiple_of(32)
        && matches!(elems_r, 8 | 16)
        && matches!(elems_pe, 2 | 4)
        && threads_usize >= 128
        && threads_usize.is_multiple_of(32)
        && elem_bytes > 0;
    let q_group = if fast_shape {
        // 1 Q head per simdgroup (q_group == num_warps) keeps RF at ~36 regs/thread -> 0 spills & max occupancy.
        if num_q_heads.is_multiple_of(num_warps) {
            num_warps
        } else {
            [4usize, 2]
                .into_iter()
                .find(|&g| num_q_heads.is_multiple_of(g) && g <= num_warps)
                .unwrap_or(1)
        }
    } else {
        1
    };
    let use_fast_grouped = fast_shape && q_group > 1 && q_group == num_warps;

    let use_flash_mla = kv_lora_rank == 512
        && qk_rope_head_dim == 64
        && num_q_heads.is_multiple_of(8)
        && threads_usize == 128
        && matches!(
            kv_enc,
            QuantEncoding::Fp8E4m3
                | QuantEncoding::Mxfp8
                | QuantEncoding::Bf16
                | QuantEncoding::F16
                | QuantEncoding::F32
        );

    let _ = writeln!(
        out,
        "struct {sym}_params {{\n\
             uint seq_len;\n\
             float inv_sqrt_d;\n\
         }};\n\
         \n\
         kernel void {sym}(\n\
             device const bfloat* q_nope [[buffer(0)]],\n\
             device const bfloat* q_pe [[buffer(1)]],\n\
             device const {kv_ty}* c_kv [[buffer(2)]],\n\
             device const {kv_ty}* k_pe [[buffer(3)]],\n\
             device const float* kv_scales [[buffer(4)]],\n\
             device float* out_partial [[buffer(5)]],\n\
             device float* lse_partial [[buffer(6)]],\n\
             constant {sym}_params& p [[buffer(7)]],\n\
             uint3 tgid [[threadgroup_position_in_grid]],\n\
             uint3 grid_dims [[threadgroups_per_grid]],\n\
             uint tid [[thread_index_in_threadgroup]],\n\
             uint lane [[thread_index_in_simdgroup]]\n\
         ) {{\n\
             constexpr uint kKvLoraRank = {kv_lora_rank}u;\n\
             constexpr uint kQkRopeDim = {qk_rope_head_dim}u;\n\
             constexpr uint kVHeadDim = {v_head_dim}u;\n\
             constexpr uint kNumQHeads = {num_q_heads}u;\n\
             constexpr uint kSplitKv = {split_kv}u;\n\
             (void)kVHeadDim;\n\
             uint num_splits = (grid_dims.z > 0u) ? grid_dims.z : kSplitKv;\n\
             uint split_id = tgid.z;\n\
             uint warp_id = tid >> 5;\n\
             (void)warp_id;"
    );

    if use_flash_mla {
        // Zero-reload, register-resident FlashMLA using Apple GPU Matrix Units
        // (simdgroup_half8x8 -> simdgroup_float8x8):
        // - Br = 8 Q heads, Bc = 16 KV tokens, 4 warps (128 threads), 21.4 KB SMEM (< 32 KB).
        // - Q_nope [8, 512], Q_pe [8, 64], and O [8, 512] stay resident in unrolled scalar
        //   simdgroup matrix registers (zero spills; each warp owns 128 cols of R and 16 of PE).
        // - c_kv [16, 512] is loaded ONCE per tile via coalesced uint4 loads into c_smem and
        //   reused for both Q@K^T (2x mq reuse across Bc=16) and P@V with lazy O-rescaling.
        let c_load_loop = match kv_enc {
            QuantEncoding::Fp8E4m3 | QuantEncoding::Mxfp8 => {
                "for (uint i = tid; i < 512u; i += 128u) {\n\
                     uint c = i >> 5;\n\
                     uint d16 = (i & 31u) << 4;\n\
                     if (c < tlen) {\n\
                         uint4 raw = *((device const uint4*)(c_kv + size_t(t0 + c) * 512u + d16));\n\
                         c_smem4[(i << 2) + 0u] = half4(decode_e4m3x4_f4(raw.x));\n\
                         c_smem4[(i << 2) + 1u] = half4(decode_e4m3x4_f4(raw.y));\n\
                         c_smem4[(i << 2) + 2u] = half4(decode_e4m3x4_f4(raw.z));\n\
                         c_smem4[(i << 2) + 3u] = half4(decode_e4m3x4_f4(raw.w));\n\
                     } else {\n\
                         c_smem4[(i << 2) + 0u] = half4(0.0h);\n\
                         c_smem4[(i << 2) + 1u] = half4(0.0h);\n\
                         c_smem4[(i << 2) + 2u] = half4(0.0h);\n\
                         c_smem4[(i << 2) + 3u] = half4(0.0h);\n\
                     }\n\
                 }"
                    .to_owned()
            }
            QuantEncoding::Bf16 => {
                "for (uint i = tid; i < 2048u; i += 128u) {\n\
                     uint c = i >> 7;\n\
                     uint d4 = (i & 127u) << 2;\n\
                     c_smem4[i] = (c < tlen) ? half4(bf16x4_to_f4(*((device const uint2*)(c_kv + size_t(t0 + c) * 512u + d4)))) : half4(0.0h);\n\
                 }"
                    .to_owned()
            }
            QuantEncoding::F16 => {
                "for (uint i = tid; i < 2048u; i += 128u) {\n\
                     uint c = i >> 7;\n\
                     uint d4 = (i & 127u) << 2;\n\
                     c_smem4[i] = (c < tlen) ? *((device const half4*)(c_kv + size_t(t0 + c) * 512u + d4)) : half4(0.0h);\n\
                 }"
                    .to_owned()
            }
            _ => {
                "for (uint i = tid; i < 2048u; i += 128u) {\n\
                     uint c = i >> 7;\n\
                     uint d4 = (i & 127u) << 2;\n\
                     c_smem4[i] = (c < tlen) ? half4(*((device const float4*)(c_kv + size_t(t0 + c) * 512u + d4))) : half4(0.0h);\n\
                 }"
                    .to_owned()
            }
        };
        let pe_load_expr = match kv_enc {
            QuantEncoding::Fp8E4m3 | QuantEncoding::Mxfp8 => {
                "half4(decode_e4m3x4_f4(*((device const uint*)(k_pe + size_t(t0 + c) * 64u + d4))))"
            }
            QuantEncoding::Bf16 => {
                "half4(bf16x4_to_f4(*((device const uint2*)(k_pe + size_t(t0 + c) * 64u + d4))))"
            }
            QuantEncoding::F16 => "*((device const half4*)(k_pe + size_t(t0 + c) * 64u + d4))",
            _ => "half4(*((device const float4*)(k_pe + size_t(t0 + c) * 64u + d4)))",
        };
        let _ = writeln!(
            out,
            "    uint q_head_base = tgid.x * 8u;\n\
             if (q_head_base >= kNumQHeads) return;\n\
             threadgroup half c_smem[16u * 512u];\n\
             threadgroup half pe_smem[16u * 64u];\n\
             threadgroup float s_part[4u * 128u];\n\
             threadgroup half p_smem[128u];\n\
             threadgroup float o_scratch[4u * 64u];\n\
             threadgroup float m_smem[8u];\n\
             threadgroup float l_smem[8u];\n\
             threadgroup float alpha_smem[8u];\n\
             threadgroup float sc_smem[16u];\n\
             threadgroup half4* c_smem4 = (threadgroup half4*)c_smem;\n\
             threadgroup half4* pe_smem4 = (threadgroup half4*)pe_smem;\n\
             // Stage Q_nope [8, 512] and Q_pe [8, 64] through c_smem/pe_smem into registers.\n\
             for (uint i = tid; i < 1024u; i += 128u) {{\n\
                 uint r = i >> 7;\n\
                 uint d4 = (i & 127u) << 2;\n\
                 uint2 raw = *((device const uint2*)(q_nope + size_t(q_head_base + r) * 512u + d4));\n\
                 c_smem4[i] = half4(bf16x4_to_f4(raw));\n\
             }}\n\
             {{\n\
                 uint r = tid >> 4;\n\
                 uint d4 = (tid & 15u) << 2;\n\
                 uint2 raw = *((device const uint2*)(q_pe + size_t(q_head_base + r) * 64u + d4));\n\
                 pe_smem4[tid] = half4(bf16x4_to_f4(raw));\n\
             }}\n\
             if (tid < 8u) {{ m_smem[tid] = -1.0e30f; l_smem[tid] = 0.0f; alpha_smem[tid] = 1.0f; }}\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             uint c_off = warp_id * 128u;\n\
             uint pe_off = warp_id * 16u;"
        );
        // Declare scalar (non-array) simdgroup matrix registers so Apple AGX never spills them.
        for k in 0..16usize {
            let off = k * 8;
            let _ = writeln!(
                out,
                "    simdgroup_half8x8 mq_{k};\n\
                 simdgroup_load(mq_{k}, c_smem + c_off + {off}u, 512u);\n\
                 simdgroup_float8x8 acc_{k} = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);"
            );
        }
        let _ = writeln!(
            out,
            "    simdgroup_half8x8 mq_pe_0, mq_pe_1;\n\
             simdgroup_load(mq_pe_0, pe_smem + pe_off, 64u);\n\
             simdgroup_load(mq_pe_1, pe_smem + pe_off + 8u, 64u);\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             uint tok_begin = (p.seq_len * split_id) / num_splits;\n\
             uint tok_end = (p.seq_len * (split_id + 1u)) / num_splits;\n\
             threadgroup float* w_scratch = o_scratch + warp_id * 64u;\n\
             for (uint t0 = tok_begin; t0 < tok_end; t0 += 16u) {{\n\
                 uint tlen = min(16u, tok_end - t0);\n\
                 if (tid < 16u) sc_smem[tid] = (tid < tlen) ? kv_scales[t0 + tid] : 0.0f;\n\
                 {c_load_loop}\n\
                 for (uint i = tid; i < 256u; i += 128u) {{\n\
                     uint c = i >> 4;\n\
                     uint d4 = (i & 15u) << 2;\n\
                     pe_smem4[i] = (c < tlen) ? ({pe_load_expr}) : half4(0.0h);\n\
                 }}\n\
                 threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                 // Phase 1: Partial S_w [8, 16] = Q_w @ C_w^T + Q_pe_w @ K_pe_w^T (2x mq reuse).\n\
                 simdgroup_float8x8 s_acc_0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n\
                 simdgroup_float8x8 s_acc_1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n\
                 simdgroup_half8x8 mc_tmp;"
        );
        for k in 0..16usize {
            let off = k * 8;
            let _ = writeln!(
                out,
                "        simdgroup_load(mc_tmp, c_smem + c_off + {off}u, 512u, ulong2(0), true);\n\
                 simdgroup_multiply_accumulate(s_acc_0, mq_{k}, mc_tmp, s_acc_0);\n\
                 simdgroup_load(mc_tmp, c_smem + 8u * 512u + c_off + {off}u, 512u, ulong2(0), true);\n\
                 simdgroup_multiply_accumulate(s_acc_1, mq_{k}, mc_tmp, s_acc_1);"
            );
        }
        let _ = writeln!(
            out,
            "        simdgroup_load(mc_tmp, pe_smem + pe_off, 64u, ulong2(0), true);\n\
                 simdgroup_multiply_accumulate(s_acc_0, mq_pe_0, mc_tmp, s_acc_0);\n\
                 simdgroup_load(mc_tmp, pe_smem + 8u * 64u + pe_off, 64u, ulong2(0), true);\n\
                 simdgroup_multiply_accumulate(s_acc_1, mq_pe_0, mc_tmp, s_acc_1);\n\
                 simdgroup_load(mc_tmp, pe_smem + pe_off + 8u, 64u, ulong2(0), true);\n\
                 simdgroup_multiply_accumulate(s_acc_0, mq_pe_1, mc_tmp, s_acc_0);\n\
                 simdgroup_load(mc_tmp, pe_smem + 8u * 64u + pe_off + 8u, 64u, ulong2(0), true);\n\
                 simdgroup_multiply_accumulate(s_acc_1, mq_pe_1, mc_tmp, s_acc_1);\n\
                 simdgroup_store(s_acc_0, s_part + warp_id * 128u, 16u);\n\
                 simdgroup_store(s_acc_1, s_part + warp_id * 128u + 8u, 16u);\n\
                 threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                 // Phase 2: Reduce 4 warps' S_part + online softmax over Bc=16 tokens.\n\
                 for (uint r = warp_id; r < 8u; r += 4u) {{\n\
                     bool valid = lane < tlen;\n\
                     float sc_l = (lane < 16u) ? sc_smem[lane] : 0.0f;\n\
                     float s_tot = valid ? (s_part[r * 16u + lane]\n\
                                          + s_part[128u + r * 16u + lane]\n\
                                          + s_part[256u + r * 16u + lane]\n\
                                          + s_part[384u + r * 16u + lane]) : 0.0f;\n\
                     float qk = valid ? (s_tot * sc_l * p.inv_sqrt_d) : -1.0e30f;\n\
                     float m_tile = simd_max(qk);\n\
                     float m_old = m_smem[r];\n\
                     float l_old = l_smem[r];\n\
                     float m_new = max(m_old, m_tile);\n\
                     float alpha = (l_old > 0.0f) ? exp(m_old - m_new) : 0.0f;\n\
                     float pv = valid ? exp(qk - m_new) : 0.0f;\n\
                     float l_new = l_old * alpha + simd_sum(pv);\n\
                     if (lane < 16u) {{\n\
                         p_smem[r * 16u + lane] = half(pv * sc_l);\n\
                     }}\n\
                     if (lane == 0u) {{\n\
                         m_smem[r] = m_new;\n\
                         l_smem[r] = l_new;\n\
                         alpha_smem[r] = alpha;\n\
                     }}\n\
                 }}\n\
                 threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                 // Phase 3: Lazy O-rescale + O += P_scaled [8, 16] @ C_kv [16, 128].\n\
                 bool need_rescale = (t0 > tok_begin) && (\n\
                     alpha_smem[0] < 0.999999f || alpha_smem[1] < 0.999999f ||\n\
                     alpha_smem[2] < 0.999999f || alpha_smem[3] < 0.999999f ||\n\
                     alpha_smem[4] < 0.999999f || alpha_smem[5] < 0.999999f ||\n\
                     alpha_smem[6] < 0.999999f || alpha_smem[7] < 0.999999f);\n\
                 if (need_rescale) {{\n\
                     uint r0 = lane >> 3;\n\
                     uint c0 = lane & 7u;\n\
                     float a0 = alpha_smem[r0];\n\
                     float a1 = alpha_smem[r0 + 4u];"
        );
        for k in 0..16usize {
            let _ = writeln!(
                out,
                "            simdgroup_store(acc_{k}, w_scratch, 8u);\n\
                 simdgroup_barrier(mem_flags::mem_threadgroup);\n\
                 w_scratch[r0 * 8u + c0] *= a0;\n\
                 w_scratch[(r0 + 4u) * 8u + c0] *= a1;\n\
                 simdgroup_barrier(mem_flags::mem_threadgroup);\n\
                 simdgroup_load(acc_{k}, w_scratch, 8u);"
            );
        }
        let _ = writeln!(
            out,
            "        }}\n\
                 simdgroup_half8x8 mp_0, mp_1;\n\
                 simdgroup_load(mp_0, p_smem, 16u);\n\
                 simdgroup_load(mp_1, p_smem + 8u, 16u);"
        );
        for k in 0..16usize {
            let off = k * 8;
            let _ = writeln!(
                out,
                "        simdgroup_load(mc_tmp, c_smem + c_off + {off}u, 512u);\n\
                 simdgroup_multiply_accumulate(acc_{k}, mp_0, mc_tmp, acc_{k});\n\
                 simdgroup_load(mc_tmp, c_smem + 8u * 512u + c_off + {off}u, 512u);\n\
                 simdgroup_multiply_accumulate(acc_{k}, mp_1, mc_tmp, acc_{k});"
            );
        }
        let _ = writeln!(
            out,
            "        threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             }}"
        );
        // Final writeback from unrolled scalar acc_0..15 through warp-private o_scratch.
        let epilogue_ctx = EpilogueContext {
            acc: "val",
            gate: "val",
            outer_scale: "1.0f",
            residual_expr: "0.0f",
            bias_expr: "0.0f",
            scatter_weight: "1.0f",
            out_buf: "out_partial",
            out_scale_buf: "nullptr",
            out_idx: "out_idx",
            default_out_enc: req.quantize_out.unwrap_or(QuantEncoding::F32),
            indent: "            ",
        };
        let epilogue_src = emit_metal_epilogue(&program.epilogue, &epilogue_ctx);
        for k in 0..16usize {
            let off = k * 8;
            let _ = writeln!(
                out,
                "    {{\n\
                 simdgroup_store(acc_{k}, w_scratch, 8u);\n\
                 simdgroup_barrier(mem_flags::mem_threadgroup);\n\
                 for (uint e = 0u; e < 2u; ++e) {{\n\
                     uint idx = lane + e * 32u;\n\
                     uint r = idx >> 3;\n\
                     uint c = idx & 7u;\n\
                     uint q_head = q_head_base + r;\n\
                     uint d = c_off + {off}u + c;\n\
                     float l_r = l_smem[r];\n\
                     float val = (l_r > 0.0f) ? (w_scratch[idx] / l_r) : 0.0f;\n\
                     uint out_idx = (split_id * kNumQHeads + q_head) * kKvLoraRank + d;"
            );
            out.push_str(&epilogue_src);
            let _ = writeln!(
                out,
                "        }}\n\
                 simdgroup_barrier(mem_flags::mem_threadgroup);\n\
                 }}"
            );
        }
        let _ = writeln!(
            out,
            "    if (tid < 8u) {{\n\
                 uint q_head = q_head_base + tid;\n\
                 lse_partial[split_id * kNumQHeads + q_head] = m_smem[tid] + log(max(l_smem[tid], 1.0e-30f));\n\
             }}\n\
             }}"
        );
        return [(num_q_heads / 8) as u32, 1, split_kv as u32];
    }

    if use_fast_grouped {
        // Zero-spill, zero-SMEM, barrier-free, branchless-ALU MLA decode:
        // - 1 Q head per simdgroup (kQPerWarp = 1), scalar half4 q_h0..3 & float4 o0..3 (NO indexable local arrays!).
        // - Direct coalesced uint4 loads of c_kv + vectorized loads of k_pe shared in core L1 across warps.
        let vec4_per_lane = elems_r / 4;
        let c_load = emit_msl_kv_vec_load(
            "_cv_raw",
            &format!("c_kv + size_t(t) * kKvLoraRank + size_t(lane * {elems_r}u)"),
            kv_enc,
            elems_r,
        );
        let pe_load = emit_msl_kv_vec_load(
            "_pe_raw",
            &format!("k_pe + size_t(t) * kQkRopeDim + size_t(lane * {elems_pe}u)"),
            kv_enc,
            elems_pe,
        );
        let pe_decode = emit_msl_kv_vec_decode("_pe_raw", "_pef", kv_enc, elems_pe);
        let rope_q_load = emit_msl_kv_vec_load(
            "_qp_raw",
            &format!("q_pe + size_t(q_head) * kQkRopeDim + size_t(lane * {elems_pe}u)"),
            QuantEncoding::Bf16,
            elems_pe,
        );
        let rope_q_decode =
            emit_msl_kv_vec_decode("_qp_raw", "q_pe_reg", QuantEncoding::Bf16, elems_pe);
        let latent_q_load = emit_msl_kv_vec_load(
            "_qn_raw",
            &format!("q_nope + size_t(q_head) * kKvLoraRank + size_t(lane * {elems_r}u)"),
            QuantEncoding::Bf16,
            elems_r,
        );
        let latent_q_decode =
            emit_msl_kv_vec_decode("_qn_raw", "_qnf", QuantEncoding::Bf16, elems_r);

        // Emit direct scalar float4 decode for c_kv (avoiding float _cf[16] stack array!).
        let c_to_vec4 = match (kv_enc, vec4_per_lane) {
            (QuantEncoding::Fp8E4m3 | QuantEncoding::Mxfp8, 4) => {
                "float4 cv_0 = decode_e4m3x4_f4(_cv_raw.x);\n\
                 float4 cv_1 = decode_e4m3x4_f4(_cv_raw.y);\n\
                 float4 cv_2 = decode_e4m3x4_f4(_cv_raw.z);\n\
                 float4 cv_3 = decode_e4m3x4_f4(_cv_raw.w);"
                    .to_owned()
            }
            (QuantEncoding::Fp8E4m3 | QuantEncoding::Mxfp8, 2) => {
                "float4 cv_0 = decode_e4m3x4_f4(_cv_raw.x);\n\
                 float4 cv_1 = decode_e4m3x4_f4(_cv_raw.y);"
                    .to_owned()
            }
            (QuantEncoding::Bf16, 4) => {
                "float4 cv_0 = bf16x4_to_f4(uint2(_cv_raw_0.x, _cv_raw_0.y));\n\
                 float4 cv_1 = bf16x4_to_f4(uint2(_cv_raw_0.z, _cv_raw_0.w));\n\
                 float4 cv_2 = bf16x4_to_f4(uint2(_cv_raw_1.x, _cv_raw_1.y));\n\
                 float4 cv_3 = bf16x4_to_f4(uint2(_cv_raw_1.z, _cv_raw_1.w));"
                    .to_owned()
            }
            (QuantEncoding::Bf16, 2) => {
                "float4 cv_0 = bf16x4_to_f4(uint2(_cv_raw.x, _cv_raw.y));\n\
                 float4 cv_1 = bf16x4_to_f4(uint2(_cv_raw.z, _cv_raw.w));"
                    .to_owned()
            }
            _ => {
                let mut fb = String::new();
                let c_dec = emit_msl_kv_vec_decode("_cv_raw", "_cf", kv_enc, elems_r);
                let _ = writeln!(fb, "float _cf[{elems_r}];\n{c_dec}");
                for v in 0..vec4_per_lane {
                    let b = v * 4;
                    let _ = writeln!(
                        fb,
                        "float4 cv_{v} = float4(_cf[{b}], _cf[{}], _cf[{}], _cf[{}]);",
                        b + 1,
                        b + 2,
                        b + 3
                    );
                }
                fb
            }
        };

        let _ = writeln!(
            out,
            "    constexpr uint kQGroup = {q_group}u;\n\
             constexpr uint kElemsR = {elems_r}u;\n\
             constexpr uint kElemsPe = {elems_pe}u;\n\
             uint q_head = tgid.x * kQGroup + warp_id;\n\
             if (q_head >= kNumQHeads) return;\n\
             {latent_q_load}\n\
             float _qnf[kElemsR];\n\
             {latent_q_decode}\n\
             {rope_q_load}\n\
             float q_pe_reg[kElemsPe];\n\
             {rope_q_decode}"
        );
        for v in 0..vec4_per_lane {
            let b = v * 4;
            let _ = writeln!(
                out,
                "    half4 qh_{v} = half4(_qnf[{b}], _qnf[{}], _qnf[{}], _qnf[{}]);\n\
                 float4 o_{v} = float4(0.0f);",
                b + 1,
                b + 2,
                b + 3
            );
        }
        let _ = writeln!(
            out,
            "    float m_w = -1.0e30f;\n\
             float l_w = 0.0f;\n\
             uint tok_begin = (p.seq_len * split_id) / num_splits;\n\
             uint tok_end = (p.seq_len * (split_id + 1u)) / num_splits;\n\
             for (uint t = tok_begin; t < tok_end; ++t) {{\n\
                 float sc = kv_scales[t];\n\
                 float qk_scale = sc * p.inv_sqrt_d;\n\
                 {c_load}\n\
                 {pe_load}\n\
                 {c_to_vec4}\n\
                 float _pef[kElemsPe];\n\
                 {pe_decode}\n\
                 float qk = 0.0f;"
        );
        for v in 0..vec4_per_lane {
            let _ = writeln!(out, "        qk += dot(float4(qh_{v}), cv_{v});");
        }
        for e in 0..elems_pe {
            let _ = writeln!(out, "        qk = fma(q_pe_reg[{e}], _pef[{e}], qk);");
        }
        let _ = writeln!(
            out,
            "        qk = simd_sum(qk) * qk_scale;\n\
                 float m_old = m_w;\n\
                 float m_new = max(m_old, qk);\n\
                 float alpha = exp(m_old - m_new);\n\
                 float pv = exp(qk - m_new);\n\
                 m_w = m_new;\n\
                 l_w = l_w * alpha + pv;\n\
                 float4 pv_v = float4(pv * sc);\n\
                 float4 al_v = float4(alpha);"
        );
        for v in 0..vec4_per_lane {
            let _ = writeln!(out, "        o_{v} = fma(pv_v, cv_{v}, o_{v} * al_v);");
        }
        let _ = writeln!(
            out,
            "    }}\n\
             float inv_l = (l_w > 0.0f) ? (1.0f / l_w) : 0.0f;"
        );
        let epilogue_ctx = EpilogueContext {
            acc: "val",
            gate: "val",
            outer_scale: "1.0f",
            residual_expr: "0.0f",
            bias_expr: "0.0f",
            scatter_weight: "1.0f",
            out_buf: "out_partial",
            out_scale_buf: "nullptr",
            out_idx: "out_idx",
            default_out_enc: req.quantize_out.unwrap_or(QuantEncoding::F32),
            indent: "        ",
        };
        let epilogue_src = emit_metal_epilogue(&program.epilogue, &epilogue_ctx);
        for v in 0..vec4_per_lane {
            let b = v * 4;
            let _ = writeln!(
                out,
                "    {{\n\
                     float4 ov = o_{v} * inv_l;\n\
                     float comps[4] = {{ ov.x, ov.y, ov.z, ov.w }};\n\
                     for (uint e = 0u; e < 4u; ++e) {{\n\
                         uint r = lane * kElemsR + {b}u + e;\n\
                         uint out_idx = (split_id * kNumQHeads + q_head) * kKvLoraRank + r;\n\
                         float val = comps[e];"
            );
            out.push_str(&epilogue_src);
            let _ = writeln!(out, "        }}\n    }}");
        }
        let _ = writeln!(
            out,
            "    if (lane == 0u) {{\n\
                 lse_partial[split_id * kNumQHeads + q_head] = m_w + log(max(l_w, 1.0e-30f));\n\
             }}\n\
             }}"
        );
        [(num_q_heads / q_group) as u32, 1, split_kv as u32]
    } else {
        let _ = writeln!(
            out,
            "    uint q_head = tgid.x;\n\
             if (q_head >= kNumQHeads) return;\n\
             threadgroup float q_nope_smem[kKvLoraRank];\n\
             threadgroup float q_pe_smem[kQkRopeDim];\n\
             threadgroup float o_smem[kKvLoraRank];\n\
             for (uint r = tid; r < kKvLoraRank; r += {threads}u) {{\n\
                 q_nope_smem[r] = float(q_nope[q_head * kKvLoraRank + r]);\n\
                 o_smem[r] = 0.0f;\n\
             }}\n\
             for (uint d = tid; d < kQkRopeDim; d += {threads}u) {{\n\
                 q_pe_smem[d] = float(q_pe[q_head * kQkRopeDim + d]);\n\
             }}\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             uint tok_begin = (p.seq_len * split_id) / num_splits;\n\
             uint tok_end = (p.seq_len * (split_id + 1u)) / num_splits;\n\
             float m_i = -1.0e30f;\n\
             float l_i = 0.0f;\n\
             for (uint t = tok_begin; t < tok_end; ++t) {{\n\
                 size_t c_base = size_t(t) * kKvLoraRank;\n\
                 size_t pe_base = size_t(t) * kQkRopeDim;\n\
                 float sc = kv_scales[t];\n\
                 float qk = 0.0f;\n\
                 for (uint r = lane; r < kKvLoraRank; r += 32u) {{\n\
                     qk = fma(q_nope_smem[r], {kv_load}(c_kv[c_base + r]) * sc, qk);\n\
                 }}\n\
                 for (uint d = lane; d < kQkRopeDim; d += 32u) {{\n\
                     qk = fma(q_pe_smem[d], {kv_load}(k_pe[pe_base + d]) * sc, qk);\n\
                 }}\n\
                 qk = simd_sum(qk) * p.inv_sqrt_d;\n\
                 float m_new = max(m_i, qk);\n\
                 float alpha = exp(m_i - m_new);\n\
                 float pv = exp(qk - m_new);\n\
                 l_i = l_i * alpha + pv;\n\
                 for (uint r = tid; r < kKvLoraRank; r += {threads}u) {{\n\
                     o_smem[r] = fma(pv, {kv_load}(c_kv[c_base + r]) * sc, o_smem[r] * alpha);\n\
                 }}\n\
                 m_i = m_new;\n\
             }}\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             for (uint r = tid; r < kKvLoraRank; r += {threads}u) {{\n\
                 uint out_idx = (split_id * kNumQHeads + q_head) * kKvLoraRank + r;\n\
                 float val = (l_i > 0.0f) ? (o_smem[r] / l_i) : 0.0f;"
        );
        let epilogue_ctx = EpilogueContext {
            acc: "val",
            gate: "val",
            outer_scale: "1.0f",
            residual_expr: "0.0f",
            bias_expr: "0.0f",
            scatter_weight: "1.0f",
            out_buf: "out_partial",
            out_scale_buf: "nullptr",
            out_idx: "out_idx",
            default_out_enc: req.quantize_out.unwrap_or(QuantEncoding::F32),
            indent: "        ",
        };
        out.push_str(&emit_metal_epilogue(&program.epilogue, &epilogue_ctx));
        let _ = writeln!(
            out,
            "    }}\n\
             if (tid == 0u) {{\n\
                 lse_partial[split_id * kNumQHeads + q_head] = m_i + log(max(l_i, 1.0e-30f));\n\
             }}\n\
             }}"
        );
        [num_q_heads as u32, 1, split_kv as u32]
    }
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Passes unpacked KernelBody::RecurrentGdnStep fields directly for MSL codegen."
)]
pub(super) fn emit_recurrent_gdn(
    out: &mut String,
    sym: &str,
    head_dim: usize,
    num_heads: usize,
    state_enc: QuantEncoding,
    num_k_heads: usize,
    l2_norm_qk: bool,
    gated_rmsnorm: bool,
    program: &KernelProgram,
    req: EpilogueRequirements,
) -> [u32; 3] {
    let st_ty = state_enc.metal_storage_type();
    let threads = program.schedule.block_threads;
    let eff_k_heads = if num_k_heads == 0 {
        num_heads
    } else {
        num_k_heads
    };
    let head_ratio = (num_heads / eff_k_heads).max(1);

    let mut bufs = vec![
        "device const bfloat* q [[buffer(0)]]".to_owned(),
        "device const bfloat* k [[buffer(1)]]".to_owned(),
        "device const bfloat* v [[buffer(2)]]".to_owned(),
        "device const float* alpha_gate [[buffer(3)]]".to_owned(),
        "device const float* beta_gate [[buffer(4)]]".to_owned(),
        format!("device {st_ty}* state [[buffer(5)]]"),
        "device float* out [[buffer(6)]]".to_owned(),
    ];
    if gated_rmsnorm {
        bufs.push("device const bfloat* z_gate [[buffer(7)]]".to_owned());
        bufs.push("device const bfloat* norm_weight [[buffer(8)]]".to_owned());
    }

    let use_vec_sg = head_dim.is_multiple_of(32) && threads >= 32;
    let elems_per_lane = head_dim / 32;
    let num_sgs = (threads / 32).max(1);
    let _ = writeln!(
        out,
        "kernel void {sym}(\n\
             {},\n\
             uint h [[threadgroup_position_in_grid]],\n\
             uint tid [[thread_index_in_threadgroup]],\n\
             uint sg [[simdgroup_index_in_threadgroup]],\n\
             uint lane [[thread_index_in_simdgroup]]\n\
         ) {{\n\
             constexpr uint kHeadDim = {head_dim}u;\n\
             constexpr uint kNumHeads = {num_heads}u;\n\
             constexpr uint kHeadRatio = {head_ratio}u;\n\
             (void)sg; (void)lane;\n\
             if (h >= kNumHeads) return;\n\
             uint k_head = h / kHeadRatio;\n\
             threadgroup float k_smem[kHeadDim];\n\
             threadgroup float q_smem[kHeadDim];\n\
             threadgroup float red_smem[32];\n\
             (void)red_smem;\n\
             for (uint d = tid; d < kHeadDim; d += {threads}u) {{\n\
                 k_smem[d] = float(k[k_head * kHeadDim + d]);\n\
                 q_smem[d] = float(q[k_head * kHeadDim + d]);\n\
             }}\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);",
        bufs.join(",\n    ")
    );
    if gated_rmsnorm {
        let _ = writeln!(out, "    threadgroup float o_smem[kHeadDim];");
    }
    if l2_norm_qk {
        let _ = writeln!(
            out,
            "    float k_sq = 0.0f, q_sq = 0.0f;\n\
             for (uint d = tid; d < kHeadDim; d += {threads}u) {{\n\
                 k_sq = fma(k_smem[d], k_smem[d], k_sq);\n\
                 q_sq = fma(q_smem[d], q_smem[d], q_sq);\n\
             }}\n\
             float inv_k = rsqrt(tg_reduce_sum(k_sq, tid, {threads}u, red_smem) + 1.0e-6f);\n\
             float inv_q = rsqrt(tg_reduce_sum(q_sq, tid, {threads}u, red_smem) + 1.0e-6f);\n\
             for (uint d = tid; d < kHeadDim; d += {threads}u) {{\n\
                 k_smem[d] *= inv_k;\n\
                 q_smem[d] *= inv_q;\n\
             }}\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);"
        );
    }

    if use_vec_sg
        && head_dim == 128
        && matches!(
            state_enc,
            QuantEncoding::F16 | QuantEncoding::Bf16 | QuantEncoding::F32
        )
    {
        // High-bandwidth 16-lane half-warp GDN state update (2 rows/SG, 128-bit coalesced loads/stores,
        // 4-step simd_shuffle_xor reduction -> ~595 GB/s on Apple M5 Max).
        let (state_load, state_store) = match state_enc {
            QuantEncoding::F16 => (
                "uint4 raw = *((device const uint4*)(state + s_base + col8));\n\
                 float4 s0 = float4(as_type<half4>(raw.xy)) * alpha;\n\
                 float4 s1 = float4(as_type<half4>(raw.zw)) * alpha;",
                "uint2 lo = as_type<uint2>(half4(s0));\n\
                 uint2 hi = as_type<uint2>(half4(s1));\n\
                 *((device uint4*)(state + s_base + col8)) = uint4(lo.x, lo.y, hi.x, hi.y);",
            ),
            QuantEncoding::Bf16 => (
                "uint4 raw = *((device const uint4*)(state + s_base + col8));\n\
                 float4 s0 = bf16x4_to_f4(raw.xy) * alpha;\n\
                 float4 s1 = bf16x4_to_f4(raw.zw) * alpha;",
                "*((device bfloat4*)(state + s_base + col8 + 0u)) = bfloat4(bfloat(s0.x), bfloat(s0.y), bfloat(s0.z), bfloat(s0.w));\n\
                 *((device bfloat4*)(state + s_base + col8 + 4u)) = bfloat4(bfloat(s1.x), bfloat(s1.y), bfloat(s1.z), bfloat(s1.w));",
            ),
            QuantEncoding::F32 => (
                "float4 s0 = *((device const float4*)(state + s_base + col8 + 0u)) * alpha;\n\
                 float4 s1 = *((device const float4*)(state + s_base + col8 + 4u)) * alpha;",
                "*((device float4*)(state + s_base + col8 + 0u)) = s0;\n\
                 *((device float4*)(state + s_base + col8 + 4u)) = s1;",
            ),
            _ => unreachable!(),
        };
        let row_stride = num_sgs * 2;
        let _ = writeln!(
            out,
            "    float alpha = alpha_gate[h];\n\
             float beta = beta_gate[h];\n\
             uint half_id = lane >> 4;\n\
             uint sub_lane = lane & 15u;\n\
             uint col8 = sub_lane << 3;\n\
             float4 k0 = *((threadgroup const float4*)(k_smem + col8 + 0u));\n\
             float4 k1 = *((threadgroup const float4*)(k_smem + col8 + 4u));\n\
             float4 q0 = *((threadgroup const float4*)(q_smem + col8 + 0u));\n\
             float4 q1 = *((threadgroup const float4*)(q_smem + col8 + 4u));\n\
             for (uint row = sg * 2u + half_id; row < kHeadDim; row += {row_stride}u) {{\n\
                 size_t s_base = (size_t(h) * kHeadDim + size_t(row)) * kHeadDim;\n\
                 {state_load}\n\
                 float pred = dot(s0, k0) + dot(s1, k1);\n\
                 pred += simd_shuffle_xor(pred, 1);\n\
                 pred += simd_shuffle_xor(pred, 2);\n\
                 pred += simd_shuffle_xor(pred, 4);\n\
                 pred += simd_shuffle_xor(pred, 8);\n\
                 float delta = beta * (float(v[h * kHeadDim + row]) - pred);\n\
                 s0 = fma(k0, float4(delta), s0);\n\
                 s1 = fma(k1, float4(delta), s1);\n\
                 {state_store}\n\
                 float val = dot(s0, q0) + dot(s1, q1);\n\
                 val += simd_shuffle_xor(val, 1);\n\
                 val += simd_shuffle_xor(val, 2);\n\
                 val += simd_shuffle_xor(val, 4);\n\
                 val += simd_shuffle_xor(val, 8);"
        );
        if gated_rmsnorm {
            let _ = writeln!(
                out,
                "        if (sub_lane == 0u) o_smem[row] = val;\n\
                 }}\n\
                 threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                 float o_sq = 0.0f;\n\
                 for (uint d = tid; d < kHeadDim; d += {threads}u) {{\n\
                     o_sq = fma(o_smem[d], o_smem[d], o_sq);\n\
                 }}\n\
                 float inv_rms = rsqrt(tg_reduce_sum(o_sq, tid, {threads}u, red_smem) / float(kHeadDim) + 1.0e-6f);\n\
                 for (uint row = tid; row < kHeadDim; row += {threads}u) {{\n\
                     float z_val = float(z_gate[h * kHeadDim + row]);\n\
                     float val = o_smem[row] * inv_rms * float(norm_weight[row]) * silu_f32(z_val);\n\
                     uint out_idx = h * kHeadDim + row;"
            );
            let epilogue_ctx = EpilogueContext {
                acc: "val",
                gate: "val",
                outer_scale: "1.0f",
                residual_expr: "0.0f",
                bias_expr: "0.0f",
                scatter_weight: "1.0f",
                out_buf: "out",
                out_scale_buf: "nullptr",
                out_idx: "out_idx",
                default_out_enc: req.quantize_out.unwrap_or(QuantEncoding::F32),
                indent: "        ",
            };
            out.push_str(&emit_metal_epilogue(&program.epilogue, &epilogue_ctx));
            let _ = writeln!(out, "    }}\n}}");
        } else {
            let _ = writeln!(
                out,
                "        if (sub_lane == 0u) {{\n\
                     uint out_idx = h * kHeadDim + row;"
            );
            let epilogue_ctx = EpilogueContext {
                acc: "val",
                gate: "val",
                outer_scale: "1.0f",
                residual_expr: "0.0f",
                bias_expr: "0.0f",
                scatter_weight: "1.0f",
                out_buf: "out",
                out_scale_buf: "nullptr",
                out_idx: "out_idx",
                default_out_enc: req.quantize_out.unwrap_or(QuantEncoding::F32),
                indent: "            ",
            };
            out.push_str(&emit_metal_epilogue(&program.epilogue, &epilogue_ctx));
            let _ = writeln!(out, "        }}\n    }}\n}}");
        }
        return [num_heads as u32, 1, 1];
    }

    if use_vec_sg && elems_per_lane == 4 {
        // Coalesced 1-simdgroup-per-row vectorized GDN state update:
        // Each lane owns 4 contiguous columns -> single coalesced load & single store per row!
        let (state_load, state_store) = match state_enc {
            QuantEncoding::F32 => (
                "float4 sv = *((device const float4*)(state + s_base + col4));",
                "*((device float4*)(state + s_base + col4)) = sv_new;",
            ),
            QuantEncoding::F16 => (
                "float4 sv = float4(*((device const half4*)(state + s_base + col4)));",
                "*((device half4*)(state + s_base + col4)) = half4(sv_new);",
            ),
            QuantEncoding::Bf16 => (
                "float4 sv = bf16x4_to_f4(*((device const uint2*)(state + s_base + col4)));",
                "state[s_base + col4 + 0u] = bfloat(sv_new.x);\n\
                 state[s_base + col4 + 1u] = bfloat(sv_new.y);\n\
                 state[s_base + col4 + 2u] = bfloat(sv_new.z);\n\
                 state[s_base + col4 + 3u] = bfloat(sv_new.w);",
            ),
            QuantEncoding::Fp8E4m3 | QuantEncoding::Mxfp8 => (
                "float4 sv = decode_e4m3x4_f4(*((device const uint*)(state + s_base + col4)));",
                "uint pk = uint(f32_to_fp8_e4m3_bits(sv_new.x))\n\
                        | (uint(f32_to_fp8_e4m3_bits(sv_new.y)) << 8u)\n\
                        | (uint(f32_to_fp8_e4m3_bits(sv_new.z)) << 16u)\n\
                        | (uint(f32_to_fp8_e4m3_bits(sv_new.w)) << 24u);\n\
                 *((device uint*)(state + s_base + col4)) = pk;",
            ),
            _ => (
                "float4 sv = float4(float(state[s_base + col4 + 0u]), float(state[s_base + col4 + 1u]), float(state[s_base + col4 + 2u]), float(state[s_base + col4 + 3u]));",
                "state[s_base + col4 + 0u] = sv_new.x;\n\
                 state[s_base + col4 + 1u] = sv_new.y;\n\
                 state[s_base + col4 + 2u] = sv_new.z;\n\
                 state[s_base + col4 + 3u] = sv_new.w;",
            ),
        };
        let _ = writeln!(
            out,
            "    float alpha = alpha_gate[h];\n\
             float beta = beta_gate[h];\n\
             uint col4 = lane << 2;\n\
             float4 kv = *((threadgroup const float4*)(k_smem + col4));\n\
             float4 qv = *((threadgroup const float4*)(q_smem + col4));\n\
             for (uint row = sg; row < kHeadDim; row += {num_sgs}u) {{\n\
                 size_t s_base = (size_t(h) * kHeadDim + size_t(row)) * kHeadDim;\n\
                 {state_load}\n\
                 float4 sa = sv * alpha;\n\
                 float pred = simd_sum(dot(sa, kv));\n\
                 float delta = beta * (float(v[h * kHeadDim + row]) - pred);\n\
                 float4 sv_new = fma(float4(delta), kv, sa);\n\
                 {state_store}\n\
                 float val = simd_sum(dot(sv_new, qv));"
        );
        if gated_rmsnorm {
            let _ = writeln!(
                out,
                "        if (lane == 0u) o_smem[row] = val;\n\
                 }}\n\
                 threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                 float o_sq = 0.0f;\n\
                 for (uint d = tid; d < kHeadDim; d += {threads}u) {{\n\
                     o_sq = fma(o_smem[d], o_smem[d], o_sq);\n\
                 }}\n\
                 float inv_rms = rsqrt(tg_reduce_sum(o_sq, tid, {threads}u, red_smem) / float(kHeadDim) + 1.0e-6f);\n\
                 for (uint row = tid; row < kHeadDim; row += {threads}u) {{\n\
                     float z_val = float(z_gate[h * kHeadDim + row]);\n\
                     float val = o_smem[row] * inv_rms * float(norm_weight[row]) * silu_f32(z_val);\n\
                     uint out_idx = h * kHeadDim + row;"
            );
            let epilogue_ctx = EpilogueContext {
                acc: "val",
                gate: "val",
                outer_scale: "1.0f",
                residual_expr: "0.0f",
                bias_expr: "0.0f",
                scatter_weight: "1.0f",
                out_buf: "out",
                out_scale_buf: "nullptr",
                out_idx: "out_idx",
                default_out_enc: req.quantize_out.unwrap_or(QuantEncoding::F32),
                indent: "        ",
            };
            out.push_str(&emit_metal_epilogue(&program.epilogue, &epilogue_ctx));
            let _ = writeln!(out, "    }}\n}}");
        } else {
            let _ = writeln!(
                out,
                "        if (lane == 0u) {{\n\
                     uint out_idx = h * kHeadDim + row;"
            );
            let epilogue_ctx = EpilogueContext {
                acc: "val",
                gate: "val",
                outer_scale: "1.0f",
                residual_expr: "0.0f",
                bias_expr: "0.0f",
                scatter_weight: "1.0f",
                out_buf: "out",
                out_scale_buf: "nullptr",
                out_idx: "out_idx",
                default_out_enc: req.quantize_out.unwrap_or(QuantEncoding::F32),
                indent: "            ",
            };
            out.push_str(&emit_metal_epilogue(&program.epilogue, &epilogue_ctx));
            let _ = writeln!(out, "        }}\n    }}\n}}");
        }
        return [num_heads as u32, 1, 1];
    }

    let _ = writeln!(
        out,
        "    float alpha = alpha_gate[h];\n\
         float beta = beta_gate[h];\n\
         for (uint row = tid; row < kHeadDim; row += {threads}u) {{\n\
             size_t s_base = (size_t(h) * kHeadDim + size_t(row)) * kHeadDim;\n\
             float pred = 0.0f;\n\
             for (uint col = 0u; col < kHeadDim; ++col) {{\n\
                 pred = fma(alpha * float(state[s_base + col]), k_smem[col], pred);\n\
             }}\n\
             float delta = beta * (float(v[h * kHeadDim + row]) - pred);\n\
             float val = 0.0f;\n\
             for (uint col = 0u; col < kHeadDim; ++col) {{\n\
                 float s_new = fma(delta, k_smem[col], alpha * float(state[s_base + col]));\n\
                 state[s_base + col] = {st_ty}(s_new);\n\
                 val = fma(s_new, q_smem[col], val);\n\
             }}"
    );
    if gated_rmsnorm {
        let _ = writeln!(
            out,
            "        o_smem[row] = val;\n\
             }}\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             float o_sq = 0.0f;\n\
             for (uint d = tid; d < kHeadDim; d += {threads}u) {{\n\
                 o_sq = fma(o_smem[d], o_smem[d], o_sq);\n\
             }}\n\
             float inv_rms = rsqrt(tg_reduce_sum(o_sq, tid, {threads}u, red_smem) / float(kHeadDim) + 1.0e-6f);\n\
             for (uint row = tid; row < kHeadDim; row += {threads}u) {{\n\
                 float z_val = float(z_gate[h * kHeadDim + row]);\n\
                 float val = o_smem[row] * inv_rms * float(norm_weight[row]) * silu_f32(z_val);\n\
                 uint out_idx = h * kHeadDim + row;"
        );
    } else {
        let _ = writeln!(out, "        uint out_idx = h * kHeadDim + row;");
    }

    let epilogue_ctx = EpilogueContext {
        acc: "val",
        gate: "val",
        outer_scale: "1.0f",
        residual_expr: "0.0f",
        bias_expr: "0.0f",
        scatter_weight: "1.0f",
        out_buf: "out",
        out_scale_buf: "nullptr",
        out_idx: "out_idx",
        default_out_enc: req.quantize_out.unwrap_or(QuantEncoding::F32),
        indent: "        ",
    };
    out.push_str(&emit_metal_epilogue(&program.epilogue, &epilogue_ctx));
    let _ = writeln!(out, "    }}\n}}");
    [num_heads as u32, 1, 1]
}

#[expect(
    clippy::too_many_arguments,
    reason = "Passes unpacked KernelBody::CausalConv1dStep fields directly for MSL codegen."
)]
pub(super) fn emit_causal_conv1d(
    out: &mut String,
    sym: &str,
    channels: usize,
    kernel_size: usize,
    silu: bool,
    act_enc: QuantEncoding,
    program: &KernelProgram,
    req: EpilogueRequirements,
) -> [u32; 3] {
    let act_ty = act_enc.metal_storage_type();
    let act_load = msl_load_fn(act_enc);
    let grid_x = (channels as u32).div_ceil(program.schedule.block_threads);
    let _ = writeln!(
        out,
        "kernel void {sym}(\n\
             device const {act_ty}* x [[buffer(0)]],\n\
             device const float* weight [[buffer(1)]],\n\
             device const float* bias [[buffer(2)]],\n\
             device float* conv_state [[buffer(3)]],\n\
             device {act_ty}* out [[buffer(4)]],\n\
             uint c [[thread_position_in_grid]]\n\
         ) {{\n\
             constexpr uint kChannels = {channels}u;\n\
             constexpr uint kKernelSize = {kernel_size}u;\n\
             if (c >= kChannels) return;\n\
             float acc = bias[c];\n\
             uint w_base = c * kKernelSize;"
    );
    if kernel_size > 1 {
        let state_len = kernel_size - 1;
        let _ = writeln!(
            out,
            "    uint st_base = c * {state_len}u;\n\
             for (uint k = 0u; k < {state_len}u; ++k) {{\n\
                 float s_k = conv_state[st_base + k];\n\
                 acc = fma(s_k, weight[w_base + k], acc);\n\
                 if (k + 1u < {state_len}u) {{\n\
                     conv_state[st_base + k] = conv_state[st_base + k + 1u];\n\
                 }}\n\
             }}\n\
             float x_cur = {act_load}(x[c]);\n\
             acc = fma(x_cur, weight[w_base + {state_len}u], acc);\n\
             conv_state[st_base + {}u] = x_cur;",
            state_len - 1
        );
    } else {
        let _ = writeln!(
            out,
            "    (void)conv_state;\n\
             float x_cur = {act_load}(x[c]);\n\
             acc = fma(x_cur, weight[w_base], acc);"
        );
    }
    if silu {
        let _ = writeln!(out, "    acc = silu_f32(acc);");
    }
    let epilogue_ctx = EpilogueContext {
        acc: "acc",
        gate: "acc",
        outer_scale: "1.0f",
        residual_expr: "0.0f",
        bias_expr: "0.0f",
        scatter_weight: "1.0f",
        out_buf: "out",
        out_scale_buf: "nullptr",
        out_idx: "c",
        default_out_enc: req.quantize_out.unwrap_or(act_enc),
        indent: "    ",
    };
    out.push_str(&emit_metal_epilogue(&program.epilogue, &epilogue_ctx));
    let _ = writeln!(out, "}}");
    [grid_x, 1, 1]
}

#[expect(
    clippy::too_many_arguments,
    reason = "Passes unpacked KernelBody::RecurrentSsmStep fields directly for MSL codegen."
)]
pub(super) fn emit_recurrent_ssm(
    out: &mut String,
    sym: &str,
    num_heads: usize,
    head_dim: usize,
    d_state: usize,
    state_enc: QuantEncoding,
    program: &KernelProgram,
    req: EpilogueRequirements,
) -> [u32; 3] {
    let st_ty = state_enc.metal_storage_type();
    let threads = program.schedule.block_threads;
    let _ = writeln!(
        out,
        "kernel void {sym}(\n\
             device const bfloat* x [[buffer(0)]],\n\
             device const float* dt_in [[buffer(1)]],\n\
             device const float* dt_bias [[buffer(2)]],\n\
             device const float* a_param [[buffer(3)]],\n\
             device const float* b_in [[buffer(4)]],\n\
             device const float* c_in [[buffer(5)]],\n\
             device const float* d_skip [[buffer(6)]],\n\
             device {st_ty}* state [[buffer(7)]],\n\
             device float* out [[buffer(8)]],\n\
             uint h [[threadgroup_position_in_grid]],\n\
             uint tid [[thread_index_in_threadgroup]]\n\
         ) {{\n\
             constexpr uint kNumHeads = {num_heads}u;\n\
             constexpr uint kHeadDim = {head_dim}u;\n\
             constexpr uint kDState = {d_state}u;\n\
             if (h >= kNumHeads) return;\n\
             threadgroup float b_smem[kDState];\n\
             threadgroup float c_smem[kDState];\n\
             for (uint s = tid; s < kDState; s += {threads}u) {{\n\
                 b_smem[s] = b_in[h * kDState + s];\n\
                 c_smem[s] = c_in[h * kDState + s];\n\
             }}\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             float dt = softplus_f32(dt_in[h] + dt_bias[h]);\n\
             float decay = exp(a_param[h] * dt);\n\
             float d_val = d_skip[h];\n\
             for (uint p = tid; p < kHeadDim; p += {threads}u) {{\n\
                 float x_val = float(x[h * kHeadDim + p]);\n\
                 float dt_x = dt * x_val;\n\
                 size_t s_base = (size_t(h) * kHeadDim + size_t(p)) * kDState;\n\
                 float y = d_val * x_val;\n\
                 for (uint s = 0u; s < kDState; ++s) {{\n\
                     float h_new = fma(dt_x, b_smem[s], decay * float(state[s_base + s]));\n\
                     state[s_base + s] = {st_ty}(h_new);\n\
                     y = fma(c_smem[s], h_new, y);\n\
                 }}\n\
                 uint out_idx = h * kHeadDim + p;"
    );
    let epilogue_ctx = EpilogueContext {
        acc: "y",
        gate: "y",
        outer_scale: "1.0f",
        residual_expr: "0.0f",
        bias_expr: "0.0f",
        scatter_weight: "1.0f",
        out_buf: "out",
        out_scale_buf: "nullptr",
        out_idx: "out_idx",
        default_out_enc: req.quantize_out.unwrap_or(QuantEncoding::F32),
        indent: "        ",
    };
    out.push_str(&emit_metal_epilogue(&program.epilogue, &epilogue_ctx));
    let _ = writeln!(out, "    }}\n}}");
    [num_heads as u32, 1, 1]
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Passes unpacked KernelBody::RopeQkNormKvWrite fields directly for MSL codegen."
)]
pub(super) fn emit_rope_qknorm_kv_write(
    out: &mut String,
    sym: &str,
    head_dim: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    rot_dim: usize,
    rope_theta: f32,
    one_plus_weight: bool,
    qk_norm: bool,
    kv_enc: QuantEncoding,
    program: &KernelProgram,
    _req: EpilogueRequirements,
) -> [u32; 3] {
    let kv_ty = kv_enc.metal_storage_type();
    let is_8bit_kv = matches!(
        kv_enc,
        QuantEncoding::Fp8E4m3 | QuantEncoding::Mxfp8 | QuantEncoding::Int8
    );
    let kv_quant_max = if kv_enc == QuantEncoding::Int8 {
        "127.0f"
    } else {
        "448.0f"
    };
    let threads = program.schedule.block_threads;

    let mut bufs = vec![
        "device bfloat* q [[buffer(0)]]".to_owned(),
        "device const bfloat* k [[buffer(1)]]".to_owned(),
        "device const bfloat* v [[buffer(2)]]".to_owned(),
    ];
    let mut next_buf = 3usize;
    if qk_norm {
        bufs.push(format!(
            "device const bfloat* q_norm_w [[buffer({next_buf})]]"
        ));
        next_buf += 1;
        bufs.push(format!(
            "device const bfloat* k_norm_w [[buffer({next_buf})]]"
        ));
        next_buf += 1;
    }
    bufs.push(format!("device {kv_ty}* k_cache [[buffer({next_buf})]]"));
    next_buf += 1;
    bufs.push(format!("device {kv_ty}* v_cache [[buffer({next_buf})]]"));
    next_buf += 1;
    bufs.push(format!("device float* kv_scales [[buffer({next_buf})]]"));
    next_buf += 1;
    bufs.push(format!("constant {sym}_params& p [[buffer({next_buf})]]"));

    let _ = writeln!(
        out,
        "struct {sym}_params {{\n\
             uint pos;\n\
             float eps;\n\
         }};\n\
         \n\
         kernel void {sym}(\n\
             {},\n\
             uint head_idx [[threadgroup_position_in_grid]],\n\
             uint tid [[thread_index_in_threadgroup]]\n\
         ) {{\n\
             constexpr uint kHeadDim = {head_dim}u;\n\
             constexpr uint kNumQHeads = {num_q_heads}u;\n\
             constexpr uint kNumKvHeads = {num_kv_heads}u;\n\
             constexpr uint kRotDim = {rot_dim}u;\n\
             constexpr uint kHalfRot = kRotDim / 2u;\n\
             constexpr float kRopeTheta = {rope_theta:?}f;\n\
             if (head_idx >= kNumQHeads + kNumKvHeads) return;\n\
             (void)kHalfRot; (void)kRopeTheta;\n\
             threadgroup float vec_smem[kHeadDim];\n\
             threadgroup float v_smem[kHeadDim];\n\
             threadgroup float red_smem[32];\n\
             (void)v_smem; (void)red_smem;\n\
             bool is_q = head_idx < kNumQHeads;\n\
             uint local_h = is_q ? head_idx : (head_idx - kNumQHeads);\n\
             for (uint d = tid; d < kHeadDim; d += {threads}u) {{\n\
                 vec_smem[d] = float(is_q ? q[local_h * kHeadDim + d] : k[local_h * kHeadDim + d]);\n\
             }}\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);",
        bufs.join(",\n    ")
    );

    if qk_norm {
        let w_expr = if one_plus_weight {
            "(1.0f + float(norm_w[d]))"
        } else {
            "float(norm_w[d])"
        };
        let _ = writeln!(
            out,
            "    device const bfloat* norm_w = is_q ? q_norm_w : k_norm_w;\n\
             float sq = 0.0f;\n\
             for (uint d = tid; d < kHeadDim; d += {threads}u) {{\n\
                 sq = fma(vec_smem[d], vec_smem[d], sq);\n\
             }}\n\
             float inv_rms = rsqrt(tg_reduce_sum(sq, tid, {threads}u, red_smem) / float(kHeadDim) + p.eps);\n\
             for (uint d = tid; d < kHeadDim; d += {threads}u) {{\n\
                 vec_smem[d] *= inv_rms * {w_expr};\n\
             }}\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);"
        );
    }

    if rot_dim > 0 {
        let _ = writeln!(
            out,
            "    for (uint i = tid; i < kHalfRot; i += {threads}u) {{\n\
                 float freq = pow(kRopeTheta, -2.0f * float(i) / float(kRotDim));\n\
                 float angle = float(p.pos) * freq;\n\
                 float s = sin(angle);\n\
                 float c = cos(angle);\n\
                 float x0 = vec_smem[i];\n\
                 float x1 = vec_smem[i + kHalfRot];\n\
                 vec_smem[i] = fma(x0, c, -x1 * s);\n\
                 vec_smem[i + kHalfRot] = fma(x0, s, x1 * c);\n\
             }}\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);"
        );
    }

    let _ = writeln!(
        out,
        "    if (is_q) {{\n\
             for (uint d = tid; d < kHeadDim; d += {threads}u) {{\n\
                 q[local_h * kHeadDim + d] = bfloat(vec_smem[d]);\n\
             }}\n\
         }} else {{\n\
             size_t kv_base = (size_t(p.pos) * kNumKvHeads + size_t(local_h)) * kHeadDim;\n\
             for (uint d = tid; d < kHeadDim; d += {threads}u) {{\n\
                 v_smem[d] = float(v[local_h * kHeadDim + d]);\n\
             }}\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);"
    );

    if is_8bit_kv {
        let k_st = msl_store_expr(kv_enc, "vec_smem[d] * inv_sc");
        let v_st = msl_store_expr(kv_enc, "v_smem[d] * inv_sc");
        let _ = writeln!(
            out,
            "        float local_max = 0.0f;\n\
             for (uint d = tid; d < kHeadDim; d += {threads}u) {{\n\
                 local_max = max(local_max, max(abs(vec_smem[d]), abs(v_smem[d])));\n\
             }}\n\
             float amax = tg_reduce_max(local_max, tid, {threads}u, red_smem);\n\
             float sc = max(amax / {kv_quant_max}, 1.0e-6f);\n\
             float inv_sc = 1.0f / sc;\n\
             if (tid == 0u) {{\n\
                 kv_scales[size_t(p.pos) * kNumKvHeads + size_t(local_h)] = sc;\n\
             }}\n\
             for (uint d = tid; d < kHeadDim; d += {threads}u) {{\n\
                 k_cache[kv_base + d] = {k_st};\n\
                 v_cache[kv_base + d] = {v_st};\n\
             }}"
        );
    } else {
        let k_st = msl_store_expr(kv_enc, "vec_smem[d]");
        let v_st = msl_store_expr(kv_enc, "v_smem[d]");
        let _ = writeln!(
            out,
            "        if (tid == 0u) {{\n\
                 kv_scales[size_t(p.pos) * kNumKvHeads + size_t(local_h)] = 1.0f;\n\
             }}\n\
             for (uint d = tid; d < kHeadDim; d += {threads}u) {{\n\
                 k_cache[kv_base + d] = {k_st};\n\
                 v_cache[kv_base + d] = {v_st};\n\
             }}"
        );
    }
    let _ = writeln!(out, "    }}\n}}");
    [(num_q_heads + num_kv_heads) as u32, 1, 1]
}
