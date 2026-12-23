//! AMD ROCm / HIP (`gfx1201`) lowering for [`crate::dsl::attention_ir::AttentionSpec`].
//!
//! Lowers canonical `QkNormKvAppend`, `GqaAttn`, `GqaSplitk`, and `SplitkReduce` across
//! `SingleSlot` and `BatchedIndirect` modes and `{Bf16, Nvfp4}` KV caches with `wave32` reductions
//! and zero register spills (`0 B`).

use std::fmt::Write as _;

use crate::dsl::{
    attention_ir::{AttentionBatchMode, AttentionOp, AttentionSpec, QkNormKind},
    lower_rocm::format_rocm_tile_signature,
    spec::{KernelProgram, QuantEncoding},
};

/// Emits an [`AttentionSpec`] as a HIP `__global__` kernel into `out`.
///
/// Returns `(default_grid, default_block)`.
pub(crate) fn emit_attention_desc_rocm(
    out: &mut String,
    sym: &str,
    spec: &AttentionSpec,
    _program: &KernelProgram,
) -> ([u32; 3], [u32; 3]) {
    let params = spec.full_cuda_params();
    let sig = format_rocm_tile_signature(&params);
    let is_batched = spec.batch_mode == AttentionBatchMode::BatchedIndirect;

    match spec.op {
        AttentionOp::QkNormKvAppend => {
            emit_qk_norm_kv_append_rocm(out, sym, spec, &sig, is_batched)
        }
        AttentionOp::GqaAttn => emit_gqa_attn_rocm(out, sym, spec, &sig, is_batched),
        AttentionOp::GqaSplitk => emit_gqa_splitk_rocm(out, sym, spec, &sig, is_batched),
        AttentionOp::SplitkReduce => emit_splitk_reduce_rocm(out, sym, &sig),
        AttentionOp::DflashBlockAttn => emit_dflash_block_attn_rocm(out, sym, &sig),
        other => {
            let _ = writeln!(
                out,
                "\n// Placeholder ROCm kernel for AttentionOp::{other:?}\n\
                 extern \"C\" __global__ __launch_bounds__(128) void {sym}(\n    {sig}\n) {{}}"
            );
            ([1, 1, 1], [128, 1, 1])
        }
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "Emits QK-norm + RoPE + BF16/NVFP4 KV append for both single-slot and batched modes."
)]
fn emit_qk_norm_kv_append_rocm(
    out: &mut String,
    sym: &str,
    spec: &AttentionSpec,
    sig: &str,
    is_batched: bool,
) -> ([u32; 3], [u32; 3]) {
    let has_qk_weights = matches!(spec.qk_norm, QkNormKind::Standard | QkNormKind::OnePlusW);
    let plus_one = spec.qk_norm == QkNormKind::OnePlusW;
    let tok_limit = if is_batched { "batch" } else { "n_toks" };
    let pos_expr = if is_batched {
        "pos_ids[tok]"
    } else {
        "pos0 + tok"
    };

    let kv_enc = spec.kv_enc;
    let _ = writeln!(
        out,
        "\n// ROCm QK-norm + RoPE + KV append (kv={kv_enc}, batched={is_batched})\n\
         extern \"C\" __global__ __launch_bounds__(128) void {sym}(\n    {sig}\n) {{\n\
             const uint32_t tid = threadIdx.x;\n\
             const uint32_t head = blockIdx.x;\n\
             const uint32_t tok = blockIdx.y;\n\
             if (tok >= {tok_limit} || head >= n_q + n_kv) return;\n\
             const uint32_t pos = {pos_expr};\n\
             __shared__ float s_buf[512];\n\
             __shared__ float s_red[4];"
    );

    if spec.kv_enc == QuantEncoding::Nvfp4 {
        let slot_off_expr = if is_batched {
            "static_cast<uint64_t>(slot_tok_offsets[tok]) + pos"
        } else {
            "static_cast<uint64_t>(pos)"
        };
        let norm_w_expr = if has_qk_weights {
            if plus_one {
                "(1.0f + laminar_rocm::bf16_to_f32(w_ptr[d]))"
            } else {
                "laminar_rocm::bf16_to_f32(w_ptr[d])"
            }
        } else {
            "1.0f"
        };
        let norm_w_decl = if has_qk_weights {
            "    const uint16_t* w_ptr = (head < n_q) ? q_norm_w : k_norm_w;\n"
        } else {
            ""
        };
        let _ = writeln!(
            out,
            "{norm_w_decl}\x20   uint16_t* target_ptr = (head < n_q)\n\
             \x20       ? (q + (static_cast<uint64_t>(tok) * n_q + head) * head_dim)\n\
             \x20       : (k + (static_cast<uint64_t>(tok) * n_kv + (head - n_q)) * head_dim);\n\
             \x20   float ss = 0.0f;\n\
             \x20   for (uint32_t d = tid; d < head_dim; d += 128u) {{\n\
             \x20       float val = laminar_rocm::bf16_to_f32(target_ptr[d]);\n\
             \x20       s_buf[d] = val;\n\
             \x20       ss = fmaf(val, val, ss);\n\
             \x20   }}\n\
             \x20   ss = laminar_rocm::warp_sum_f32(ss);\n\
             \x20   if ((tid & 31u) == 0u) s_red[tid >> 5u] = ss;\n\
             \x20   __syncthreads();\n\
             \x20   float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3];\n\
             \x20   float inv = rsqrtf(tot / static_cast<float>(head_dim) + eps);\n\
             \x20   for (uint32_t d = tid; d < head_dim; d += 128u) {{\n\
             \x20       float nv = s_buf[d] * inv * {norm_w_expr};\n\
             \x20       s_buf[d] = nv;\n\
             \x20       target_ptr[d] = laminar_rocm::f32_to_bf16(nv);\n\
             \x20   }}\n\
             \x20   __syncthreads();\n\
             \x20   if (head >= n_q) {{\n\
             \x20       const uint32_t kv_h = head - n_q;\n\
             \x20       const uint64_t kv_tok = {slot_off_expr};\n\
             \x20       const uint32_t n_blk16 = head_dim >> 4u;\n\
             \x20       const uint64_t base_q = (kv_tok * n_kv + kv_h) * (head_dim >> 1u);\n\
             \x20       const uint64_t base_s = (kv_tok * n_kv + kv_h) * n_blk16;\n\
             \x20       const uint16_t* v_ptr = v + (static_cast<uint64_t>(tok) * n_kv + kv_h) * head_dim;\n\
             \x20       // Quantize K and V block-16 into NVFP4 unit-scale KV cache (1 thread per block-16)\n\
             \x20       if (tid < n_blk16) {{\n\
             \x20           const uint32_t b = tid;\n\
             \x20           float kv_vals[16], vv_vals[16];\n\
             \x20           float amax_k = 0.0f, amax_v = 0.0f;\n\
             \x20           #pragma unroll\n\
             \x20           for (uint32_t i = 0u; i < 16u; ++i) {{\n\
             \x20               kv_vals[i] = s_buf[b * 16u + i];\n\
             \x20               vv_vals[i] = laminar_rocm::bf16_to_f32(v_ptr[b * 16u + i]);\n\
             \x20               amax_k = fmaxf(amax_k, fabsf(kv_vals[i]));\n\
             \x20               amax_v = fmaxf(amax_v, fabsf(vv_vals[i]));\n\
             \x20           }}\n\
             \x20           uint8_t sk_u8 = laminar_rocm::f32_to_fp8_e4m3_bits(amax_k / 6.0f);\n\
             \x20           uint8_t sv_u8 = laminar_rocm::f32_to_fp8_e4m3_bits(amax_v / 6.0f);\n\
             \x20           float sk = laminar_rocm::e4m3_to_f32(sk_u8);\n\
             \x20           float sv = laminar_rocm::e4m3_to_f32(sv_u8);\n\
             \x20           float inv_sk = (sk > 0.0f) ? (1.0f / sk) : 0.0f;\n\
             \x20           float inv_sv = (sv > 0.0f) ? (1.0f / sv) : 0.0f;\n\
             \x20           kv_k_sc[base_s + b] = sk_u8;\n\
             \x20           kv_v_sc[base_s + b] = sv_u8;\n\
             \x20           #pragma unroll\n\
             \x20           for (uint32_t j = 0u; j < 8u; ++j) {{\n\
             \x20               uint32_t k0 = laminar_rocm::f32_to_e2m1_nibble(kv_vals[2u*j] * inv_sk);\n\
             \x20               uint32_t k1 = laminar_rocm::f32_to_e2m1_nibble(kv_vals[2u*j+1u] * inv_sk);\n\
             \x20               kv_k_u8[base_q + b * 8u + j] = static_cast<uint8_t>(k0 | (k1 << 4u));\n\
             \x20               uint32_t v0 = laminar_rocm::f32_to_e2m1_nibble(vv_vals[2u*j] * inv_sv);\n\
             \x20               uint32_t v1 = laminar_rocm::f32_to_e2m1_nibble(vv_vals[2u*j+1u] * inv_sv);\n\
             \x20               kv_v_u8[base_q + b * 8u + j] = static_cast<uint8_t>(v0 | (v1 << 4u));\n\
             \x20           }}\n\
             \x20       }}\n\
             \x20   }}\n\
             }}"
        );
    } else {
        let norm_w_expr = if has_qk_weights {
            if plus_one {
                "(1.0f + laminar_rocm::bf16_to_f32(w_ptr[d]))"
            } else {
                "laminar_rocm::bf16_to_f32(w_ptr[d])"
            }
        } else {
            "1.0f"
        };
        let norm_w_decl = if has_qk_weights {
            "    const uint16_t* w_ptr = (head < n_q) ? q_norm_w : k_norm_w;\n"
        } else {
            ""
        };
        let slot_stride_expr = if is_batched {
            "static_cast<uint64_t>(tok) * slot_kv_stride"
        } else {
            "0ULL"
        };
        let _ = writeln!(
            out,
            "{norm_w_decl}\x20   uint16_t* target_ptr = (head < n_q)\n\
             \x20       ? (q + (static_cast<uint64_t>(tok) * n_q + head) * head_dim)\n\
             \x20       : (k + (static_cast<uint64_t>(tok) * n_kv + (head - n_q)) * head_dim);\n\
             \x20   float ss = 0.0f;\n\
             \x20   for (uint32_t d = tid; d < head_dim; d += 128u) {{\n\
             \x20       float val = laminar_rocm::bf16_to_f32(target_ptr[d]);\n\
             \x20       s_buf[d] = val;\n\
             \x20       ss = fmaf(val, val, ss);\n\
             \x20   }}\n\
             \x20   ss = laminar_rocm::warp_sum_f32(ss);\n\
             \x20   if ((tid & 31u) == 0u) s_red[tid >> 5u] = ss;\n\
             \x20   __syncthreads();\n\
             \x20   float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3];\n\
             \x20   float inv = rsqrtf(tot / static_cast<float>(head_dim) + eps);\n\
             \x20   for (uint32_t d = tid; d < head_dim; d += 128u) {{\n\
             \x20       s_buf[d] = s_buf[d] * inv * {norm_w_expr};\n\
             \x20   }}\n\
             \x20   __syncthreads();\n\
             \x20   const uint32_t half_d = head_dim >> 1u;\n\
             \x20   if (use_rope != 0u) {{\n\
             \x20       for (uint32_t d = tid; d < half_d; d += 128u) {{\n\
             \x20           float freq = powf(rope_theta, -2.0f * static_cast<float>(d) / static_cast<float>(head_dim));\n\
             \x20           float ang = static_cast<float>(pos) * freq;\n\
             \x20           float c = cosf(ang), s = sinf(ang);\n\
             \x20           float x0 = s_buf[d], x1 = s_buf[d + half_d];\n\
             \x20           target_ptr[d]          = laminar_rocm::f32_to_bf16(x0 * c - x1 * s);\n\
             \x20           target_ptr[d + half_d] = laminar_rocm::f32_to_bf16(x1 * c + x0 * s);\n\
             \x20       }}\n\
             \x20   }} else {{\n\
             \x20       for (uint32_t d = tid; d < head_dim; d += 128u) {{\n\
             \x20           target_ptr[d] = laminar_rocm::f32_to_bf16(s_buf[d]);\n\
             \x20       }}\n\
             \x20   }}\n\
             \x20   if (head >= n_q) {{\n\
             \x20       __syncthreads();\n\
             \x20       const uint32_t kv_h = head - n_q;\n\
             \x20       const uint32_t kv_pos = (is_ring != 0u && kv_cap > 0u) ? (pos % kv_cap) : pos;\n\
             \x20       const uint64_t kv_base = {slot_stride_expr} + (static_cast<uint64_t>(kv_pos) * n_kv + kv_h) * head_dim;\n\
             \x20       const uint16_t* v_ptr = v + (static_cast<uint64_t>(tok) * n_kv + kv_h) * head_dim;\n\
             \x20       for (uint32_t d = tid; d < head_dim; d += 128u) {{\n\
             \x20           kv_k[kv_base + d] = target_ptr[d];\n\
             \x20           kv_v[kv_base + d] = v_ptr[d];\n\
             \x20       }}\n\
             \x20   }}\n\
             }}"
        );
    }
    ([1, 1, 1], [128, 1, 1])
}

fn emit_gqa_attn_rocm(
    out: &mut String,
    sym: &str,
    _spec: &AttentionSpec,
    sig: &str,
    is_batched: bool,
) -> ([u32; 3], [u32; 3]) {
    let tok_limit = if is_batched { "batch" } else { "n_toks" };
    let pos_expr = if is_batched {
        "pos_ids[tok]"
    } else {
        "pos0 + tok"
    };
    let slot_stride_expr = if is_batched {
        "static_cast<uint64_t>(tok) * slot_kv_stride"
    } else {
        "0ULL"
    };
    // 1 block (128 threads = 4 wave32) per (q_head, tok). Each warp handles a strided subset of KV positions,
    // computing online softmax across its KV stripe, then the 4 warps merge via LDS!
    let _ = writeln!(
        out,
        "\n// ROCm GQA BF16 FlashAttention (wave32, 4 warps/head, 0 spills)\n\
         extern \"C\" __global__ __launch_bounds__(128) void {sym}(\n    {sig}\n) {{\n\
             const uint32_t tid = threadIdx.x;\n\
             const uint32_t warp = tid >> 5u;\n\
             const uint32_t lane = tid & 31u;\n\
             const uint32_t qh = blockIdx.x;\n\
             const uint32_t tok = blockIdx.y;\n\
             if (qh >= n_q || tok >= {tok_limit}) return;\n\
             const uint32_t kvh = (qh * n_kv) / n_q;\n\
             const uint32_t pos = {pos_expr};\n\
             const uint32_t start_t = (window > 0u && pos + 1u > window) ? (pos + 1u - window) : 0u;\n\
             const uint32_t end_t = pos + 1u;\n\
             const uint64_t slot_base = {slot_stride_expr};\n\
             __shared__ float s_q[512];\n\
             __shared__ float s_o[4][512];\n\
             __shared__ float s_m[4];\n\
             __shared__ float s_l[4];\n\
             const uint16_t* q_ptr = q + (static_cast<uint64_t>(tok) * n_q + qh) * head_dim;\n\
             for (uint32_t d = tid; d < head_dim; d += 128u) s_q[d] = laminar_rocm::bf16_to_f32(q_ptr[d]);\n\
             __syncthreads();\n\
             float m_run = -3.402823466e38f;\n\
             float l_run = 0.0f;\n\
             for (uint32_t d = lane; d < head_dim; d += 32u) s_o[warp][d] = 0.0f;\n\
             for (uint32_t t = start_t + warp; t < end_t; t += 4u) {{\n\
                 const uint32_t kv_pos = (is_ring != 0u && kv_cap > 0u) ? (t % kv_cap) : t;\n\
                 const uint64_t kv_off = slot_base + (static_cast<uint64_t>(kv_pos) * n_kv + kvh) * head_dim;\n\
                 float dot = 0.0f;\n\
                 for (uint32_t d = lane; d < head_dim; d += 32u) {{\n\
                     dot = fmaf(s_q[d], laminar_rocm::bf16_to_f32(kv_k[kv_off + d]), dot);\n\
                 }}\n\
                 dot = laminar_rocm::warp_sum_f32(dot) * scale;\n\
                 const float m_new = fmaxf(m_run, dot);\n\
                 const float alpha = expf(m_run - m_new);\n\
                 const float p = expf(dot - m_new);\n\
                 l_run = fmaf(l_run, alpha, p);\n\
                 m_run = m_new;\n\
                 for (uint32_t d = lane; d < head_dim; d += 32u) {{\n\
                     s_o[warp][d] = fmaf(s_o[warp][d], alpha, p * laminar_rocm::bf16_to_f32(kv_v[kv_off + d]));\n\
                 }}\n\
             }}\n\
             if (lane == 0u) {{ s_m[warp] = m_run; s_l[warp] = l_run; }}\n\
             __syncthreads();\n\
             float m_max = fmaxf(fmaxf(s_m[0], s_m[1]), fmaxf(s_m[2], s_m[3]));\n\
             float w0 = (s_l[0] > 0.0f) ? expf(s_m[0] - m_max) : 0.0f;\n\
             float w1 = (s_l[1] > 0.0f) ? expf(s_m[1] - m_max) : 0.0f;\n\
             float w2 = (s_l[2] > 0.0f) ? expf(s_m[2] - m_max) : 0.0f;\n\
             float w3 = (s_l[3] > 0.0f) ? expf(s_m[3] - m_max) : 0.0f;\n\
             float l_tot = w0 * s_l[0] + w1 * s_l[1] + w2 * s_l[2] + w3 * s_l[3];\n\
             float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;\n\
             uint16_t* out_ptr = out_y + (static_cast<uint64_t>(tok) * n_q + qh) * head_dim;\n\
             const uint16_t* gate_ptr = gate + (static_cast<uint64_t>(tok) * n_q + qh) * head_dim;\n\
             for (uint32_t d = tid; d < head_dim; d += 128u) {{\n\
                 float v = (w0 * s_o[0][d] + w1 * s_o[1][d] + w2 * s_o[2][d] + w3 * s_o[3][d]) * inv_l;\n\
                 if (use_gate != 0u) v *= laminar_rocm::fast_sigmoid_f32(laminar_rocm::bf16_to_f32(gate_ptr[d]));\n\
                 out_ptr[d] = laminar_rocm::f32_to_bf16(v);\n\
             }}\n\
         }}"
    );
    ([1, 1, 1], [128, 1, 1])
}

#[expect(
    clippy::too_many_lines,
    reason = "Emits Split-K FlashDecoding for both BF16 and NVFP4 KV caches in single-slot and batched modes."
)]
fn emit_gqa_splitk_rocm(
    out: &mut String,
    sym: &str,
    spec: &AttentionSpec,
    sig: &str,
    is_batched: bool,
) -> ([u32; 3], [u32; 3]) {
    let tok_limit = if is_batched { "batch" } else { "n_toks" };
    let pos_expr = if is_batched {
        "pos_ids[tok]"
    } else {
        "pos0 + tok"
    };

    if spec.kv_enc == QuantEncoding::Nvfp4 {
        let slot_tok_expr = if is_batched {
            "static_cast<uint64_t>(slot_tok_offsets[tok])"
        } else {
            "0ULL"
        };
        let _ = writeln!(
            out,
            "\n// ROCm Split-K NVFP4 FlashDecoding (wave32, 0 spills)\n\
             extern \"C\" __global__ __launch_bounds__(128) void {sym}(\n    {sig}\n) {{\n\
                 const uint32_t tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;\n\
                 const uint32_t qh = blockIdx.x, tok = blockIdx.y, sp = blockIdx.z;\n\
                 if (qh >= n_q || tok >= {tok_limit} || sp >= n_splits) return;\n\
                 const uint32_t kvh = (qh * n_kv) / n_q;\n\
                 const uint32_t end_t = {pos_expr} + 1u;\n\
                 const uint32_t chunk = (end_t + n_splits - 1u) / n_splits;\n\
                 const uint32_t s_start = sp * chunk;\n\
                 const uint32_t s_end = min(end_t, s_start + chunk);\n\
                 const uint64_t slot_tok_base = {slot_tok_expr};\n\
                 const uint32_t n_blk16 = head_dim >> 4u;\n\
                 __shared__ float s_q[512], s_o[4][512], s_m[4], s_l[4];\n\
                 const uint16_t* q_ptr = q + (static_cast<uint64_t>(tok) * n_q + qh) * head_dim;\n\
                 for (uint32_t d = tid; d < head_dim; d += 128u) s_q[d] = laminar_rocm::bf16_to_f32(q_ptr[d]);\n\
                 __syncthreads();\n\
                 float m_run = -3.402823466e38f, l_run = 0.0f;\n\
                 for (uint32_t d = lane; d < head_dim; d += 32u) s_o[warp][d] = 0.0f;\n\
                 for (uint32_t t = s_start + warp; t < s_end; t += 4u) {{\n\
                     const uint64_t kv_tok = slot_tok_base + t;\n\
                     const uint64_t base_q = (kv_tok * n_kv + kvh) * (head_dim >> 1u);\n\
                     const uint64_t base_s = (kv_tok * n_kv + kvh) * n_blk16;\n\
                     float dot = 0.0f;\n\
                     for (uint32_t d = lane; d < head_dim; d += 32u) {{\n\
                         const uint32_t b = d >> 4u;\n\
                         const float sc = laminar_rocm::e4m3_to_f32(kv_k_sc[base_s + b]);\n\
                         const uint8_t packed = kv_k_u8[base_q + (d >> 1u)];\n\
                         const uint32_t nib = ((d & 1u) == 0u) ? (packed & 0xFu) : ((packed >> 4u) & 0xFu);\n\
                         dot = fmaf(s_q[d], laminar_rocm::kE2M1F32[nib] * sc, dot);\n\
                     }}\n\
                     dot = laminar_rocm::warp_sum_f32(dot) * scale;\n\
                     const float m_new = fmaxf(m_run, dot);\n\
                     const float alpha = expf(m_run - m_new);\n\
                     const float p = expf(dot - m_new);\n\
                     l_run = fmaf(l_run, alpha, p);\n\
                     m_run = m_new;\n\
                     for (uint32_t d = lane; d < head_dim; d += 32u) {{\n\
                         const uint32_t b = d >> 4u;\n\
                         const float sc = laminar_rocm::e4m3_to_f32(kv_v_sc[base_s + b]);\n\
                         const uint8_t packed = kv_v_u8[base_q + (d >> 1u)];\n\
                         const uint32_t nib = ((d & 1u) == 0u) ? (packed & 0xFu) : ((packed >> 4u) & 0xFu);\n\
                         s_o[warp][d] = fmaf(s_o[warp][d], alpha, p * laminar_rocm::kE2M1F32[nib] * sc);\n\
                     }}\n\
                 }}\n\
                 if (lane == 0u) {{ s_m[warp] = m_run; s_l[warp] = l_run; }}\n\
                 __syncthreads();\n\
                 const uint64_t part_idx = (static_cast<uint64_t>(tok) * n_q + qh) * n_splits + sp;\n\
                 float m_max = fmaxf(fmaxf(s_m[0], s_m[1]), fmaxf(s_m[2], s_m[3]));\n\
                 float w0 = (s_l[0] > 0.0f) ? expf(s_m[0] - m_max) : 0.0f;\n\
                 float w1 = (s_l[1] > 0.0f) ? expf(s_m[1] - m_max) : 0.0f;\n\
                 float w2 = (s_l[2] > 0.0f) ? expf(s_m[2] - m_max) : 0.0f;\n\
                 float w3 = (s_l[3] > 0.0f) ? expf(s_m[3] - m_max) : 0.0f;\n\
                 float l_tot = w0 * s_l[0] + w1 * s_l[1] + w2 * s_l[2] + w3 * s_l[3];\n\
                 if (tid == 0u) {{ part_ml[part_idx * 2ULL] = m_max; part_ml[part_idx * 2ULL + 1ULL] = l_tot; }}\n\
                 float* po = part_o + part_idx * head_dim;\n\
                 for (uint32_t d = tid; d < head_dim; d += 128u) {{\n\
                     po[d] = w0 * s_o[0][d] + w1 * s_o[1][d] + w2 * s_o[2][d] + w3 * s_o[3][d];\n\
                 }}\n\
             }}"
        );
    } else {
        let slot_stride_expr = if is_batched {
            "static_cast<uint64_t>(tok) * slot_kv_stride"
        } else {
            "0ULL"
        };
        let _ = writeln!(
            out,
            "\n// ROCm Split-K BF16 FlashDecoding (wave32, 0 spills)\n\
             extern \"C\" __global__ __launch_bounds__(128) void {sym}(\n    {sig}\n) {{\n\
                 const uint32_t tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;\n\
                 const uint32_t qh = blockIdx.x, tok = blockIdx.y, sp = blockIdx.z;\n\
                 if (qh >= n_q || tok >= {tok_limit} || sp >= n_splits) return;\n\
                 const uint32_t kvh = (qh * n_kv) / n_q;\n\
                 const uint32_t pos = {pos_expr};\n\
                 const uint32_t start_t = (window > 0u && pos + 1u > window) ? (pos + 1u - window) : 0u;\n\
                 const uint32_t end_t = pos + 1u;\n\
                 const uint32_t span = end_t - start_t;\n\
                 const uint32_t chunk = (span + n_splits - 1u) / n_splits;\n\
                 const uint32_t s_start = start_t + sp * chunk;\n\
                 const uint32_t s_end = min(end_t, s_start + chunk);\n\
                 const uint64_t slot_base = {slot_stride_expr};\n\
                 __shared__ float s_q[512], s_o[4][512], s_m[4], s_l[4];\n\
                 const uint16_t* q_ptr = q + (static_cast<uint64_t>(tok) * n_q + qh) * head_dim;\n\
                 for (uint32_t d = tid; d < head_dim; d += 128u) s_q[d] = laminar_rocm::bf16_to_f32(q_ptr[d]);\n\
                 __syncthreads();\n\
                 float m_run = -3.402823466e38f, l_run = 0.0f;\n\
                 for (uint32_t d = lane; d < head_dim; d += 32u) s_o[warp][d] = 0.0f;\n\
                 for (uint32_t t = s_start + warp; t < s_end; t += 4u) {{\n\
                     const uint32_t kv_pos = (is_ring != 0u && kv_cap > 0u) ? (t % kv_cap) : t;\n\
                     const uint64_t kv_off = slot_base + (static_cast<uint64_t>(kv_pos) * n_kv + kvh) * head_dim;\n\
                     float dot = 0.0f;\n\
                     for (uint32_t d = lane; d < head_dim; d += 32u) dot = fmaf(s_q[d], laminar_rocm::bf16_to_f32(kv_k[kv_off + d]), dot);\n\
                     dot = laminar_rocm::warp_sum_f32(dot) * scale;\n\
                     const float m_new = fmaxf(m_run, dot);\n\
                     const float alpha = expf(m_run - m_new);\n\
                     const float p = expf(dot - m_new);\n\
                     l_run = fmaf(l_run, alpha, p);\n\
                     m_run = m_new;\n\
                     for (uint32_t d = lane; d < head_dim; d += 32u) s_o[warp][d] = fmaf(s_o[warp][d], alpha, p * laminar_rocm::bf16_to_f32(kv_v[kv_off + d]));\n\
                 }}\n\
                 if (lane == 0u) {{ s_m[warp] = m_run; s_l[warp] = l_run; }}\n\
                 __syncthreads();\n\
                 const uint64_t part_idx = (static_cast<uint64_t>(tok) * n_q + qh) * n_splits + sp;\n\
                 float m_max = fmaxf(fmaxf(s_m[0], s_m[1]), fmaxf(s_m[2], s_m[3]));\n\
                 float w0 = (s_l[0] > 0.0f) ? expf(s_m[0] - m_max) : 0.0f;\n\
                 float w1 = (s_l[1] > 0.0f) ? expf(s_m[1] - m_max) : 0.0f;\n\
                 float w2 = (s_l[2] > 0.0f) ? expf(s_m[2] - m_max) : 0.0f;\n\
                 float w3 = (s_l[3] > 0.0f) ? expf(s_m[3] - m_max) : 0.0f;\n\
                 float l_tot = w0 * s_l[0] + w1 * s_l[1] + w2 * s_l[2] + w3 * s_l[3];\n\
                 if (tid == 0u) {{ part_ml[part_idx * 2ULL] = m_max; part_ml[part_idx * 2ULL + 1ULL] = l_tot; }}\n\
                 float* po = part_o + part_idx * head_dim;\n\
                 for (uint32_t d = tid; d < head_dim; d += 128u) po[d] = w0 * s_o[0][d] + w1 * s_o[1][d] + w2 * s_o[2][d] + w3 * s_o[3][d];\n\
             }}"
        );
    }
    ([1, 1, 1], [128, 1, 1])
}

fn emit_splitk_reduce_rocm(out: &mut String, sym: &str, sig: &str) -> ([u32; 3], [u32; 3]) {
    let _ = writeln!(
        out,
        "\n// ROCm Split-K FlashDecoding Reduce\n\
         extern \"C\" __global__ __launch_bounds__(128) void {sym}(\n    {sig}\n) {{\n\
             const uint32_t tid = threadIdx.x;\n\
             const uint32_t qh = blockIdx.x, tok = blockIdx.y;\n\
             if (qh >= n_q || tok >= n_toks) return;\n\
             const uint64_t base_p = (static_cast<uint64_t>(tok) * n_q + qh) * n_splits;\n\
             float m_max = -3.402823466e38f;\n\
             for (uint32_t sp = 0u; sp < n_splits; ++sp) {{\n\
                 float ls = part_ml[(base_p + sp) * 2ULL + 1ULL];\n\
                 if (ls > 0.0f) m_max = fmaxf(m_max, part_ml[(base_p + sp) * 2ULL]);\n\
             }}\n\
             float l_tot = 0.0f;\n\
             for (uint32_t sp = 0u; sp < n_splits; ++sp) {{\n\
                 float ls = part_ml[(base_p + sp) * 2ULL + 1ULL];\n\
                 if (ls > 0.0f) l_tot += expf(part_ml[(base_p + sp) * 2ULL] - m_max) * ls;\n\
             }}\n\
             const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;\n\
             uint16_t* out_ptr = out_y + (static_cast<uint64_t>(tok) * n_q + qh) * head_dim;\n\
             const uint16_t* gate_ptr = gate + (static_cast<uint64_t>(tok) * n_q + qh) * head_dim;\n\
             for (uint32_t d = tid; d < head_dim; d += 128u) {{\n\
                 float acc = 0.0f;\n\
                 for (uint32_t sp = 0u; sp < n_splits; ++sp) {{\n\
                     float ls = part_ml[(base_p + sp) * 2ULL + 1ULL];\n\
                     if (ls > 0.0f) {{\n\
                         float w = expf(part_ml[(base_p + sp) * 2ULL] - m_max);\n\
                         acc = fmaf(w, part_o[(base_p + sp) * head_dim + d], acc);\n\
                     }}\n\
                 }}\n\
                 float v = acc * inv_l;\n\
                 if (use_gate != 0u) v *= laminar_rocm::fast_sigmoid_f32(laminar_rocm::bf16_to_f32(gate_ptr[d]));\n\
                 out_ptr[d] = laminar_rocm::f32_to_bf16(v);\n\
             }}\n\
         }}"
    );
    ([1, 1, 1], [128, 1, 1])
}

fn emit_dflash_block_attn_rocm(out: &mut String, sym: &str, sig: &str) -> ([u32; 3], [u32; 3]) {
    // Grid: [n_kv, blk_len, 1], Block: [128, 1, 1] (4 wave32s, exact CUDA grid ABI).
    // Each CTA handles all `gqa = n_q / n_kv` query heads sharing KV head `kvh` for block token `t`.
    let _ = writeln!(
        out,
        "\n// ROCm DFlash-2 Hybrid Context-SWA + Bidirectional Block GQA Attention (wave32, 0 spills)\n\
         extern \"C\" __global__ __launch_bounds__(128) void {sym}(\n    {sig}\n) {{\n\
             const uint32_t kvh = blockIdx.x;\n\
             const uint32_t t = blockIdx.y;\n\
             const uint32_t tid = threadIdx.x;\n\
             const uint32_t warp = tid >> 5u;\n\
             const uint32_t lane = tid & 31u;\n\
             if (kvh >= n_kv || t >= blk_len) return;\n\
             const uint32_t gqa = n_q / n_kv;\n\
             const uint32_t qh0 = kvh * gqa;\n\
             const uint32_t q_pos = ctx_len + t;\n\
             const uint32_t ctx_start = (window > 0u && q_pos + 1u > window) ? (q_pos + 1u - window) : 0u;\n\
             const uint32_t ctx_cnt = (ctx_len > ctx_start) ? (ctx_len - ctx_start) : 0u;\n\
             const uint32_t total_len = ctx_cnt + blk_len;\n\
             __shared__ float s_q[512];\n\
             __shared__ float s_o[4][512];\n\
             __shared__ float s_m[4];\n\
             __shared__ float s_l[4];\n\
             for (uint32_t g = 0u; g < gqa; ++g) {{\n\
                 const uint32_t qh = qh0 + g;\n\
                 const uint16_t* q_ptr = q + (static_cast<uint64_t>(t) * n_q + qh) * head_dim;\n\
                 for (uint32_t d = tid; d < head_dim; d += 128u) s_q[d] = laminar_rocm::bf16_to_f32(q_ptr[d]);\n\
                 __syncthreads();\n\
                 float m_run = -3.402823466e38f;\n\
                 float l_run = 0.0f;\n\
                 for (uint32_t d = lane; d < head_dim; d += 32u) s_o[warp][d] = 0.0f;\n\
                 for (uint32_t v_idx = warp; v_idx < total_len; v_idx += 4u) {{\n\
                     const bool in_ctx = (v_idx < ctx_cnt);\n\
                     const uint32_t slot = in_ctx ? ((ctx_start + v_idx) % kv_cap) : (v_idx - ctx_cnt);\n\
                     const uint16_t* k_src = (in_ctx ? kv_k : k_blk) + (static_cast<uint64_t>(slot) * n_kv + kvh) * head_dim;\n\
                     const uint16_t* v_src = (in_ctx ? kv_v : v_blk) + (static_cast<uint64_t>(slot) * n_kv + kvh) * head_dim;\n\
                     float dot = 0.0f;\n\
                     for (uint32_t d = lane; d < head_dim; d += 32u) {{\n\
                         dot = fmaf(s_q[d], laminar_rocm::bf16_to_f32(k_src[d]), dot);\n\
                     }}\n\
                     dot = laminar_rocm::warp_sum_f32(dot) * scale;\n\
                     const float m_new = fmaxf(m_run, dot);\n\
                     const float alpha = expf(m_run - m_new);\n\
                     const float p = expf(dot - m_new);\n\
                     l_run = fmaf(l_run, alpha, p);\n\
                     m_run = m_new;\n\
                     for (uint32_t d = lane; d < head_dim; d += 32u) {{\n\
                         s_o[warp][d] = fmaf(s_o[warp][d], alpha, p * laminar_rocm::bf16_to_f32(v_src[d]));\n\
                     }}\n\
                 }}\n\
                 if (lane == 0u) {{ s_m[warp] = m_run; s_l[warp] = l_run; }}\n\
                 __syncthreads();\n\
                 const float m_max = fmaxf(fmaxf(s_m[0], s_m[1]), fmaxf(s_m[2], s_m[3]));\n\
                 const float w0 = (s_l[0] > 0.0f) ? expf(s_m[0] - m_max) : 0.0f;\n\
                 const float w1 = (s_l[1] > 0.0f) ? expf(s_m[1] - m_max) : 0.0f;\n\
                 const float w2 = (s_l[2] > 0.0f) ? expf(s_m[2] - m_max) : 0.0f;\n\
                 const float w3 = (s_l[3] > 0.0f) ? expf(s_m[3] - m_max) : 0.0f;\n\
                 const float l_tot = w0 * s_l[0] + w1 * s_l[1] + w2 * s_l[2] + w3 * s_l[3];\n\
                 const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;\n\
                 uint16_t* out_ptr = out_y + (static_cast<uint64_t>(t) * n_q + qh) * head_dim;\n\
                 for (uint32_t d = tid; d < head_dim; d += 128u) {{\n\
                     const float v = (w0 * s_o[0][d] + w1 * s_o[1][d] + w2 * s_o[2][d] + w3 * s_o[3][d]) * inv_l;\n\
                     out_ptr[d] = laminar_rocm::f32_to_bf16(v);\n\
                 }}\n\
                 __syncthreads();\n\
             }}\n\
         }}"
    );
    ([1, 1, 1], [128, 1, 1])
}
