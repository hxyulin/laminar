//! MSL 3.1+ (Metal 3.1 & Apple10 Metal 4.0) macro-fused kernels for hyper-connected decoder
//! residual streams and shared-KV NVFP4 SWA writes:
//! - `laminar_mhc_post_and_pre_rmsnorm_hc4_bf16`: Fuses 1- or 2-branch `mhc_post` update +
//!   `mhc_pre` collapse + `RMSNorm` in a single pass (`hc == 4`, `dim % 4 == 0`).
//! - `laminar_wkv_norm_rope_swa_nvfp4_hd512`: Fuses `RMSNorm` + tail interleaved partial RoPE
//!   (`[512 - rope_dim .. 512)`) + block-16 NVFP4 quantization + SWA ring/undo/stage write in a
//!   single 256-thread threadgroup per token (`head_dim == 512`).

const METAL4_MACRO_FUSED_MSL: &str = r"
// --- Laminar MSL 3.1+ Macro-Fused mHC Post+Pre+RMSNorm & WKV Norm+RoPE+NVFP4 SWA ---
struct LaminarMhcPostPreRmsParams {
    uint n_tokens;
    uint dim;
    uint has_branch_b;
    float eps;
};

struct LaminarWkvNormRopeSwaNvfp4Params {
    uint n_rows;
    uint head_dim;
    uint rope_dim;
    uint start_pos;
    uint win_size;
    uint write_ring;
    uint record_undo;
    uint do_stage;
    uint stage_row_offset;
    float eps;
};

namespace laminar_m4_macro_fused {

static inline float e4m3_to_f32(uchar bits) {
    uint b = uint(bits);
    uint sign = (b & 0x80u) << 24u;
    uint em = b & 0x7fu;
    float norm = as_type<float>(sign | ((em + 960u) << 20u));
    float sub = as_type<float>(sign | as_type<uint>(float(em) * 0.001953125f));
    return select(select(norm, sub, em < 8u), 0.0f, em == 127u);
}

static inline uchar f32_to_fp8_e4m3_bits(float v) {
    uint sign = (v < 0.0f) ? 0x80u : 0u;
    float a = clamp(abs(v), 0.0f, 448.0f);
    if (a < 0.015625f) {
        int sm = int(rint(a * 512.0f));
        if (sm <= 0) return uchar(sign);
        if (sm >= 8) return uchar(sign | (1u << 3u));
        return uchar(sign | uint(sm));
    }
    int e;
    float m = frexp(a, e);
    int exp_biased = e + 6;
    int mant = int(rint((m * 2.0f - 1.0f) * 8.0f));
    if (mant >= 8) { mant = 0; exp_biased += 1; }
    if (exp_biased >= 15) { exp_biased = 15; if (mant > 6) mant = 6; }
    return uchar(sign | (uint(exp_biased) << 3u) | uint(mant));
}

static inline uchar f32_to_e2m1_nibble(float v) {
    uchar sign = (v < 0.0f) ? 8u : 0u;
    float a = min(abs(v), 6.0f);
    uchar code = (a < 0.25f) ? 0u : (a < 0.75f) ? 1u : (a < 1.25f) ? 2u :
                 (a < 1.75f) ? 3u : (a < 2.50f) ? 4u : (a < 3.50f) ? 5u :
                 (a < 5.00f) ? 6u : 7u;
    return uchar(sign | code);
}

} // namespace laminar_m4_macro_fused

kernel void laminar_mhc_post_and_pre_rmsnorm_hc4_bf16(
    device const bfloat* h_in [[buffer(0)]],
    device const bfloat* branch_a [[buffer(1)]],
    device const bfloat* branch_b [[buffer(2)]],
    device const float* post [[buffer(3)]],
    device const float* comb [[buffer(4)]],
    device const float* pre_mix [[buffer(5)]],
    device const bfloat* norm_w [[buffer(6)]],
    device bfloat* h_out [[buffer(7)]],
    device bfloat* x_out [[buffer(8)]],
    constant LaminarMhcPostPreRmsParams& p [[buffer(9)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint t = tgid;
    if (t >= p.n_tokens) return;

    ulong dim_u64 = ulong(p.dim);
    ulong h_t_base = ulong(t) * 4ul * dim_u64;
    ulong br_t_base = ulong(t) * dim_u64;

    float p0 = post[ulong(t) * 4ul + 0ul];
    float p1 = post[ulong(t) * 4ul + 1ul];
    float p2 = post[ulong(t) * 4ul + 2ul];
    float p3 = post[ulong(t) * 4ul + 3ul];

    ulong cb = ulong(t) * 16ul;
    float c00 = comb[cb + 0ul],  c01 = comb[cb + 1ul],  c02 = comb[cb + 2ul],  c03 = comb[cb + 3ul];
    float c10 = comb[cb + 4ul],  c11 = comb[cb + 5ul],  c12 = comb[cb + 6ul],  c13 = comb[cb + 7ul];
    float c20 = comb[cb + 8ul],  c21 = comb[cb + 9ul],  c22 = comb[cb + 10ul], c23 = comb[cb + 11ul];
    float c30 = comb[cb + 12ul], c31 = comb[cb + 13ul], c32 = comb[cb + 14ul], c33 = comb[cb + 15ul];

    float m0 = pre_mix[ulong(t) * 4ul + 0ul];
    float m1 = pre_mix[ulong(t) * 4ul + 1ul];
    float m2 = pre_mix[ulong(t) * 4ul + 2ul];
    float m3 = pre_mix[ulong(t) * 4ul + 3ul];

    // Up to 8 vec4s/thread covers dim <= 8192 cleanly in registers without reload.
    float4 pre_reg[8];
    uint n_vec4 = p.dim >> 2u;
    float ss = 0.0f;
    uint k_it = 0u;
    for (uint v = tid; v < n_vec4; v += 256u) {
        ulong d4 = ulong(v) << 2ul;
        float4 br = float4(*(device const bfloat4*)(branch_a + br_t_base + d4));
        if (p.has_branch_b != 0u) {
            br += float4(*(device const bfloat4*)(branch_b + br_t_base + d4));
        }
        float4 r0 = float4(*(device const bfloat4*)(h_in + h_t_base + 0ul * dim_u64 + d4));
        float4 r1 = float4(*(device const bfloat4*)(h_in + h_t_base + 1ul * dim_u64 + d4));
        float4 r2 = float4(*(device const bfloat4*)(h_in + h_t_base + 2ul * dim_u64 + d4));
        float4 r3 = float4(*(device const bfloat4*)(h_in + h_t_base + 3ul * dim_u64 + d4));

        bfloat4 o0 = bfloat4(fma(r3, float4(c30), fma(r2, float4(c20), fma(r1, float4(c10), fma(r0, float4(c00), br * p0)))));
        bfloat4 o1 = bfloat4(fma(r3, float4(c31), fma(r2, float4(c21), fma(r1, float4(c11), fma(r0, float4(c01), br * p1)))));
        bfloat4 o2 = bfloat4(fma(r3, float4(c32), fma(r2, float4(c22), fma(r1, float4(c12), fma(r0, float4(c02), br * p2)))));
        bfloat4 o3 = bfloat4(fma(r3, float4(c33), fma(r2, float4(c23), fma(r1, float4(c13), fma(r0, float4(c03), br * p3)))));

        *(device bfloat4*)(h_out + h_t_base + 0ul * dim_u64 + d4) = o0;
        *(device bfloat4*)(h_out + h_t_base + 1ul * dim_u64 + d4) = o1;
        *(device bfloat4*)(h_out + h_t_base + 2ul * dim_u64 + d4) = o2;
        *(device bfloat4*)(h_out + h_t_base + 3ul * dim_u64 + d4) = o3;

        float4 pv = float4(bfloat4(fma(float4(o3), float4(m3), fma(float4(o2), float4(m2), fma(float4(o1), float4(m1), float4(o0) * m0)))));
        ss += dot(pv, pv);
        if (k_it < 8u) {
            pre_reg[k_it] = pv;
        }
        k_it += 1u;
    }

    threadgroup float s_red[8];
    float sg_s = simd_sum(ss);
    if (lane == 0u) s_red[sg] = sg_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum((lane < 8u) ? s_red[lane] : 0.0f);
        if (lane == 0u) s_red[0] = rsqrt(tot / float(p.dim) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = s_red[0];

    k_it = 0u;
    for (uint v = tid; v < n_vec4; v += 256u) {
        ulong d4 = ulong(v) << 2ul;
        float4 pv;
        if (k_it < 8u) {
            pv = pre_reg[k_it];
        } else {
            float4 o0 = float4(*(device const bfloat4*)(h_out + h_t_base + 0ul * dim_u64 + d4));
            float4 o1 = float4(*(device const bfloat4*)(h_out + h_t_base + 1ul * dim_u64 + d4));
            float4 o2 = float4(*(device const bfloat4*)(h_out + h_t_base + 2ul * dim_u64 + d4));
            float4 o3 = float4(*(device const bfloat4*)(h_out + h_t_base + 3ul * dim_u64 + d4));
            pv = float4(bfloat4(fma(o3, float4(m3), fma(o2, float4(m2), fma(o1, float4(m1), o0 * m0)))));
        }
        float4 w = float4(*(device const bfloat4*)(norm_w + d4));
        *(device bfloat4*)(x_out + br_t_base + d4) = bfloat4((pv * inv) * w);
        k_it += 1u;
    }
}

kernel void laminar_wkv_norm_rope_swa_nvfp4_hd512(
    device const bfloat* wkv_raw [[buffer(0)]],
    device const bfloat* kv_norm_w [[buffer(1)]],
    device const float* cos_tbl [[buffer(2)]],
    device const float* sin_tbl [[buffer(3)]],
    device const uint* pos_ids [[buffer(4)]],
    device uchar* ring_q [[buffer(5)]],
    device uchar* ring_s [[buffer(6)]],
    device uchar* undo_q [[buffer(7)]],
    device uchar* undo_s [[buffer(8)]],
    device uchar* stage_q [[buffer(9)]],
    device uchar* stage_s [[buffer(10)]],
    constant LaminarWkvNormRopeSwaNvfp4Params& p [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint t = tgid;
    if (t >= p.n_rows) return;

    threadgroup float s_v[512];
    threadgroup float s_red[8];

    ulong row_off = ulong(t) * 512ul;
    uint i0 = tid;
    uint i1 = tid + 256u;
    float x0 = float(wkv_raw[row_off + ulong(i0)]);
    float x1 = float(wkv_raw[row_off + ulong(i1)]);
    float ss = fma(x0, x0, x1 * x1);
    float sg_s = simd_sum(ss);
    if (lane == 0u) s_red[sg] = sg_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum((lane < 8u) ? s_red[lane] : 0.0f);
        if (lane == 0u) s_red[0] = rsqrt(tot * (1.0f / 512.0f) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = s_red[0];

    s_v[i0] = float(bfloat((x0 * inv) * float(kv_norm_w[i0])));
    s_v[i1] = float(bfloat((x1 * inv) * float(kv_norm_w[i1])));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Interleaved partial RoPE on tail [512 - rope_dim .. 512) in TG SRAM.
    uint half_rope = p.rope_dim >> 1u;
    if (tid < half_rope) {
        uint rope_start = 512u - p.rope_dim;
        uint pos = pos_ids[t];
        ulong cs_idx = ulong(pos) * ulong(half_rope) + ulong(tid);
        float c = cos_tbl[cs_idx];
        float s = sin_tbl[cs_idx];
        uint idx0 = rope_start + tid * 2u;
        float a = s_v[idx0];
        float b = s_v[idx0 + 1u];
        s_v[idx0]      = float(bfloat(fma(a, c, -b * s)));
        s_v[idx0 + 1u] = float(bfloat(fma(a, s,  b * c)));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Quantize 32 blocks of 16 -> NVFP4 + E4M3 scale (1 full simdgroup, tid < 32).
    if (tid < 32u) {
        uint b = tid;
        float blk[16];
        float bmax = 0.01171875f;
        uint b_off = b << 4u;
        #pragma unroll
        for (uint j = 0u; j < 16u; ++j) {
            float v = s_v[b_off + j];
            blk[j] = v;
            bmax = max(bmax, fabs(v));
        }
        uchar sc_u8 = laminar_m4_macro_fused::f32_to_fp8_e4m3_bits(min(bmax / 6.0f, 448.0f));
        float sc = laminar_m4_macro_fused::e4m3_to_f32(sc_u8);
        float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;

        uchar qbytes[8];
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            uchar q0 = laminar_m4_macro_fused::f32_to_e2m1_nibble(blk[j << 1u] * inv_sc);
            uchar q1 = laminar_m4_macro_fused::f32_to_e2m1_nibble(blk[(j << 1u) + 1u] * inv_sc);
            qbytes[j] = uchar(uint(q0) | (uint(q1) << 4u));
        }

        ulong q_off = ulong(b << 3u);
        if (p.write_ring != 0u) {
            uint slot = (p.start_pos + t) % p.win_size;
            ulong rq_base = ulong(slot) * 256ul;
            ulong rs_base = ulong(slot) * 32ul;
            if (p.record_undo != 0u) {
                ulong uq_base = ulong(t) * 256ul;
                ulong us_base = ulong(t) * 32ul;
                undo_s[us_base + ulong(b)] = ring_s[rs_base + ulong(b)];
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) {
                    undo_q[uq_base + q_off + ulong(j)] = ring_q[rq_base + q_off + ulong(j)];
                }
            }
            ring_s[rs_base + ulong(b)] = sc_u8;
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                ring_q[rq_base + q_off + ulong(j)] = qbytes[j];
            }
        }
        if (p.do_stage != 0u) {
            ulong sq_base = ulong(p.stage_row_offset + t) * 256ul;
            ulong ss_base = ulong(p.stage_row_offset + t) * 32ul;
            stage_s[ss_base + ulong(b)] = sc_u8;
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                stage_q[sq_base + q_off + ulong(j)] = qbytes[j];
            }
        }
    }
}
";

/// Emits the canonical MSL 3.1+ macro-fused `mhc_post_and_pre_rmsnorm_hc4_bf16` and
/// `wkv_norm_rope_swa_nvfp4_hd512` kernels into `out`.
pub(super) fn emit_metal4_macro_fused_kernels(out: &mut String) {
    out.push_str(METAL4_MACRO_FUSED_MSL);
}
