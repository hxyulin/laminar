//! Apple10 Metal 4 (`__METAL_VERSION__ >= 400`, `mpp::tensor_ops::matmul2d`) emitters for
//! shared-KV NVFP4 MQA FlashAttention (`hd = 512`, `32Q` and `64Q` query-head tiles):
//! - `laminar_sparse_kv_attn_32q_m4_nvfp4_hd512` (`BQ=32, BKV=16, HD=512`, 8 SGs = 256 threads)
//! - `laminar_sparse_kv_attn_64q_m4_nvfp4_hd512` (`BQ=64, BKV=16, HD=512`, 8 SGs = 256 threads)
//!
//! Dequantizes each `BKV=16` NVFP4 KV block ONCE into `16 KiB` `threadgroup half s_kv[16 * 512]`
//! and shares it across `32` or `64` MQA query heads for both `Q @ K^T` (`BK=128`) and `P @ V` via
//! 8-SG `mpp::tensor_ops::matmul2d`, including SWA ring-wrap, sparse compressed top-K KV indices,
//! learned per-head `attn_sink` logits, and an optional fused inverse tail interleaved RoPE
//! epilogue (`inv_rope_dim` in `1..=64` on `[512 - inv_rope_dim .. 512)`).

const METAL4_SPARSE_KV_ATTN_NVFP4_MSL: &str = r"
// --- Laminar Apple10 Metal 4 Shared-KV NVFP4 FlashAttention (hd=512, 32Q & 64Q MQA) ---
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400 && defined(__HAVE_TENSOR__)

struct LaminarSparseKvAttnNvfp4M4Params {
    uint n_tokens;
    uint n_heads;
    uint start_pos;
    uint win;
    uint n_comp_slots;
    uint comp_len;
    uint wrapped;
    float softmax_scale;
    uint inv_rope_dim;
};

namespace laminar_m4_attn {

constant float E4M3_POS_FN_F[128] = {
    0.0f, 0.001953125f, 0.00390625f, 0.005859375f, 0.0078125f, 0.009765625f, 0.01171875f, 0.013671875f,
    0.015625f, 0.017578125f, 0.01953125f, 0.021484375f, 0.0234375f, 0.025390625f, 0.02734375f, 0.029296875f,
    0.03125f, 0.03515625f, 0.0390625f, 0.04296875f, 0.046875f, 0.05078125f, 0.0546875f, 0.05859375f,
    0.0625f, 0.0703125f, 0.078125f, 0.0859375f, 0.09375f, 0.1015625f, 0.109375f, 0.1171875f,
    0.125f, 0.140625f, 0.15625f, 0.171875f, 0.1875f, 0.203125f, 0.21875f, 0.234375f,
    0.25f, 0.28125f, 0.3125f, 0.34375f, 0.375f, 0.40625f, 0.4375f, 0.46875f,
    0.5f, 0.5625f, 0.625f, 0.6875f, 0.75f, 0.8125f, 0.875f, 0.9375f,
    1.0f, 1.125f, 1.25f, 1.375f, 1.5f, 1.625f, 1.75f, 1.875f,
    2.0f, 2.25f, 2.5f, 2.75f, 3.0f, 3.25f, 3.5f, 3.75f,
    4.0f, 4.5f, 5.0f, 5.5f, 6.0f, 6.5f, 7.0f, 7.5f,
    8.0f, 9.0f, 10.0f, 11.0f, 12.0f, 13.0f, 14.0f, 15.0f,
    16.0f, 18.0f, 20.0f, 22.0f, 24.0f, 26.0f, 28.0f, 30.0f,
    32.0f, 36.0f, 40.0f, 44.0f, 48.0f, 52.0f, 56.0f, 60.0f,
    64.0f, 72.0f, 80.0f, 88.0f, 96.0f, 104.0f, 112.0f, 120.0f,
    128.0f, 144.0f, 160.0f, 176.0f, 192.0f, 208.0f, 224.0f, 240.0f,
    256.0f, 288.0f, 320.0f, 352.0f, 384.0f, 416.0f, 448.0f, 0.0f,
};

constant half2 E2M1_PAIR_H2[256] = {
    half2(0.0h, 0.0h), half2(0.5h, 0.0h), half2(1.0h, 0.0h), half2(1.5h, 0.0h),
    half2(2.0h, 0.0h), half2(3.0h, 0.0h), half2(4.0h, 0.0h), half2(6.0h, 0.0h),
    half2(-0.0h, 0.0h), half2(-0.5h, 0.0h), half2(-1.0h, 0.0h), half2(-1.5h, 0.0h),
    half2(-2.0h, 0.0h), half2(-3.0h, 0.0h), half2(-4.0h, 0.0h), half2(-6.0h, 0.0h),
    half2(0.0h, 0.5h), half2(0.5h, 0.5h), half2(1.0h, 0.5h), half2(1.5h, 0.5h),
    half2(2.0h, 0.5h), half2(3.0h, 0.5h), half2(4.0h, 0.5h), half2(6.0h, 0.5h),
    half2(-0.0h, 0.5h), half2(-0.5h, 0.5h), half2(-1.0h, 0.5h), half2(-1.5h, 0.5h),
    half2(-2.0h, 0.5h), half2(-3.0h, 0.5h), half2(-4.0h, 0.5h), half2(-6.0h, 0.5h),
    half2(0.0h, 1.0h), half2(0.5h, 1.0h), half2(1.0h, 1.0h), half2(1.5h, 1.0h),
    half2(2.0h, 1.0h), half2(3.0h, 1.0h), half2(4.0h, 1.0h), half2(6.0h, 1.0h),
    half2(-0.0h, 1.0h), half2(-0.5h, 1.0h), half2(-1.0h, 1.0h), half2(-1.5h, 1.0h),
    half2(-2.0h, 1.0h), half2(-3.0h, 1.0h), half2(-4.0h, 1.0h), half2(-6.0h, 1.0h),
    half2(0.0h, 1.5h), half2(0.5h, 1.5h), half2(1.0h, 1.5h), half2(1.5h, 1.5h),
    half2(2.0h, 1.5h), half2(3.0h, 1.5h), half2(4.0h, 1.5h), half2(6.0h, 1.5h),
    half2(-0.0h, 1.5h), half2(-0.5h, 1.5h), half2(-1.0h, 1.5h), half2(-1.5h, 1.5h),
    half2(-2.0h, 1.5h), half2(-3.0h, 1.5h), half2(-4.0h, 1.5h), half2(-6.0h, 1.5h),
    half2(0.0h, 2.0h), half2(0.5h, 2.0h), half2(1.0h, 2.0h), half2(1.5h, 2.0h),
    half2(2.0h, 2.0h), half2(3.0h, 2.0h), half2(4.0h, 2.0h), half2(6.0h, 2.0h),
    half2(-0.0h, 2.0h), half2(-0.5h, 2.0h), half2(-1.0h, 2.0h), half2(-1.5h, 2.0h),
    half2(-2.0h, 2.0h), half2(-3.0h, 2.0h), half2(-4.0h, 2.0h), half2(-6.0h, 2.0h),
    half2(0.0h, 3.0h), half2(0.5h, 3.0h), half2(1.0h, 3.0h), half2(1.5h, 3.0h),
    half2(2.0h, 3.0h), half2(3.0h, 3.0h), half2(4.0h, 3.0h), half2(6.0h, 3.0h),
    half2(-0.0h, 3.0h), half2(-0.5h, 3.0h), half2(-1.0h, 3.0h), half2(-1.5h, 3.0h),
    half2(-2.0h, 3.0h), half2(-3.0h, 3.0h), half2(-4.0h, 3.0h), half2(-6.0h, 3.0h),
    half2(0.0h, 4.0h), half2(0.5h, 4.0h), half2(1.0h, 4.0h), half2(1.5h, 4.0h),
    half2(2.0h, 4.0h), half2(3.0h, 4.0h), half2(4.0h, 4.0h), half2(6.0h, 4.0h),
    half2(-0.0h, 4.0h), half2(-0.5h, 4.0h), half2(-1.0h, 4.0h), half2(-1.5h, 4.0h),
    half2(-2.0h, 4.0h), half2(-3.0h, 4.0h), half2(-4.0h, 4.0h), half2(-6.0h, 4.0h),
    half2(0.0h, 6.0h), half2(0.5h, 6.0h), half2(1.0h, 6.0h), half2(1.5h, 6.0h),
    half2(2.0h, 6.0h), half2(3.0h, 6.0h), half2(4.0h, 6.0h), half2(6.0h, 6.0h),
    half2(-0.0h, 6.0h), half2(-0.5h, 6.0h), half2(-1.0h, 6.0h), half2(-1.5h, 6.0h),
    half2(-2.0h, 6.0h), half2(-3.0h, 6.0h), half2(-4.0h, 6.0h), half2(-6.0h, 6.0h),
    half2(0.0h, -0.0h), half2(0.5h, -0.0h), half2(1.0h, -0.0h), half2(1.5h, -0.0h),
    half2(2.0h, -0.0h), half2(3.0h, -0.0h), half2(4.0h, -0.0h), half2(6.0h, -0.0h),
    half2(-0.0h, -0.0h), half2(-0.5h, -0.0h), half2(-1.0h, -0.0h), half2(-1.5h, -0.0h),
    half2(-2.0h, -0.0h), half2(-3.0h, -0.0h), half2(-4.0h, -0.0h), half2(-6.0h, -0.0h),
    half2(0.0h, -0.5h), half2(0.5h, -0.5h), half2(1.0h, -0.5h), half2(1.5h, -0.5h),
    half2(2.0h, -0.5h), half2(3.0h, -0.5h), half2(4.0h, -0.5h), half2(6.0h, -0.5h),
    half2(-0.0h, -0.5h), half2(-0.5h, -0.5h), half2(-1.0h, -0.5h), half2(-1.5h, -0.5h),
    half2(-2.0h, -0.5h), half2(-3.0h, -0.5h), half2(-4.0h, -0.5h), half2(-6.0h, -0.5h),
    half2(0.0h, -1.0h), half2(0.5h, -1.0h), half2(1.0h, -1.0h), half2(1.5h, -1.0h),
    half2(2.0h, -1.0h), half2(3.0h, -1.0h), half2(4.0h, -1.0h), half2(6.0h, -1.0h),
    half2(-0.0h, -1.0h), half2(-0.5h, -1.0h), half2(-1.0h, -1.0h), half2(-1.5h, -1.0h),
    half2(-2.0h, -1.0h), half2(-3.0h, -1.0h), half2(-4.0h, -1.0h), half2(-6.0h, -1.0h),
    half2(0.0h, -1.5h), half2(0.5h, -1.5h), half2(1.0h, -1.5h), half2(1.5h, -1.5h),
    half2(2.0h, -1.5h), half2(3.0h, -1.5h), half2(4.0h, -1.5h), half2(6.0h, -1.5h),
    half2(-0.0h, -1.5h), half2(-0.5h, -1.5h), half2(-1.0h, -1.5h), half2(-1.5h, -1.5h),
    half2(-2.0h, -1.5h), half2(-3.0h, -1.5h), half2(-4.0h, -1.5h), half2(-6.0h, -1.5h),
    half2(0.0h, -2.0h), half2(0.5h, -2.0h), half2(1.0h, -2.0h), half2(1.5h, -2.0h),
    half2(2.0h, -2.0h), half2(3.0h, -2.0h), half2(4.0h, -2.0h), half2(6.0h, -2.0h),
    half2(-0.0h, -2.0h), half2(-0.5h, -2.0h), half2(-1.0h, -2.0h), half2(-1.5h, -2.0h),
    half2(-2.0h, -2.0h), half2(-3.0h, -2.0h), half2(-4.0h, -2.0h), half2(-6.0h, -2.0h),
    half2(0.0h, -3.0h), half2(0.5h, -3.0h), half2(1.0h, -3.0h), half2(1.5h, -3.0h),
    half2(2.0h, -3.0h), half2(3.0h, -3.0h), half2(4.0h, -3.0h), half2(6.0h, -3.0h),
    half2(-0.0h, -3.0h), half2(-0.5h, -3.0h), half2(-1.0h, -3.0h), half2(-1.5h, -3.0h),
    half2(-2.0h, -3.0h), half2(-3.0h, -3.0h), half2(-4.0h, -3.0h), half2(-6.0h, -3.0h),
    half2(0.0h, -4.0h), half2(0.5h, -4.0h), half2(1.0h, -4.0h), half2(1.5h, -4.0h),
    half2(2.0h, -4.0h), half2(3.0h, -4.0h), half2(4.0h, -4.0h), half2(6.0h, -4.0h),
    half2(-0.0h, -4.0h), half2(-0.5h, -4.0h), half2(-1.0h, -4.0h), half2(-1.5h, -4.0h),
    half2(-2.0h, -4.0h), half2(-3.0h, -4.0h), half2(-4.0h, -4.0h), half2(-6.0h, -4.0h),
    half2(0.0h, -6.0h), half2(0.5h, -6.0h), half2(1.0h, -6.0h), half2(1.5h, -6.0h),
    half2(2.0h, -6.0h), half2(3.0h, -6.0h), half2(4.0h, -6.0h), half2(6.0h, -6.0h),
    half2(-0.0h, -6.0h), half2(-0.5h, -6.0h), half2(-1.0h, -6.0h), half2(-1.5h, -6.0h),
    half2(-2.0h, -6.0h), half2(-3.0h, -6.0h), half2(-4.0h, -6.0h), half2(-6.0h, -6.0h),
};

template <uint BQ>
static inline void sparse_kv_attn_m4_nvfp4_hd512_run(
    device const bfloat* q,
    device const uchar* swa_q,
    device const uchar* swa_s,
    device const uchar* new_q,
    device const uchar* new_s,
    device const uchar* comp_q,
    device const uchar* comp_s,
    device const int* active_topk,
    device const float* attn_sink,
    device bfloat* out,
    device const float* cos_tbl,
    device const float* sin_tbl,
    device const uint* pos_ids,
    constant LaminarSparseKvAttnNvfp4M4Params& p,
    threadgroup float* s_kv_f32,
    threadgroup float* s_s,
    threadgroup half* s_p,
    threadgroup float* s_m,
    threadgroup float* s_l,
    threadgroup float* s_alpha,
    threadgroup int* s_row,
    threadgroup uint& s_any_valid,
    uint2 tgid,
    uint tid
) {
    constexpr uint BKV = 16u;
    uint h0 = tgid.x * BQ;
    uint t = tgid.y;
    if (h0 >= p.n_heads || t >= p.n_tokens) return;

    threadgroup half* s_kv = (threadgroup half*)s_kv_f32;
    if (tid < BQ) {
        s_m[tid] = -1.0000000150474662e30f;
        s_l[tid] = 0.0f;
    }

    constexpr auto desc_qk = mpp::tensor_ops::matmul2d_descriptor(
        BQ, BKV, 128, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
    );
    constexpr auto desc_pv = mpp::tensor_ops::matmul2d_descriptor(
        BQ, 64, BKV, false, false, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
    );
    mpp::tensor_ops::matmul2d<desc_qk, execution_simdgroups<8>> op_qk;
    mpp::tensor_ops::matmul2d<desc_pv, execution_simdgroups<8>> op_pv;

    auto tQ0 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
        const_cast<device bfloat*>(q) + (ulong(t) * ulong(p.n_heads) + ulong(h0)) * 512ul,
        dextents<int, 2>(512, int(min(BQ, p.n_heads - h0)))
    );
    auto tK_full = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(
        s_kv, dextents<int, 2>(512, int(BKV))
    );
    auto tP = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(
        s_p, dextents<int, 2>(int(BKV), int(BQ))
    );

    auto o0 = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tK_full.slice(0, 0)), float>();
    auto o1 = o0; auto o2 = o0; auto o3 = o0;
    auto o4 = o0; auto o5 = o0; auto o6 = o0; auto o7 = o0;
    #pragma clang loop unroll(full)
    for (int i = 0; i < o0.get_capacity(); ++i) {
        if (o0.is_valid_element(i)) {
            o0[i] = 0.0f; o1[i] = 0.0f; o2[i] = 0.0f; o3[i] = 0.0f;
            o4[i] = 0.0f; o5[i] = 0.0f; o6[i] = 0.0f; o7[i] = 0.0f;
        }
    }

    constexpr float LOG2E = 1.4426950408889634f;
    float scale_log2 = p.softmax_scale * LOG2E;

    // Phase 1: Sliding-window KV [0..valid_t)
    uint valid_t = min(p.start_pos + t + 1u, p.win);
    uint pos = p.start_pos + t;
    uint win_lo = (pos + 1u > p.win) ? (pos + 1u - p.win) : 0u;
    for (uint k0 = 0u; k0 < valid_t; k0 += BKV) {
        uint kb = min(BKV, valid_t - k0);
        for (uint blk = tid; blk < BKV * 32u; blk += 256u) {
            uint r = blk >> 5u;
            uint b = blk & 31u;
            threadgroup half4* dst = (threadgroup half4*)(&s_kv[r * 512u + b * 16u]);
            if (r < kb) {
                device const uchar* kq_ptr = swa_q;
                device const uchar* ks_ptr = swa_s;
                ulong kv_row;
                if (p.wrapped == 0u) {
                    kv_row = ulong(k0 + r);
                } else {
                    uint pr = win_lo + k0 + r;
                    bool is_n = (pr >= p.start_pos);
                    kq_ptr = is_n ? new_q : swa_q;
                    ks_ptr = is_n ? new_s : swa_s;
                    kv_row = ulong(is_n ? (pr - p.start_pos) : (pr % p.win));
                }
                half sc = half(E4M3_POS_FN_F[ks_ptr[kv_row * 32ul + ulong(b)] & 0x7Fu]);
                uint2 wq = *(device const uint2*)(kq_ptr + kv_row * 256ul + ulong(b) * 8ul);
                dst[0] = half4(E2M1_PAIR_H2[wq.x & 255u], E2M1_PAIR_H2[(wq.x >> 8u) & 255u]) * sc;
                dst[1] = half4(E2M1_PAIR_H2[(wq.x >> 16u) & 255u], E2M1_PAIR_H2[wq.x >> 24u]) * sc;
                dst[2] = half4(E2M1_PAIR_H2[wq.y & 255u], E2M1_PAIR_H2[(wq.y >> 8u) & 255u]) * sc;
                dst[3] = half4(E2M1_PAIR_H2[(wq.y >> 16u) & 255u], E2M1_PAIR_H2[wq.y >> 24u]) * sc;
            } else {
                dst[0] = half4(0.0h); dst[1] = half4(0.0h);
                dst[2] = half4(0.0h); dst[3] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto cs = op_qk.template get_destination_cooperative_tensor<decltype(tQ0.slice(0, 0)), decltype(tK_full.slice(0, 0)), float>();
        #pragma clang loop unroll(full)
        for (int i = 0; i < cs.get_capacity(); ++i) if (cs.is_valid_element(i)) cs[i] = 0.0f;
        #pragma unroll
        for (int d0 = 0; d0 < 512; d0 += 128) {
            auto tQ = tQ0.slice(d0, 0);
            auto tK = tK_full.slice(d0, 0);
            op_qk.run(tQ, tK, cs);
        }
        auto tS = tensor<threadgroup float, dextents<int, 2>, tensor_inline>(s_s, dextents<int, 2>(int(BKV), int(BQ)));
        cs.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < BQ) {
            float m_old = s_m[tid];
            float l_old = s_l[tid];
            float m_blk = m_old;
            for (uint j = 0u; j < kb; ++j) {
                m_blk = max(m_blk, s_s[tid * BKV + j] * scale_log2);
            }
            float alpha = (l_old > 0.0f) ? exp2(m_old - m_blk) : 0.0f;
            float l_new = l_old * alpha;
            for (uint j = 0u; j < BKV; ++j) {
                float w = (j < kb) ? exp2(s_s[tid * BKV + j] * scale_log2 - m_blk) : 0.0f;
                s_p[tid * BKV + j] = half(w);
                l_new += w;
            }
            s_m[tid] = m_blk;
            s_l[tid] = l_new;
            s_alpha[tid] = alpha;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (int i = 0; i < o0.get_capacity(); ++i) {
            if (o0.is_valid_element(i)) {
                auto idx = o0.get_multidimensional_index(i);
                float a = s_alpha[uint(idx[1])];
                o0[i] *= a; o1[i] *= a; o2[i] *= a; o3[i] *= a;
                o4[i] *= a; o5[i] *= a; o6[i] *= a; o7[i] *= a;
            }
        }
        { auto tV = tK_full.slice(0,   0); op_pv.run(tP, tV, o0); }
        { auto tV = tK_full.slice(64,  0); op_pv.run(tP, tV, o1); }
        { auto tV = tK_full.slice(128, 0); op_pv.run(tP, tV, o2); }
        { auto tV = tK_full.slice(192, 0); op_pv.run(tP, tV, o3); }
        { auto tV = tK_full.slice(256, 0); op_pv.run(tP, tV, o4); }
        { auto tV = tK_full.slice(320, 0); op_pv.run(tP, tV, o5); }
        { auto tV = tK_full.slice(384, 0); op_pv.run(tP, tV, o6); }
        { auto tV = tK_full.slice(448, 0); op_pv.run(tP, tV, o7); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Phase 2: Sparse compressed KV `active_topk` [0..comp_limit)
    uint comp_limit = min(p.n_comp_slots, p.comp_len);
    if (comp_limit > 0u) {
        ulong tk_base = ulong(t) * ulong(p.n_comp_slots);
        for (uint k0 = 0u; k0 < comp_limit; k0 += BKV) {
            if (tid < 32u) {
                uint ki = k0 + tid;
                int idx = (tid < BKV && ki < comp_limit) ? active_topk[tk_base + ulong(ki)] : -1;
                int v_row = (idx >= 0 && uint(idx) < p.comp_len) ? idx : -1;
                if (tid < BKV) s_row[tid] = v_row;
                uint any = simd_or(v_row >= 0 ? 1u : 0u);
                if (tid == 0u) s_any_valid = any;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (s_any_valid == 0u) break;

            for (uint blk = tid; blk < BKV * 32u; blk += 256u) {
                uint r = blk >> 5u;
                uint b = blk & 31u;
                threadgroup half4* dst = (threadgroup half4*)(&s_kv[r * 512u + b * 16u]);
                int row_i = s_row[r];
                if (row_i >= 0) {
                    ulong kv_row = ulong(uint(row_i));
                    half sc = half(E4M3_POS_FN_F[comp_s[kv_row * 32ul + ulong(b)] & 0x7Fu]);
                    uint2 wq = *(device const uint2*)(comp_q + kv_row * 256ul + ulong(b) * 8ul);
                    dst[0] = half4(E2M1_PAIR_H2[wq.x & 255u], E2M1_PAIR_H2[(wq.x >> 8u) & 255u]) * sc;
                    dst[1] = half4(E2M1_PAIR_H2[(wq.x >> 16u) & 255u], E2M1_PAIR_H2[wq.x >> 24u]) * sc;
                    dst[2] = half4(E2M1_PAIR_H2[wq.y & 255u], E2M1_PAIR_H2[(wq.y >> 8u) & 255u]) * sc;
                    dst[3] = half4(E2M1_PAIR_H2[(wq.y >> 16u) & 255u], E2M1_PAIR_H2[wq.y >> 24u]) * sc;
                } else {
                    dst[0] = half4(0.0h); dst[1] = half4(0.0h);
                    dst[2] = half4(0.0h); dst[3] = half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            auto cs = op_qk.template get_destination_cooperative_tensor<decltype(tQ0.slice(0, 0)), decltype(tK_full.slice(0, 0)), float>();
            #pragma clang loop unroll(full)
            for (int i = 0; i < cs.get_capacity(); ++i) if (cs.is_valid_element(i)) cs[i] = 0.0f;
            #pragma unroll
            for (int d0 = 0; d0 < 512; d0 += 128) {
                auto tQ = tQ0.slice(d0, 0);
                auto tK = tK_full.slice(d0, 0);
                op_qk.run(tQ, tK, cs);
            }
            auto tS = tensor<threadgroup float, dextents<int, 2>, tensor_inline>(s_s, dextents<int, 2>(int(BKV), int(BQ)));
            cs.store(tS);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tid < BQ) {
                float m_old = s_m[tid];
                float l_old = s_l[tid];
                float m_blk = m_old;
                for (uint j = 0u; j < BKV; ++j) {
                    if (s_row[j] >= 0) {
                        m_blk = max(m_blk, s_s[tid * BKV + j] * scale_log2);
                    }
                }
                float alpha = (l_old > 0.0f) ? exp2(m_old - m_blk) : 0.0f;
                float l_new = l_old * alpha;
                for (uint j = 0u; j < BKV; ++j) {
                    float w = (s_row[j] >= 0) ? exp2(s_s[tid * BKV + j] * scale_log2 - m_blk) : 0.0f;
                    s_p[tid * BKV + j] = half(w);
                    l_new += w;
                }
                s_m[tid] = m_blk;
                s_l[tid] = l_new;
                s_alpha[tid] = alpha;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma clang loop unroll(full)
            for (int i = 0; i < o0.get_capacity(); ++i) {
                if (o0.is_valid_element(i)) {
                    auto idx = o0.get_multidimensional_index(i);
                    float a = s_alpha[uint(idx[1])];
                    o0[i] *= a; o1[i] *= a; o2[i] *= a; o3[i] *= a;
                    o4[i] *= a; o5[i] *= a; o6[i] *= a; o7[i] *= a;
                }
            }
            { auto tV = tK_full.slice(0,   0); op_pv.run(tP, tV, o0); }
            { auto tV = tK_full.slice(64,  0); op_pv.run(tP, tV, o1); }
            { auto tV = tK_full.slice(128, 0); op_pv.run(tP, tV, o2); }
            { auto tV = tK_full.slice(192, 0); op_pv.run(tP, tV, o3); }
            { auto tV = tK_full.slice(256, 0); op_pv.run(tP, tV, o4); }
            { auto tV = tK_full.slice(320, 0); op_pv.run(tP, tV, o5); }
            { auto tV = tK_full.slice(384, 0); op_pv.run(tP, tV, o6); }
            { auto tV = tK_full.slice(448, 0); op_pv.run(tP, tV, o7); }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (tid < BQ && (h0 + tid) < p.n_heads) {
        float sk = attn_sink[ulong(h0 + tid)] * LOG2E;
        float m = s_m[tid];
        float l = s_l[tid];
        float m_fin = max(m, sk);
        float wm = (l > 0.0f) ? exp2(m - m_fin) : 0.0f;
        float denom = l * wm + exp2(sk - m_fin);
        s_alpha[tid] = (l > 0.0f) ? (wm / denom) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    ulong out_base = (ulong(t) * ulong(p.n_heads) + ulong(h0)) * 512ul;
    #define LAMINAR_M4_ATTN_STORE_TILE(ot, d_off) \
        do { \
            for (int i = 0; i < (ot).get_capacity(); ++i) { \
                if ((ot).is_valid_element(i)) { \
                    auto idx = (ot).get_multidimensional_index(i); \
                    uint lh = uint(idx[1]); \
                    uint ld = (d_off) + uint(idx[0]); \
                    if (h0 + lh < p.n_heads) { \
                        out[out_base + ulong(lh) * 512ul + ulong(ld)] = bfloat((ot)[i] * s_alpha[lh]); \
                    } \
                } \
            } \
        } while (0)
    LAMINAR_M4_ATTN_STORE_TILE(o0, 0u);   LAMINAR_M4_ATTN_STORE_TILE(o1, 64u);
    LAMINAR_M4_ATTN_STORE_TILE(o2, 128u); LAMINAR_M4_ATTN_STORE_TILE(o3, 192u);
    LAMINAR_M4_ATTN_STORE_TILE(o4, 256u); LAMINAR_M4_ATTN_STORE_TILE(o5, 320u);
    LAMINAR_M4_ATTN_STORE_TILE(o6, 384u);
    if (p.inv_rope_dim > 0u && p.inv_rope_dim <= 64u) {
        // Reuse 16 KiB `s_kv_f32` (4096 floats == 64 * 64 >= BQ * 64) to apply inverse
        // interleaved tail RoPE on `[512 - inv_rope_dim .. 512)` in a single pass.
        auto tO7 = tensor<threadgroup float, dextents<int, 2>, tensor_inline>(
            s_kv_f32, dextents<int, 2>(64, int(BQ))
        );
        o7.store(tO7);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint rope_start = 512u - p.inv_rope_dim;
        uint half_rope = p.inv_rope_dim >> 1u;
        ulong cs_off = ulong(pos_ids[t]) * ulong(half_rope);
        device const float* cr = cos_tbl + cs_off;
        device const float* sr = sin_tbl + cs_off;
        for (uint pidx = tid; pidx < BQ * 32u; pidx += 256u) {
            uint lh = pidx >> 5u;
            uint pair = pidx & 31u;
            if (h0 + lh < p.n_heads) {
                float al = s_alpha[lh];
                float a = s_kv_f32[lh * 64u + pair * 2u] * al;
                float b = s_kv_f32[lh * 64u + pair * 2u + 1u] * al;
                uint d_abs = 448u + pair * 2u;
                if (d_abs >= rope_start) {
                    uint rp = (d_abs - rope_start) >> 1u;
                    float c = cr[rp], s = sr[rp];
                    float ra = fma(a, c, b * s);
                    float rb = fma(-a, s, b * c);
                    a = ra; b = rb;
                }
                ulong dst_off = out_base + ulong(lh) * 512ul + ulong(d_abs);
                out[dst_off]      = bfloat(a);
                out[dst_off + 1u] = bfloat(b);
            }
        }
    } else {
        LAMINAR_M4_ATTN_STORE_TILE(o7, 448u);
    }
    #undef LAMINAR_M4_ATTN_STORE_TILE
}

} // namespace laminar_m4_attn

kernel void laminar_sparse_kv_attn_32q_m4_nvfp4_hd512(
    device const bfloat* q [[buffer(0)]],
    device const uchar* swa_q [[buffer(1)]],
    device const uchar* swa_s [[buffer(2)]],
    device const uchar* new_q [[buffer(3)]],
    device const uchar* new_s [[buffer(4)]],
    device const uchar* comp_q [[buffer(5)]],
    device const uchar* comp_s [[buffer(6)]],
    device const int* active_topk [[buffer(7)]],
    device const float* attn_sink [[buffer(8)]],
    device bfloat* out [[buffer(9)]],
    device const float* cos_tbl [[buffer(10)]],
    device const float* sin_tbl [[buffer(11)]],
    device const uint* pos_ids [[buffer(12)]],
    constant LaminarSparseKvAttnNvfp4M4Params& p [[buffer(13)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float s_kv_f32[4096];
    threadgroup float s_s[32 * 16];
    threadgroup half s_p[32 * 16];
    threadgroup float s_m[32];
    threadgroup float s_l[32];
    threadgroup float s_alpha[32];
    threadgroup int s_row[16];
    threadgroup uint s_any_valid;
    laminar_m4_attn::sparse_kv_attn_m4_nvfp4_hd512_run<32u>(
        q, swa_q, swa_s, new_q, new_s, comp_q, comp_s, active_topk, attn_sink, out,
        cos_tbl, sin_tbl, pos_ids, p,
        s_kv_f32, s_s, s_p, s_m, s_l, s_alpha, s_row, s_any_valid, tgid, tid
    );
}

kernel void laminar_sparse_kv_attn_64q_m4_nvfp4_hd512(
    device const bfloat* q [[buffer(0)]],
    device const uchar* swa_q [[buffer(1)]],
    device const uchar* swa_s [[buffer(2)]],
    device const uchar* new_q [[buffer(3)]],
    device const uchar* new_s [[buffer(4)]],
    device const uchar* comp_q [[buffer(5)]],
    device const uchar* comp_s [[buffer(6)]],
    device const int* active_topk [[buffer(7)]],
    device const float* attn_sink [[buffer(8)]],
    device bfloat* out [[buffer(9)]],
    device const float* cos_tbl [[buffer(10)]],
    device const float* sin_tbl [[buffer(11)]],
    device const uint* pos_ids [[buffer(12)]],
    constant LaminarSparseKvAttnNvfp4M4Params& p [[buffer(13)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float s_kv_f32[4096];
    threadgroup float s_s[64 * 16];
    threadgroup half s_p[64 * 16];
    threadgroup float s_m[64];
    threadgroup float s_l[64];
    threadgroup float s_alpha[64];
    threadgroup int s_row[16];
    threadgroup uint s_any_valid;
    laminar_m4_attn::sparse_kv_attn_m4_nvfp4_hd512_run<64u>(
        q, swa_q, swa_s, new_q, new_s, comp_q, comp_s, active_topk, attn_sink, out,
        cos_tbl, sin_tbl, pos_ids, p,
        s_kv_f32, s_s, s_p, s_m, s_l, s_alpha, s_row, s_any_valid, tgid, tid
    );
}

#endif
";

/// Emits the Apple10 Metal 4 shared-KV NVFP4 MQA FlashAttention (`hd=512`, `32Q` and `64Q`)
/// kernels into `out`.
pub(super) fn emit_metal4_sparse_kv_attn_nvfp4_kernels(out: &mut String) {
    out.push_str(METAL4_SPARSE_KV_ATTN_NVFP4_MSL);
}
