//! Apple10 Metal 4 (`__METAL_VERSION__ >= 400`, `mpp::tensor_ops::matmul2d`) and MSL 3.1+
//! high-throughput Flash-MLA Shared-KV Sparse Attention kernels (`qk_dim = 576`, `v_dim = 512`,
//! `n_heads % 32 == 0`, learned per-head `attn_sink`):
//!
//! - **`laminar_mla_sparse_kv_share_attn_sink_m4_32h_fast`** (Prefill & batch-decode drop-in ABI
//!   for `laminar_mla_sparse_kv_share_attn_sink_m4_32h`):
//!   - `grid = [n_heads / 32, n_tokens, 1]`, `tg = [128, 1, 1]` (`4` simdgroups, `24,720 B` TGEMEM)
//!   - Uses `BKV = 128` (`32 x 128 x 96` `Q @ K^T` in 6 steps, `32 x 64 x 128` `P @ V` in 8 steps),
//!     unioned `24 KiB` threadgroup staging, `simd_ballot` 16-byte validity masks, register-resident
//!     `m`/`l`, bank-conflict-free swizzled `uint4` burst loads, and a branchless `all_ok` fast path.
//!
//! - **`laminar_mla_sparse_kv_share_attn_sink_m4_32h_splitk`** (Stage 1 Split-KV Decode):
//!   - `grid = [n_heads / 32, n_tokens, n_splits]`, `tg = [128, 1, 1]` (`24,976 B` TGEMEM)
//!   - Partitions `topk` in 64-token tiles across `n_splits`, selecting an adaptive zero-spill
//!     1-accumulator `mode::multiply` streaming fast path for `span <= 64` (`BKV = 64` double-buffered)
//!     and `64 < span <= 128` (`BKV = 128`), or multi-tile `BKV = 128` for `span > 128`.
//!   - Writes unnormalized FP32 `part_o[n_splits, n_tokens, n_heads, 512]` and log2-space
//!     `part_ml[n_splits, n_tokens, n_heads, 2]` (`(m_s, l_s)` with `l_s == 0.0f` for empty splits).
//!
//! - **`laminar_mla_splitk_reduce_bf16`** (Stage 2 Split-KV Reduce, MSL 3.1+):
//!   - `grid = [n_heads, n_tokens, 1]`, `tg = [128, 1, 1]` (`528 B` TGEMEM)
//!   - Combines `n_splits` partials + `attn_sink[h]` in log2 space with 1-barrier compacted weight
//!     broadcast and 4x-unrolled coalesced `float4` reads, writing final BF16 `out[n_tokens, n_heads, 512]`.

const METAL4_MLA_FAST_MSL: &str = r"
// --- Laminar Apple10 Metal 4 Flash-MLA Fast Prefill & Split-KV Decode Kernels ---
namespace laminar_mla_fast {

struct MlaSparseKvShareSplitKParams {
    uint n_tokens;
    uint n_heads;
    uint qk_dim;
    uint v_dim;
    uint kv_len;
    uint topk;
    uint q_pos0;
    uint causal;
    float softmax_scale;
    uint n_splits;
};

struct MlaSplitKReduceParams {
    uint n_tokens;
    uint n_heads;
    uint n_splits;
};

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400 && defined(__HAVE_TENSOR__)
union Bkv128Smem {
    bfloat kv96[128 * 96]; // 24 KiB
    struct {
        union {
            bfloat kv64[128 * 64]; // 16 KiB
            float  sc[32 * 128];   // 16 KiB
        };
        bfloat p[32 * 128];        // 8 KiB
    } pv;
};

union SplitKSmem {
    bfloat kv96_128[128 * 96];    // 24 KiB (BKV=128)
    bfloat kv96_64db[2][64 * 96]; // 24 KiB (BKV=64 double-buffered)
    struct {
        union {
            bfloat kv64_128[128 * 64];    // 16 KiB
            bfloat kv64_64db[2][64 * 64]; // 16 KiB
            float  sc[32 * 128];          // 16 KiB (also holds 32*64 = 8 KiB)
        };
        bfloat p[32 * 128];               // 8 KiB (also holds 32*64 = 4 KiB)
    } pv;
};
#endif

} // namespace laminar_mla_fast

// --- Stage 2 Split-KV Reduce (MSL 3.1+, 128 threads x float4 = 512, 1 barrier, 4x unrolled) ---
[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_mla_splitk_reduce_bf16(
    device const float* part_o [[buffer(0)]],
    device const float* part_ml [[buffer(1)]],
    device const float* attn_sink [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant laminar_mla_fast::MlaSplitKReduceParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint t = tgid.y;
    if (h >= p.n_heads || t >= p.n_tokens) return;

    ulong th = ulong(t) * ulong(p.n_heads) + ulong(h);
    ulong split_stride_th = ulong(p.n_tokens) * ulong(p.n_heads);

    threadgroup float s_w[64];
    threadgroup uint  s_valid_idx[64];
    threadgroup uint  s_n_valid;
    threadgroup float s_m_max;
    threadgroup float s_inv_d;

    if (tid < 32u) {
        float sk = attn_sink[h] * 1.44269504f;
        float m_loc = sk;
        uint any_loc = 0u;
        for (uint s = lane; s < p.n_splits; s += 32u) {
            ulong ml_idx = (ulong(s) * split_stride_th + th) * 2ul;
            float ls = part_ml[ml_idx + 1ul];
            if (ls > 0.0f) {
                any_loc = 1u;
                m_loc = max(m_loc, part_ml[ml_idx]);
            }
        }
        uint any_all = simd_or(any_loc);
        float m_max = simd_max(m_loc);
        float denom_loc = 0.0f;
        for (uint s = lane; s < p.n_splits; s += 32u) {
            ulong ml_idx = (ulong(s) * split_stride_th + th) * 2ul;
            float ls = part_ml[ml_idx + 1ul];
            float w = (ls > 0.0f) ? fast::exp2(part_ml[ml_idx] - m_max) : 0.0f;
            denom_loc = fma(ls, w, denom_loc);
            if (s < 64u) s_w[s] = w;
        }
        float denom = simd_sum(denom_loc) + fast::exp2(sk - m_max);
        float inv_d = (any_all != 0u) ? (1.0f / denom) : 0.0f;
        if (lane == 0u) {
            s_m_max = m_max;
            s_inv_d = inv_d;
            uint nv = 0u;
            if (any_all != 0u && p.n_splits <= 64u) {
                for (uint s = 0u; s < p.n_splits; ++s) {
                    if (s_w[s] > 0.0f) {
                        s_w[nv] = s_w[s] * inv_d;
                        s_valid_idx[nv] = s;
                        nv++;
                    }
                }
            } else if (any_all != 0u) {
                nv = 0xffffffffu;
            }
            s_n_valid = nv;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device bfloat4* out4 = reinterpret_cast<device bfloat4*>(out + th * 512ul);
    uint nv = s_n_valid;
    if (nv == 0u) {
        out4[tid] = bfloat4(float4(0.0f));
        return;
    }

    device const float4* po_base = reinterpret_cast<device const float4*>(part_o + th * 512ul) + tid;
    ulong split_stride_f4 = split_stride_th * 128ul;
    float4 acc = float4(0.0f);

    if (nv != 0xffffffffu) {
        uint i = 0u;
        for (; i + 3u < nv; i += 4u) {
            float4 v0 = po_base[ulong(s_valid_idx[i + 0u]) * split_stride_f4];
            float4 v1 = po_base[ulong(s_valid_idx[i + 1u]) * split_stride_f4];
            float4 v2 = po_base[ulong(s_valid_idx[i + 2u]) * split_stride_f4];
            float4 v3 = po_base[ulong(s_valid_idx[i + 3u]) * split_stride_f4];
            acc = fma(v0, float4(s_w[i + 0u]), acc);
            acc = fma(v1, float4(s_w[i + 1u]), acc);
            acc = fma(v2, float4(s_w[i + 2u]), acc);
            acc = fma(v3, float4(s_w[i + 3u]), acc);
        }
        for (; i < nv; ++i) {
            acc = fma(po_base[ulong(s_valid_idx[i]) * split_stride_f4], float4(s_w[i]), acc);
        }
    } else {
        float m_max = s_m_max;
        float inv_d = s_inv_d;
        for (uint s = 0u; s < p.n_splits; ++s) {
            ulong ml_idx = (ulong(s) * split_stride_th + th) * 2ul;
            if (part_ml[ml_idx + 1ul] > 0.0f) {
                float w = fast::exp2(part_ml[ml_idx] - m_max) * inv_d;
                acc = fma(po_base[ulong(s) * split_stride_f4], float4(w), acc);
            }
        }
    }
    out4[tid] = bfloat4(acc);
}

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400 && defined(__HAVE_TENSOR__)
// --- Apple10 Metal 4 Fast Prefill MLA (BKV=128, K_QK=96, 4 SGs, 24 KiB unioned TGEMEM) ---
// Exact drop-in ABI of `laminar_mla_sparse_kv_share_attn_sink_m4_32h`.
// Grid = [n_heads / 32, n_tokens, 1], TG = [128, 1, 1].
[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_mla_sparse_kv_share_attn_sink_m4_32h_fast(
    device const bfloat* q [[buffer(0)]],
    device const bfloat* kv_cache [[buffer(1)]],
    device const int* topk_indices [[buffer(2)]],
    device const float* attn_sink [[buffer(3)]],
    device bfloat* out [[buffer(4)]],
    constant laminar_hy::MlaSparseKvShareParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint h0 = tgid.x * 32u;
    uint t = tgid.y;
    if (h0 >= p.n_heads || t >= p.n_tokens) return;
    uint max_pos = p.q_pos0 + t;
    device const int* idx_row = topk_indices + ulong(t) * ulong(p.topk);
    float sc_log2 = p.softmax_scale * 1.44269504f;

    threadgroup laminar_mla_fast::Bkv128Smem u;
    threadgroup float s_al[32];
    threadgroup uint  s_ok[4];
    float r_m[8];
    float r_l[8];
    #pragma unroll
    for (uint k = 0u; k < 8u; ++k) {
        r_m[k] = -1.0e30f;
        r_l[k] = 0.0f;
    }

    auto tQ0 = tensor<device bfloat, extents<int, 576, 32>, tensor_inline>(
        const_cast<device bfloat*>(q) + (ulong(t) * ulong(p.n_heads) + ulong(h0)) * 576ul,
        extents<int, 576, 32>()
    );
    auto tK96 = tensor<threadgroup bfloat, extents<int, 96, 128>, tensor_inline>(
        u.kv96, extents<int, 96, 128>()
    );
    auto tK64 = tensor<threadgroup bfloat, extents<int, 64, 128>, tensor_inline>(
        u.pv.kv64, extents<int, 64, 128>()
    );
    auto tP = tensor<threadgroup bfloat, extents<int, 128, 32>, tensor_inline>(
        u.pv.p, extents<int, 128, 32>()
    );

    constexpr auto descQK = mpp::tensor_ops::matmul2d_descriptor(
        32u, 128u, 96u, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
    );
    mpp::tensor_ops::matmul2d<descQK, execution_simdgroups<4>> opQK;

    constexpr auto descPV = mpp::tensor_ops::matmul2d_descriptor(
        32u, 64u, 128u, false, false, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
    );
    mpp::tensor_ops::matmul2d<descPV, execution_simdgroups<4>> opPV;

    auto o0 = opPV.template get_destination_cooperative_tensor<decltype(tP), decltype(tK64), float>();
    auto o1 = opPV.template get_destination_cooperative_tensor<decltype(tP), decltype(tK64), float>();
    auto o2 = opPV.template get_destination_cooperative_tensor<decltype(tP), decltype(tK64), float>();
    auto o3 = opPV.template get_destination_cooperative_tensor<decltype(tP), decltype(tK64), float>();
    auto o4 = opPV.template get_destination_cooperative_tensor<decltype(tP), decltype(tK64), float>();
    auto o5 = opPV.template get_destination_cooperative_tensor<decltype(tP), decltype(tK64), float>();
    auto o6 = opPV.template get_destination_cooperative_tensor<decltype(tP), decltype(tK64), float>();
    auto o7 = opPV.template get_destination_cooperative_tensor<decltype(tP), decltype(tK64), float>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < o0.get_capacity(); ++i) if (o0.is_valid_element(i)) {
        o0[i] = 0.0f; o1[i] = 0.0f; o2[i] = 0.0f; o3[i] = 0.0f;
        o4[i] = 0.0f; o5[i] = 0.0f; o6[i] = 0.0f; o7[i] = 0.0f;
    }

    uint total_valid = 0u;
    uint swz8 = lane & 7u;
    uint lane_bit = 1u << lane;

    for (uint j0 = 0u; j0 < p.topk; j0 += 128u) {
        int raw_r = -1;
        {
            uint j = j0 + tid;
            if (j < p.topk) {
                int r = idx_row[j];
                if (r >= 0 && uint(r) < p.kv_len && (p.causal == 0u || uint(r) <= max_pos)) {
                    raw_r = r;
                }
            }
        }
        uint msk = uint(simd_vote::vote_t(simd_ballot(raw_r >= 0)));
        if (lane == 0u) s_ok[sg] = msk;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint m0 = s_ok[0], m1 = s_ok[1], m2 = s_ok[2], m3 = s_ok[3];
        if ((m0 | m1 | m2 | m3) == 0u) continue;
        bool all_ok = ((m0 & m1 & m2 & m3) == 0xffffffffu);

        bool row_ok = (raw_r >= 0);
        device const uint4* kv_row = reinterpret_cast<device const uint4*>(
            kv_cache + ulong(uint(max(raw_r, 0))) * 576ul
        );

        auto tQ_i = tQ0.template slice<96, 32>(0, 0);
        auto cS = opQK.template get_destination_cooperative_tensor<decltype(tQ_i), decltype(tK96), float>();
        #pragma clang loop unroll(full)
        for (int i = 0; i < cS.get_capacity(); ++i) if (cS.is_valid_element(i)) cS[i] = 0.0f;

        threadgroup uint4* dst96 = reinterpret_cast<threadgroup uint4*>(&u.kv96[tid * 96u]);
        threadgroup uint4* dst64 = reinterpret_cast<threadgroup uint4*>(&u.pv.kv64[tid * 64u]);

        if (all_ok) {
            #pragma unroll
            for (uint d0 = 0u; d0 < 576u; d0 += 96u) {
                device const uint4* src = kv_row + (d0 >> 3u);
                #pragma unroll
                for (uint c = 0u; c < 12u; ++c) dst96[c] = src[c];
                threadgroup_barrier(mem_flags::mem_threadgroup);
                auto tQs = tQ0.template slice<96, 32>(int(d0), 0);
                opQK.run(tQs, tK96, cS);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            auto tS = tensor<threadgroup float, extents<int, 128, 32>, tensor_inline>(
                u.pv.sc, extents<int, 128, 32>()
            );
            cS.store(tS);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint k = 0u; k < 8u; ++k) {
                uint hr = sg + k * 4u;
                float v0 = u.pv.sc[hr * 128u + lane] * sc_log2;
                float v1 = u.pv.sc[hr * 128u + 32u + lane] * sc_log2;
                float v2 = u.pv.sc[hr * 128u + 64u + lane] * sc_log2;
                float v3 = u.pv.sc[hr * 128u + 96u + lane] * sc_log2;
                float bmax = simd_max(max(max(v0, v1), max(v2, v3)));
                float om = r_m[k];
                float nm = (total_valid > 0u) ? max(om, bmax) : bmax;
                float al = (total_valid > 0u) ? fast::exp2(om - nm) : 0.0f;
                float p0 = fast::exp2(v0 - nm);
                float p1 = fast::exp2(v1 - nm);
                float p2 = fast::exp2(v2 - nm);
                float p3 = fast::exp2(v3 - nm);
                float bl = simd_sum((p0 + p1) + (p2 + p3));
                u.pv.p[hr * 128u + lane] = bfloat(p0);
                u.pv.p[hr * 128u + 32u + lane] = bfloat(p1);
                u.pv.p[hr * 128u + 64u + lane] = bfloat(p2);
                u.pv.p[hr * 128u + 96u + lane] = bfloat(p3);
                r_l[k] = (total_valid > 0u) ? fma(r_l[k], al, bl) : bl;
                r_m[k] = nm;
                if (lane == 0u) s_al[hr] = al;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (total_valid > 0u) {
                #pragma clang loop unroll(full)
                for (int i = 0; i < o0.get_capacity(); ++i) if (o0.is_valid_element(i)) {
                    auto ix = o0.get_multidimensional_index(i);
                    float al = s_al[uint(ix[1])];
                    o0[i] *= al; o1[i] *= al; o2[i] *= al; o3[i] *= al;
                    o4[i] *= al; o5[i] *= al; o6[i] *= al; o7[i] *= al;
                }
            }
            total_valid = 1u;

            #define LAMINAR_MLA_FAST_PV_ALL(IDX, ACC) do { \
                device const uint4* src = kv_row + ((IDX) * 8u); \
                uint4 b0 = src[0u ^ swz8], b1 = src[1u ^ swz8], b2 = src[2u ^ swz8], b3 = src[3u ^ swz8]; \
                uint4 b4 = src[4u ^ swz8], b5 = src[5u ^ swz8], b6 = src[6u ^ swz8], b7 = src[7u ^ swz8]; \
                dst64[0u ^ swz8] = b0; dst64[1u ^ swz8] = b1; dst64[2u ^ swz8] = b2; dst64[3u ^ swz8] = b3; \
                dst64[4u ^ swz8] = b4; dst64[5u ^ swz8] = b5; dst64[6u ^ swz8] = b6; dst64[7u ^ swz8] = b7; \
                threadgroup_barrier(mem_flags::mem_threadgroup); \
                opPV.run(tP, tK64, ACC); \
                threadgroup_barrier(mem_flags::mem_threadgroup); \
            } while (0)
            LAMINAR_MLA_FAST_PV_ALL(0u, o0); LAMINAR_MLA_FAST_PV_ALL(1u, o1);
            LAMINAR_MLA_FAST_PV_ALL(2u, o2); LAMINAR_MLA_FAST_PV_ALL(3u, o3);
            LAMINAR_MLA_FAST_PV_ALL(4u, o4); LAMINAR_MLA_FAST_PV_ALL(5u, o5);
            LAMINAR_MLA_FAST_PV_ALL(6u, o6); LAMINAR_MLA_FAST_PV_ALL(7u, o7);
            #undef LAMINAR_MLA_FAST_PV_ALL
        } else {
            #pragma unroll
            for (uint d0 = 0u; d0 < 576u; d0 += 96u) {
                if (row_ok) {
                    device const uint4* src = kv_row + (d0 >> 3u);
                    #pragma unroll
                    for (uint c = 0u; c < 12u; ++c) dst96[c] = src[c];
                } else {
                    #pragma unroll
                    for (uint c = 0u; c < 12u; ++c) dst96[c] = uint4(0u);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                auto tQs = tQ0.template slice<96, 32>(int(d0), 0);
                opQK.run(tQs, tK96, cS);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            auto tS = tensor<threadgroup float, extents<int, 128, 32>, tensor_inline>(
                u.pv.sc, extents<int, 128, 32>()
            );
            cS.store(tS);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            bool ok0 = ((m0 & lane_bit) != 0u);
            bool ok1 = ((m1 & lane_bit) != 0u);
            bool ok2 = ((m2 & lane_bit) != 0u);
            bool ok3 = ((m3 & lane_bit) != 0u);
            #pragma unroll
            for (uint k = 0u; k < 8u; ++k) {
                uint hr = sg + k * 4u;
                float v0 = ok0 ? (u.pv.sc[hr * 128u + lane] * sc_log2) : -1.0e30f;
                float v1 = ok1 ? (u.pv.sc[hr * 128u + 32u + lane] * sc_log2) : -1.0e30f;
                float v2 = ok2 ? (u.pv.sc[hr * 128u + 64u + lane] * sc_log2) : -1.0e30f;
                float v3 = ok3 ? (u.pv.sc[hr * 128u + 96u + lane] * sc_log2) : -1.0e30f;
                float bmax = simd_max(max(max(v0, v1), max(v2, v3)));
                float om = r_m[k];
                float nm = (total_valid > 0u) ? max(om, bmax) : bmax;
                float al = (total_valid > 0u) ? fast::exp2(om - nm) : 0.0f;
                float p0 = ok0 ? fast::exp2(v0 - nm) : 0.0f;
                float p1 = ok1 ? fast::exp2(v1 - nm) : 0.0f;
                float p2 = ok2 ? fast::exp2(v2 - nm) : 0.0f;
                float p3 = ok3 ? fast::exp2(v3 - nm) : 0.0f;
                float bl = simd_sum((p0 + p1) + (p2 + p3));
                u.pv.p[hr * 128u + lane] = bfloat(p0);
                u.pv.p[hr * 128u + 32u + lane] = bfloat(p1);
                u.pv.p[hr * 128u + 64u + lane] = bfloat(p2);
                u.pv.p[hr * 128u + 96u + lane] = bfloat(p3);
                r_l[k] = (total_valid > 0u) ? fma(r_l[k], al, bl) : bl;
                r_m[k] = nm;
                if (lane == 0u) s_al[hr] = al;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (total_valid > 0u) {
                #pragma clang loop unroll(full)
                for (int i = 0; i < o0.get_capacity(); ++i) if (o0.is_valid_element(i)) {
                    auto ix = o0.get_multidimensional_index(i);
                    float al = s_al[uint(ix[1])];
                    o0[i] *= al; o1[i] *= al; o2[i] *= al; o3[i] *= al;
                    o4[i] *= al; o5[i] *= al; o6[i] *= al; o7[i] *= al;
                }
            }
            total_valid = 1u;

            #define LAMINAR_MLA_FAST_PV_PART(IDX, ACC) do { \
                if (row_ok) { \
                    device const uint4* src = kv_row + ((IDX) * 8u); \
                    for (uint c = 0u; c < 8u; ++c) { uint cs = c ^ swz8; dst64[cs] = src[cs]; } \
                } else { \
                    for (uint c = 0u; c < 8u; ++c) dst64[c] = uint4(0u); \
                } \
                threadgroup_barrier(mem_flags::mem_threadgroup); \
                opPV.run(tP, tK64, ACC); \
                threadgroup_barrier(mem_flags::mem_threadgroup); \
            } while (0)
            LAMINAR_MLA_FAST_PV_PART(0u, o0); LAMINAR_MLA_FAST_PV_PART(1u, o1);
            LAMINAR_MLA_FAST_PV_PART(2u, o2); LAMINAR_MLA_FAST_PV_PART(3u, o3);
            LAMINAR_MLA_FAST_PV_PART(4u, o4); LAMINAR_MLA_FAST_PV_PART(5u, o5);
            LAMINAR_MLA_FAST_PV_PART(6u, o6); LAMINAR_MLA_FAST_PV_PART(7u, o7);
            #undef LAMINAR_MLA_FAST_PV_PART
        }
    }

    ulong ob = (ulong(t) * ulong(p.n_heads) + ulong(h0)) * 512ul;
    if (total_valid == 0u) {
        device uint4* out_u = reinterpret_cast<device uint4*>(out + ob);
        for (uint ui = tid; ui < 32u * 64u; ui += 128u) out_u[ui] = uint4(0u);
        return;
    }

    if (lane == 0u) {
        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) {
            uint hr = sg + k * 4u;
            float sk = attn_sink[h0 + hr] * 1.44269504f;
            float om = r_m[k];
            float mf = max(om, sk);
            float sp = fast::exp2(om - mf);
            float se = fast::exp2(sk - mf);
            s_al[hr] = sp / fma(r_l[k], sp, se);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #define LAMINAR_MLA_FAST_STORE(IDX, ACC) do { \
        for (int i = 0; i < ACC.get_capacity(); ++i) if (ACC.is_valid_element(i)) { \
            auto ix = ACC.get_multidimensional_index(i); \
            uint hr = uint(ix[1]), vc = (IDX) * 64u + uint(ix[0]); \
            out[ob + ulong(hr) * 512ul + ulong(vc)] = bfloat(ACC[i] * s_al[hr]); \
        } \
    } while (0)
    LAMINAR_MLA_FAST_STORE(0u, o0); LAMINAR_MLA_FAST_STORE(1u, o1);
    LAMINAR_MLA_FAST_STORE(2u, o2); LAMINAR_MLA_FAST_STORE(3u, o3);
    LAMINAR_MLA_FAST_STORE(4u, o4); LAMINAR_MLA_FAST_STORE(5u, o5);
    LAMINAR_MLA_FAST_STORE(6u, o6); LAMINAR_MLA_FAST_STORE(7u, o7);
    #undef LAMINAR_MLA_FAST_STORE
}

// --- Apple10 Metal 4 Stage 1 Split-KV Multi-Head Decode MLA (32 heads/TG) ---
// Grid = [n_heads / 32, n_tokens, n_splits], TG = [128, 1, 1].
// Adaptive zero-spill 1-acc fast path for span <= 64 (BKV=64 db) and 64 < span <= 128 (BKV=128),
// plus general multi-tile BKV=128 loop for span > 128.
[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_mla_sparse_kv_share_attn_sink_m4_32h_splitk(
    device const bfloat* q [[buffer(0)]],
    device const bfloat* kv_cache [[buffer(1)]],
    device const int* topk_indices [[buffer(2)]],
    device float* part_o [[buffer(3)]],
    device float* part_ml [[buffer(4)]],
    constant laminar_mla_fast::MlaSparseKvShareSplitKParams& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint h0 = tgid.x * 32u;
    uint t = tgid.y;
    uint sp_id = tgid.z;
    if (h0 >= p.n_heads || t >= p.n_tokens || p.n_splits == 0u || sp_id >= p.n_splits) return;

    uint total_t64 = (p.topk + 63u) >> 6u;
    uint t64_lo = (sp_id * total_t64) / p.n_splits;
    uint t64_hi = ((sp_id + 1u) * total_t64) / p.n_splits;
    uint j_lo = t64_lo * 64u;
    uint j_hi = min(t64_hi * 64u, p.topk);

    ulong ml_base = ((ulong(sp_id) * ulong(p.n_tokens) + ulong(t)) * ulong(p.n_heads) + ulong(h0)) * 2ul;
    if (j_lo >= j_hi) {
        if (tid < 32u) {
            part_ml[ml_base + ulong(tid) * 2ul + 0ul] = -1.0e30f;
            part_ml[ml_base + ulong(tid) * 2ul + 1ul] = 0.0f;
        }
        return;
    }

    uint max_pos = p.q_pos0 + t;
    device const int* idx_row = topk_indices + ulong(t) * ulong(p.topk);
    float sc_log2 = p.softmax_scale * 1.44269504f;
    uint span = j_hi - j_lo;

    threadgroup laminar_mla_fast::SplitKSmem u;
    threadgroup float s_al[32];
    threadgroup uint  s_ok[4];
    threadgroup int   s_idx64[64];

    auto tQ0 = tensor<device bfloat, extents<int, 576, 32>, tensor_inline>(
        const_cast<device bfloat*>(q) + (ulong(t) * ulong(p.n_heads) + ulong(h0)) * 576ul,
        extents<int, 576, 32>()
    );
    ulong ob = ((ulong(sp_id) * ulong(p.n_tokens) + ulong(t)) * ulong(p.n_heads) + ulong(h0)) * 512ul;
    auto tOut = tensor<device float, extents<int, 512, 32>, tensor_inline>(
        part_o + ob, extents<int, 512, 32>()
    );
    uint lane_bit = 1u << lane;

    // Path 1: span <= 64 -> zero-spill 1-accumulator BKV=64 double-buffered
    if (span <= 64u) {
        if (tid < 64u) {
            uint j = j_lo + tid;
            int r = (j < j_hi) ? idx_row[j] : -1;
            if (r < 0 || uint(r) >= p.kv_len || (p.causal != 0u && uint(r) > max_pos)) r = -1;
            s_idx64[tid] = r;
            uint msk = uint(simd_vote::vote_t(simd_ballot(r >= 0)));
            if (lane == 0u) s_ok[sg] = msk;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint m0 = s_ok[0], m1 = s_ok[1];
        if ((m0 | m1) == 0u) {
            if (tid < 32u) {
                part_ml[ml_base + ulong(tid) * 2ul + 0ul] = -1.0e30f;
                part_ml[ml_base + ulong(tid) * 2ul + 1ul] = 0.0f;
            }
            return;
        }

        uint kr = tid >> 1u;
        uint kh = tid & 1u;
        uint swz4 = (lane >> 1u) & 3u;
        int raw_r = s_idx64[kr];
        bool row_ok = (raw_r >= 0);
        device const uint4* kv_row = reinterpret_cast<device const uint4*>(
            kv_cache + ulong(uint(max(raw_r, 0))) * 576ul
        );

        auto tK96_0 = tensor<threadgroup bfloat, extents<int, 96, 64>, tensor_inline>(u.kv96_64db[0], extents<int, 96, 64>());
        auto tK96_1 = tensor<threadgroup bfloat, extents<int, 96, 64>, tensor_inline>(u.kv96_64db[1], extents<int, 96, 64>());
        auto tK64_0 = tensor<threadgroup bfloat, extents<int, 64, 64>, tensor_inline>(u.pv.kv64_64db[0], extents<int, 64, 64>());
        auto tK64_1 = tensor<threadgroup bfloat, extents<int, 64, 64>, tensor_inline>(u.pv.kv64_64db[1], extents<int, 64, 64>());
        auto tP64   = tensor<threadgroup bfloat, extents<int, 64, 32>, tensor_inline>(u.pv.p, extents<int, 64, 32>());

        constexpr auto descQK64 = mpp::tensor_ops::matmul2d_descriptor(
            32u, 64u, 96u, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
        );
        mpp::tensor_ops::matmul2d<descQK64, execution_simdgroups<4>> opQK64;

        auto tQ_i = tQ0.template slice<96, 32>(0, 0);
        auto cS = opQK64.template get_destination_cooperative_tensor<decltype(tQ_i), decltype(tK96_0), float>();
        #pragma clang loop unroll(full)
        for (int i = 0; i < cS.get_capacity(); ++i) if (cS.is_valid_element(i)) cS[i] = 0.0f;

        uint buf = 0u;
        #pragma unroll
        for (uint d0 = 0u; d0 < 576u; d0 += 96u) {
            threadgroup uint4* dst = reinterpret_cast<threadgroup uint4*>(&u.kv96_64db[buf][kr * 96u]) + kh * 6u;
            if (row_ok) {
                device const uint4* src = kv_row + (d0 >> 3u) + kh * 6u;
                uint4 v0 = src[0], v1 = src[1], v2 = src[2], v3 = src[3], v4 = src[4], v5 = src[5];
                dst[0] = v0; dst[1] = v1; dst[2] = v2; dst[3] = v3; dst[4] = v4; dst[5] = v5;
            } else {
                dst[0] = uint4(0u); dst[1] = uint4(0u); dst[2] = uint4(0u);
                dst[3] = uint4(0u); dst[4] = uint4(0u); dst[5] = uint4(0u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto tQs = tQ0.template slice<96, 32>(int(d0), 0);
            if (buf == 0u) opQK64.run(tQs, tK96_0, cS); else opQK64.run(tQs, tK96_1, cS);
            buf ^= 1u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto tS = tensor<threadgroup float, extents<int, 64, 32>, tensor_inline>(u.pv.sc, extents<int, 64, 32>());
        cS.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bool ok0 = ((m0 & lane_bit) != 0u);
        bool ok1 = ((m1 & lane_bit) != 0u);
        for (uint hr = sg; hr < 32u; hr += 4u) {
            float v0 = ok0 ? (u.pv.sc[hr * 64u + lane] * sc_log2) : -1.0e30f;
            float v1 = ok1 ? (u.pv.sc[hr * 64u + 32u + lane] * sc_log2) : -1.0e30f;
            float bmax = simd_max(max(v0, v1));
            float p0 = ok0 ? fast::exp2(v0 - bmax) : 0.0f;
            float p1 = ok1 ? fast::exp2(v1 - bmax) : 0.0f;
            float bl = simd_sum(p0 + p1);
            u.pv.p[hr * 64u + lane] = bfloat(p0);
            u.pv.p[hr * 64u + 32u + lane] = bfloat(p1);
            if (lane == 0u) {
                part_ml[ml_base + ulong(hr) * 2ul + 0ul] = bmax;
                part_ml[ml_base + ulong(hr) * 2ul + 1ul] = bl;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        constexpr auto descPV_mul = mpp::tensor_ops::matmul2d_descriptor(
            32u, 64u, 64u, false, false, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply
        );
        mpp::tensor_ops::matmul2d<descPV_mul, execution_simdgroups<4>> opPV_mul;
        #pragma unroll
        for (uint idx = 0u; idx < 8u; ++idx) {
            uint b = idx & 1u;
            threadgroup uint4* dst = reinterpret_cast<threadgroup uint4*>(&u.pv.kv64_64db[b][kr * 64u]) + kh * 4u;
            if (row_ok) {
                device const uint4* src = kv_row + (idx * 8u) + kh * 4u;
                uint4 v0 = src[0u ^ swz4], v1 = src[1u ^ swz4], v2 = src[2u ^ swz4], v3 = src[3u ^ swz4];
                dst[0u ^ swz4] = v0; dst[1u ^ swz4] = v1; dst[2u ^ swz4] = v2; dst[3u ^ swz4] = v3;
            } else {
                dst[0] = uint4(0u); dst[1] = uint4(0u); dst[2] = uint4(0u); dst[3] = uint4(0u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto tOs = tOut.template slice<64, 32>(int(idx * 64u), 0);
            if (b == 0u) opPV_mul.run(tP64, tK64_0, tOs);
            else         opPV_mul.run(tP64, tK64_1, tOs);
        }
        return;
    }

    auto tK96 = tensor<threadgroup bfloat, extents<int, 96, 128>, tensor_inline>(u.kv96_128, extents<int, 96, 128>());
    auto tK64 = tensor<threadgroup bfloat, extents<int, 64, 128>, tensor_inline>(u.pv.kv64_128, extents<int, 64, 128>());
    auto tP   = tensor<threadgroup bfloat, extents<int, 128, 32>, tensor_inline>(u.pv.p, extents<int, 128, 32>());
    constexpr auto descQK128 = mpp::tensor_ops::matmul2d_descriptor(
        32u, 128u, 96u, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
    );
    mpp::tensor_ops::matmul2d<descQK128, execution_simdgroups<4>> opQK128;
    uint swz8 = lane & 7u;

    // Path 2: 64 < span <= 128 -> zero-spill 1-accumulator BKV=128
    if (span <= 128u) {
        int raw_r = -1;
        {
            uint j = j_lo + tid;
            if (j < j_hi) {
                int r = idx_row[j];
                if (r >= 0 && uint(r) < p.kv_len && (p.causal == 0u || uint(r) <= max_pos)) raw_r = r;
            }
        }
        uint msk = uint(simd_vote::vote_t(simd_ballot(raw_r >= 0)));
        if (lane == 0u) s_ok[sg] = msk;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint m0 = s_ok[0], m1 = s_ok[1], m2 = s_ok[2], m3 = s_ok[3];
        if ((m0 | m1 | m2 | m3) == 0u) {
            if (tid < 32u) {
                part_ml[ml_base + ulong(tid) * 2ul + 0ul] = -1.0e30f;
                part_ml[ml_base + ulong(tid) * 2ul + 1ul] = 0.0f;
            }
            return;
        }

        bool row_ok = (raw_r >= 0);
        device const uint4* kv_row = reinterpret_cast<device const uint4*>(
            kv_cache + ulong(uint(max(raw_r, 0))) * 576ul
        );
        auto tQ_i = tQ0.template slice<96, 32>(0, 0);
        auto cS = opQK128.template get_destination_cooperative_tensor<decltype(tQ_i), decltype(tK96), float>();
        #pragma clang loop unroll(full)
        for (int i = 0; i < cS.get_capacity(); ++i) if (cS.is_valid_element(i)) cS[i] = 0.0f;

        threadgroup uint4* dst96 = reinterpret_cast<threadgroup uint4*>(&u.kv96_128[tid * 96u]);
        #pragma unroll
        for (uint d0 = 0u; d0 < 576u; d0 += 96u) {
            if (row_ok) {
                device const uint4* src = kv_row + (d0 >> 3u);
                #pragma unroll
                for (uint c = 0u; c < 12u; ++c) dst96[c] = src[c];
            } else {
                #pragma unroll
                for (uint c = 0u; c < 12u; ++c) dst96[c] = uint4(0u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto tQs = tQ0.template slice<96, 32>(int(d0), 0);
            opQK128.run(tQs, tK96, cS);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        auto tS = tensor<threadgroup float, extents<int, 128, 32>, tensor_inline>(u.pv.sc, extents<int, 128, 32>());
        cS.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bool ok0 = ((m0 & lane_bit) != 0u);
        bool ok1 = ((m1 & lane_bit) != 0u);
        bool ok2 = ((m2 & lane_bit) != 0u);
        bool ok3 = ((m3 & lane_bit) != 0u);
        for (uint hr = sg; hr < 32u; hr += 4u) {
            float v0 = ok0 ? (u.pv.sc[hr * 128u + lane] * sc_log2) : -1.0e30f;
            float v1 = ok1 ? (u.pv.sc[hr * 128u + 32u + lane] * sc_log2) : -1.0e30f;
            float v2 = ok2 ? (u.pv.sc[hr * 128u + 64u + lane] * sc_log2) : -1.0e30f;
            float v3 = ok3 ? (u.pv.sc[hr * 128u + 96u + lane] * sc_log2) : -1.0e30f;
            float bmax = simd_max(max(max(v0, v1), max(v2, v3)));
            float p0 = ok0 ? fast::exp2(v0 - bmax) : 0.0f;
            float p1 = ok1 ? fast::exp2(v1 - bmax) : 0.0f;
            float p2 = ok2 ? fast::exp2(v2 - bmax) : 0.0f;
            float p3 = ok3 ? fast::exp2(v3 - bmax) : 0.0f;
            float bl = simd_sum((p0 + p1) + (p2 + p3));
            u.pv.p[hr * 128u + lane] = bfloat(p0);
            u.pv.p[hr * 128u + 32u + lane] = bfloat(p1);
            u.pv.p[hr * 128u + 64u + lane] = bfloat(p2);
            u.pv.p[hr * 128u + 96u + lane] = bfloat(p3);
            if (lane == 0u) {
                part_ml[ml_base + ulong(hr) * 2ul + 0ul] = bmax;
                part_ml[ml_base + ulong(hr) * 2ul + 1ul] = bl;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        constexpr auto descPV_mul = mpp::tensor_ops::matmul2d_descriptor(
            32u, 64u, 128u, false, false, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply
        );
        mpp::tensor_ops::matmul2d<descPV_mul, execution_simdgroups<4>> opPV_mul;
        threadgroup uint4* dst64 = reinterpret_cast<threadgroup uint4*>(&u.pv.kv64_128[tid * 64u]);
        #pragma unroll
        for (uint idx = 0u; idx < 8u; ++idx) {
            if (row_ok) {
                device const uint4* src = kv_row + (idx * 8u);
                uint4 b0 = src[0u ^ swz8], b1 = src[1u ^ swz8], b2 = src[2u ^ swz8], b3 = src[3u ^ swz8];
                uint4 b4 = src[4u ^ swz8], b5 = src[5u ^ swz8], b6 = src[6u ^ swz8], b7 = src[7u ^ swz8];
                dst64[0u ^ swz8] = b0; dst64[1u ^ swz8] = b1; dst64[2u ^ swz8] = b2; dst64[3u ^ swz8] = b3;
                dst64[4u ^ swz8] = b4; dst64[5u ^ swz8] = b5; dst64[6u ^ swz8] = b6; dst64[7u ^ swz8] = b7;
            } else {
                #pragma unroll
                for (uint c = 0u; c < 8u; ++c) dst64[c] = uint4(0u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto tOs = tOut.template slice<64, 32>(int(idx * 64u), 0);
            opPV_mul.run(tP, tK64, tOs);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        return;
    }

    // Path 3: span > 128 -> multi-tile BKV=128
    float r_m[8];
    float r_l[8];
    #pragma unroll
    for (uint k = 0u; k < 8u; ++k) {
        r_m[k] = -1.0e30f;
        r_l[k] = 0.0f;
    }

    constexpr auto descPV = mpp::tensor_ops::matmul2d_descriptor(
        32u, 64u, 128u, false, false, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
    );
    mpp::tensor_ops::matmul2d<descPV, execution_simdgroups<4>> opPV;

    auto o0 = opPV.template get_destination_cooperative_tensor<decltype(tP), decltype(tK64), float>();
    auto o1 = opPV.template get_destination_cooperative_tensor<decltype(tP), decltype(tK64), float>();
    auto o2 = opPV.template get_destination_cooperative_tensor<decltype(tP), decltype(tK64), float>();
    auto o3 = opPV.template get_destination_cooperative_tensor<decltype(tP), decltype(tK64), float>();
    auto o4 = opPV.template get_destination_cooperative_tensor<decltype(tP), decltype(tK64), float>();
    auto o5 = opPV.template get_destination_cooperative_tensor<decltype(tP), decltype(tK64), float>();
    auto o6 = opPV.template get_destination_cooperative_tensor<decltype(tP), decltype(tK64), float>();
    auto o7 = opPV.template get_destination_cooperative_tensor<decltype(tP), decltype(tK64), float>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < o0.get_capacity(); ++i) if (o0.is_valid_element(i)) {
        o0[i] = 0.0f; o1[i] = 0.0f; o2[i] = 0.0f; o3[i] = 0.0f;
        o4[i] = 0.0f; o5[i] = 0.0f; o6[i] = 0.0f; o7[i] = 0.0f;
    }

    uint total_valid = 0u;
    for (uint j0 = j_lo; j0 < j_hi; j0 += 128u) {
        int raw_r = -1;
        {
            uint j = j0 + tid;
            if (j < j_hi) {
                int r = idx_row[j];
                if (r >= 0 && uint(r) < p.kv_len && (p.causal == 0u || uint(r) <= max_pos)) raw_r = r;
            }
        }
        uint msk = uint(simd_vote::vote_t(simd_ballot(raw_r >= 0)));
        if (lane == 0u) s_ok[sg] = msk;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint m0 = s_ok[0], m1 = s_ok[1], m2 = s_ok[2], m3 = s_ok[3];
        if ((m0 | m1 | m2 | m3) == 0u) continue;

        bool row_ok = (raw_r >= 0);
        device const uint4* kv_row = reinterpret_cast<device const uint4*>(
            kv_cache + ulong(uint(max(raw_r, 0))) * 576ul
        );
        auto tQ_i = tQ0.template slice<96, 32>(0, 0);
        auto cS = opQK128.template get_destination_cooperative_tensor<decltype(tQ_i), decltype(tK96), float>();
        #pragma clang loop unroll(full)
        for (int i = 0; i < cS.get_capacity(); ++i) if (cS.is_valid_element(i)) cS[i] = 0.0f;

        threadgroup uint4* dst96 = reinterpret_cast<threadgroup uint4*>(&u.kv96_128[tid * 96u]);
        #pragma unroll
        for (uint d0 = 0u; d0 < 576u; d0 += 96u) {
            if (row_ok) {
                device const uint4* src = kv_row + (d0 >> 3u);
                #pragma unroll
                for (uint c = 0u; c < 12u; ++c) dst96[c] = src[c];
            } else {
                #pragma unroll
                for (uint c = 0u; c < 12u; ++c) dst96[c] = uint4(0u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto tQs = tQ0.template slice<96, 32>(int(d0), 0);
            opQK128.run(tQs, tK96, cS);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        auto tS = tensor<threadgroup float, extents<int, 128, 32>, tensor_inline>(u.pv.sc, extents<int, 128, 32>());
        cS.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bool ok0 = ((m0 & lane_bit) != 0u);
        bool ok1 = ((m1 & lane_bit) != 0u);
        bool ok2 = ((m2 & lane_bit) != 0u);
        bool ok3 = ((m3 & lane_bit) != 0u);
        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) {
            uint hr = sg + k * 4u;
            float v0 = ok0 ? (u.pv.sc[hr * 128u + lane] * sc_log2) : -1.0e30f;
            float v1 = ok1 ? (u.pv.sc[hr * 128u + 32u + lane] * sc_log2) : -1.0e30f;
            float v2 = ok2 ? (u.pv.sc[hr * 128u + 64u + lane] * sc_log2) : -1.0e30f;
            float v3 = ok3 ? (u.pv.sc[hr * 128u + 96u + lane] * sc_log2) : -1.0e30f;
            float bmax = simd_max(max(max(v0, v1), max(v2, v3)));
            float om = r_m[k];
            float nm = (total_valid > 0u) ? max(om, bmax) : bmax;
            float al = (total_valid > 0u) ? fast::exp2(om - nm) : 0.0f;
            float p0 = ok0 ? fast::exp2(v0 - nm) : 0.0f;
            float p1 = ok1 ? fast::exp2(v1 - nm) : 0.0f;
            float p2 = ok2 ? fast::exp2(v2 - nm) : 0.0f;
            float p3 = ok3 ? fast::exp2(v3 - nm) : 0.0f;
            float bl = simd_sum((p0 + p1) + (p2 + p3));
            u.pv.p[hr * 128u + lane] = bfloat(p0);
            u.pv.p[hr * 128u + 32u + lane] = bfloat(p1);
            u.pv.p[hr * 128u + 64u + lane] = bfloat(p2);
            u.pv.p[hr * 128u + 96u + lane] = bfloat(p3);
            r_l[k] = (total_valid > 0u) ? fma(r_l[k], al, bl) : bl;
            r_m[k] = nm;
            if (lane == 0u) s_al[hr] = al;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (total_valid > 0u) {
            #pragma clang loop unroll(full)
            for (int i = 0; i < o0.get_capacity(); ++i) if (o0.is_valid_element(i)) {
                auto ix = o0.get_multidimensional_index(i);
                float al = s_al[uint(ix[1])];
                o0[i] *= al; o1[i] *= al; o2[i] *= al; o3[i] *= al;
                o4[i] *= al; o5[i] *= al; o6[i] *= al; o7[i] *= al;
            }
        }
        total_valid = 1u;

        threadgroup uint4* dst64 = reinterpret_cast<threadgroup uint4*>(&u.pv.kv64_128[tid * 64u]);
        #define LAMINAR_MLA_SK_PV(IDX, ACC) do { \
            if (row_ok) { \
                device const uint4* src = kv_row + ((IDX) * 8u); \
                uint4 b0 = src[0u ^ swz8], b1 = src[1u ^ swz8], b2 = src[2u ^ swz8], b3 = src[3u ^ swz8]; \
                uint4 b4 = src[4u ^ swz8], b5 = src[5u ^ swz8], b6 = src[6u ^ swz8], b7 = src[7u ^ swz8]; \
                dst64[0u ^ swz8] = b0; dst64[1u ^ swz8] = b1; dst64[2u ^ swz8] = b2; dst64[3u ^ swz8] = b3; \
                dst64[4u ^ swz8] = b4; dst64[5u ^ swz8] = b5; dst64[6u ^ swz8] = b6; dst64[7u ^ swz8] = b7; \
            } else { \
                for (uint c = 0u; c < 8u; ++c) dst64[c] = uint4(0u); \
            } \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
            opPV.run(tP, tK64, ACC); \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
        } while (0)
        LAMINAR_MLA_SK_PV(0u, o0); LAMINAR_MLA_SK_PV(1u, o1);
        LAMINAR_MLA_SK_PV(2u, o2); LAMINAR_MLA_SK_PV(3u, o3);
        LAMINAR_MLA_SK_PV(4u, o4); LAMINAR_MLA_SK_PV(5u, o5);
        LAMINAR_MLA_SK_PV(6u, o6); LAMINAR_MLA_SK_PV(7u, o7);
        #undef LAMINAR_MLA_SK_PV
    }

    if (total_valid == 0u) {
        if (tid < 32u) {
            part_ml[ml_base + ulong(tid) * 2ul + 0ul] = -1.0e30f;
            part_ml[ml_base + ulong(tid) * 2ul + 1ul] = 0.0f;
        }
        return;
    }

    if (lane == 0u) {
        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) {
            uint hr = sg + k * 4u;
            part_ml[ml_base + ulong(hr) * 2ul + 0ul] = r_m[k];
            part_ml[ml_base + ulong(hr) * 2ul + 1ul] = r_l[k];
        }
    }
    { auto ts = tOut.template slice<64, 32>(0,   0); o0.store(ts); }
    { auto ts = tOut.template slice<64, 32>(64,  0); o1.store(ts); }
    { auto ts = tOut.template slice<64, 32>(128, 0); o2.store(ts); }
    { auto ts = tOut.template slice<64, 32>(192, 0); o3.store(ts); }
    { auto ts = tOut.template slice<64, 32>(256, 0); o4.store(ts); }
    { auto ts = tOut.template slice<64, 32>(320, 0); o5.store(ts); }
    { auto ts = tOut.template slice<64, 32>(384, 0); o6.store(ts); }
    { auto ts = tOut.template slice<64, 32>(448, 0); o7.store(ts); }
}
#endif
";

/// Emits the Apple10 Metal 4 Flash-MLA fast prefill (`m4_32h_fast`) and Split-KV decode
/// (`m4_32h_splitk` + `laminar_mla_splitk_reduce_bf16`) kernels.
pub(super) fn emit_metal4_mla_fast_kernels(out: &mut String) {
    out.push_str(METAL4_MLA_FAST_MSL);
}
