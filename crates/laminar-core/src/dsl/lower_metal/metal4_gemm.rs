//! Apple10 Metal 4 (`__METAL_VERSION__ >= 400`, `mpp::tensor_ops::matmul2d`) emitters for
//! FP8 E4M3 + block-32x32 UE8M0 GEMM / grouped GEMM / Gate+Up+SwiGLU, INT8 rowwise LM head,
//! direct-device BF16 `f32`-scale GEMM, and Split-K BF16 mHC projection + row sum-squares.

use crate::dsl::metal4_abi::Metal4FastPathFlags;

const METAL4_FP8_PRELUDE: &str = r"
// --- Laminar Apple10 Metal 4 FP8 / Linear Fast-Path Helpers ---
namespace laminar_m4_gemm {

constant half FP8_E4M3_H256[256] = {
    0.0h, 0.001953125h, 0.00390625h, 0.005859375h, 0.0078125h, 0.009765625h, 0.01171875h, 0.013671875h,
    0.015625h, 0.017578125h, 0.01953125h, 0.021484375h, 0.0234375h, 0.025390625h, 0.02734375h, 0.029296875h,
    0.03125h, 0.03515625h, 0.0390625h, 0.04296875h, 0.046875h, 0.05078125h, 0.0546875h, 0.05859375h,
    0.0625h, 0.0703125h, 0.078125h, 0.0859375h, 0.09375h, 0.1015625h, 0.109375h, 0.1171875h,
    0.125h, 0.140625h, 0.15625h, 0.171875h, 0.1875h, 0.203125h, 0.21875h, 0.234375h,
    0.25h, 0.28125h, 0.3125h, 0.34375h, 0.375h, 0.40625h, 0.4375h, 0.46875h,
    0.5h, 0.5625h, 0.625h, 0.6875h, 0.75h, 0.8125h, 0.875h, 0.9375h,
    1.0h, 1.125h, 1.25h, 1.375h, 1.5h, 1.625h, 1.75h, 1.875h,
    2.0h, 2.25h, 2.5h, 2.75h, 3.0h, 3.25h, 3.5h, 3.75h,
    4.0h, 4.5h, 5.0h, 5.5h, 6.0h, 6.5h, 7.0h, 7.5h,
    8.0h, 9.0h, 10.0h, 11.0h, 12.0h, 13.0h, 14.0h, 15.0h,
    16.0h, 18.0h, 20.0h, 22.0h, 24.0h, 26.0h, 28.0h, 30.0h,
    32.0h, 36.0h, 40.0h, 44.0h, 48.0h, 52.0h, 56.0h, 60.0h,
    64.0h, 72.0h, 80.0h, 88.0h, 96.0h, 104.0h, 112.0h, 120.0h,
    128.0h, 144.0h, 160.0h, 176.0h, 192.0h, 208.0h, 224.0h, 240.0h,
    256.0h, 288.0h, 320.0h, 352.0h, 384.0h, 416.0h, 448.0h, 0.0h,
    -0.0h, -0.001953125h, -0.00390625h, -0.005859375h, -0.0078125h, -0.009765625h, -0.01171875h, -0.013671875h,
    -0.015625h, -0.017578125h, -0.01953125h, -0.021484375h, -0.0234375h, -0.025390625h, -0.02734375h, -0.029296875h,
    -0.03125h, -0.03515625h, -0.0390625h, -0.04296875h, -0.046875h, -0.05078125h, -0.0546875h, -0.05859375h,
    -0.0625h, -0.0703125h, -0.078125h, -0.0859375h, -0.09375h, -0.1015625h, -0.109375h, -0.1171875h,
    -0.125h, -0.140625h, -0.15625h, -0.171875h, -0.1875h, -0.203125h, -0.21875h, -0.234375h,
    -0.25h, -0.28125h, -0.3125h, -0.34375h, -0.375h, -0.40625h, -0.4375h, -0.46875h,
    -0.5h, -0.5625h, -0.625h, -0.6875h, -0.75h, -0.8125h, -0.875h, -0.9375h,
    -1.0h, -1.125h, -1.25h, -1.375h, -1.5h, -1.625h, -1.75h, -1.875h,
    -2.0h, -2.25h, -2.5h, -2.75h, -3.0h, -3.25h, -3.5h, -3.75h,
    -4.0h, -4.5h, -5.0h, -5.5h, -6.0h, -6.5h, -7.0h, -7.5h,
    -8.0h, -9.0h, -10.0h, -11.0h, -12.0h, -13.0h, -14.0h, -15.0h,
    -16.0h, -18.0h, -20.0h, -22.0h, -24.0h, -26.0h, -28.0h, -30.0h,
    -32.0h, -36.0h, -40.0h, -44.0h, -48.0h, -52.0h, -56.0h, -60.0h,
    -64.0h, -72.0h, -80.0h, -88.0h, -96.0h, -104.0h, -112.0h, -120.0h,
    -128.0h, -144.0h, -160.0h, -176.0h, -192.0h, -208.0h, -224.0h, -240.0h,
    -256.0h, -288.0h, -320.0h, -352.0h, -384.0h, -416.0h, -448.0h, 0.0h,
};

static inline float ue8m0_f32(uchar bits) {
    uint b = uint(bits);
    return as_type<float>((b == 0u) ? 0x00400000u : (b << 23u));
}

static inline float sigmoid_f32(float x) {
    return 1.0f / (1.0f + exp(-x));
}

} // namespace laminar_m4_gemm
";

const METAL4_FP8_B32_GEMMS: &str = r"
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400 && defined(__HAVE_TENSOR__)

struct LaminarFp8GemmM4Params {
    uint m;
    uint n;
    uint k;
    uint s_stride;
    uint add_inplace;
};

struct LaminarFp8GemmM4RopeParams {
    uint m;
    uint n;
    uint k;
    uint s_stride;
    uint head_dim;
    uint rope_dim;
};

struct LaminarGroupedFp8M4Params {
    uint m;
    uint o_groups;
    uint o_rank;
    uint group_in;
    uint s_stride;
};

struct LaminarFp8GateUpM4Params {
    uint m;
    uint n;
    uint k;
    uint s_stride;
    float limit;
};

namespace laminar_m4_gemm {

template <uint BM, uint BN, uint BK>
static inline void fp8_b32_gemm_m4_run(
    device const bfloat* x,
    device const uchar* w,
    device const uchar* sc,
    device bfloat* y,
    constant LaminarFp8GemmM4Params& p,
    threadgroup bfloat* s_w_all,
    uint2 tgid,
    uint tid
) {
    uint m0 = tgid.y * BM;
    uint n0 = tgid.x * BN;
    if (m0 >= p.m || n0 >= p.n) return;

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BN, BK, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
    );
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;

    auto tA0 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
        const_cast<device bfloat*>(x) + ulong(m0) * ulong(p.k),
        dextents<int, 2>(int(p.k), int(p.m - m0))
    );
    auto tB0 = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(
        s_w_all, dextents<int, 2>(BK, BN)
    );
    auto tB1 = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(
        s_w_all + BN * BK, dextents<int, 2>(BK, BN)
    );
    auto c_coop = op.template get_destination_cooperative_tensor<decltype(tA0.slice(0, 0)), decltype(tB0), float>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < c_coop.get_capacity(); ++i) {
        if (c_coop.is_valid_element(i)) c_coop[i] = 0.0f;
    }

    constexpr uint kThreadsPerRow = 128u / BN;
    constexpr uint kColsPerThread = BK / kThreadsPerRow;
    uint w_row_l = tid / kThreadsPerRow;
    uint w_col_l = (tid % kThreadsPerRow) * kColsPerThread;
    uint w_row_g = n0 + w_row_l;
    ulong ku = ulong(p.k);
    ulong s_row = ulong(w_row_g >> 5u) * ulong(p.s_stride);
    uint buf = 0u;

    for (uint k0 = 0u; k0 < p.k; k0 += BK) {
        threadgroup bfloat* s_w = s_w_all + buf * (BN * BK);
        uint k_col = k0 + w_col_l;
        threadgroup bfloat4* sw4 = (threadgroup bfloat4*)(&s_w[w_row_l * BK + w_col_l]);
        if (w_row_g < p.n && k_col < p.k) {
            float sf = ue8m0_f32(sc[s_row + ulong(k_col >> 5u)]);
            device const uchar4* wp4 = (device const uchar4*)(w + ulong(w_row_g) * ku + ulong(k_col));
            #pragma unroll
            for (uint j = 0u; j < kColsPerThread / 4u; ++j) {
                uchar4 wv = wp4[j];
                sw4[j] = bfloat4(float4(
                    float(FP8_E4M3_H256[wv.x]),
                    float(FP8_E4M3_H256[wv.y]),
                    float(FP8_E4M3_H256[wv.z]),
                    float(FP8_E4M3_H256[wv.w])
                ) * sf);
            }
        } else {
            #pragma unroll
            for (uint j = 0u; j < kColsPerThread / 4u; ++j) sw4[j] = bfloat4(0.0bf);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tA = tA0.slice(int(k0), 0);
        if (buf == 0u) op.run(tA, tB0, c_coop);
        else           op.run(tA, tB1, c_coop);
        buf ^= 1u;
    }

    ulong nu = ulong(p.n);
    #pragma clang loop unroll(full)
    for (int i = 0; i < c_coop.get_capacity(); ++i) {
        if (c_coop.is_valid_element(i)) {
            auto idx = c_coop.get_multidimensional_index(i);
            uint gm = m0 + uint(idx[1]);
            uint gn = n0 + uint(idx[0]);
            if (gm < p.m && gn < p.n) {
                ulong di = ulong(gm) * nu + ulong(gn);
                float v = c_coop[i];
                y[di] = (p.add_inplace != 0u) ? bfloat(float(y[di]) + v) : bfloat(v);
            }
        }
    }
}

template <uint BM, uint BN, uint BK>
static inline void grouped_fp8_b32_m4_run(
    device const bfloat* x,
    device const uchar* w,
    device const uchar* sc,
    device bfloat* y,
    constant LaminarGroupedFp8M4Params& p,
    threadgroup bfloat* s_w_all,
    uint3 tgid,
    uint tid
) {
    uint g = tgid.z;
    uint m0 = tgid.y * BM;
    uint local_n0 = tgid.x * BN;
    if (g >= p.o_groups || m0 >= p.m || local_n0 >= p.o_rank) return;

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BN, BK, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
    );
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;

    uint x_stride = p.o_groups * p.group_in;
    auto tA0 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
        const_cast<device bfloat*>(x) + ulong(m0) * ulong(x_stride),
        dextents<int, 2>(int(x_stride), int(p.m - m0))
    );
    auto tB0 = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(
        s_w_all, dextents<int, 2>(BK, BN)
    );
    auto tB1 = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(
        s_w_all + BN * BK, dextents<int, 2>(BK, BN)
    );
    auto c_coop = op.template get_destination_cooperative_tensor<decltype(tA0.slice(0, 0)), decltype(tB0), float>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < c_coop.get_capacity(); ++i) {
        if (c_coop.is_valid_element(i)) c_coop[i] = 0.0f;
    }

    constexpr uint kThreadsPerRow = 128u / BN;
    constexpr uint kColsPerThread = BK / kThreadsPerRow;
    uint w_row_l = tid / kThreadsPerRow;
    uint w_col_l = (tid % kThreadsPerRow) * kColsPerThread;
    uint local_row = local_n0 + w_row_l;
    uint out_row = g * p.o_rank + local_row;
    ulong ku = ulong(p.group_in);
    ulong s_row = ulong(out_row >> 5u) * ulong(p.s_stride);
    uint g_x_off = g * p.group_in;
    uint buf = 0u;

    for (uint k0 = 0u; k0 < p.group_in; k0 += BK) {
        threadgroup bfloat* s_w = s_w_all + buf * (BN * BK);
        uint k_col = k0 + w_col_l;
        threadgroup bfloat4* sw4 = (threadgroup bfloat4*)(&s_w[w_row_l * BK + w_col_l]);
        if (local_row < p.o_rank && k_col < p.group_in) {
            float sf = ue8m0_f32(sc[s_row + ulong(k_col >> 5u)]);
            device const uchar4* wp4 = (device const uchar4*)(w + ulong(out_row) * ku + ulong(k_col));
            #pragma unroll
            for (uint j = 0u; j < kColsPerThread / 4u; ++j) {
                uchar4 wv = wp4[j];
                sw4[j] = bfloat4(float4(
                    float(FP8_E4M3_H256[wv.x]),
                    float(FP8_E4M3_H256[wv.y]),
                    float(FP8_E4M3_H256[wv.z]),
                    float(FP8_E4M3_H256[wv.w])
                ) * sf);
            }
        } else {
            #pragma unroll
            for (uint j = 0u; j < kColsPerThread / 4u; ++j) sw4[j] = bfloat4(0.0bf);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tA = tA0.slice(int(g_x_off + k0), 0);
        if (buf == 0u) op.run(tA, tB0, c_coop);
        else           op.run(tA, tB1, c_coop);
        buf ^= 1u;
    }

    ulong y_stride = ulong(p.o_groups) * ulong(p.o_rank);
    uint g_y_off = g * p.o_rank;
    #pragma clang loop unroll(full)
    for (int i = 0; i < c_coop.get_capacity(); ++i) {
        if (c_coop.is_valid_element(i)) {
            auto idx = c_coop.get_multidimensional_index(i);
            uint gm = m0 + uint(idx[1]);
            uint ln = local_n0 + uint(idx[0]);
            if (gm < p.m && ln < p.o_rank) {
                y[ulong(gm) * y_stride + ulong(g_y_off + ln)] = bfloat(c_coop[i]);
            }
        }
    }
}

template <uint BM, uint BN, uint BK>
static inline void fp8_b32_gate_up_swiglu_m4_run(
    device const bfloat* x,
    device const uchar* w1,
    device const uchar* s1,
    device const uchar* w3,
    device const uchar* s3,
    device bfloat* y,
    constant LaminarFp8GateUpM4Params& p,
    threadgroup bfloat* s_wg,
    threadgroup bfloat* s_wu,
    uint2 tgid,
    uint tid
) {
    uint m0 = tgid.y * BM;
    uint n0 = tgid.x * BN;
    if (m0 >= p.m || n0 >= p.n) return;

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BN, BK, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
    );
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;

    auto tA0 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
        const_cast<device bfloat*>(x) + ulong(m0) * ulong(p.k),
        dextents<int, 2>(int(p.k), int(p.m - m0))
    );
    auto tBg = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(
        s_wg, dextents<int, 2>(BK, BN)
    );
    auto tBu = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(
        s_wu, dextents<int, 2>(BK, BN)
    );
    auto cg = op.template get_destination_cooperative_tensor<decltype(tA0.slice(0, 0)), decltype(tBg), float>();
    auto cu = op.template get_destination_cooperative_tensor<decltype(tA0.slice(0, 0)), decltype(tBu), float>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < cg.get_capacity(); ++i) {
        if (cg.is_valid_element(i)) { cg[i] = 0.0f; cu[i] = 0.0f; }
    }

    constexpr uint kThreadsPerRow = 128u / BN;
    constexpr uint kColsPerThread = BK / kThreadsPerRow;
    uint w_row_l = tid / kThreadsPerRow;
    uint w_col_l = (tid % kThreadsPerRow) * kColsPerThread;
    uint w_row_g = n0 + w_row_l;
    ulong ku = ulong(p.k);
    ulong s_row = ulong(w_row_g >> 5u) * ulong(p.s_stride);

    for (uint k0 = 0u; k0 < p.k; k0 += BK) {
        uint k_col = k0 + w_col_l;
        threadgroup bfloat4* dg4 = (threadgroup bfloat4*)(&s_wg[w_row_l * BK + w_col_l]);
        threadgroup bfloat4* du4 = (threadgroup bfloat4*)(&s_wu[w_row_l * BK + w_col_l]);
        if (w_row_g < p.n && k_col < p.k) {
            ulong s_idx = s_row + ulong(k_col >> 5u);
            float sf1 = ue8m0_f32(s1[s_idx]);
            float sf3 = ue8m0_f32(s3[s_idx]);
            ulong w_off = ulong(w_row_g) * ku + ulong(k_col);
            device const uchar4* g4 = (device const uchar4*)(w1 + w_off);
            device const uchar4* u4 = (device const uchar4*)(w3 + w_off);
            #pragma unroll
            for (uint j = 0u; j < kColsPerThread / 4u; ++j) {
                uchar4 gv = g4[j];
                uchar4 uv = u4[j];
                dg4[j] = bfloat4(float4(
                    float(FP8_E4M3_H256[gv.x]),
                    float(FP8_E4M3_H256[gv.y]),
                    float(FP8_E4M3_H256[gv.z]),
                    float(FP8_E4M3_H256[gv.w])
                ) * sf1);
                du4[j] = bfloat4(float4(
                    float(FP8_E4M3_H256[uv.x]),
                    float(FP8_E4M3_H256[uv.y]),
                    float(FP8_E4M3_H256[uv.z]),
                    float(FP8_E4M3_H256[uv.w])
                ) * sf3);
            }
        } else {
            #pragma unroll
            for (uint j = 0u; j < kColsPerThread / 4u; ++j) {
                dg4[j] = bfloat4(0.0bf);
                du4[j] = bfloat4(0.0bf);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tA = tA0.slice(int(k0), 0);
        op.run(tA, tBg, cg);
        op.run(tA, tBu, cu);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    ulong nu = ulong(p.n);
    #pragma clang loop unroll(full)
    for (int i = 0; i < cg.get_capacity(); ++i) {
        if (cg.is_valid_element(i)) {
            auto idx = cg.get_multidimensional_index(i);
            uint gm = m0 + uint(idx[1]);
            uint gn = n0 + uint(idx[0]);
            if (gm < p.m && gn < p.n) {
                float gc = (p.limit > 0.0f) ? clamp(cg[i], -p.limit, p.limit) : cg[i];
                float uc = (p.limit > 0.0f) ? clamp(cu[i], -p.limit, p.limit) : cu[i];
                y[ulong(gm) * nu + ulong(gn)] = bfloat((gc * sigmoid_f32(gc)) * uc);
            }
        }
    }
}

} // namespace laminar_m4_gemm

kernel void laminar_fp8_b32_gemm_m4_64x32x64(
    device const bfloat* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device const uchar* sc [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant LaminarFp8GemmM4Params& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup bfloat s_w_all[2 * 32 * 64];
    laminar_m4_gemm::fp8_b32_gemm_m4_run<64u, 32u, 64u>(x, w, sc, y, p, s_w_all, tgid, tid);
}

kernel void laminar_fp8_b32_gemm_m4_128x64x64(
    device const bfloat* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device const uchar* sc [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant LaminarFp8GemmM4Params& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup bfloat s_w_all[2 * 64 * 64];
    laminar_m4_gemm::fp8_b32_gemm_m4_run<128u, 64u, 64u>(x, w, sc, y, p, s_w_all, tgid, tid);
}

kernel void laminar_fp8_b32_gemm_m4_64x32x64_rope(
    device const bfloat* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device const uchar* sc [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    device const float* cos_tbl [[buffer(4)]],
    device const float* sin_tbl [[buffer(5)]],
    device const uint* pos_ids [[buffer(6)]],
    constant LaminarFp8GemmM4RopeParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    constexpr uint BM = 64u;
    constexpr uint BN = 32u;
    constexpr uint BK = 64u;
    uint m0 = tgid.y * BM;
    uint n0 = tgid.x * BN;
    if (m0 >= p.m || n0 >= p.n) return;

    threadgroup bfloat s_w_all[2 * BN * BK];
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BN, BK, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
    );
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
    auto tA0 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
        const_cast<device bfloat*>(x) + ulong(m0) * ulong(p.k),
        dextents<int, 2>(int(p.k), int(p.m - m0))
    );
    auto tB0 = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(
        s_w_all, dextents<int, 2>(BK, BN)
    );
    auto tB1 = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(
        s_w_all + BN * BK, dextents<int, 2>(BK, BN)
    );
    auto c_coop = op.template get_destination_cooperative_tensor<decltype(tA0.slice(0, 0)), decltype(tB0), float>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < c_coop.get_capacity(); ++i) {
        if (c_coop.is_valid_element(i)) c_coop[i] = 0.0f;
    }

    uint w_row_l = tid >> 2u;
    uint w_col_l = (tid & 3u) * 16u;
    uint w_row_g = n0 + w_row_l;
    ulong ku = ulong(p.k);
    ulong s_row = ulong(w_row_g >> 5u) * ulong(p.s_stride);
    uint buf = 0u;

    for (uint k0 = 0u; k0 < p.k; k0 += BK) {
        threadgroup bfloat* s_w = s_w_all + buf * (BN * BK);
        uint k_col = k0 + w_col_l;
        threadgroup bfloat4* sw4 = (threadgroup bfloat4*)(&s_w[w_row_l * BK + w_col_l]);
        if (w_row_g < p.n && k_col < p.k) {
            float sf = laminar_m4_gemm::ue8m0_f32(sc[s_row + ulong(k_col >> 5u)]);
            device const uchar4* wp4 = (device const uchar4*)(w + ulong(w_row_g) * ku + ulong(k_col));
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                uchar4 wv = wp4[j];
                sw4[j] = bfloat4(float4(
                    float(laminar_m4_gemm::FP8_E4M3_H256[wv.x]),
                    float(laminar_m4_gemm::FP8_E4M3_H256[wv.y]),
                    float(laminar_m4_gemm::FP8_E4M3_H256[wv.z]),
                    float(laminar_m4_gemm::FP8_E4M3_H256[wv.w])
                ) * sf);
            }
        } else {
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) sw4[j] = bfloat4(0.0bf);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tA = tA0.slice(int(k0), 0);
        if (buf == 0u) op.run(tA, tB0, c_coop);
        else           op.run(tA, tB1, c_coop);
        buf ^= 1u;
    }

    ulong nu = ulong(p.n);
    uint ch0 = n0 % p.head_dim;
    uint rope_start = p.head_dim - p.rope_dim;
    if (p.rope_dim > 0u && ch0 + BN > rope_start) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float* s_c = (threadgroup float*)s_w_all;
        auto tC = tensor<threadgroup float, dextents<int, 2>, tensor_inline>(
            s_c, dextents<int, 2>(int(BN), int(BM))
        );
        c_coop.store(tC);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint half_rope = p.rope_dim >> 1u;
        uint pairs_per_row = BN >> 1u;
        uint m_lim = min(BM, p.m - m0);
        for (uint pidx = tid; pidx < m_lim * pairs_per_row; pidx += 128u) {
            uint lm = pidx >> 4u;
            uint lp = pidx & 15u;
            uint gn = n0 + lp * 2u;
            if (gn < p.n) {
                float a = s_c[lm * BN + lp * 2u];
                float b = s_c[lm * BN + lp * 2u + 1u];
                uint ch = ch0 + lp * 2u;
                if (ch >= rope_start && gn + 1u < p.n) {
                    ulong cs_idx = ulong(pos_ids[m0 + lm]) * ulong(half_rope)
                                 + ulong((ch - rope_start) >> 1u);
                    float c = cos_tbl[cs_idx];
                    float s = sin_tbl[cs_idx];
                    float ra = fma(a, c, -b * s);
                    float rb = fma(a, s,  b * c);
                    a = ra; b = rb;
                }
                ulong di = ulong(m0 + lm) * nu + ulong(gn);
                y[di] = bfloat(a);
                if (gn + 1u < p.n) y[di + 1ul] = bfloat(b);
            }
        }
    } else {
        #pragma clang loop unroll(full)
        for (int i = 0; i < c_coop.get_capacity(); ++i) {
            if (c_coop.is_valid_element(i)) {
                auto idx = c_coop.get_multidimensional_index(i);
                uint gm = m0 + uint(idx[1]);
                uint gn = n0 + uint(idx[0]);
                if (gm < p.m && gn < p.n) {
                    y[ulong(gm) * nu + ulong(gn)] = bfloat(c_coop[i]);
                }
            }
        }
    }
}

kernel void laminar_grouped_fp8_b32_m4_64x32x64(
    device const bfloat* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device const uchar* sc [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant LaminarGroupedFp8M4Params& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup bfloat s_w_all[2 * 32 * 64];
    laminar_m4_gemm::grouped_fp8_b32_m4_run<64u, 32u, 64u>(x, w, sc, y, p, s_w_all, tgid, tid);
}

kernel void laminar_grouped_fp8_b32_m4_128x64x64(
    device const bfloat* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device const uchar* sc [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant LaminarGroupedFp8M4Params& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup bfloat s_w_all[2 * 64 * 64];
    laminar_m4_gemm::grouped_fp8_b32_m4_run<128u, 64u, 64u>(x, w, sc, y, p, s_w_all, tgid, tid);
}

kernel void laminar_fp8_b32_gate_up_swiglu_m4_64x32x64(
    device const bfloat* x [[buffer(0)]],
    device const uchar* w1 [[buffer(1)]],
    device const uchar* s1 [[buffer(2)]],
    device const uchar* w3 [[buffer(3)]],
    device const uchar* s3 [[buffer(4)]],
    device bfloat* y [[buffer(5)]],
    constant LaminarFp8GateUpM4Params& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup bfloat s_wg[32 * 64];
    threadgroup bfloat s_wu[32 * 64];
    laminar_m4_gemm::fp8_b32_gate_up_swiglu_m4_run<64u, 32u, 64u>(x, w1, s1, w3, s3, y, p, s_wg, s_wu, tgid, tid);
}

kernel void laminar_fp8_b32_gate_up_swiglu_m4_128x64x64(
    device const bfloat* x [[buffer(0)]],
    device const uchar* w1 [[buffer(1)]],
    device const uchar* s1 [[buffer(2)]],
    device const uchar* w3 [[buffer(3)]],
    device const uchar* s3 [[buffer(4)]],
    device bfloat* y [[buffer(5)]],
    constant LaminarFp8GateUpM4Params& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup bfloat s_wg[64 * 64];
    threadgroup bfloat s_wu[64 * 64];
    laminar_m4_gemm::fp8_b32_gate_up_swiglu_m4_run<128u, 64u, 64u>(x, w1, s1, w3, s3, y, p, s_wg, s_wu, tgid, tid);
}

#endif
";

const METAL4_INT8_ROWWISE_GEMM: &str = r"
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400 && defined(__HAVE_TENSOR__)

struct LaminarInt8RowwiseM4Params {
    uint m;
    uint n;
    uint k;
};

kernel void laminar_gemm_int8_rowwise_m4_64x32x64(
    device const bfloat* x [[buffer(0)]],
    device const char* w_q [[buffer(1)]],
    device const float* w_scale [[buffer(2)]],
    device float* y_f32 [[buffer(3)]],
    constant LaminarInt8RowwiseM4Params& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint m0 = tgid.y * 64u;
    uint n0 = tgid.x * 32u;
    if (m0 >= p.m || n0 >= p.n) return;

    threadgroup half s_w_all[2 * 32 * 64];
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        64, 32, 64, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
    );
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
    auto tA0 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
        const_cast<device bfloat*>(x) + ulong(m0) * ulong(p.k),
        dextents<int, 2>(int(p.k), int(min(64u, p.m - m0)))
    );
    auto tW0 = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(
        s_w_all, dextents<int, 2>(64, 32)
    );
    auto tW1 = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(
        s_w_all + 32 * 64, dextents<int, 2>(64, 32)
    );
    auto cc = op.template get_destination_cooperative_tensor<decltype(tA0.slice(0, 0)), decltype(tW0), float>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < cc.get_capacity(); ++i) if (cc.is_valid_element(i)) cc[i] = 0.0f;

    uint row_in_iter = tid >> 4u;
    uint col4 = (tid & 15u) * 4u;
    uint buf = 0u;
    for (uint k0 = 0u; k0 < p.k; k0 += 64u) {
        threadgroup half* sw = s_w_all + buf * (32u * 64u);
        #pragma unroll
        for (uint r0 = 0u; r0 < 32u; r0 += 8u) {
            uint r = r0 + row_in_iter;
            uint gn = n0 + r;
            threadgroup half4* dst = (threadgroup half4*)(&sw[r * 64u + col4]);
            *dst = (gn < p.n && (k0 + col4) < p.k)
                ? half4(*(device const char4*)(w_q + ulong(gn) * ulong(p.k) + ulong(k0 + col4)))
                : half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tA = tA0.slice(int(k0), 0);
        if (buf == 0u) op.run(tA, tW0, cc);
        else           op.run(tA, tW1, cc);
        buf ^= 1u;
    }

    #pragma clang loop unroll(full)
    for (int i = 0; i < cc.get_capacity(); ++i) {
        if (cc.is_valid_element(i)) {
            auto idx = cc.get_multidimensional_index(i);
            uint gm = m0 + uint(idx[1]);
            uint gn = n0 + uint(idx[0]);
            if (gm < p.m && gn < p.n) {
                y_f32[ulong(gm) * ulong(p.n) + ulong(gn)] = cc[i] * w_scale[gn];
            }
        }
    }
}

#endif
";

const METAL4_BF16_SCALE_GEMM: &str = r"
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400 && defined(__HAVE_TENSOR__)

struct LaminarBf16GemmScaleM4Params {
    uint m;
    uint n;
    uint k;
    float scale;
};

kernel void laminar_bf16_gemm_f32_scale_m4_64x32x64(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device float* y_f32 [[buffer(2)]],
    constant LaminarBf16GemmScaleM4Params& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    uint m0 = tgid.y * 64u;
    uint n0 = tgid.x * 32u;
    if (m0 >= p.m || n0 >= p.n) return;

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        64, 32, 64, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
    );
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
    auto tA0 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
        const_cast<device bfloat*>(x) + ulong(m0) * ulong(p.k),
        dextents<int, 2>(int(p.k), int(min(64u, p.m - m0)))
    );
    auto tB0 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
        const_cast<device bfloat*>(w) + ulong(n0) * ulong(p.k),
        dextents<int, 2>(int(p.k), int(min(32u, p.n - n0)))
    );
    auto cc = op.template get_destination_cooperative_tensor<decltype(tA0.slice(0, 0)), decltype(tB0.slice(0, 0)), float>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < cc.get_capacity(); ++i) if (cc.is_valid_element(i)) cc[i] = 0.0f;

    for (uint k0 = 0u; k0 < p.k; k0 += 64u) {
        auto tA = tA0.slice(int(k0), 0);
        auto tB = tB0.slice(int(k0), 0);
        op.run(tA, tB, cc);
    }

    #pragma clang loop unroll(full)
    for (int i = 0; i < cc.get_capacity(); ++i) {
        if (cc.is_valid_element(i)) {
            auto idx = cc.get_multidimensional_index(i);
            uint gm = m0 + uint(idx[1]);
            uint gn = n0 + uint(idx[0]);
            if (gm < p.m && gn < p.n) {
                y_f32[ulong(gm) * ulong(p.n) + ulong(gn)] = cc[i] * p.scale;
            }
        }
    }
}

#endif
";

const METAL4_MHC_PROJ: &str = r"
struct LaminarMhcProjM4Params {
    uint m;
    uint mix_hc;
    uint hc_dim;
    uint k_split;
};

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400 && defined(__HAVE_TENSOR__)

kernel void laminar_mhc_proj_m4_64x32x64(
    device const bfloat* h [[buffer(0)]],
    device const bfloat* fn_w [[buffer(1)]],
    device float* mixes_out [[buffer(2)]],
    constant LaminarMhcProjM4Params& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint m0 = tgid.y * 64u;
    uint n0 = tgid.x * 32u;
    uint split = tgid.z;
    if (m0 >= p.m || n0 >= p.mix_hc || split >= p.k_split) return;

    uint chunk_k = p.hc_dim / p.k_split;
    uint k_start = split * chunk_k;
    uint k_end = k_start + chunk_k;

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        64, 32, 64, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
    );
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
    auto tA0 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
        const_cast<device bfloat*>(h) + ulong(m0) * ulong(p.hc_dim),
        dextents<int, 2>(int(p.hc_dim), int(min(64u, p.m - m0)))
    );
    auto tB0 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
        const_cast<device bfloat*>(fn_w) + ulong(n0) * ulong(p.hc_dim),
        dextents<int, 2>(int(p.hc_dim), int(min(32u, p.mix_hc - n0)))
    );
    auto cc = op.template get_destination_cooperative_tensor<decltype(tA0.slice(0, 0)), decltype(tB0.slice(0, 0)), float>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < cc.get_capacity(); ++i) if (cc.is_valid_element(i)) cc[i] = 0.0f;

    for (uint k0 = k_start; k0 < k_end; k0 += 64u) {
        auto tA = tA0.slice(int(k0), 0);
        auto tB = tB0.slice(int(k0), 0);
        op.run(tA, tB, cc);
    }

    ulong out_stride = ulong(p.mix_hc + 1u);
    ulong ks64 = ulong(p.k_split);
    #pragma clang loop unroll(full)
    for (int i = 0; i < cc.get_capacity(); ++i) {
        if (cc.is_valid_element(i)) {
            auto idx = cc.get_multidimensional_index(i);
            uint gm = m0 + uint(idx[1]);
            uint gn = n0 + uint(idx[0]);
            if (gm < p.m && gn < p.mix_hc) {
                mixes_out[(ulong(gm) * out_stride + ulong(gn)) * ks64 + ulong(split)] = cc[i];
            }
        }
    }
}

#endif

kernel void laminar_mhc_row_sumsq_bf16(
    device const bfloat* h [[buffer(0)]],
    device float* mixes_out [[buffer(1)]],
    constant LaminarMhcProjM4Params& p [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float s_red[8];
    uint tok = tgid.x;
    uint split = tgid.y;
    if (tok >= p.m || split >= p.k_split) return;
    uint chunk_k = p.hc_dim / p.k_split;
    uint k_start = split * chunk_k;
    uint k_end = k_start + chunk_k;
    ulong row_base = ulong(tok) * ulong(p.hc_dim);
    float acc = 0.0f;
    uint elem_off = tid << 2u;
    for (uint c = k_start; c < k_end; c += 1024u) {
        if (c + elem_off < k_end) {
            float4 v = float4(*(device const bfloat4*)(h + row_base + ulong(c + elem_off)));
            acc += dot(v, v);
        }
    }
    float s = simd_sum(acc);
    if (lane == 0u) s_red[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3]
                  + s_red[4] + s_red[5] + s_red[6] + s_red[7];
        ulong out_stride = ulong(p.mix_hc + 1u);
        ulong ks64 = ulong(p.k_split);
        mixes_out[(ulong(tok) * out_stride + ulong(p.mix_hc)) * ks64 + ulong(split)] = tot;
    }
}
";

/// Emits the requested Apple10 Metal 4 linear / GEMM / mHC projection kernels into `out`.
pub(super) fn emit_metal4_gemm_kernels(out: &mut String, flags: Metal4FastPathFlags) {
    if flags.fp8_b32 {
        out.push_str(METAL4_FP8_PRELUDE);
        out.push_str(METAL4_FP8_B32_GEMMS);
    }
    if flags.int8_rowwise {
        out.push_str(METAL4_INT8_ROWWISE_GEMM);
    }
    if flags.bf16_scale {
        out.push_str(METAL4_BF16_SCALE_GEMM);
    }
    if flags.mhc_proj {
        out.push_str(METAL4_MHC_PROJ);
    }
}
