//! Dense BF16 GEMV/GEMM and strided batched BF16 BMM Metal 3.1+ & Metal 4 MSL kernels.

pub(super) const BF16_HELPERS_MSL: &str = r"template <uint R>
static inline void bf16_gemv_128b_impl(
    device const bfloat* x,
    device const bfloat* w,
    device bfloat* y,
    GemmDimsParams p,
    uint2 tgid,
    uint sg,
    uint lane
) {
    uint n0 = tgid.x * (4u * R) + sg * R;
    if (n0 >= p.n) return;
    uint k8 = p.k >> 3u;
    float acc[R];
    device const bfloat4* w4[R];
    #pragma unroll
    for (uint r = 0u; r < R; ++r) {
        acc[r] = 0.0f;
        uint row = min(n0 + r, p.n - 1u);
        w4[r] = (device const bfloat4*)(w + ulong(row) * ulong(p.k));
    }
    device const bfloat4* x4 = (device const bfloat4*)x;
    for (uint i = lane; i < k8; i += 32u) {
        float4 xa = float4(x4[i * 2u]);
        float4 xb = float4(x4[i * 2u + 1u]);
        #pragma unroll
        for (uint r = 0u; r < R; ++r) {
            acc[r] += dot(xa, float4(w4[r][i * 2u]))
                    + dot(xb, float4(w4[r][i * 2u + 1u]));
        }
    }
    #pragma unroll
    for (uint r = 0u; r < R; ++r) {
        float v = simd_sum(acc[r]);
        if (lane == 0u && n0 + r < p.n) y[n0 + r] = bfloat(v);
    }
}

template <uint NT>
static inline void bf16_gemm_tn_impl(
    device const bfloat* x,
    device const bfloat* w,
    device bfloat* y,
    GemmDimsParams p,
    uint2 tgid,
    uint sg,
    uint lane
) {
    uint n0 = tgid.x * 8u + sg * 2u;
    if (n0 >= p.n) return;
    uint r0 = n0;
    uint r1 = min(n0 + 1u, p.n - 1u);
    float a0[NT], a1[NT];
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) { a0[t] = 0.0f; a1[t] = 0.0f; }
    if ((p.k & 7u) == 0u) {
        uint k8 = p.k >> 3u;
        device const bfloat4* w0 = (device const bfloat4*)(w + ulong(r0) * ulong(p.k));
        device const bfloat4* w1 = (device const bfloat4*)(w + ulong(r1) * ulong(p.k));
        for (uint i = lane; i < k8; i += 32u) {
            float4 w0a = float4(w0[i * 2u]), w0b = float4(w0[i * 2u + 1u]);
            float4 w1a = float4(w1[i * 2u]), w1b = float4(w1[i * 2u + 1u]);
            #pragma unroll
            for (uint t = 0u; t < NT; ++t) {
                device const bfloat4* xt = (device const bfloat4*)(x + ulong(t) * ulong(p.k));
                float4 xa = float4(xt[i * 2u]), xb = float4(xt[i * 2u + 1u]);
                a0[t] += dot(xa, w0a) + dot(xb, w0b);
                a1[t] += dot(xa, w1a) + dot(xb, w1b);
            }
        }
    } else {
        uint k4 = p.k >> 2u;
        device const bfloat4* w0 = (device const bfloat4*)(w + ulong(r0) * ulong(p.k));
        device const bfloat4* w1 = (device const bfloat4*)(w + ulong(r1) * ulong(p.k));
        for (uint i = lane; i < k4; i += 32u) {
            float4 wv0 = float4(w0[i]);
            float4 wv1 = float4(w1[i]);
            #pragma unroll
            for (uint t = 0u; t < NT; ++t) {
                float4 xv = float4(((device const bfloat4*)(x + ulong(t) * ulong(p.k)))[i]);
                a0[t] += dot(xv, wv0);
                a1[t] += dot(xv, wv1);
            }
        }
    }
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) {
        float v0 = simd_sum(a0[t]);
        float v1 = simd_sum(a1[t]);
        if (lane == 0u) {
            y[ulong(t) * ulong(p.n) + ulong(r0)] = bfloat(v0);
            if (n0 + 1u < p.n) y[ulong(t) * ulong(p.n) + ulong(r1)] = bfloat(v1);
        }
    }
}

// 16-lane sub-SG, 2-row/sub-SG (16 rows/TG, 128t, k % 8 == 0): 585 GB/s on large-N BF16 M=2..8!
template <uint NT>
static inline void bf16_gemm_16l2r_tn_impl(
    device const bfloat* x,
    device const bfloat* w,
    device bfloat* y,
    GemmDimsParams p,
    uint2 tgid,
    uint tid
) {
    uint sub = tid >> 4u;
    uint sl = tid & 15u;
    uint r0 = tgid.x * 16u + sub * 2u;
    if (r0 >= p.n) return;
    bool ok1 = (r0 + 1u) < p.n;
    uint r1 = ok1 ? (r0 + 1u) : r0;
    uint k8 = p.k >> 3u;
    device const bfloat4* w0 = (device const bfloat4*)(w + ulong(r0) * ulong(p.k));
    device const bfloat4* w1 = (device const bfloat4*)(w + ulong(r1) * ulong(p.k));
    float a0[NT], a1[NT];
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) { a0[t] = 0.0f; a1[t] = 0.0f; }
    for (uint i = sl; i < k8; i += 16u) {
        float4 w0a = float4(w0[i * 2u]), w0b = float4(w0[i * 2u + 1u]);
        float4 w1a = float4(w1[i * 2u]), w1b = float4(w1[i * 2u + 1u]);
        #pragma unroll
        for (uint t = 0u; t < NT; ++t) {
            device const bfloat4* xt = (device const bfloat4*)(x + ulong(t) * ulong(p.k));
            float4 xa = float4(xt[i * 2u]), xb = float4(xt[i * 2u + 1u]);
            a0[t] += dot(xa, w0a) + dot(xb, w0b);
            a1[t] += dot(xa, w1a) + dot(xb, w1b);
        }
    }
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) {
        float v0 = a0[t], v1 = a1[t];
        v0 += simd_shuffle_xor(v0, 8); v1 += simd_shuffle_xor(v1, 8);
        v0 += simd_shuffle_xor(v0, 4); v1 += simd_shuffle_xor(v1, 4);
        v0 += simd_shuffle_xor(v0, 2); v1 += simd_shuffle_xor(v1, 2);
        v0 += simd_shuffle_xor(v0, 1); v1 += simd_shuffle_xor(v1, 1);
        if (sl == 0u) {
            ulong base = ulong(t) * ulong(p.n);
            y[base + ulong(r0)] = bfloat(v0);
            if (ok1) y[base + ulong(r1)] = bfloat(v1);
        }
    }
}

";

pub(super) const BF16_M4_HELPER_MSL: &str = r"template <uint BM, uint BN, uint BK>
static inline void bf16_m4_impl(
    device const bfloat* x,
    device const bfloat* w,
    device bfloat* y,
    GemmDimsParams p,
    uint2 tgid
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
    auto tB0 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
        const_cast<device bfloat*>(w) + ulong(n0) * ulong(p.k),
        dextents<int, 2>(int(p.k), int(p.n - n0))
    );
    auto cc = op.template get_destination_cooperative_tensor<decltype(tA0.slice(0, 0)), decltype(tB0.slice(0, 0)), float>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < cc.get_capacity(); ++i) if (cc.is_valid_element(i)) cc[i] = 0.0f;
    for (uint k0 = 0u; k0 < p.k; k0 += BK) {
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
            if (gm < p.m && gn < p.n) y[ulong(gm) * ulong(p.n) + ulong(gn)] = bfloat(cc[i]);
        }
    }
}

";

pub(super) const BMM_M4_HELPER_MSL: &str = r"template <uint BM, uint BN, uint BK>
static inline void bmm_strided_m4_impl(
    device const bfloat* x,
    device const bfloat* w,
    device bfloat* y,
    BmmStridedParams p,
    uint3 tgid
) {
    uint m0 = tgid.z * BM;
    uint n0 = tgid.x * BN;
    uint h  = tgid.y;
    if (m0 >= p.m || n0 >= p.n || h >= p.h) return;
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BN, BK, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
    );
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
    ulong x_row_s = ulong(p.h) * ulong(p.sx);
    auto tA0 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
        const_cast<device bfloat*>(x) + ulong(m0) * x_row_s + ulong(h) * ulong(p.sx),
        dextents<int, 2>(int(x_row_s), int(p.m - m0))
    );
    auto tB0 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
        const_cast<device bfloat*>(w) + (ulong(h) * ulong(p.n) + ulong(n0)) * ulong(p.k),
        dextents<int, 2>(int(p.k), int(p.n - n0))
    );
    auto cc = op.template get_destination_cooperative_tensor<decltype(tA0.slice(0, 0)), decltype(tB0.slice(0, 0)), float>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < cc.get_capacity(); ++i) if (cc.is_valid_element(i)) cc[i] = 0.0f;
    for (uint k0 = 0u; k0 < p.k; k0 += BK) {
        auto tA = tA0.slice(int(k0), 0);
        auto tB = tB0.slice(int(k0), 0);
        op.run(tA, tB, cc);
    }
    ulong y_row_s = ulong(p.h) * ulong(p.sy);
    #pragma clang loop unroll(full)
    for (int i = 0; i < cc.get_capacity(); ++i) {
        if (cc.is_valid_element(i)) {
            auto idx = cc.get_multidimensional_index(i);
            uint gm = m0 + uint(idx[1]);
            uint gn = n0 + uint(idx[0]);
            if (gm < p.m && gn < p.n) {
                y[ulong(gm) * y_row_s + ulong(h) * ulong(p.sy) + ulong(gn)] = bfloat(cc[i]);
            }
        }
    }
}
";

pub(super) const BMM_HELPERS_MSL: &str = r"// --- Strided Batched BF16 BMM M=2..8 128-bit 16-lane sub-SG (k % 8 == 0, 500+ GB/s) ---
template <uint NT>
static inline void bmm_strided_bf16_128b_tn_impl(
    device const bfloat* x,
    device const bfloat* w,
    device bfloat* y,
    BmmStridedParams p,
    uint3 tgid,
    uint sg,
    uint lane
) {
    uint sub = lane >> 4u;
    uint sl = lane & 15u;
    uint r = tgid.x * 8u + sg * 2u + sub;
    uint h = tgid.y;
    if (r >= p.n || h >= p.h) return;
    uint k8 = p.k >> 3u;
    device const bfloat4* w4 = (device const bfloat4*)(w + (ulong(h) * ulong(p.n) + ulong(r)) * ulong(p.k));
    ulong x_row_s = ulong(p.h) * ulong(p.sx);
    ulong y_row_s = ulong(p.h) * ulong(p.sy);
    ulong xh = ulong(h) * ulong(p.sx);
    ulong yh = ulong(h) * ulong(p.sy);
    device const bfloat4* x_ptrs[NT];
    float acc[NT];
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) {
        x_ptrs[t] = (device const bfloat4*)(x + ulong(t) * x_row_s + xh);
        acc[t] = 0.0f;
    }
    for (uint i = sl; i < k8; i += 16u) {
        float4 wv0 = float4(w4[i * 2u + 0u]);
        float4 wv1 = float4(w4[i * 2u + 1u]);
        #pragma unroll
        for (uint t = 0u; t < NT; ++t) {
            float4 xv0 = float4(x_ptrs[t][i * 2u + 0u]);
            float4 xv1 = float4(x_ptrs[t][i * 2u + 1u]);
            acc[t] += dot(xv0, wv0) + dot(xv1, wv1);
        }
    }
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) {
        float v = acc[t];
        v += simd_shuffle_xor(v, 8);
        v += simd_shuffle_xor(v, 4);
        v += simd_shuffle_xor(v, 2);
        v += simd_shuffle_xor(v, 1);
        if (sl == 0u) {
            y[ulong(t) * y_row_s + yh + ulong(r)] = bfloat(v);
        }
    }
}

// --- Strided Batched BF16 BMM M=2..8 128-bit 16-lane sub-SG, 2-row/sub-SG (16 rows/TG) ---
template <uint NT>
static inline void bmm_strided_bf16_128b_2r_tn_impl(
    device const bfloat* x,
    device const bfloat* w,
    device bfloat* y,
    BmmStridedParams p,
    uint3 tgid,
    uint sg,
    uint lane
) {
    uint sub = lane >> 4u;
    uint sl = lane & 15u;
    uint r0 = tgid.x * 16u + (sg * 2u + sub) * 2u;
    uint h = tgid.y;
    if (r0 >= p.n || h >= p.h) return;
    bool ok1 = (r0 + 1u) < p.n;
    uint r1 = ok1 ? (r0 + 1u) : r0;
    uint k8 = p.k >> 3u;
    device const bfloat4* w0 = (device const bfloat4*)(w + (ulong(h) * ulong(p.n) + ulong(r0)) * ulong(p.k));
    device const bfloat4* w1 = (device const bfloat4*)(w + (ulong(h) * ulong(p.n) + ulong(r1)) * ulong(p.k));
    ulong x_row_s = ulong(p.h) * ulong(p.sx);
    ulong y_row_s = ulong(p.h) * ulong(p.sy);
    ulong xh = ulong(h) * ulong(p.sx);
    ulong yh = ulong(h) * ulong(p.sy);
    device const bfloat4* x_ptrs[NT];
    float acc0[NT], acc1[NT];
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) {
        x_ptrs[t] = (device const bfloat4*)(x + ulong(t) * x_row_s + xh);
        acc0[t] = 0.0f;
        acc1[t] = 0.0f;
    }
    for (uint i = sl; i < k8; i += 16u) {
        float4 a0 = float4(w0[i * 2u + 0u]), a1 = float4(w0[i * 2u + 1u]);
        float4 b0 = float4(w1[i * 2u + 0u]), b1 = float4(w1[i * 2u + 1u]);
        #pragma unroll
        for (uint t = 0u; t < NT; ++t) {
            float4 xv0 = float4(x_ptrs[t][i * 2u + 0u]);
            float4 xv1 = float4(x_ptrs[t][i * 2u + 1u]);
            acc0[t] += dot(xv0, a0) + dot(xv1, a1);
            acc1[t] += dot(xv0, b0) + dot(xv1, b1);
        }
    }
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) {
        float v0 = acc0[t], v1 = acc1[t];
        v0 += simd_shuffle_xor(v0, 8); v1 += simd_shuffle_xor(v1, 8);
        v0 += simd_shuffle_xor(v0, 4); v1 += simd_shuffle_xor(v1, 4);
        v0 += simd_shuffle_xor(v0, 2); v1 += simd_shuffle_xor(v1, 2);
        v0 += simd_shuffle_xor(v0, 1); v1 += simd_shuffle_xor(v1, 1);
        if (sl == 0u) {
            ulong yb = ulong(t) * y_row_s + yh;
            y[yb + ulong(r0)] = bfloat(v0);
            if (ok1) y[yb + ulong(r1)] = bfloat(v1);
        }
    }
}

// --- Strided Batched BF16 BMM M=2..8 128-bit 8-lane sub-SG, 2-row/sub-SG (32 rows/TG) ---
// Eliminates 50% warp divergence on K=192 (k8=24 -> 3 even iters/lane -> 3.0-3.36x faster on w_kc_t!).
template <uint NT>
static inline void bmm_strided_bf16_128b_8l2r_tn_impl(
    device const bfloat* x,
    device const bfloat* w,
    device bfloat* y,
    BmmStridedParams p,
    uint3 tgid,
    uint tid
) {
    uint sub = tid >> 3u;
    uint sl = tid & 7u;
    uint r0 = tgid.x * 32u + sub * 2u;
    uint h = tgid.y;
    if (r0 >= p.n || h >= p.h) return;
    bool ok1 = (r0 + 1u) < p.n;
    uint r1 = ok1 ? (r0 + 1u) : r0;
    uint k8 = p.k >> 3u;
    device const bfloat4* w0 = (device const bfloat4*)(w + (ulong(h) * ulong(p.n) + ulong(r0)) * ulong(p.k));
    device const bfloat4* w1 = (device const bfloat4*)(w + (ulong(h) * ulong(p.n) + ulong(r1)) * ulong(p.k));
    ulong x_row_s = ulong(p.h) * ulong(p.sx);
    ulong y_row_s = ulong(p.h) * ulong(p.sy);
    ulong xh = ulong(h) * ulong(p.sx);
    ulong yh = ulong(h) * ulong(p.sy);
    float acc0[NT], acc1[NT];
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }
    for (uint i = sl; i < k8; i += 8u) {
        float4 a0 = float4(w0[i * 2u + 0u]), a1 = float4(w0[i * 2u + 1u]);
        float4 b0 = float4(w1[i * 2u + 0u]), b1 = float4(w1[i * 2u + 1u]);
        #pragma unroll
        for (uint t = 0u; t < NT; ++t) {
            device const bfloat4* xt = (device const bfloat4*)(x + ulong(t) * x_row_s + xh);
            float4 xv0 = float4(xt[i * 2u + 0u]);
            float4 xv1 = float4(xt[i * 2u + 1u]);
            acc0[t] += dot(xv0, a0) + dot(xv1, a1);
            acc1[t] += dot(xv0, b0) + dot(xv1, b1);
        }
    }
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) {
        float v0 = acc0[t], v1 = acc1[t];
        v0 += simd_shuffle_xor(v0, 4); v1 += simd_shuffle_xor(v1, 4);
        v0 += simd_shuffle_xor(v0, 2); v1 += simd_shuffle_xor(v1, 2);
        v0 += simd_shuffle_xor(v0, 1); v1 += simd_shuffle_xor(v1, 1);
        if (sl == 0u) {
            ulong yb = ulong(t) * y_row_s + yh;
            y[yb + ulong(r0)] = bfloat(v0);
            if (ok1) y[yb + ulong(r1)] = bfloat(v1);
        }
    }
}
";

pub(super) const BF16_ENTRYPOINTS_MSL: &str = r"
// --- Dense BF16 M=1 Zero-TGEMEM GEMV ---
[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_gemm_bf16_fast_1r_128b(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device bfloat* y [[buffer(2)]],
    constant laminar_dm::GemmDimsParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    laminar_dm::bf16_gemv_128b_impl<1u>(x, w, y, p, tgid, sg, lane);
}

[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_gemm_bf16_fast_2r_128b(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device bfloat* y [[buffer(2)]],
    constant laminar_dm::GemmDimsParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    laminar_dm::bf16_gemv_128b_impl<2u>(x, w, y, p, tgid, sg, lane);
}

[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_gemm_bf16_fast_4r_128b(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device bfloat* y [[buffer(2)]],
    constant laminar_dm::GemmDimsParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    laminar_dm::bf16_gemv_128b_impl<4u>(x, w, y, p, tgid, sg, lane);
}

[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_gemm_bf16_fast_coop_1r(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device bfloat* y [[buffer(2)]],
    constant laminar_dm::GemmDimsParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = tgid.x;
    if (row >= p.n) return;
    uint k8 = p.k >> 3u;
    device const bfloat4* x4 = (device const bfloat4*)x;
    device const bfloat4* w4 = (device const bfloat4*)(w + ulong(row) * ulong(p.k));
    float acc = 0.0f;
    for (uint i = tid; i < k8; i += 128u) {
        acc += dot(float4(x4[i * 2u]), float4(w4[i * 2u]))
             + dot(float4(x4[i * 2u + 1u]), float4(w4[i * 2u + 1u]));
    }
    acc = simd_sum(acc);
    threadgroup float s_sg[4];
    if (lane == 0u) s_sg[sg] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) y[row] = bfloat(s_sg[0] + s_sg[1] + s_sg[2] + s_sg[3]);
}

";

pub(super) const BMM_ENTRYPOINTS_MSL: &str = r"// --- Strided Batched BF16 BMM M=1 Vectorized 2r 128-bit ---
[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_bmm_strided_bf16_fast_m1_2r_128b(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device bfloat* y [[buffer(2)]],
    constant laminar_dm::BmmStridedParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint n0 = tgid.x * 8u + sg * 2u;
    uint h = tgid.y;
    if (n0 >= p.n || h >= p.h) return;
    uint k8 = p.k >> 3u;
    uint r0 = n0;
    uint r1 = min(n0 + 1u, p.n - 1u);
    device const bfloat4* x4 = (device const bfloat4*)(x + ulong(h) * ulong(p.sx));
    device const bfloat4* w0 = (device const bfloat4*)(w + (ulong(h) * ulong(p.n) + ulong(r0)) * ulong(p.k));
    device const bfloat4* w1 = (device const bfloat4*)(w + (ulong(h) * ulong(p.n) + ulong(r1)) * ulong(p.k));
    float a0 = 0.0f, a1 = 0.0f;
    for (uint i = lane; i < k8; i += 32u) {
        float4 xa = float4(x4[i * 2u]);
        float4 xb = float4(x4[i * 2u + 1u]);
        a0 += dot(xa, float4(w0[i * 2u])) + dot(xb, float4(w0[i * 2u + 1u]));
        a1 += dot(xa, float4(w1[i * 2u])) + dot(xb, float4(w1[i * 2u + 1u]));
    }
    a0 = simd_sum(a0);
    a1 = simd_sum(a1);
    if (lane == 0u) {
        ulong yb = ulong(h) * ulong(p.sy);
        y[yb + ulong(r0)] = bfloat(a0);
        if (n0 + 1u < p.n) y[yb + ulong(r1)] = bfloat(a1);
    }
}

// --- Strided Batched BF16 BMM M=2..8 Vectorized 2r ---
[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_bmm_strided_bf16_fast_2r(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device bfloat* y [[buffer(2)]],
    constant laminar_dm::BmmStridedParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint n0 = tgid.x * 8u + sg * 2u;
    uint h = tgid.y;
    uint m0 = tgid.z * 8u;
    if (n0 >= p.n || h >= p.h || m0 >= p.m) return;
    uint bm = min(8u, p.m - m0);
    uint k4 = p.k >> 2u;
    uint r0 = n0;
    uint r1 = min(n0 + 1u, p.n - 1u);
    device const bfloat4* w0 = (device const bfloat4*)(w + (ulong(h) * ulong(p.n) + ulong(r0)) * ulong(p.k));
    device const bfloat4* w1 = (device const bfloat4*)(w + (ulong(h) * ulong(p.n) + ulong(r1)) * ulong(p.k));
    ulong x_row_s = ulong(p.h) * ulong(p.sx);
    ulong y_row_s = ulong(p.h) * ulong(p.sy);
    ulong xh = ulong(h) * ulong(p.sx);
    ulong yh = ulong(h) * ulong(p.sy);
    float a0[8] = {0,0,0,0,0,0,0,0};
    float a1[8] = {0,0,0,0,0,0,0,0};
    for (uint i = lane; i < k4; i += 32u) {
        float4 wv0 = float4(w0[i]);
        float4 wv1 = float4(w1[i]);
        for (uint t = 0u; t < bm; ++t) {
            float4 xv = float4(((device const bfloat4*)(x + ulong(m0 + t) * x_row_s + xh))[i]);
            a0[t] += dot(xv, wv0);
            a1[t] += dot(xv, wv1);
        }
    }
    for (uint t = 0u; t < bm; ++t) {
        float v0 = simd_sum(a0[t]);
        float v1 = simd_sum(a1[t]);
        if (lane == 0u) {
            ulong yb = ulong(m0 + t) * y_row_s + yh;
            y[yb + ulong(r0)] = bfloat(v0);
            if (n0 + 1u < p.n) y[yb + ulong(r1)] = bfloat(v1);
        }
    }
}

";

pub(super) const BF16_M4_ENTRYPOINTS_MSL: &str = r"// --- Metal 4 Direct-Device BF16 matmul2d ---
[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_gemm_bf16_m4_16x32x64(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device bfloat* y [[buffer(2)]],
    constant laminar_dm::GemmDimsParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    laminar_dm::bf16_m4_impl<16u, 32u, 64u>(x, w, y, p, tgid);
}

[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_gemm_bf16_m4_64x32x64(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device bfloat* y [[buffer(2)]],
    constant laminar_dm::GemmDimsParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    laminar_dm::bf16_m4_impl<64u, 32u, 64u>(x, w, y, p, tgid);
}

[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_gemm_bf16_m4_128x64x64(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device bfloat* y [[buffer(2)]],
    constant laminar_dm::GemmDimsParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    laminar_dm::bf16_m4_impl<128u, 64u, 64u>(x, w, y, p, tgid);
}

";

pub(super) const BMM_M4_ENTRYPOINTS_MSL: &str = r"// --- Metal 4 Strided Batched BF16 BMM matmul2d ---
[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_bmm_strided_bf16_m4_16x32x64(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device bfloat* y [[buffer(2)]],
    constant laminar_dm::BmmStridedParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    laminar_dm::bmm_strided_m4_impl<16u, 32u, 64u>(x, w, y, p, tgid);
}

[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_bmm_strided_bf16_m4_64x32x64(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device bfloat* y [[buffer(2)]],
    constant laminar_dm::BmmStridedParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    laminar_dm::bmm_strided_m4_impl<64u, 32u, 64u>(x, w, y, p, tgid);
}

";
