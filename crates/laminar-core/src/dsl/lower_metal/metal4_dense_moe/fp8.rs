//! Block-128x128 FP8 E4M3fn Metal 3.1+ & Metal 4 MSL helpers and entrypoints.

pub(super) const FP8_HELPERS_MSL: &str = r"template <uint R, uint NSG = 4u, bool USE_U2 = false>
static inline void fp8_b128_gemv_u4_impl(
    device const bfloat* x,
    device const uchar* w,
    device const float* s,
    device bfloat* y,
    GemmDimsParams p,
    uint2 tgid,
    uint sg,
    uint lane
) {
    uint n0 = tgid.x * (NSG * R) + sg * R;
    if (n0 >= p.n) return;
    uint kb = (p.k + 127u) >> 7u;
    uint k16 = p.k >> 4u;
    // NSG*R divides 128 (8, 16, or 32), so n0..n0+R-1 never crosses a 128-row scale block.
    device const float* s_row = s + ulong(n0 >> 7u) * ulong(kb);
    float acc[R];
    #pragma unroll
    for (uint r = 0u; r < R; ++r) acc[r] = 0.0f;
    device const uint4* xu = (device const uint4*)x;
    if constexpr (!USE_U2) {
        device const uint4* wu[R];
        #pragma unroll
        for (uint r = 0u; r < R; ++r) {
            uint row = min(n0 + r, p.n - 1u);
            wu[r] = (device const uint4*)(w + ulong(row) * ulong(p.k));
        }
        for (uint i = lane; i < k16; i += 32u) {
            float sc = s_row[i >> 3u];
            uint4 xva = xu[i * 2u];
            uint4 xvb = xu[i * 2u + 1u];
            float4 x0 = float4(as_type<bfloat4>(xva.xy));
            float4 x1 = float4(as_type<bfloat4>(xva.zw));
            float4 x2 = float4(as_type<bfloat4>(xvb.xy));
            float4 x3 = float4(as_type<bfloat4>(xvb.zw));
            #pragma unroll
            for (uint r = 0u; r < R; ++r) {
                uint4 wv = wu[r][i];
                float d = (dot(x0, fp8x4_f4(wv.x)) + dot(x1, fp8x4_f4(wv.y)))
                        + (dot(x2, fp8x4_f4(wv.z)) + dot(x3, fp8x4_f4(wv.w)));
                acc[r] = fma(d, sc, acc[r]);
            }
        }
    } else {
        device const uint2* wu[R];
        #pragma unroll
        for (uint r = 0u; r < R; ++r) {
            uint row = min(n0 + r, p.n - 1u);
            wu[r] = (device const uint2*)(w + ulong(row) * ulong(p.k));
        }
        for (uint i = lane; i < k16; i += 32u) {
            float sc = s_row[i >> 3u];
            uint4 xva = xu[i * 2u];
            uint4 xvb = xu[i * 2u + 1u];
            float4 x0 = float4(as_type<bfloat4>(xva.xy));
            float4 x1 = float4(as_type<bfloat4>(xva.zw));
            float4 x2 = float4(as_type<bfloat4>(xvb.xy));
            float4 x3 = float4(as_type<bfloat4>(xvb.zw));
            #pragma unroll
            for (uint r = 0u; r < R; ++r) {
                uint2 wa = wu[r][i * 2u];
                uint2 wb = wu[r][i * 2u + 1u];
                float d = (dot(x0, fp8x4_f4(wa.x)) + dot(x1, fp8x4_f4(wa.y)))
                        + (dot(x2, fp8x4_f4(wb.x)) + dot(x3, fp8x4_f4(wb.y)));
                acc[r] = fma(d, sc, acc[r]);
            }
        }
    }
    #pragma unroll
    for (uint r = 0u; r < R; ++r) {
        float v = simd_sum(acc[r]);
        if (lane == 0u && n0 + r < p.n) y[n0 + r] = bfloat(v);
    }
}

template <uint NT>
static inline void fp8_b128_gemm_tn_impl(
    device const bfloat* x,
    device const uchar* w,
    device const float* s,
    device bfloat* y,
    GemmDimsParams p,
    uint2 tgid,
    uint sg,
    uint lane
) {
    uint n0 = tgid.x * 8u + sg * 2u;
    if (n0 >= p.n) return;
    uint k4 = p.k >> 2u;
    uint kb = (p.k + 127u) >> 7u;
    uint r0 = n0;
    uint r1 = min(n0 + 1u, p.n - 1u);
    device const uint* w0 = (device const uint*)(w + ulong(r0) * ulong(p.k));
    device const uint* w1 = (device const uint*)(w + ulong(r1) * ulong(p.k));
    device const float* s_row = s + ulong(n0 >> 7u) * ulong(kb);
    float a0[NT], a1[NT];
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) { a0[t] = 0.0f; a1[t] = 0.0f; }
    for (uint b = 0u; b < kb; ++b) {
        uint idx = b * 32u + lane;
        if (idx < k4) {
            float sc = s_row[b];
            float4 wv0 = fp8x4_f4(w0[idx]) * sc;
            float4 wv1 = fp8x4_f4(w1[idx]) * sc;
            #pragma unroll
            for (uint t = 0u; t < NT; ++t) {
                float4 xv = float4(((device const bfloat4*)(x + ulong(t) * ulong(p.k)))[idx]);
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

// 1-row/SG 128-bit uint4 FP8-B128 GEMM for M=2..8 (k % 16 == 0, 16B-aligned w -> 476-536 GB/s).
template <uint NT>
static inline void fp8_b128_gemm_tn_u4_impl(
    device const bfloat* x,
    device const uchar* w,
    device const float* s,
    device bfloat* y,
    GemmDimsParams p,
    uint2 tgid,
    uint sg,
    uint lane
) {
    uint r = tgid.x * 4u + sg;
    if (r >= p.n) return;
    uint k16 = p.k >> 4u;
    uint kb = (p.k + 127u) >> 7u;
    device const uint4* wu = (device const uint4*)(w + ulong(r) * ulong(p.k));
    device const float* s_row = s + ulong(r >> 7u) * ulong(kb);
    float acc[NT];
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) acc[t] = 0.0f;
    for (uint i = lane; i < k16; i += 32u) {
        float sc = s_row[i >> 3u];
        uint4 wv = wu[i];
        float4 f0 = fp8x4_f4(wv.x) * sc;
        float4 f1 = fp8x4_f4(wv.y) * sc;
        float4 f2 = fp8x4_f4(wv.z) * sc;
        float4 f3 = fp8x4_f4(wv.w) * sc;
        #pragma unroll
        for (uint t = 0u; t < NT; ++t) {
            device const uint4* xu = (device const uint4*)(x + ulong(t) * ulong(p.k));
            uint4 xa = xu[i * 2u];
            uint4 xb = xu[i * 2u + 1u];
            acc[t] += (dot(float4(as_type<bfloat4>(xa.xy)), f0)
                     + dot(float4(as_type<bfloat4>(xa.zw)), f1))
                    + (dot(float4(as_type<bfloat4>(xb.xy)), f2)
                     + dot(float4(as_type<bfloat4>(xb.zw)), f3));
        }
    }
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) {
        float v = simd_sum(acc[t]);
        if (lane == 0u) y[ulong(t) * ulong(p.n) + ulong(r)] = bfloat(v);
    }
}

// 8-lane sub-SG, 2-row/sub-SG (32 rows/TG, 128t), 128-bit uint4 + 512B kLaminarE4m3H256 + full
// FP32 float4 dot (zero FP16 overflow risk): 475-566 GB/s SLC-cold on Apple10 M5 Max!
template <uint NT>
static inline void fp8_b128_gemm_tn_u4_8l2r_impl(
    device const bfloat* x,
    device const uchar* w,
    device const float* s,
    device bfloat* y,
    GemmDimsParams p,
    uint2 tgid,
    uint tid
) {
    uint sub = tid >> 3u;
    uint sl = tid & 7u;
    uint r0 = tgid.x * 32u + sub * 2u;
    if (r0 >= p.n) return;
    bool ok1 = (r0 + 1u) < p.n;
    uint r1 = ok1 ? (r0 + 1u) : r0;
    uint k16 = p.k >> 4u;
    uint kb = (p.k + 127u) >> 7u;
    device const uint4* wu0 = (device const uint4*)(w + ulong(r0) * ulong(p.k));
    device const uint4* wu1 = (device const uint4*)(w + ulong(r1) * ulong(p.k));
    device const float* s_row0 = s + ulong(r0 >> 7u) * ulong(kb);
    device const float* s_row1 = s + ulong(r1 >> 7u) * ulong(kb);
    float acc0[NT], acc1[NT];
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }
    for (uint i = sl; i < k16; i += 8u) {
        float sc0 = s_row0[i >> 3u];
        float sc1 = s_row1[i >> 3u];
        uint4 v0 = wu0[i];
        uint4 v1 = wu1[i];
        float4 a0 = fp8x4_f4(v0.x), a1 = fp8x4_f4(v0.y), a2 = fp8x4_f4(v0.z), a3 = fp8x4_f4(v0.w);
        float4 b0 = fp8x4_f4(v1.x), b1 = fp8x4_f4(v1.y), b2 = fp8x4_f4(v1.z), b3 = fp8x4_f4(v1.w);
        #pragma unroll
        for (uint t = 0u; t < NT; ++t) {
            device const bfloat4* xp = (device const bfloat4*)(x + ulong(t) * ulong(p.k) + ulong(i) * 16ul);
            float4 x0 = float4(xp[0]), x1 = float4(xp[1]), x2 = float4(xp[2]), x3 = float4(xp[3]);
            acc0[t] = fma((dot(x0, a0) + dot(x1, a1)) + (dot(x2, a2) + dot(x3, a3)), sc0, acc0[t]);
            acc1[t] = fma((dot(x0, b0) + dot(x1, b1)) + (dot(x2, b2) + dot(x3, b3)), sc1, acc1[t]);
        }
    }
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) {
        float v0 = acc0[t], v1 = acc1[t];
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

// Small-N 16-lane sub-SG, 1-row/sub-SG (4 rows/TG, 64t) for N <= 2048 GPU saturation!
template <uint NT>
static inline void fp8_b128_gemm_tn_u4_sn_impl(
    device const bfloat* x,
    device const uchar* w,
    device const float* s,
    device bfloat* y,
    GemmDimsParams p,
    uint2 tgid,
    uint tid
) {
    uint sub = tid >> 4u;
    uint sl = tid & 15u;
    uint r = tgid.x * 4u + sub;
    if (r >= p.n) return;
    uint k16 = p.k >> 4u;
    uint kb = (p.k + 127u) >> 7u;
    device const uint4* wu = (device const uint4*)(w + ulong(r) * ulong(p.k));
    device const float* s_row = s + ulong(r >> 7u) * ulong(kb);
    float acc[NT];
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) acc[t] = 0.0f;
    for (uint i = sl; i < k16; i += 16u) {
        float sc = s_row[i >> 3u];
        uint4 v = wu[i];
        float4 a0 = fp8x4_f4(v.x), a1 = fp8x4_f4(v.y), a2 = fp8x4_f4(v.z), a3 = fp8x4_f4(v.w);
        #pragma unroll
        for (uint t = 0u; t < NT; ++t) {
            device const bfloat4* xp = (device const bfloat4*)(x + ulong(t) * ulong(p.k) + ulong(i) * 16ul);
            float4 x0 = float4(xp[0]), x1 = float4(xp[1]), x2 = float4(xp[2]), x3 = float4(xp[3]);
            acc[t] = fma((dot(x0, a0) + dot(x1, a1)) + (dot(x2, a2) + dot(x3, a3)), sc, acc[t]);
        }
    }
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) {
        float v = acc[t];
        v += simd_shuffle_xor(v, 8);
        v += simd_shuffle_xor(v, 4);
        v += simd_shuffle_xor(v, 2);
        v += simd_shuffle_xor(v, 1);
        if (sl == 0u) y[ulong(t) * ulong(p.n) + ulong(r)] = bfloat(v);
    }
}

// 16-lane sub-SG, 1-row/sub-SG (8 rows/TG, 128t): eliminates 8l2r register pressure and tail-wave
// underfill on medium-N / large-K FP8-B128 GEMM at M=2..6 (up to 1.48x faster on o_proj_swa!).
template <uint NT>
static inline void fp8_b128_gemm_tn_u4_16l1r_impl(
    device const bfloat* x,
    device const uchar* w,
    device const float* s,
    device bfloat* y,
    GemmDimsParams p,
    uint2 tgid,
    uint tid
) {
    uint sub = tid >> 4u;
    uint sl = tid & 15u;
    uint r = tgid.x * 8u + sub;
    if (r >= p.n) return;
    uint k16 = p.k >> 4u;
    uint kb = (p.k + 127u) >> 7u;
    device const uint4* wu = (device const uint4*)(w + ulong(r) * ulong(p.k));
    device const float* s_row = s + ulong(r >> 7u) * ulong(kb);
    float acc[NT];
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) acc[t] = 0.0f;
    for (uint i = sl; i < k16; i += 16u) {
        float sc = s_row[i >> 3u];
        uint4 v = wu[i];
        float4 a0 = fp8x4_f4(v.x), a1 = fp8x4_f4(v.y), a2 = fp8x4_f4(v.z), a3 = fp8x4_f4(v.w);
        #pragma unroll
        for (uint t = 0u; t < NT; ++t) {
            device const bfloat4* xp = (device const bfloat4*)(x + ulong(t) * ulong(p.k) + ulong(i) * 16ul);
            float4 x0 = float4(xp[0]), x1 = float4(xp[1]), x2 = float4(xp[2]), x3 = float4(xp[3]);
            acc[t] = fma((dot(x0, a0) + dot(x1, a1)) + (dot(x2, a2) + dot(x3, a3)), sc, acc[t]);
        }
    }
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) {
        float v = acc[t];
        v += simd_shuffle_xor(v, 8);
        v += simd_shuffle_xor(v, 4);
        v += simd_shuffle_xor(v, 2);
        v += simd_shuffle_xor(v, 1);
        if (sl == 0u) y[ulong(t) * ulong(p.n) + ulong(r)] = bfloat(v);
    }
}

// 8-lane sub-SG, 1-row/sub-SG (16 rows/TG, 128t): lowest-register M=7..8 FP8-B128 fast path
// (up to 1.60x faster than 8l2r on o_proj_swa / dfly_down at M=8!).
template <uint NT>
static inline void fp8_b128_gemm_tn_u4_8l1r_impl(
    device const bfloat* x,
    device const uchar* w,
    device const float* s,
    device bfloat* y,
    GemmDimsParams p,
    uint2 tgid,
    uint tid
) {
    uint sub = tid >> 3u;
    uint sl = tid & 7u;
    uint r = tgid.x * 16u + sub;
    if (r >= p.n) return;
    uint k16 = p.k >> 4u;
    uint kb = (p.k + 127u) >> 7u;
    device const uint4* wu = (device const uint4*)(w + ulong(r) * ulong(p.k));
    device const float* s_row = s + ulong(r >> 7u) * ulong(kb);
    float acc[NT];
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) acc[t] = 0.0f;
    for (uint i = sl; i < k16; i += 8u) {
        float sc = s_row[i >> 3u];
        uint4 v = wu[i];
        float4 a0 = fp8x4_f4(v.x), a1 = fp8x4_f4(v.y), a2 = fp8x4_f4(v.z), a3 = fp8x4_f4(v.w);
        #pragma unroll
        for (uint t = 0u; t < NT; ++t) {
            device const bfloat4* xp = (device const bfloat4*)(x + ulong(t) * ulong(p.k) + ulong(i) * 16ul);
            float4 x0 = float4(xp[0]), x1 = float4(xp[1]), x2 = float4(xp[2]), x3 = float4(xp[3]);
            acc[t] = fma((dot(x0, a0) + dot(x1, a1)) + (dot(x2, a2) + dot(x3, a3)), sc, acc[t]);
        }
    }
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) {
        float v = acc[t];
        v += simd_shuffle_xor(v, 4);
        v += simd_shuffle_xor(v, 2);
        v += simd_shuffle_xor(v, 1);
        if (sl == 0u) y[ulong(t) * ulong(p.n) + ulong(r)] = bfloat(v);
    }
}

// Compile-time NT-specialized Dense INT4-G128 M=2..8 128-bit uint4 + 16-lane sub-SG with hoisted
// per-uint nibble unpack (unpacks each weight word ONCE across all NT tokens instead of NT times).
";

pub(super) const FP8_M4_HELPER_MSL: &str = r"template <uint BM, uint BN, uint BK>
static inline void fp8_b128_m4_impl(
    device const bfloat* x,
    device const uchar* w,
    device const float* s,
    device bfloat* y,
    threadgroup bfloat* s_w,
    GemmDimsParams p,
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
    auto tB = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(s_w, dextents<int, 2>(BK, BN));
    auto cc = op.template get_destination_cooperative_tensor<decltype(tA0.slice(0, 0)), decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < cc.get_capacity(); ++i) if (cc.is_valid_element(i)) cc[i] = 0.0f;

    constexpr uint kTPR = 128u / BN;
    constexpr uint kCPT = BK / kTPR;
    uint wr_l = tid / kTPR;
    uint wc_l = (tid % kTPR) * kCPT;
    uint wg = n0 + wr_l;
    uint kb = (p.k + 127u) >> 7u;
    // BN (32 or 64) divides 128, so every row in this tile shares one 128x128 scale row.
    device const float* s_row = s + ulong(n0 >> 7u) * ulong(kb);
    if constexpr (BM < 64u) {
        auto cb = op.template get_destination_cooperative_tensor<decltype(tA0.slice(0, 0)), decltype(tB), float>();
        for (uint k_blk = 0u; k_blk < p.k; k_blk += 128u) {
            #pragma clang loop unroll(full)
            for (int i = 0; i < cb.get_capacity(); ++i) if (cb.is_valid_element(i)) cb[i] = 0.0f;
            for (uint sub = 0u; sub < 2u; ++sub) {
                uint k0 = k_blk + sub * BK;
                if (k0 >= p.k) break;
                threadgroup bfloat4* sw4 = (threadgroup bfloat4*)(&s_w[wr_l * BK + wc_l]);
                uint kc = k0 + wc_l;
                if (wg < p.n && kc < p.k) {
                    device const uint* wp = (device const uint*)(w + ulong(wg) * ulong(p.k) + ulong(kc));
                    #pragma unroll
                    for (uint j = 0u; j < kCPT / 4u; ++j) sw4[j] = fp8x4_bf4(wp[j]);
                } else {
                    #pragma unroll
                    for (uint j = 0u; j < kCPT / 4u; ++j) sw4[j] = bfloat4(0.0bf);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                auto tA = tA0.slice(int(k0), 0);
                op.run(tA, tB, cb);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            float sc = s_row[k_blk >> 7u];
            #pragma clang loop unroll(full)
            for (int i = 0; i < cc.get_capacity(); ++i) if (cc.is_valid_element(i)) cc[i] = fma(cb[i], sc, cc[i]);
        }
    } else {
        for (uint k0 = 0u; k0 < p.k; k0 += BK) {
            float sc = s_row[k0 >> 7u];
            threadgroup bfloat4* sw4 = (threadgroup bfloat4*)(&s_w[wr_l * BK + wc_l]);
            uint kc = k0 + wc_l;
            if (wg < p.n && kc < p.k) {
                device const uint* wp = (device const uint*)(w + ulong(wg) * ulong(p.k) + ulong(kc));
                #pragma unroll
                for (uint j = 0u; j < kCPT / 4u; ++j) sw4[j] = fp8x4_bf4_s(wp[j], sc);
            } else {
                #pragma unroll
                for (uint j = 0u; j < kCPT / 4u; ++j) sw4[j] = bfloat4(0.0bf);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto tA = tA0.slice(int(k0), 0);
            op.run(tA, tB, cc);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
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

pub(super) const FP8_ENTRYPOINTS_MSL: &str = r"// --- FP8 B128 M=1 Zero-TGEMEM GEMV (uint4 + hoisted f32 scale) ---
[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_gemm_fp8_b128_fast_2r_u4(
    device const bfloat* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device const float* s [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant laminar_dm::GemmDimsParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    laminar_dm::fp8_b128_gemv_u4_impl<2u>(x, w, s, y, p, tgid, sg, lane);
}

[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_gemm_fp8_b128_fast_4r_u4(
    device const bfloat* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device const float* s [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant laminar_dm::GemmDimsParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    laminar_dm::fp8_b128_gemv_u4_impl<4u, 4u>(x, w, s, y, p, tgid, sg, lane);
}

kernel void laminar_gemm_fp8_b128_fast_2r_u4_256(
    device const bfloat* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device const float* s [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant laminar_dm::GemmDimsParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    laminar_dm::fp8_b128_gemv_u4_impl<2u, 8u, false>(x, w, s, y, p, tgid, sg, lane);
}

[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_gemm_fp8_b128_fast_2r_u2(
    device const bfloat* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device const float* s [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant laminar_dm::GemmDimsParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    laminar_dm::fp8_b128_gemv_u4_impl<2u, 4u, true>(x, w, s, y, p, tgid, sg, lane);
}

kernel void laminar_gemm_fp8_b128_fast_2r_u2_256(
    device const bfloat* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device const float* s [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant laminar_dm::GemmDimsParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    laminar_dm::fp8_b128_gemv_u4_impl<2u, 8u, true>(x, w, s, y, p, tgid, sg, lane);
}

";

pub(super) const FP8_M4_ENTRYPOINTS_MSL: &str = r"// --- Metal 4 Lossless FP8-B128 matmul2d ---
[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_gemm_fp8_b128_m4_16x32x64(
    device const bfloat* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device const float* s [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant laminar_dm::GemmDimsParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup bfloat s_w[32 * 64];
    laminar_dm::fp8_b128_m4_impl<16u, 32u, 64u>(x, w, s, y, s_w, p, tgid, tid);
}

[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_gemm_fp8_b128_m4_64x32x64(
    device const bfloat* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device const float* s [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant laminar_dm::GemmDimsParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup bfloat s_w[32 * 64];
    laminar_dm::fp8_b128_m4_impl<64u, 32u, 64u>(x, w, s, y, s_w, p, tgid, tid);
}

[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_gemm_fp8_b128_m4_128x64x64(
    device const bfloat* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device const float* s [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant laminar_dm::GemmDimsParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup bfloat s_w[64 * 64];
    laminar_dm::fp8_b128_m4_impl<128u, 64u, 64u>(x, w, s, y, s_w, p, tgid, tid);
}

";
