//! Dense symmetric packed INT4-G128 Metal 3.1+ MSL helpers and entrypoints.

pub(super) const INT4_HELPER_MSL: &str = r"template <uint NT>
static inline void int4_g128_gemm_tn_u4_impl(
    device const bfloat* x,
    device const uint* w_packed,
    device const bfloat* scales,
    device bfloat* y,
    GemmDimsParams p,
    uint tgid,
    uint sg,
    uint lane
) {
    uint sub = lane >> 4u;
    uint sl = lane & 15u;
    uint row = tgid * 8u + sg * 2u + sub;
    if (row >= p.n) return;
    uint kw4 = p.k >> 5u;
    ulong kw = ulong(p.k >> 3u);
    uint kg = (p.k + 127u) >> 7u;
    device const uint4* wp = (device const uint4*)(w_packed + ulong(row) * kw);
    device const bfloat* sp = scales + ulong(row) * ulong(kg);
    float acc[NT];
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) acc[t] = 0.0f;
    for (uint wi = sl; wi < kw4; wi += 16u) {
        uint grp = wi >> 2u;
        uint4 w4 = wp[wi];
        float sc = float(sp[grp]);
        uint wa[4] = {w4.x, w4.y, w4.z, w4.w};
        float d[NT];
        #pragma unroll
        for (uint t = 0u; t < NT; ++t) d[t] = 0.0f;
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            float4 qa, qb;
            q4_sym_unpack(wa[j], qa, qb);
            #pragma unroll
            for (uint t = 0u; t < NT; ++t) {
                device const bfloat4* x4 = (device const bfloat4*)(x + ulong(t) * ulong(p.k));
                float4 xa = float4(x4[wi * 8u + j * 2u]);
                float4 xb = float4(x4[wi * 8u + j * 2u + 1u]);
                d[t] += dot(xa, qa) + dot(xb, qb);
            }
        }
        #pragma unroll
        for (uint t = 0u; t < NT; ++t) acc[t] = fma(d[t], sc, acc[t]);
    }
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) {
        float v = acc[t];
        v += simd_shuffle_xor(v, 8);
        v += simd_shuffle_xor(v, 4);
        v += simd_shuffle_xor(v, 2);
        v += simd_shuffle_xor(v, 1);
        if (sl == 0u) y[ulong(t) * ulong(p.n) + ulong(row)] = bfloat(v);
    }
}

";

pub(super) const INT4_DENSE_ENTRYPOINTS_MSL: &str = r"// --- Dense INT4-G128 M=1 128-bit uint4 + 16-lane sub-SG (k % 32 == 0, 16B aligned w, 540+ GB/s) ---
[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_gemm_int4_g128_fast_u4_16l(
    device const bfloat* x [[buffer(0)]],
    device const uint* w_packed [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant laminar_dm::GemmDimsParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint sub = lane >> 4u;
    uint sl = lane & 15u;
    uint row = tgid * 8u + sg * 2u + sub;
    if (row >= p.n) return;
    uint kw4 = p.k >> 5u;
    ulong kw = ulong(p.k >> 3u);
    uint kg = (p.k + 127u) >> 7u;
    device const uint4* wp = (device const uint4*)(w_packed + ulong(row) * kw);
    device const bfloat* sp = scales + ulong(row) * ulong(kg);
    device const bfloat4* x4 = (device const bfloat4*)x;
    float acc = 0.0f;
    for (uint wi = sl; wi < kw4; wi += 16u) {
        uint grp = wi >> 2u;
        uint4 w4 = wp[wi];
        float4 f0 = float4(x4[wi * 8u + 0u]), f1 = float4(x4[wi * 8u + 1u]);
        float4 f2 = float4(x4[wi * 8u + 2u]), f3 = float4(x4[wi * 8u + 3u]);
        float4 f4 = float4(x4[wi * 8u + 4u]), f5 = float4(x4[wi * 8u + 5u]);
        float4 f6 = float4(x4[wi * 8u + 6u]), f7 = float4(x4[wi * 8u + 7u]);
        float d = (laminar_dm::q4_sym_dot(w4.x, f0, f1) + laminar_dm::q4_sym_dot(w4.y, f2, f3))
                + (laminar_dm::q4_sym_dot(w4.z, f4, f5) + laminar_dm::q4_sym_dot(w4.w, f6, f7));
        acc = fma(d, float(sp[grp]), acc);
    }
    acc += simd_shuffle_xor(acc, 8);
    acc += simd_shuffle_xor(acc, 4);
    acc += simd_shuffle_xor(acc, 2);
    acc += simd_shuffle_xor(acc, 1);
    if (sl == 0u) y[row] = bfloat(acc);
}

// --- Dense INT4-G128 M=1 4-lane sub-SG (32 rows/TG, 100% active lanes for K=128..256 -> 553 GB/s) ---
[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_gemm_int4_g128_fast_u4_4l(
    device const bfloat* x [[buffer(0)]],
    device const uint* w_packed [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant laminar_dm::GemmDimsParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint sub = tid >> 2u;
    uint sl = tid & 3u;
    uint row = tgid * 32u + sub;
    if (row >= p.n) return;
    uint kw4 = p.k >> 5u;
    ulong kw = ulong(p.k >> 3u);
    uint kg = (p.k + 127u) >> 7u;
    device const uint4* wp = (device const uint4*)(w_packed + ulong(row) * kw);
    device const bfloat* sp = scales + ulong(row) * ulong(kg);
    device const bfloat4* x4 = (device const bfloat4*)x;
    float acc = 0.0f;
    for (uint wi = sl; wi < kw4; wi += 4u) {
        uint grp = wi >> 2u;
        uint4 w4 = wp[wi];
        float4 f0 = float4(x4[wi * 8u + 0u]), f1 = float4(x4[wi * 8u + 1u]);
        float4 f2 = float4(x4[wi * 8u + 2u]), f3 = float4(x4[wi * 8u + 3u]);
        float4 f4 = float4(x4[wi * 8u + 4u]), f5 = float4(x4[wi * 8u + 5u]);
        float4 f6 = float4(x4[wi * 8u + 6u]), f7 = float4(x4[wi * 8u + 7u]);
        float d = (laminar_dm::q4_sym_dot(w4.x, f0, f1) + laminar_dm::q4_sym_dot(w4.y, f2, f3))
                + (laminar_dm::q4_sym_dot(w4.z, f4, f5) + laminar_dm::q4_sym_dot(w4.w, f6, f7));
        acc = fma(d, float(sp[grp]), acc);
    }
    acc += simd_shuffle_xor(acc, 2);
    acc += simd_shuffle_xor(acc, 1);
    if (sl == 0u) y[row] = bfloat(acc);
}

// --- Dense INT4-G128 M=1 Cooperative 128-thread/row (small-N, large-K e.g. lc.down_proj 128x3072) ---
[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_gemm_int4_g128_fast_u4_coop(
    device const bfloat* x [[buffer(0)]],
    device const uint* w_packed [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant laminar_dm::GemmDimsParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = tgid;
    if (row >= p.n) return;
    uint kw4 = p.k >> 5u;
    ulong kw = ulong(p.k >> 3u);
    uint kg = (p.k + 127u) >> 7u;
    device const uint4* wp = (device const uint4*)(w_packed + ulong(row) * kw);
    device const bfloat* sp = scales + ulong(row) * ulong(kg);
    device const bfloat4* x4 = (device const bfloat4*)x;
    float acc = 0.0f;
    for (uint wi = tid; wi < kw4; wi += 128u) {
        uint grp = wi >> 2u;
        uint4 w4 = wp[wi];
        float4 f0 = float4(x4[wi * 8u + 0u]), f1 = float4(x4[wi * 8u + 1u]);
        float4 f2 = float4(x4[wi * 8u + 2u]), f3 = float4(x4[wi * 8u + 3u]);
        float4 f4 = float4(x4[wi * 8u + 4u]), f5 = float4(x4[wi * 8u + 5u]);
        float4 f6 = float4(x4[wi * 8u + 6u]), f7 = float4(x4[wi * 8u + 7u]);
        float d = (laminar_dm::q4_sym_dot(w4.x, f0, f1) + laminar_dm::q4_sym_dot(w4.y, f2, f3))
                + (laminar_dm::q4_sym_dot(w4.z, f4, f5) + laminar_dm::q4_sym_dot(w4.w, f6, f7));
        acc = fma(d, float(sp[grp]), acc);
    }
    acc = simd_sum(acc);
    threadgroup float s_sg[4];
    if (lane == 0u) s_sg[sg] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) y[row] = bfloat(s_sg[0] + s_sg[1] + s_sg[2] + s_sg[3]);
}

// --- Dense INT4-G128 M=2..8 128-bit uint4 + 16-lane sub-SG (k % 32 == 0, 16B aligned w) ---
[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_gemm_int4_g128_fast_u4_m8(
    device const bfloat* x [[buffer(0)]],
    device const uint* w_packed [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant laminar_dm::GemmDimsParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint sub = lane >> 4u;
    uint sl = lane & 15u;
    uint row = tgid * 8u + sg * 2u + sub;
    if (row >= p.n) return;
    uint bm = min(8u, p.m);
    uint kw4 = p.k >> 5u;
    ulong kw = ulong(p.k >> 3u);
    uint kg = (p.k + 127u) >> 7u;
    device const uint4* wp = (device const uint4*)(w_packed + ulong(row) * kw);
    device const bfloat* sp = scales + ulong(row) * ulong(kg);
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (uint wi = sl; wi < kw4; wi += 16u) {
        uint grp = wi >> 2u;
        uint4 w4 = wp[wi];
        float sc = float(sp[grp]);
        for (uint t = 0u; t < bm; ++t) {
            device const bfloat4* x4 = (device const bfloat4*)(x + ulong(t) * ulong(p.k));
            float4 f0 = float4(x4[wi * 8u + 0u]), f1 = float4(x4[wi * 8u + 1u]);
            float4 f2 = float4(x4[wi * 8u + 2u]), f3 = float4(x4[wi * 8u + 3u]);
            float4 f4 = float4(x4[wi * 8u + 4u]), f5 = float4(x4[wi * 8u + 5u]);
            float4 f6 = float4(x4[wi * 8u + 6u]), f7 = float4(x4[wi * 8u + 7u]);
            float d = (laminar_dm::q4_sym_dot(w4.x, f0, f1) + laminar_dm::q4_sym_dot(w4.y, f2, f3))
                    + (laminar_dm::q4_sym_dot(w4.z, f4, f5) + laminar_dm::q4_sym_dot(w4.w, f6, f7));
            acc[t] = fma(d, sc, acc[t]);
        }
    }
    for (uint t = 0u; t < bm; ++t) {
        float v = acc[t];
        v += simd_shuffle_xor(v, 8);
        v += simd_shuffle_xor(v, 4);
        v += simd_shuffle_xor(v, 2);
        v += simd_shuffle_xor(v, 1);
        if (sl == 0u) y[ulong(t) * ulong(p.n) + ulong(row)] = bfloat(v);
    }
}

";
