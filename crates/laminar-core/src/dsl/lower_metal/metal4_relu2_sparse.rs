//! Apple Silicon Metal 3.1+ / Metal 4 vectorized elementwise helpers and experimental ReLU²
//! activation-sparsity zero-weight-skipping GEMV / MoE kernels.
//!
//! Includes:
//! - Vectorized `bfloat4` fast paths for `Relu2Bf16`, `AttnSigmoidGateBf16`, and 4-param
//!   `MoeWeightedCombineBf16`.
//! - Experimental ReLU² active-K zero-weight-skipping Split-K Column-Major GEMV for `BF16` and
//!   per-row `INT8` (`NemoChonk` `ffn.w2` / `shared_experts.w2`, `Nemotron-H` `down_proj`):
//!   1. `laminar_relu2_compact_nz_bf16`: 1-TG SIMD-prefix-sum nonzero compactor (zero atomics).
//!   2. `laminar_gemv_bf16_colmajor_sparse_splitk`: Split-K `[K, N]` BF16 active-K GEMV.
//!   3. `laminar_gemv_int8_colmajor_sparse_splitk`: Split-K `[K, N]` INT8 active-K GEMV.
//!   4. `laminar_sparse_splitk_reduce_bf16` & `laminar_sparse_splitk_reduce_int8_bf16`.
//! - Experimental zero-repack `laminar_moe_nvfp4_w2_combine_sparse_skip`: 2-row/SG vectorized
//!   NVFP4 `W2` combine that checks 16-element BF16 activation blocks before issuing weight/scale
//!   DRAM reads, skipping all-zero ReLU² blocks cleanly.

const RELU2_SPARSE_MSL: &str = r"
// --- Laminar Vectorized Elementwise & Experimental ReLU2 Zero-Skipping Metal Kernels ---
namespace laminar_sp {

struct ElemCountParams {
    uint n_elems;
};

struct MoeCombine4Params {
    uint num_tokens;
    uint topk;
    uint hidden_dim;
    uint num_experts;
};

struct SparseSplitKParams {
    uint n;
    uint k;
    uint splits;
};

struct MoeNvfp4W2Params {
    uint num_tokens;
    uint topk;
    uint latent_dim;
    uint hidden_dim;
    float global_scale;
};

constant half kE2m1H16[16] = {
    0.0h, 0.5h, 1.0h, 1.5h, 2.0h, 3.0h, 4.0h, 6.0h,
    -0.0h, -0.5h, -1.0h, -1.5h, -2.0h, -3.0h, -4.0h, -6.0h
};

static inline float4 e2m1_pair_f4(uchar b0, uchar b1) {
    return float4(
        float(kE2m1H16[b0 & 0xfu]),
        float(kE2m1H16[b0 >> 4u]),
        float(kE2m1H16[b1 & 0xfu]),
        float(kE2m1H16[b1 >> 4u])
    );
}

} // namespace laminar_sp

// --- Vectorized bfloat4 ReLU² (n_elems % 4 == 0) ---
[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_relu2_bf16_fast_bf4(
    device const bfloat4* x [[buffer(0)]],
    device bfloat4* y [[buffer(1)]],
    constant laminar_sp::ElemCountParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    uint n4 = p.n_elems >> 2u;
    if (gid >= n4) return;
    float4 r = max(float4(x[gid]), float4(0.0f));
    y[gid] = bfloat4(r * r);
}

// --- Vectorized bfloat4 Attention Sigmoid Output Gate (n_elems % 4 == 0) ---
[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_attn_sigmoid_gate_bf16_fast_bf4(
    device const bfloat4* attn [[buffer(0)]],
    device const bfloat4* gate [[buffer(1)]],
    device bfloat4* y [[buffer(2)]],
    constant laminar_sp::ElemCountParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    uint n4 = p.n_elems >> 2u;
    if (gid >= n4) return;
    float4 a = float4(attn[gid]);
    float4 g = float4(gate[gid]);
    y[gid] = bfloat4(a / (float4(1.0f) + exp(-g)));
}

// --- Vectorized bfloat4 4-Scalar-ABI MoE Weighted Combine (hidden_dim % 4 == 0) ---
[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_moe_weighted_combine_4p_fast_bf4(
    device const bfloat* tmp [[buffer(0)]],
    device const uint* topk_ids [[buffer(1)]],
    device const float* topk_w [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant laminar_sp::MoeCombine4Params& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint c4 = gid.x;
    uint tok = gid.y;
    uint hd4 = p.hidden_dim >> 2u;
    if (tok >= p.num_tokens || c4 >= hd4) return;
    float4 acc = float4(0.0f);
    ulong tb = ulong(tok) * ulong(p.topk);
    for (uint s = 0u; s < p.topk; ++s) {
        uint eid = topk_ids[tb + ulong(s)];
        if (eid >= p.num_experts) continue;
        float wt = topk_w[tb + ulong(s)];
        device const bfloat4* t4 = (device const bfloat4*)(tmp + (tb + ulong(s)) * ulong(p.hidden_dim));
        acc = fma(float4(wt), float4(t4[c4]), acc);
    }
    device bfloat4* y4 = (device bfloat4*)(y + ulong(tok) * ulong(p.hidden_dim));
    y4[c4] = bfloat4(acc);
}

// --- Experimental ReLU² Nonzero Compactor (1 TG, 256 threads, zero global atomics) ---
[[max_total_threads_per_threadgroup(256)]]
kernel void laminar_relu2_compact_nz_bf16(
    device const bfloat* x [[buffer(0)]],
    device uint* nz_idx [[buffer(1)]],
    device bfloat* nz_val [[buffer(2)]],
    device uint* nz_cnt [[buffer(3)]],
    constant laminar_sp::ElemCountParams& p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup uint sg_totals[8];
    threadgroup uint base_off;
    if (tid == 0u) base_off = 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint k4_tot = (p.n_elems + 3u) >> 2u;
    for (uint base = 0u; base < k4_tot; base += 256u) {
        uint idx4 = base + tid;
        uint k0 = idx4 * 4u;
        uint cnt = 0u;
        uint ks[4];
        bfloat vs[4];
        if (k0 + 3u < p.n_elems) {
            bfloat4 v = ((device const bfloat4*)x)[idx4];
            if ((as_type<ushort>(v.x) & 0x7fffu) != 0u) { ks[cnt] = k0 + 0u; vs[cnt] = v.x; cnt++; }
            if ((as_type<ushort>(v.y) & 0x7fffu) != 0u) { ks[cnt] = k0 + 1u; vs[cnt] = v.y; cnt++; }
            if ((as_type<ushort>(v.z) & 0x7fffu) != 0u) { ks[cnt] = k0 + 2u; vs[cnt] = v.z; cnt++; }
            if ((as_type<ushort>(v.w) & 0x7fffu) != 0u) { ks[cnt] = k0 + 3u; vs[cnt] = v.w; cnt++; }
        } else {
            for (uint j = 0u; j < 4u && (k0 + j) < p.n_elems; ++j) {
                bfloat v = x[k0 + j];
                if ((as_type<ushort>(v) & 0x7fffu) != 0u) { ks[cnt] = k0 + j; vs[cnt] = v; cnt++; }
            }
        }
        uint lane_off = simd_prefix_exclusive_sum(cnt);
        uint sg_sum = simd_sum(cnt);
        if (lane == 0u) sg_totals[sg] = sg_sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint sg_off = 0u;
        for (uint s = 0u; s < sg; ++s) sg_off += sg_totals[s];
        uint out = base_off + sg_off + lane_off;
        for (uint i = 0u; i < cnt; ++i) {
            nz_idx[out + i] = ks[i];
            nz_val[out + i] = vs[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint tot = 0u;
            for (uint s = 0u; s < 8u; ++s) tot += sg_totals[s];
            base_off += tot;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) nz_cnt[0] = base_off;
}

// --- Experimental Split-K Column-Major [K, N] BF16 Active-K GEMV (grid=[ceil(N/256), splits, 1], tg=64) ---
[[max_total_threads_per_threadgroup(64)]]
kernel void laminar_gemv_bf16_colmajor_sparse_splitk(
    device const uint* nz_idx [[buffer(0)]],
    device const bfloat* nz_val [[buffer(1)]],
    device const uint* nz_cnt [[buffer(2)]],
    device const bfloat* w_kn [[buffer(3)]],
    device float* partial [[buffer(4)]],
    constant laminar_sp::SparseSplitKParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup uint s_k[64];
    threadgroup float s_x[64];
    uint col4 = tgid.x * 64u + tid;
    uint n4 = p.n >> 2u;
    uint cnt = nz_cnt[0];
    uint s = tgid.y;
    uint start = (cnt * s) / p.splits;
    uint end = (cnt * (s + 1u)) / p.splits;
    device const bfloat4* w4 = (device const bfloat4*)w_kn;
    float4 acc = float4(0.0f);
    for (uint base = start; base < end; base += 64u) {
        uint tile = min(64u, end - base);
        if (tid < tile) {
            s_k[tid] = nz_idx[base + tid];
            s_x[tid] = float(nz_val[base + tid]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (col4 < n4) {
            uint i = 0u;
            for (; i + 3u < tile; i += 4u) {
                acc = fma(float4(w4[ulong(s_k[i + 0u]) * ulong(n4) + ulong(col4)]), s_x[i + 0u], acc);
                acc = fma(float4(w4[ulong(s_k[i + 1u]) * ulong(n4) + ulong(col4)]), s_x[i + 1u], acc);
                acc = fma(float4(w4[ulong(s_k[i + 2u]) * ulong(n4) + ulong(col4)]), s_x[i + 2u], acc);
                acc = fma(float4(w4[ulong(s_k[i + 3u]) * ulong(n4) + ulong(col4)]), s_x[i + 3u], acc);
            }
            for (; i < tile; ++i) {
                acc = fma(float4(w4[ulong(s_k[i]) * ulong(n4) + ulong(col4)]), s_x[i], acc);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (col4 < n4) {
        ((device float4*)(partial + ulong(s) * ulong(p.n)))[col4] = acc;
    }
}

// --- Experimental Split-K Column-Major [K, N] INT8 Active-K GEMV (grid=[ceil(N/256), splits, 1], tg=64) ---
[[max_total_threads_per_threadgroup(64)]]
kernel void laminar_gemv_int8_colmajor_sparse_splitk(
    device const uint* nz_idx [[buffer(0)]],
    device const bfloat* nz_val [[buffer(1)]],
    device const uint* nz_cnt [[buffer(2)]],
    device const char* w_kn [[buffer(3)]],
    device float* partial [[buffer(4)]],
    constant laminar_sp::SparseSplitKParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup uint s_k[64];
    threadgroup float s_x[64];
    uint col4 = tgid.x * 64u + tid;
    uint n4 = p.n >> 2u;
    uint cnt = nz_cnt[0];
    uint s = tgid.y;
    uint start = (cnt * s) / p.splits;
    uint end = (cnt * (s + 1u)) / p.splits;
    device const char4* w4 = (device const char4*)w_kn;
    float4 acc = float4(0.0f);
    for (uint base = start; base < end; base += 64u) {
        uint tile = min(64u, end - base);
        if (tid < tile) {
            s_k[tid] = nz_idx[base + tid];
            s_x[tid] = float(nz_val[base + tid]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (col4 < n4) {
            uint i = 0u;
            for (; i + 3u < tile; i += 4u) {
                acc = fma(float4(w4[ulong(s_k[i + 0u]) * ulong(n4) + ulong(col4)]), s_x[i + 0u], acc);
                acc = fma(float4(w4[ulong(s_k[i + 1u]) * ulong(n4) + ulong(col4)]), s_x[i + 1u], acc);
                acc = fma(float4(w4[ulong(s_k[i + 2u]) * ulong(n4) + ulong(col4)]), s_x[i + 2u], acc);
                acc = fma(float4(w4[ulong(s_k[i + 3u]) * ulong(n4) + ulong(col4)]), s_x[i + 3u], acc);
            }
            for (; i < tile; ++i) {
                acc = fma(float4(w4[ulong(s_k[i]) * ulong(n4) + ulong(col4)]), s_x[i], acc);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (col4 < n4) {
        ((device float4*)(partial + ulong(s) * ulong(p.n)))[col4] = acc;
    }
}

// --- Split-K Partial Reduction -> BF16 (unscaled BF16 weights) ---
[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_sparse_splitk_reduce_bf16(
    device const float* partial [[buffer(0)]],
    device bfloat4* y [[buffer(1)]],
    constant laminar_sp::SparseSplitKParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    uint n4 = p.n >> 2u;
    if (gid >= n4) return;
    float4 acc = float4(0.0f);
    for (uint s = 0u; s < p.splits; ++s) {
        acc += ((device const float4*)(partial + ulong(s) * ulong(p.n)))[gid];
    }
    y[gid] = bfloat4(acc);
}

// --- Split-K Partial Reduction -> BF16 with Per-Row INT8 Scale ---
[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_sparse_splitk_reduce_int8_bf16(
    device const float* partial [[buffer(0)]],
    device const float4* scales [[buffer(1)]],
    device bfloat4* y [[buffer(2)]],
    constant laminar_sp::SparseSplitKParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    uint n4 = p.n >> 2u;
    if (gid >= n4) return;
    float4 acc = float4(0.0f);
    for (uint s = 0u; s < p.splits; ++s) {
        acc += ((device const float4*)(partial + ulong(s) * ulong(p.n)))[gid];
    }
    y[gid] = bfloat4(acc * scales[gid]);
}

// --- Experimental Zero-Repack NVFP4 MoE W2 Combine with 16-Element ReLU² Zero-Block Skipping ---
// Matches `KernelId::MoeNvfp4W2Combine` exact buffer + 5-field scalar ABI.
// 2 rows/SG (8 rows/TG, 128t): checks all 16 BF16 activations before loading NVFP4 weights/scales.
[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_moe_nvfp4_w2_combine_sparse_skip(
    device const bfloat* expert_hidden [[buffer(0)]],
    device const uint* topk_ids [[buffer(1)]],
    device const float* topk_weights [[buffer(2)]],
    device const uchar* w2_q [[buffer(3)]],
    device const uchar* w2_s [[buffer(4)]],
    device bfloat* latent_out [[buffer(5)]],
    constant laminar_sp::MoeNvfp4W2Params& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = tgid.y;
    uint d0 = tgid.x * 8u + sg * 2u;
    if (row >= p.num_tokens || d0 >= p.latent_dim) return;
    bool ok1 = (d0 + 1u) < p.latent_dim;
    uint d1 = ok1 ? (d0 + 1u) : d0;
    uint n_blk = p.hidden_dim >> 4u;
    ulong wq_stride = ulong(p.hidden_dim >> 1u);
    ulong ws_stride = ulong(n_blk);
    float tot0 = 0.0f, tot1 = 0.0f;
    for (uint slot = 0u; slot < p.topk; ++slot) {
        ulong slot_idx = ulong(row) * ulong(p.topk) + ulong(slot);
        uint eid = topk_ids[slot_idx];
        float wt = topk_weights[slot_idx] * p.global_scale;
        device const uint4* x_u4 = (device const uint4*)(expert_hidden + slot_idx * ulong(p.hidden_dim));
        ulong er0 = ulong(eid) * ulong(p.latent_dim) + ulong(d0);
        ulong er1 = ulong(eid) * ulong(p.latent_dim) + ulong(d1);
        device const uchar* q0_base = w2_q + er0 * wq_stride;
        device const uchar* q1_base = w2_q + er1 * wq_stride;
        device const uchar* s0_base = w2_s + er0 * ws_stride;
        device const uchar* s1_base = w2_s + er1 * ws_stride;
        float a0 = 0.0f, a1 = 0.0f;
        for (uint b = lane; b < n_blk; b += 32u) {
            uint4 xa = x_u4[b * 2u + 0u];
            uint4 xb = x_u4[b * 2u + 1u];
            uint nz = ((xa.x | xa.y | xa.z | xa.w | xb.x | xb.y | xb.z | xb.w) & 0x7fff7fffu);
            if (nz == 0u) continue;
            float4 f0 = float4(as_type<bfloat4>(xa.xy));
            float4 f1 = float4(as_type<bfloat4>(xa.zw));
            float4 f2 = float4(as_type<bfloat4>(xb.xy));
            float4 f3 = float4(as_type<bfloat4>(xb.zw));
            ulong qb = ulong(b) << 3ul;
            float sc0 = float(kLaminarE4m3H256[s0_base[b]]);
            float d_0 = (dot(f0, laminar_sp::e2m1_pair_f4(q0_base[qb + 0u], q0_base[qb + 1u]))
                       + dot(f1, laminar_sp::e2m1_pair_f4(q0_base[qb + 2u], q0_base[qb + 3u])))
                      + (dot(f2, laminar_sp::e2m1_pair_f4(q0_base[qb + 4u], q0_base[qb + 5u]))
                       + dot(f3, laminar_sp::e2m1_pair_f4(q0_base[qb + 6u], q0_base[qb + 7u])));
            a0 = fma(d_0, sc0, a0);
            if (ok1) {
                float sc1 = float(kLaminarE4m3H256[s1_base[b]]);
                float d_1 = (dot(f0, laminar_sp::e2m1_pair_f4(q1_base[qb + 0u], q1_base[qb + 1u]))
                           + dot(f1, laminar_sp::e2m1_pair_f4(q1_base[qb + 2u], q1_base[qb + 3u])))
                          + (dot(f2, laminar_sp::e2m1_pair_f4(q1_base[qb + 4u], q1_base[qb + 5u]))
                           + dot(f3, laminar_sp::e2m1_pair_f4(q1_base[qb + 6u], q1_base[qb + 7u])));
                a1 = fma(d_1, sc1, a1);
            }
        }
        tot0 = fma(simd_sum(a0), wt, tot0);
        if (ok1) tot1 = fma(simd_sum(a1), wt, tot1);
    }
    if (lane == 0u) {
        ulong ob = ulong(row) * ulong(p.latent_dim);
        latent_out[ob + ulong(d0)] = bfloat(tot0);
        if (ok1) latent_out[ob + ulong(d1)] = bfloat(tot1);
    }
}
";

/// Emits vectorized elementwise (`Relu2`, `AttnSigmoidGate`, 4-param `MoeWeightedCombine`) and
/// experimental ReLU² activation-sparsity zero-weight-skipping Metal kernels.
pub(super) fn emit_metal4_relu2_sparse_kernels(out: &mut String) {
    out.push_str(RELU2_SPARSE_MSL);
}
