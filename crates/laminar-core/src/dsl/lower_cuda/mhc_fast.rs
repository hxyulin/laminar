//! Fast CUDA C++ emitters for canonical mHC kernels (`laminar_mhc_pre_rmsnorm_bf16`,
//! `laminar_mhc_sinkhorn_f32`, and its fused B=1 companion `laminar_mhc_mixes_fused_bf16`).
//!
//! All emitted kernels are verified `0B` stack frame, `0B` register spills, and PTX-MCM
//! acquire-release legal for cross-CTA reductions (`sm_121a`, `sm_120a`, `sm_89`).

use std::fmt::Write as _;

/// Emits a 1-pass `uint4`-vectorized CUDA kernel for `laminar_mhc_pre_rmsnorm_bf16`.
///
/// For `hc == 4 && (dim & 7) == 0 && dim <= 8192`, contracts all 4 BF16 streams in a single
/// vectorized pass, caches the BF16-rounded contracted activations in `uint16_t s_mix[8192]`
/// (`16 KB` SMEM, bit-exact with `round_to(bf16, acc)`), reduces `sum(v*v)` once, and writes
/// `uint4`-packed BF16 outputs. Falls back to a generic loop for any other `hc` or `dim`.
#[expect(
    clippy::too_many_lines,
    reason = "Self-contained zero-spill CUDA kernel emitter for vectorized 1-pass mhc_pre_rmsnorm_bf16."
)]
pub(super) fn emit_mhc_pre_rmsnorm_bf16_cuda(src: &mut String, entry_symbol: &str) -> [u32; 3] {
    let _ = writeln!(
        src,
        r#"
// Fast 1-pass uint4-vectorized mHC stream pre-contraction + RMSNorm (`laminar_mhc_pre_rmsnorm_bf16`)
extern "C" __global__ __launch_bounds__(256, 2) void {entry_symbol}(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ pre,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    uint32_t rows,
    uint32_t hc,
    uint32_t dim,
    float eps
) {{
    const uint32_t r = blockIdx.x;
    if (r >= rows) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    __shared__ float s_wsq[8];
    __shared__ float s_inv;

    if (hc == 4u && (dim & 7u) == 0u && dim <= 8192u) {{
        __shared__ __align__(16) uint4 s_mix_v[1024];
        const uint32_t n_vec = dim >> 3u;
        const uint64_t r_hc = static_cast<uint64_t>(r) * 4ull;
        const float p0 = __ldg(pre + r_hc + 0ull);
        const float p1 = __ldg(pre + r_hc + 1ull);
        const float p2 = __ldg(pre + r_hc + 2ull);
        const float p3 = __ldg(pre + r_hc + 3ull);
        const uint4* h0 = reinterpret_cast<const uint4*>(x + (r_hc + 0ull) * static_cast<uint64_t>(dim));
        const uint4* h1 = reinterpret_cast<const uint4*>(x + (r_hc + 1ull) * static_cast<uint64_t>(dim));
        const uint4* h2 = reinterpret_cast<const uint4*>(x + (r_hc + 2ull) * static_cast<uint64_t>(dim));
        const uint4* h3 = reinterpret_cast<const uint4*>(x + (r_hc + 3ull) * static_cast<uint64_t>(dim));
        const uint4* wv = reinterpret_cast<const uint4*>(w);
        uint4* ov = reinterpret_cast<uint4*>(y + static_cast<uint64_t>(r) * static_cast<uint64_t>(dim));

        float sq = 0.0f;
        for (uint32_t i = tid; i < n_vec; i += 256u) {{
            const uint4 a0 = h0[i], a1 = h1[i], a2 = h2[i], a3 = h3[i];
            float m[8];
            m[0] = fmaf(p3, siphon_dsl::bf16_lo(a3.x), fmaf(p2, siphon_dsl::bf16_lo(a2.x), fmaf(p1, siphon_dsl::bf16_lo(a1.x), p0 * siphon_dsl::bf16_lo(a0.x))));
            m[1] = fmaf(p3, siphon_dsl::bf16_hi(a3.x), fmaf(p2, siphon_dsl::bf16_hi(a2.x), fmaf(p1, siphon_dsl::bf16_hi(a1.x), p0 * siphon_dsl::bf16_hi(a0.x))));
            m[2] = fmaf(p3, siphon_dsl::bf16_lo(a3.y), fmaf(p2, siphon_dsl::bf16_lo(a2.y), fmaf(p1, siphon_dsl::bf16_lo(a1.y), p0 * siphon_dsl::bf16_lo(a0.y))));
            m[3] = fmaf(p3, siphon_dsl::bf16_hi(a3.y), fmaf(p2, siphon_dsl::bf16_hi(a2.y), fmaf(p1, siphon_dsl::bf16_hi(a1.y), p0 * siphon_dsl::bf16_hi(a0.y))));
            m[4] = fmaf(p3, siphon_dsl::bf16_lo(a3.z), fmaf(p2, siphon_dsl::bf16_lo(a2.z), fmaf(p1, siphon_dsl::bf16_lo(a1.z), p0 * siphon_dsl::bf16_lo(a0.z))));
            m[5] = fmaf(p3, siphon_dsl::bf16_hi(a3.z), fmaf(p2, siphon_dsl::bf16_hi(a2.z), fmaf(p1, siphon_dsl::bf16_hi(a1.z), p0 * siphon_dsl::bf16_hi(a0.z))));
            m[6] = fmaf(p3, siphon_dsl::bf16_lo(a3.w), fmaf(p2, siphon_dsl::bf16_lo(a2.w), fmaf(p1, siphon_dsl::bf16_lo(a1.w), p0 * siphon_dsl::bf16_lo(a0.w))));
            m[7] = fmaf(p3, siphon_dsl::bf16_hi(a3.w), fmaf(p2, siphon_dsl::bf16_hi(a2.w), fmaf(p1, siphon_dsl::bf16_hi(a1.w), p0 * siphon_dsl::bf16_hi(a0.w))));
            uint16_t b[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {{
                const __nv_bfloat16 bh = __float2bfloat16_rn(m[j]);
                b[j] = __bfloat16_as_ushort(bh);
                const float vf = __bfloat162float(bh);
                sq = fmaf(vf, vf, sq);
            }}
            uint4 mv;
            mv.x = static_cast<uint32_t>(b[0]) | (static_cast<uint32_t>(b[1]) << 16u);
            mv.y = static_cast<uint32_t>(b[2]) | (static_cast<uint32_t>(b[3]) << 16u);
            mv.z = static_cast<uint32_t>(b[4]) | (static_cast<uint32_t>(b[5]) << 16u);
            mv.w = static_cast<uint32_t>(b[6]) | (static_cast<uint32_t>(b[7]) << 16u);
            s_mix_v[i] = mv;
        }}
        sq = siphon_dsl::warp_sum_f32(sq);
        if (lane == 0u) s_wsq[warp] = sq;
        __syncthreads();
        if (tid == 0u) {{
            const float tot = s_wsq[0] + s_wsq[1] + s_wsq[2] + s_wsq[3]
                            + s_wsq[4] + s_wsq[5] + s_wsq[6] + s_wsq[7];
            s_inv = rsqrtf(tot / static_cast<float>(dim) + eps);
        }}
        __syncthreads();
        const float inv = s_inv;
        auto pack2 = [](float a, float b) -> uint32_t {{
            return static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16_rn(a)))
                | (static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16_rn(b))) << 16u);
        }};
        for (uint32_t i = tid; i < n_vec; i += 256u) {{
            const uint4 mv = s_mix_v[i];
            const uint4 wt = __ldg(wv + i);
            uint4 o;
            o.x = pack2(siphon_dsl::bf16_lo(mv.x) * inv * siphon_dsl::bf16_lo(wt.x),
                        siphon_dsl::bf16_hi(mv.x) * inv * siphon_dsl::bf16_hi(wt.x));
            o.y = pack2(siphon_dsl::bf16_lo(mv.y) * inv * siphon_dsl::bf16_lo(wt.y),
                        siphon_dsl::bf16_hi(mv.y) * inv * siphon_dsl::bf16_hi(wt.y));
            o.z = pack2(siphon_dsl::bf16_lo(mv.z) * inv * siphon_dsl::bf16_lo(wt.z),
                        siphon_dsl::bf16_hi(mv.z) * inv * siphon_dsl::bf16_hi(wt.z));
            o.w = pack2(siphon_dsl::bf16_lo(mv.w) * inv * siphon_dsl::bf16_lo(wt.w),
                        siphon_dsl::bf16_hi(mv.w) * inv * siphon_dsl::bf16_hi(wt.w));
            ov[i] = o;
        }}
        return;
    }}

    // Generic fallback for arbitrary hc / dim.
    const uint64_t r_hc = static_cast<uint64_t>(r) * static_cast<uint64_t>(hc);
    float sq = 0.0f;
    for (uint32_t c = tid; c < dim; c += 256u) {{
        float acc = 0.0f;
        for (uint32_t j = 0u; j < hc; ++j) {{
            acc = fmaf(pre[r_hc + j], __bfloat162float(x[(r_hc + j) * static_cast<uint64_t>(dim) + c]), acc);
        }}
        const float v = __bfloat162float(__float2bfloat16_rn(acc));
        sq = fmaf(v, v, sq);
    }}
    sq = siphon_dsl::warp_sum_f32(sq);
    if (lane == 0u) s_wsq[warp] = sq;
    __syncthreads();
    if (tid == 0u) {{
        const float tot = s_wsq[0] + s_wsq[1] + s_wsq[2] + s_wsq[3]
                        + s_wsq[4] + s_wsq[5] + s_wsq[6] + s_wsq[7];
        s_inv = rsqrtf(tot / static_cast<float>(dim) + eps);
    }}
    __syncthreads();
    const float inv = s_inv;
    __nv_bfloat16* y_row = y + static_cast<uint64_t>(r) * static_cast<uint64_t>(dim);
    for (uint32_t c = tid; c < dim; c += 256u) {{
        float acc = 0.0f;
        for (uint32_t j = 0u; j < hc; ++j) {{
            acc = fmaf(pre[r_hc + j], __bfloat162float(x[(r_hc + j) * static_cast<uint64_t>(dim) + c]), acc);
        }}
        const float v = __bfloat162float(__float2bfloat16_rn(acc));
        y_row[c] = __float2bfloat16_rn(v * inv * __bfloat162float(w[c]));
    }}
}}
"#
    );
    [1, 1, 1]
}

/// Emits:
/// 1. Register-only 1-warp shuffle `laminar_mhc_sinkhorn_f32` (0 CTA barriers for `num_streams == 4`).
/// 2. Fused single-kernel `laminar_mhc_mixes_fused_bf16` (`rmsnorm(h) + gemv(w[24, k]) + scale +
///    20-iter Sinkhorn`, `grid = (24 * n_splits, 1, 1)`, `block = 256`, PTX-MCM acquire-release
///    last-CTA handoff, self-resetting scratch `[25]` + counter `[1]`).
#[expect(
    clippy::too_many_lines,
    reason = "Self-contained zero-spill CUDA emitters for mhc_sinkhorn and fused 1-kernel mhc_mixes."
)]
pub(super) fn emit_mhc_sinkhorn_and_fused_cuda(src: &mut String, entry_symbol: &str) -> [u32; 3] {
    let _ = writeln!(
        src,
        r#"
// Fast register-only 1-warp shuffle mHC Sinkhorn (`laminar_mhc_sinkhorn_f32`, 0 CTA barriers for hc==4)
extern "C" __global__ __launch_bounds__(64, 4) void {entry_symbol}(
    const float* __restrict__ mixes,
    const float* __restrict__ scale,
    const float* __restrict__ base,
    float* __restrict__ pre,
    float* __restrict__ post,
    float* __restrict__ comb,
    uint32_t n_tokens,
    uint32_t num_streams,
    uint32_t sinkhorn_iters,
    float eps
) {{
    const uint32_t tok = blockIdx.x;
    if (tok >= n_tokens) return;
    const uint32_t tid = threadIdx.x;
    const float sc0 = __ldg(scale + 0u);
    const float sc1 = __ldg(scale + 1u);
    const float sc2 = __ldg(scale + 2u);

    if (num_streams == 4u) {{
        if (tid < 32u) {{
            const uint64_t mix_base = static_cast<uint64_t>(tok) * 24ull;
            if (tid < 4u) {{
                const float pre_in = fmaf(mixes[mix_base + tid], sc0, __ldg(base + tid));
                pre[static_cast<uint64_t>(tok) * 4ull + tid] = (1.0f / (1.0f + __expf(-pre_in))) + eps;
            }} else if (tid < 8u) {{
                const uint32_t j = tid - 4u;
                const float post_in = fmaf(mixes[mix_base + tid], sc1, __ldg(base + tid));
                post[static_cast<uint64_t>(tok) * 4ull + j] = 2.0f / (1.0f + __expf(-post_in));
            }}
            // Lanes 0..15 hold comb[row=tid>>2, col=tid&3]: xor 1/2 = row, xor 4/8 = col (100% closed on 0..15!).
            float m = 0.0f;
            if (tid < 16u) {{
                m = fmaf(mixes[mix_base + 8u + tid], sc2, __ldg(base + 8u + tid));
            }}
            if (sinkhorn_iters > 0u) {{
                float rmax = m;
                rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 1));
                rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 2));
                const float ev = (tid < 16u) ? __expf(m - rmax) : 1.0f;
                float rsum = ev;
                rsum += __shfl_xor_sync(0xffffffffu, rsum, 1);
                rsum += __shfl_xor_sync(0xffffffffu, rsum, 2);
                m = fmaf(ev, 1.0f / rsum, eps);
                float csum = m;
                csum += __shfl_xor_sync(0xffffffffu, csum, 4);
                csum += __shfl_xor_sync(0xffffffffu, csum, 8);
                m *= (1.0f / (csum + eps));
                #pragma unroll 1
                for (uint32_t it = 1u; it < sinkhorn_iters; ++it) {{
                    float rs = m;
                    rs += __shfl_xor_sync(0xffffffffu, rs, 1);
                    rs += __shfl_xor_sync(0xffffffffu, rs, 2);
                    m *= (1.0f / (rs + eps));
                    float cs = m;
                    cs += __shfl_xor_sync(0xffffffffu, cs, 4);
                    cs += __shfl_xor_sync(0xffffffffu, cs, 8);
                    m *= (1.0f / (cs + eps));
                }}
            }}
            if (tid < 16u) {{
                comb[static_cast<uint64_t>(tok) * 16ull + tid] = m;
            }}
        }}
        return;
    }}

    // Generic fallback for num_streams != 4 (up to 8).
    __shared__ float s_mat[64];
    const uint32_t ss = num_streams * num_streams;
    const uint32_t two_s = num_streams << 1u;
    const uint64_t mix_base = static_cast<uint64_t>(tok) * static_cast<uint64_t>(two_s + ss);
    if (tid < num_streams) {{
        const uint64_t p_idx = static_cast<uint64_t>(tok) * static_cast<uint64_t>(num_streams) + tid;
        const float pre_in = fmaf(mixes[mix_base + tid], sc0, base[tid]);
        pre[p_idx] = (1.0f / (1.0f + expf(-pre_in))) + eps;
        const uint32_t s_tid = num_streams + tid;
        const float post_in = fmaf(mixes[mix_base + s_tid], sc1, base[s_tid]);
        post[p_idx] = 2.0f / (1.0f + expf(-post_in));
    }}
    if (tid < ss) {{
        const uint32_t c_off = two_s + tid;
        s_mat[tid] = fmaf(mixes[mix_base + c_off], sc2, base[c_off]);
    }}
    __syncthreads();
    if (sinkhorn_iters > 0u) {{
        if (tid < num_streams) {{
            const uint32_t ro = tid * num_streams;
            float rmax = s_mat[ro];
            for (uint32_t k = 1u; k < num_streams; ++k) rmax = fmaxf(rmax, s_mat[ro + k]);
            float rsum = 0.0f;
            for (uint32_t k = 0u; k < num_streams; ++k) {{
                const float ev = expf(s_mat[ro + k] - rmax);
                s_mat[ro + k] = ev;
                rsum += ev;
            }}
            const float inv_r = 1.0f / rsum;
            for (uint32_t k = 0u; k < num_streams; ++k) s_mat[ro + k] = fmaf(s_mat[ro + k], inv_r, eps);
        }}
        __syncthreads();
        if (tid < num_streams) {{
            float csum = 0.0f;
            for (uint32_t j = 0u; j < num_streams; ++j) csum += s_mat[j * num_streams + tid];
            const float inv_c = 1.0f / (csum + eps);
            for (uint32_t j = 0u; j < num_streams; ++j) s_mat[j * num_streams + tid] *= inv_c;
        }}
        __syncthreads();
        for (uint32_t it = 1u; it < sinkhorn_iters; ++it) {{
            if (tid < num_streams) {{
                const uint32_t ro = tid * num_streams;
                float rsum = 0.0f;
                for (uint32_t k = 0u; k < num_streams; ++k) rsum += s_mat[ro + k];
                const float inv_r = 1.0f / (rsum + eps);
                for (uint32_t k = 0u; k < num_streams; ++k) s_mat[ro + k] *= inv_r;
            }}
            __syncthreads();
            if (tid < num_streams) {{
                float csum = 0.0f;
                for (uint32_t j = 0u; j < num_streams; ++j) csum += s_mat[j * num_streams + tid];
                const float inv_c = 1.0f / (csum + eps);
                for (uint32_t j = 0u; j < num_streams; ++j) s_mat[j * num_streams + tid] *= inv_c;
            }}
            __syncthreads();
        }}
    }}
    if (tid < ss) comb[static_cast<uint64_t>(tok) * static_cast<uint64_t>(ss) + tid] = s_mat[tid];
}}

// Fused 1-kernel deterministic hc=4 mHC Mixes (seq_len >= 1): rmsnorm(h) + gemv(w[24, k]) + scale/base + Sinkhorn!
// Grid: (24 * n_splits, seq_len, 1), Block: (256, 1, 1), n_splits in 1..=2.
// `partials` has shape [seq_len, 2, 25] floats (deterministic sum: no FP32 atomicAdd!);
// `counter` has shape [seq_len] u32s (zero-initialized before first call, self-resetting on last CTA).
extern "C" __global__ __launch_bounds__(256) void laminar_mhc_mixes_fused_bf16(
    const __nv_bfloat16* __restrict__ h,
    const __nv_bfloat16* __restrict__ w,
    float* __restrict__ partials,
    uint32_t* __restrict__ counter,
    const float* __restrict__ scale,
    const float* __restrict__ base,
    float* __restrict__ pre_out,
    float* __restrict__ post_out,
    float* __restrict__ comb_out,
    uint32_t k,
    float rms_eps,
    float hc_eps,
    uint32_t sinkhorn_iters
) {{
    const uint32_t n_splits = gridDim.x / 24u;
    const uint32_t row = blockIdx.x / n_splits;
    const uint32_t sp = blockIdx.x - row * n_splits;
    const uint32_t tok = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t n_vec = k >> 3u;
    const uint32_t v_per_sp = (n_vec + n_splits - 1u) / n_splits;
    const uint32_t v0 = sp * v_per_sp;
    const uint32_t v1 = min(v0 + v_per_sp, n_vec);

    const uint4* wv = reinterpret_cast<const uint4*>(w + static_cast<uint64_t>(row) * static_cast<uint64_t>(k));
    const uint4* hv = reinterpret_cast<const uint4*>(h + static_cast<uint64_t>(tok) * static_cast<uint64_t>(k));

    float a0 = 0.0f, a1 = 0.0f, sq = 0.0f;
    for (uint32_t j = v0 + tid; j < v1; j += 256u) {{
        uint4 a;
#if __CUDA_ARCH__ >= 800
        asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {{%0,%1,%2,%3}}, [%4];"
            : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w) : "l"(wv + j));
#else
        a = __ldg(wv + j);
#endif
        const uint4 b = hv[j];
        const float b0 = siphon_dsl::bf16_lo(b.x), b1 = siphon_dsl::bf16_hi(b.x);
        const float b2 = siphon_dsl::bf16_lo(b.y), b3 = siphon_dsl::bf16_hi(b.y);
        const float b4 = siphon_dsl::bf16_lo(b.z), b5 = siphon_dsl::bf16_hi(b.z);
        const float b6 = siphon_dsl::bf16_lo(b.w), b7 = siphon_dsl::bf16_hi(b.w);
        a0 = fmaf(siphon_dsl::bf16_lo(a.x), b0, a0); a1 = fmaf(siphon_dsl::bf16_hi(a.x), b1, a1);
        a0 = fmaf(siphon_dsl::bf16_lo(a.y), b2, a0); a1 = fmaf(siphon_dsl::bf16_hi(a.y), b3, a1);
        a0 = fmaf(siphon_dsl::bf16_lo(a.z), b4, a0); a1 = fmaf(siphon_dsl::bf16_hi(a.z), b5, a1);
        a0 = fmaf(siphon_dsl::bf16_lo(a.w), b6, a0); a1 = fmaf(siphon_dsl::bf16_hi(a.w), b7, a1);
        if (row == 0u) {{
            sq = fmaf(b0, b0, sq); sq = fmaf(b1, b1, sq); sq = fmaf(b2, b2, sq); sq = fmaf(b3, b3, sq);
            sq = fmaf(b4, b4, sq); sq = fmaf(b5, b5, sq); sq = fmaf(b6, b6, sq); sq = fmaf(b7, b7, sq);
        }}
    }}
    const float dot = siphon_dsl::warp_sum_f32(a0 + a1);
    if (row == 0u) sq = siphon_dsl::warp_sum_f32(sq);
    __shared__ float s_dot[8], s_sq[8];
    if (lane == 0u) {{
        s_dot[warp] = dot;
        if (row == 0u) s_sq[warp] = sq;
    }}
    __syncthreads();
    float* tok_part = partials + static_cast<uint64_t>(tok) * 50ull;
    __shared__ uint32_t s_is_last;
    if (tid == 0u) {{
        const float td = s_dot[0] + s_dot[1] + s_dot[2] + s_dot[3]
                       + s_dot[4] + s_dot[5] + s_dot[6] + s_dot[7];
        tok_part[sp * 25u + row] = td;
        if (row == 0u) {{
            const float ts = s_sq[0] + s_sq[1] + s_sq[2] + s_sq[3]
                           + s_sq[4] + s_sq[5] + s_sq[6] + s_sq[7];
            tok_part[sp * 25u + 24u] = ts;
        }}
        uint32_t prev = 0u;
#if __CUDA_ARCH__ >= 700
        asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;" : "=r"(prev) : "l"(counter + tok) : "memory");
#else
        __threadfence();
        prev = atomicAdd(counter + tok, 1u);
#endif
        s_is_last = (prev + 1u == gridDim.x) ? 1u : 0u;
    }}
    __syncthreads();
    if (s_is_last && warp == 0u) {{
        if (lane == 0u) counter[tok] = 0u;
        float sum = 0.0f;
        if (lane < 25u) {{
            sum = tok_part[lane];
            if (n_splits == 2u) sum += tok_part[25u + lane];
        }}
        const float tot_sq = __shfl_sync(0xffffffffu, sum, 24);
        const float inv_rms = rsqrtf(tot_sq / static_cast<float>(k) + rms_eps);
        const float val = __bfloat162float(__float2bfloat16_rn(sum * inv_rms));
        const float sc0 = __ldg(scale + 0u);
        const float sc1 = __ldg(scale + 1u);
        const float sc2 = __ldg(scale + 2u);
        if (lane < 4u) {{
            const float pre_in = fmaf(val, sc0, __ldg(base + lane));
            pre_out[static_cast<uint64_t>(tok) * 4ull + lane] = (1.0f / (1.0f + __expf(-pre_in))) + hc_eps;
        }} else if (lane < 8u) {{
            const float post_in = fmaf(val, sc1, __ldg(base + lane));
            post_out[static_cast<uint64_t>(tok) * 4ull + (lane - 4u)] = 2.0f / (1.0f + __expf(-post_in));
        }}
        // Shift lanes 8..23 down into lanes 0..15 so xor 1/2 (row) and xor 4/8 (col) are 100% closed!
        const float cval = __shfl_sync(0xffffffffu, val, (lane + 8u) & 31u);
        float m = (lane < 16u) ? fmaf(cval, sc2, __ldg(base + 8u + lane)) : 0.0f;
        if (sinkhorn_iters > 0u) {{
            float rmax = m;
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 1));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 2));
            const float ev = (lane < 16u) ? __expf(m - rmax) : 1.0f;
            float rsum = ev;
            rsum += __shfl_xor_sync(0xffffffffu, rsum, 1);
            rsum += __shfl_xor_sync(0xffffffffu, rsum, 2);
            m = fmaf(ev, 1.0f / rsum, hc_eps);
            float csum = m;
            csum += __shfl_xor_sync(0xffffffffu, csum, 4);
            csum += __shfl_xor_sync(0xffffffffu, csum, 8);
            m *= (1.0f / (csum + hc_eps));
            #pragma unroll 1
            for (uint32_t it = 1u; it < sinkhorn_iters; ++it) {{
                float rs = m;
                rs += __shfl_xor_sync(0xffffffffu, rs, 1);
                rs += __shfl_xor_sync(0xffffffffu, rs, 2);
                m *= (1.0f / (rs + hc_eps));
                float cs = m;
                cs += __shfl_xor_sync(0xffffffffu, cs, 4);
                cs += __shfl_xor_sync(0xffffffffu, cs, 8);
                m *= (1.0f / (cs + hc_eps));
            }}
        }}
        if (lane < 16u) comb_out[static_cast<uint64_t>(tok) * 16ull + lane] = m;
    }}
}}
"#
    );
    [1, 1, 1]
}

/// Emits a zero-spill `uint4`-vectorized CUDA kernel for `laminar_mhc_post_bf16` plus its
/// 1-pass all-4-streams fused companion `laminar_mhc_post_add_bf16` (supporting an optional
/// `peer_branch` pointer to eliminate the preceding `laminar_add_inplace_bf16` on RDMA RX!).
#[expect(
    clippy::too_many_lines,
    reason = "Self-contained zero-spill CUDA kernel emitter for vectorized mhc_post_bf16 + fused 4-stream mhc_post_add_bf16."
)]
pub(super) fn emit_mhc_post_bf16_and_add_cuda(src: &mut String, entry_symbol: &str) -> [u32; 3] {
    let _ = writeln!(
        src,
        r#"
// Fast mHC stream post-update (`laminar_mhc_post_bf16`, exact ABI match)
extern "C" __global__ __launch_bounds__(256, 2) void {entry_symbol}(
    const __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ branch,
    const float* __restrict__ post,
    const float* __restrict__ comb,
    __nv_bfloat16* __restrict__ out,
    uint32_t n_tokens,
    uint32_t num_streams,
    uint32_t dim
) {{
    const uint32_t k = blockIdx.y;
    const uint32_t tok = blockIdx.z;
    if (k >= num_streams || tok >= n_tokens) return;
    const uint32_t d = blockIdx.x * 256u + threadIdx.x;
    if (d >= dim) return;
    const uint64_t s64 = static_cast<uint64_t>(num_streams);
    const uint64_t dim64 = static_cast<uint64_t>(dim);
    const uint64_t tok_s = static_cast<uint64_t>(tok) * s64;
    const float post_k = __ldg(post + tok_s + static_cast<uint64_t>(k));
    const uint64_t comb_base = tok_s * s64 + static_cast<uint64_t>(k);
    const uint64_t res_tok_base = tok_s * dim64;
    const uint64_t branch_base = static_cast<uint64_t>(tok) * dim64;
    const uint64_t out_base = res_tok_base + static_cast<uint64_t>(k) * dim64;
    float acc = post_k * __bfloat162float(branch[branch_base + static_cast<uint64_t>(d)]);
    if (num_streams == 4u) {{
        const float c0 = __ldg(comb + comb_base + 0ull);
        const float c1 = __ldg(comb + comb_base + 4ull);
        const float c2 = __ldg(comb + comb_base + 8ull);
        const float c3 = __ldg(comb + comb_base + 12ull);
        acc = fmaf(c0, __bfloat162float(residual[res_tok_base + 0ull * dim64 + d]), acc);
        acc = fmaf(c1, __bfloat162float(residual[res_tok_base + 1ull * dim64 + d]), acc);
        acc = fmaf(c2, __bfloat162float(residual[res_tok_base + 2ull * dim64 + d]), acc);
        acc = fmaf(c3, __bfloat162float(residual[res_tok_base + 3ull * dim64 + d]), acc);
    }} else {{
        for (uint32_t j = 0u; j < num_streams; ++j) {{
            const float c_jk = __ldg(comb + comb_base + static_cast<uint64_t>(j) * s64);
            acc = fmaf(c_jk, __bfloat162float(residual[res_tok_base + static_cast<uint64_t>(j) * dim64 + d]), acc);
        }}
    }}
    out[out_base + static_cast<uint64_t>(d)] = __float2bfloat16_rn(acc);
}}

// Fused 1-pass all-4-streams uint4 mHC post-update with optional peer_branch add (eliminates RDMA add_inplace + 4x reads!)
// Grid: ((dim / 8 + 127) / 128, n_tokens, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 4) void laminar_mhc_post_add_bf16(
    const __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ branch,
    const __nv_bfloat16* __restrict__ peer_branch,
    const float* __restrict__ post,
    const float* __restrict__ comb,
    __nv_bfloat16* __restrict__ out,
    uint32_t n_tokens,
    uint32_t num_streams,
    uint32_t dim
) {{
    const uint32_t tok = blockIdx.y;
    if (tok >= n_tokens) return;
    const uint32_t vec_i = blockIdx.x * 128u + threadIdx.x;
    const uint64_t dim64 = static_cast<uint64_t>(dim);
    if (num_streams == 4u && (dim & 7u) == 0u) {{
        const uint32_t n_vec = dim >> 3u;
        if (vec_i >= n_vec) return;
        const uint64_t tok4 = static_cast<uint64_t>(tok) * 4ull;
        const float p0 = __ldg(post + tok4 + 0ull);
        const float p1 = __ldg(post + tok4 + 1ull);
        const float p2 = __ldg(post + tok4 + 2ull);
        const float p3 = __ldg(post + tok4 + 3ull);
        const float* cb = comb + static_cast<uint64_t>(tok) * 16ull;
        const float c00 = __ldg(cb + 0u),  c01 = __ldg(cb + 1u),  c02 = __ldg(cb + 2u),  c03 = __ldg(cb + 3u);
        const float c10 = __ldg(cb + 4u),  c11 = __ldg(cb + 5u),  c12 = __ldg(cb + 6u),  c13 = __ldg(cb + 7u);
        const float c20 = __ldg(cb + 8u),  c21 = __ldg(cb + 9u),  c22 = __ldg(cb + 10u), c23 = __ldg(cb + 11u);
        const float c30 = __ldg(cb + 12u), c31 = __ldg(cb + 13u), c32 = __ldg(cb + 14u), c33 = __ldg(cb + 15u);

        const uint64_t b_off = static_cast<uint64_t>(tok) * dim64;
        const uint4 bv = reinterpret_cast<const uint4*>(branch + b_off)[vec_i];
        float b[8];
        b[0] = siphon_dsl::bf16_lo(bv.x); b[1] = siphon_dsl::bf16_hi(bv.x);
        b[2] = siphon_dsl::bf16_lo(bv.y); b[3] = siphon_dsl::bf16_hi(bv.y);
        b[4] = siphon_dsl::bf16_lo(bv.z); b[5] = siphon_dsl::bf16_hi(bv.z);
        b[6] = siphon_dsl::bf16_lo(bv.w); b[7] = siphon_dsl::bf16_hi(bv.w);
        if (peer_branch != nullptr) {{
            const uint4 pv = reinterpret_cast<const uint4*>(peer_branch + b_off)[vec_i];
            // Exact BF16 rounding matches `add_inplace_bf16` + `mhc_post_bf16` bit-for-bit!
            b[0] = __bfloat162float(__float2bfloat16_rn(b[0] + siphon_dsl::bf16_lo(pv.x)));
            b[1] = __bfloat162float(__float2bfloat16_rn(b[1] + siphon_dsl::bf16_hi(pv.x)));
            b[2] = __bfloat162float(__float2bfloat16_rn(b[2] + siphon_dsl::bf16_lo(pv.y)));
            b[3] = __bfloat162float(__float2bfloat16_rn(b[3] + siphon_dsl::bf16_hi(pv.y)));
            b[4] = __bfloat162float(__float2bfloat16_rn(b[4] + siphon_dsl::bf16_lo(pv.z)));
            b[5] = __bfloat162float(__float2bfloat16_rn(b[5] + siphon_dsl::bf16_hi(pv.z)));
            b[6] = __bfloat162float(__float2bfloat16_rn(b[6] + siphon_dsl::bf16_lo(pv.w)));
            b[7] = __bfloat162float(__float2bfloat16_rn(b[7] + siphon_dsl::bf16_hi(pv.w)));
        }}
        const uint64_t r_base = tok4 * dim64;
        const uint4 r0v = reinterpret_cast<const uint4*>(residual + r_base + 0ull * dim64)[vec_i];
        const uint4 r1v = reinterpret_cast<const uint4*>(residual + r_base + 1ull * dim64)[vec_i];
        const uint4 r2v = reinterpret_cast<const uint4*>(residual + r_base + 2ull * dim64)[vec_i];
        const uint4 r3v = reinterpret_cast<const uint4*>(residual + r_base + 3ull * dim64)[vec_i];
        float r0[8] = {{
            siphon_dsl::bf16_lo(r0v.x), siphon_dsl::bf16_hi(r0v.x),
            siphon_dsl::bf16_lo(r0v.y), siphon_dsl::bf16_hi(r0v.y),
            siphon_dsl::bf16_lo(r0v.z), siphon_dsl::bf16_hi(r0v.z),
            siphon_dsl::bf16_lo(r0v.w), siphon_dsl::bf16_hi(r0v.w)
        }};
        float r1[8] = {{
            siphon_dsl::bf16_lo(r1v.x), siphon_dsl::bf16_hi(r1v.x),
            siphon_dsl::bf16_lo(r1v.y), siphon_dsl::bf16_hi(r1v.y),
            siphon_dsl::bf16_lo(r1v.z), siphon_dsl::bf16_hi(r1v.z),
            siphon_dsl::bf16_lo(r1v.w), siphon_dsl::bf16_hi(r1v.w)
        }};
        float r2[8] = {{
            siphon_dsl::bf16_lo(r2v.x), siphon_dsl::bf16_hi(r2v.x),
            siphon_dsl::bf16_lo(r2v.y), siphon_dsl::bf16_hi(r2v.y),
            siphon_dsl::bf16_lo(r2v.z), siphon_dsl::bf16_hi(r2v.z),
            siphon_dsl::bf16_lo(r2v.w), siphon_dsl::bf16_hi(r2v.w)
        }};
        float r3[8] = {{
            siphon_dsl::bf16_lo(r3v.x), siphon_dsl::bf16_hi(r3v.x),
            siphon_dsl::bf16_lo(r3v.y), siphon_dsl::bf16_hi(r3v.y),
            siphon_dsl::bf16_lo(r3v.z), siphon_dsl::bf16_hi(r3v.z),
            siphon_dsl::bf16_lo(r3v.w), siphon_dsl::bf16_hi(r3v.w)
        }};
        auto pack2 = [](float a, float c) -> uint32_t {{
            return static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16_rn(a)))
                | (static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16_rn(c))) << 16u);
        }};
        auto emit_stream = [&](uint64_t k, float pk, float ck0, float ck1, float ck2, float ck3) {{
            float v[8];
            #pragma unroll
            for (int e = 0; e < 8; ++e) {{
                v[e] = fmaf(ck3, r3[e], fmaf(ck2, r2[e], fmaf(ck1, r1[e], fmaf(ck0, r0[e], pk * b[e]))));
            }}
            uint4 ov;
            ov.x = pack2(v[0], v[1]); ov.y = pack2(v[2], v[3]);
            ov.z = pack2(v[4], v[5]); ov.w = pack2(v[6], v[7]);
            reinterpret_cast<uint4*>(out + r_base + k * dim64)[vec_i] = ov;
        }};
        emit_stream(0ull, p0, c00, c10, c20, c30);
        emit_stream(1ull, p1, c01, c11, c21, c31);
        emit_stream(2ull, p2, c02, c12, c22, c32);
        emit_stream(3ull, p3, c03, c13, c23, c33);
        return;
    }}
    const uint32_t d0 = vec_i * 8u;
    const uint64_t s64 = static_cast<uint64_t>(num_streams);
    const uint64_t tok_s = static_cast<uint64_t>(tok) * s64;
    const uint64_t res_tok_base = tok_s * dim64;
    const uint64_t branch_base = static_cast<uint64_t>(tok) * dim64;
    for (uint32_t e = 0u; e < 8u; ++e) {{
        const uint32_t d = d0 + e;
        if (d >= dim) break;
        float bv = __bfloat162float(branch[branch_base + d]);
        if (peer_branch != nullptr) {{
            bv = __bfloat162float(__float2bfloat16_rn(bv + __bfloat162float(peer_branch[branch_base + d])));
        }}
        for (uint32_t k = 0u; k < num_streams; ++k) {{
            float acc = __ldg(post + tok_s + k) * bv;
            for (uint32_t j = 0u; j < num_streams; ++j) {{
                acc = fmaf(__ldg(comb + tok_s * s64 + static_cast<uint64_t>(j) * s64 + k),
                           __bfloat162float(residual[res_tok_base + static_cast<uint64_t>(j) * dim64 + d]), acc);
            }}
            out[res_tok_base + static_cast<uint64_t>(k) * dim64 + d] = __float2bfloat16_rn(acc);
        }}
    }}
}}
"#
    );
    [1, 1, 1]
}
