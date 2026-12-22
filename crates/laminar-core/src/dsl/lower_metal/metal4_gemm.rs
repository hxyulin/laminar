//! Apple10 Metal 4 (`__METAL_VERSION__ >= 400`, `mpp::tensor_ops::matmul2d`) Split-K BF16 mHC
//! projection + row sum-squares companion kernels.
//!
//! All dense & quantized Metal GEMM/GEMV fast paths (`FP8 B32 UE8M0`, `NVFP4 E4M3 GS2`,
//! `INT8 Rowwise`, `BF16 Scaled`) live in the unified [`super::parametric_gemm`] engine.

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

/// Emits the Split-K Metal 4 mHC projection and row sum-squares companion kernels into `out`.
pub(super) fn emit_metal4_mhc_proj_kernels(out: &mut String) {
    out.push_str(METAL4_MHC_PROJ);
}
