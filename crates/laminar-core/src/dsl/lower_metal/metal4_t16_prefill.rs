//! Apple10 Metal 4 (`__METAL_VERSION__ >= 400`, `mpp::tensor_ops::matmul2d`) and MSL 3.1+
//! companion emitters for `T16` (`K=2, 3`, `S=10`, `8 KiB` L1-resident Pair-LUT `2048 * half2`)
//! multi-bucket routed MoE prefill:
//! - `laminar_t16_gather_x_sorted_bf16`: vectorized CSR-sorted activation gather
//! - `laminar_t16_k{2,3}_gu_prefill_sc_r2` & `laminar_t16_k{2,3}_w2_prefill_ep_r4`:
//!   Bucket A zero-TG scalar prefill (`bc = 1..4`)
//! - `laminar_t16_k{2,3}_{gu,w2}_prefill_m4_{16,32,64}`:
//!   Direct-Device-A Metal 4 Neural Accelerator prefill (`BM=16` for `bc=5..16`, `BM=32` for
//!   `bc=17..32`, `BM=64` for `bc>=33`)
//! - `laminar_t16_slot_combine_bf16`: vectorized `bfloat4` top-K slot reduction
//!
//! `cb_u8` transparently accepts BOTH Laminar's headered `T16_METAL_PAIR_LUT_MAGIC`
//! (`16 + 8192` B from `build_t16_metal_pair_lut_bytes`) AND raw headerless `8192` B
//! (`2048 * half2` from `build_t16_metal_pair_lut_8k_raw_bytes`).

use std::fmt::Write as _;

const METAL4_T16_PREFILL_MSL: &str = r"
// --- Laminar T16 (K=2, 3, 8 KiB Pair-LUT) Multi-Bucket Prefill + Apple10 Metal 4 Kernels ---
struct LaminarT16GatherSortedParams {
    uint total_slots;
    uint topk;
    uint hidden_dim;
};

struct LaminarT16PrefillGuParams {
    uint num_tokens;
    uint topk;
    uint hidden_dim;
    uint inter_dim;
    uint group_shift;
    float swiglu_limit;
    uint min_bc;
    uint max_bc_excl;
    uint grid_z;
};

struct LaminarT16PrefillW2Params {
    uint num_tokens;
    uint topk;
    uint latent_dim;
    uint hidden_dim;
    uint group_shift;
    uint min_bc;
    uint max_bc_excl;
    uint grid_z;
};

struct LaminarT16SlotCombineParams {
    uint num_tokens;
    uint topk;
    uint latent_dim;
};

namespace laminar_m4_t16 {

constant float kT16PrefillInvRms = 0.0192275058f;
constant float kT16PrefillGaussInvRms = 0.022765245f;
constant uint kT16PairLutMagic = 0x54313650u;
constant uint kT16Pair12LutMagic = 0x54313250u;
constant uint kT16Pair12I8LutMagic = 0x54313243u;

static inline float silu_f32(float x) {
    return x / (1.0f + exp(-x));
}

static inline half t16_load_scale_half(device const uchar* base, ulong elem_idx, bool is_ue4m4) {
    if (is_ue4m4) {
        uchar b = base[elem_idx];
        return (b == 0u) ? half(0.0h) : as_type<half>(ushort((uint(b) << 6u) + 0x1000u));
    }
    return ((device const half*)base)[elem_idx];
}

static inline float t16_load_scale_f32(device const uchar* base, ulong elem_idx, bool is_ue4m4) {
    return float(t16_load_scale_half(base, elem_idx, is_ue4m4));
}

static inline bfloat swiglu_bf16(float gv, float uv, float limit) {
    if (limit > 0.0f) {
        gv = min(gv, limit);
        uv = clamp(uv, -limit, limit);
    }
    return bfloat(silu_f32(gv) * uv);
}

static inline device const uchar* resolve_plut(
    device const uchar* cb_u8,
    uint group_shift,
    thread uint& pmask,
    thread bool& is_i8
) {
    uint magic = *(device const uint*)cb_u8;
    is_i8 = (magic == kT16Pair12I8LutMagic);
    bool is_s12 = is_i8 || (magic == kT16Pair12LutMagic) || ((group_shift & 0x20000000u) != 0u);
    pmask = is_s12 ? 0x1FFFu : 0x7FFu;
    return (is_i8 || magic == kT16PairLutMagic || magic == kT16Pair12LutMagic)
        ? (cb_u8 + 16u)
        : cb_u8;
}

template <uint K_TOTAL>
static inline void extract_pair(
    device const uint* w32,
    uint lane,
    thread uint& win0,
    thread uint& win1
) {
    constexpr uint kWords = 4u * K_TOTAL;
    uint bit_off = lane * (4u * K_TOTAL);
    uint w0 = bit_off >> 5u;
    uint w1 = (w0 + 1u == kWords) ? 0u : (w0 + 1u);
    uint sh = bit_off & 31u;
    ulong pair = (ulong(w32[w1]) << 32ul) | ulong(w32[w0]);
    uint w = uint(pair >> sh);
    win0 = w;
    win1 = w >> (2u * K_TOTAL);
}

template <uint K_TOTAL>
static inline void decode8_plut(
    uint win0,
    uint win1,
    device const uchar* plut_raw,
    uint pmask,
    bool is_i8,
    thread half4& v0,
    thread half4& v1
) {
    if (is_i8) {
        device const char2* plut = (device const char2*)plut_raw;
        v0 = half4(half2(plut[win0 & pmask]), half2(plut[(win0 >> K_TOTAL) & pmask]));
        v1 = half4(half2(plut[win1 & pmask]), half2(plut[(win1 >> K_TOTAL) & pmask]));
    } else {
        device const half2* plut = (device const half2*)plut_raw;
        v0 = half4(plut[win0 & pmask], plut[(win0 >> K_TOTAL) & pmask]);
        v1 = half4(plut[win1 & pmask], plut[(win1 >> K_TOTAL) & pmask]);
    }
}

template <uint K_TOTAL, uint R, uint BC>
static inline void gu_run_bc(
    device const bfloat* x_sorted,
    device const uchar* gq0,
    device const uchar* gs0,
    device const uchar* uq0,
    device const uchar* us0,
    device const uchar* plut,
    uint pmask,
    bool is_i8,
    device bfloat* eh_sorted,
    uint pos,
    uint hidden_dim,
    uint inter_dim,
    uint out_n0,
    ulong rb,
    ulong rs,
    uint n_chunks,
    uint group_shift,
    float swiglu_limit,
    uint lane
) {
    constexpr ulong kChBytes = 16ul * ulong(K_TOTAL);
    const bool is_ue4m4 = (group_shift & 0x80000000u) != 0u;
    const uint gshift = group_shift & 0x1fffffffu;
    device const bfloat* xp[BC];
    float ag[R][BC];
    float au[R][BC];
    #pragma unroll
    for (uint t = 0u; t < BC; ++t) {
        xp[t] = x_sorted + ulong(pos + t) * ulong(hidden_dim) + lane * 8u;
        #pragma unroll
        for (uint r = 0u; r < R; ++r) {
            ag[r][t] = 0.0f;
            au[r][t] = 0.0f;
        }
    }
    for (uint ch = 0u; ch < n_chunks; ++ch) {
        uint c0 = ch << 8u;
        uint s_idx = (c0 + lane * 8u) >> gshift;
        ulong ch_off = ulong(ch) * kChBytes;
        half4 x0[BC], x1[BC];
        #pragma unroll
        for (uint t = 0u; t < BC; ++t) {
            x0[t] = half4(*(device const bfloat4*)(xp[t] + c0));
            x1[t] = half4(*(device const bfloat4*)(xp[t] + c0 + 4u));
        }
        #pragma unroll
        for (uint r = 0u; r < R; ++r) {
            uint row_ok = (out_n0 + r < inter_dim) ? r : 0u;
            uint w0, w1;
            half4 wg0, wg1, wu0, wu1;
            extract_pair<K_TOTAL>((device const uint*)(gq0 + ulong(row_ok) * rb + ch_off), lane, w0, w1);
            decode8_plut<K_TOTAL>(w0, w1, plut, pmask, is_i8, wg0, wg1);
            float sgv = t16_load_scale_f32(gs0, ulong(row_ok) * rs + ulong(s_idx), is_ue4m4);
            extract_pair<K_TOTAL>((device const uint*)(uq0 + ulong(row_ok) * rb + ch_off), lane, w0, w1);
            decode8_plut<K_TOTAL>(w0, w1, plut, pmask, is_i8, wu0, wu1);
            float suv = t16_load_scale_f32(us0, ulong(row_ok) * rs + ulong(s_idx), is_ue4m4);
            #pragma unroll
            for (uint t = 0u; t < BC; ++t) {
                ag[r][t] = fma(float(dot(wg0, x0[t]) + dot(wg1, x1[t])), sgv, ag[r][t]);
                au[r][t] = fma(float(dot(wu0, x0[t]) + dot(wu1, x1[t])), suv, au[r][t]);
            }
        }
    }
    const float inv_rms = is_i8 ? kT16PrefillGaussInvRms : kT16PrefillInvRms;
    #pragma unroll
    for (uint t = 0u; t < BC; ++t) {
        #pragma unroll
        for (uint r = 0u; r < R; ++r) {
            float gv = simd_sum(ag[r][t]) * inv_rms;
            float uv = simd_sum(au[r][t]) * inv_rms;
            if (lane == 0u && (out_n0 + r) < inter_dim) {
                eh_sorted[ulong(pos + t) * ulong(inter_dim) + ulong(out_n0 + r)] =
                    swiglu_bf16(gv, uv, swiglu_limit);
            }
        }
    }
}

template <uint K_TOTAL, uint R, uint BC>
static inline void w2_run_bc(
    device const bfloat* eh,
    device const float* tw_buf,
    device const uint* sorted_tok_slot,
    device const uchar* q0,
    device const uchar* s0,
    device const uchar* plut,
    uint pmask,
    bool is_i8,
    device bfloat* slot_out,
    uint pos,
    uint latent_dim,
    uint hidden_dim,
    uint out_d0,
    ulong rb,
    ulong rs,
    uint n_chunks,
    uint group_shift,
    uint lane
) {
    constexpr ulong kChBytes = 16ul * ulong(K_TOTAL);
    const bool is_ue4m4 = (group_shift & 0x80000000u) != 0u;
    const uint gshift = group_shift & 0x1fffffffu;
    uint tsv[BC];
    device const bfloat* hp[BC];
    float acc[R][BC];
    #pragma unroll
    for (uint t = 0u; t < BC; ++t) {
        tsv[t] = sorted_tok_slot[pos + t];
        hp[t] = eh + ulong(pos + t) * ulong(hidden_dim) + lane * 8u;
        #pragma unroll
        for (uint r = 0u; r < R; ++r) acc[r][t] = 0.0f;
    }
    for (uint ch = 0u; ch < n_chunks; ++ch) {
        uint c0 = ch << 8u;
        uint s_idx = (c0 + lane * 8u) >> gshift;
        ulong ch_off = ulong(ch) * kChBytes;
        half4 x0[BC], x1[BC];
        #pragma unroll
        for (uint t = 0u; t < BC; ++t) {
            x0[t] = half4(*(device const bfloat4*)(hp[t] + c0));
            x1[t] = half4(*(device const bfloat4*)(hp[t] + c0 + 4u));
        }
        #pragma unroll
        for (uint r = 0u; r < R; ++r) {
            uint row_ok = (out_d0 + r < latent_dim) ? r : 0u;
            uint w0, w1;
            half4 wv0, wv1;
            extract_pair<K_TOTAL>((device const uint*)(q0 + ulong(row_ok) * rb + ch_off), lane, w0, w1);
            decode8_plut<K_TOTAL>(w0, w1, plut, pmask, is_i8, wv0, wv1);
            float sc = t16_load_scale_f32(s0, ulong(row_ok) * rs + ulong(s_idx), is_ue4m4);
            #pragma unroll
            for (uint t = 0u; t < BC; ++t) {
                acc[r][t] = fma(float(dot(wv0, x0[t]) + dot(wv1, x1[t])), sc, acc[r][t]);
            }
        }
    }
    const float inv_rms = is_i8 ? kT16PrefillGaussInvRms : kT16PrefillInvRms;
    #pragma unroll
    for (uint t = 0u; t < BC; ++t) {
        float tw = tw_buf[tsv[t]] * inv_rms;
        #pragma unroll
        for (uint r = 0u; r < R; ++r) {
            float v = simd_sum(acc[r][t]) * tw;
            if (lane == 0u && (out_d0 + r) < latent_dim) {
                slot_out[ulong(tsv[t]) * ulong(latent_dim) + ulong(out_d0 + r)] = bfloat(v);
            }
        }
    }
}

template <uint K_TOTAL>
static inline void gu_prefill_sc_r2_run(
    device const bfloat* x_sorted,
    device const uint* unique_expert_ids,
    device const uint* csr_offsets,
    device const uint* sorted_tok_slot,
    device const uint* num_unique_out,
    device const uchar* w_gate_q,
    device const half* w_gate_s,
    device const uchar* w_up_q,
    device const half* w_up_s,
    device const uchar* cb_u8,
    device bfloat* eh_sorted,
    constant LaminarT16PrefillGuParams& p,
    uint2 tgid,
    uint sg,
    uint lane
) {
    (void)sorted_tok_slot;
    uint u = tgid.y;
    if (u >= num_unique_out[0] || p.num_tokens == 0u || p.topk == 0u) return;
    uint start = csr_offsets[u];
    uint end = csr_offsets[u + 1u];
    uint total_bc = end - start;
    if (total_bc < p.min_bc || total_bc >= p.max_bc_excl) return;
    uint out_n0 = (tgid.x * 4u + sg) * 2u;
    if (out_n0 >= p.inter_dim) return;

    constexpr ulong kChBytes = 16ul * ulong(K_TOTAL);
    const bool is_ue4m4 = (p.group_shift & 0x80000000u) != 0u;
    const uint gshift = p.group_shift & 0x1fffffffu;
    uint expert_id = unique_expert_ids[u];
    uint n_chunks = p.hidden_dim >> 8u;
    ulong rb = ulong(n_chunks) * kChBytes;
    ulong rs = ulong(p.hidden_dim >> gshift);
    ulong rs_bytes = is_ue4m4 ? rs : (rs << 1ul);
    ulong erow = ulong(expert_id) * ulong(p.inter_dim) + ulong(out_n0);
    device const uchar* gq0 = w_gate_q + erow * rb;
    device const uchar* gs0 = (device const uchar*)w_gate_s + erow * rs_bytes;
    device const uchar* uq0 = w_up_q + erow * rb;
    device const uchar* us0 = (device const uchar*)w_up_s + erow * rs_bytes;
    uint pmask;
    bool is_i8;
    device const uchar* plut = resolve_plut(cb_u8, p.group_shift, pmask, is_i8);

    uint pos = start;
    while (pos + 4u <= end) {
        gu_run_bc<K_TOTAL, 2u, 4u>(
            x_sorted, gq0, gs0, uq0, us0, plut, pmask, is_i8, eh_sorted,
            pos, p.hidden_dim, p.inter_dim, out_n0, rb, rs, n_chunks, p.group_shift, p.swiglu_limit, lane
        );
        pos += 4u;
    }
    uint rem = end - pos;
    if (rem == 3u) {
        gu_run_bc<K_TOTAL, 2u, 3u>(
            x_sorted, gq0, gs0, uq0, us0, plut, pmask, is_i8, eh_sorted,
            pos, p.hidden_dim, p.inter_dim, out_n0, rb, rs, n_chunks, p.group_shift, p.swiglu_limit, lane
        );
    } else if (rem == 2u) {
        gu_run_bc<K_TOTAL, 2u, 2u>(
            x_sorted, gq0, gs0, uq0, us0, plut, pmask, is_i8, eh_sorted,
            pos, p.hidden_dim, p.inter_dim, out_n0, rb, rs, n_chunks, p.group_shift, p.swiglu_limit, lane
        );
    } else if (rem == 1u) {
        gu_run_bc<K_TOTAL, 2u, 1u>(
            x_sorted, gq0, gs0, uq0, us0, plut, pmask, is_i8, eh_sorted,
            pos, p.hidden_dim, p.inter_dim, out_n0, rb, rs, n_chunks, p.group_shift, p.swiglu_limit, lane
        );
    }
}

template <uint K_TOTAL>
static inline void w2_prefill_ep_r4_run(
    device const bfloat* eh,
    device const float* tw_buf,
    device const uint* unique_expert_ids,
    device const uint* csr_offsets,
    device const uint* sorted_tok_slot,
    device const uint* num_unique_out,
    device const uchar* w2_q,
    device const half* w2_s,
    device const uchar* cb_u8,
    device bfloat* slot_out,
    constant LaminarT16PrefillW2Params& p,
    uint2 tgid,
    uint sg,
    uint lane
) {
    uint u = tgid.y;
    if (u >= num_unique_out[0] || p.num_tokens == 0u || p.topk == 0u) return;
    uint start = csr_offsets[u];
    uint end = csr_offsets[u + 1u];
    uint total_bc = end - start;
    if (total_bc < p.min_bc || total_bc >= p.max_bc_excl) return;
    uint out_d0 = (tgid.x * 4u + sg) * 4u;
    if (out_d0 >= p.latent_dim) return;

    constexpr ulong kChBytes = 16ul * ulong(K_TOTAL);
    const bool is_ue4m4 = (p.group_shift & 0x80000000u) != 0u;
    const uint gshift = p.group_shift & 0x1fffffffu;
    uint expert_id = unique_expert_ids[u];
    uint n_chunks = p.hidden_dim >> 8u;
    ulong rb = ulong(n_chunks) * kChBytes;
    ulong rs = ulong(p.hidden_dim >> gshift);
    ulong rs_bytes = is_ue4m4 ? rs : (rs << 1ul);
    ulong base_row = ulong(expert_id) * ulong(p.latent_dim) + ulong(out_d0);
    device const uchar* q0 = w2_q + base_row * rb;
    device const uchar* s0 = (device const uchar*)w2_s + base_row * rs_bytes;
    uint pmask;
    bool is_i8;
    device const uchar* plut = resolve_plut(cb_u8, p.group_shift, pmask, is_i8);

    uint pos = start;
    while (pos + 4u <= end) {
        w2_run_bc<K_TOTAL, 4u, 4u>(
            eh, tw_buf, sorted_tok_slot, q0, s0, plut, pmask, is_i8, slot_out,
            pos, p.latent_dim, p.hidden_dim, out_d0, rb, rs, n_chunks, p.group_shift, lane
        );
        pos += 4u;
    }
    uint rem = end - pos;
    if (rem == 3u) {
        w2_run_bc<K_TOTAL, 4u, 3u>(
            eh, tw_buf, sorted_tok_slot, q0, s0, plut, pmask, is_i8, slot_out,
            pos, p.latent_dim, p.hidden_dim, out_d0, rb, rs, n_chunks, p.group_shift, lane
        );
    } else if (rem == 2u) {
        w2_run_bc<K_TOTAL, 4u, 2u>(
            eh, tw_buf, sorted_tok_slot, q0, s0, plut, pmask, is_i8, slot_out,
            pos, p.latent_dim, p.hidden_dim, out_d0, rb, rs, n_chunks, p.group_shift, lane
        );
    } else if (rem == 1u) {
        w2_run_bc<K_TOTAL, 4u, 1u>(
            eh, tw_buf, sorted_tok_slot, q0, s0, plut, pmask, is_i8, slot_out,
            pos, p.latent_dim, p.hidden_dim, out_d0, rb, rs, n_chunks, p.group_shift, lane
        );
    }
}

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400 && defined(__HAVE_TENSOR__)

template <uint K_TOTAL, uint BM>
static inline void gu_prefill_m4_run(
    device const bfloat* x_sorted,
    device const uint* unique_expert_ids,
    device const uint* csr_offsets,
    device const uint* sorted_tok_slot,
    device const uint* num_unique_out,
    device const uchar* w_gate_q,
    device const half* w_gate_s,
    device const uchar* w_up_q,
    device const half* w_up_s,
    device const uchar* cb_u8,
    device bfloat* eh_sorted,
    constant LaminarT16PrefillGuParams& p,
    threadgroup half* s_w_all,
    uint3 tgid,
    uint tid
) {
    (void)sorted_tok_slot;
    uint u = tgid.y;
    if (u >= num_unique_out[0] || p.num_tokens == 0u || p.topk == 0u) return;
    uint start = csr_offsets[u];
    uint end = csr_offsets[u + 1u];
    uint total_bc = end - start;
    if (total_bc < p.min_bc || total_bc >= p.max_bc_excl) return;
    uint pos0 = start + tgid.z * BM;
    if (pos0 >= end) return;
    uint n0 = tgid.x * 32u;
    if (n0 >= p.inter_dim) return;

    constexpr ulong kChBytes = 16ul * ulong(K_TOTAL);
    const bool is_ue4m4 = (p.group_shift & 0x80000000u) != 0u;
    const uint gshift = p.group_shift & 0x1fffffffu;
    uint expert_id = unique_expert_ids[u];
    uint n_chunks = p.hidden_dim >> 8u;
    ulong rb = ulong(n_chunks) * kChBytes;
    ulong rs = ulong(p.hidden_dim >> gshift);
    ulong erow_base = ulong(expert_id) * ulong(p.inter_dim);
    device const uchar* w_gate_s_b = (device const uchar*)w_gate_s;
    device const uchar* w_up_s_b = (device const uchar*)w_up_s;
    uint pmask;
    bool is_i8;
    device const uchar* plut = resolve_plut(cb_u8, p.group_shift, pmask, is_i8);

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, 32, 64, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
    );
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
    auto tW0 = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(
        s_w_all, dextents<int, 2>(64, 32)
    );
    auto tW1 = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(
        s_w_all + 32 * 64, dextents<int, 2>(64, 32)
    );

    uint row_in_iter = tid >> 3u;
    uint col_lane = tid & 7u;
    uint pos_stride = BM * max(1u, p.grid_z);

    for (uint pos = pos0; pos < end; pos += pos_stride) {
        uint bc = min(BM, end - pos);
        auto tA0 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
            const_cast<device bfloat*>(x_sorted) + ulong(pos) * ulong(p.hidden_dim),
            dextents<int, 2>(int(p.hidden_dim), int(bc))
        );
        auto cg = op.template get_destination_cooperative_tensor<decltype(tA0.slice(0, 0)), decltype(tW0), float>();
        auto cu = op.template get_destination_cooperative_tensor<decltype(tA0.slice(0, 0)), decltype(tW1), float>();
        #pragma clang loop unroll(full)
        for (int i = 0; i < cg.get_capacity(); ++i) {
            if (cg.is_valid_element(i)) { cg[i] = 0.0f; cu[i] = 0.0f; }
        }

        for (uint k0 = 0u; k0 < p.hidden_dim; k0 += 64u) {
            uint ch = k0 >> 8u;
            uint t16_lane = ((k0 & 255u) >> 3u) + col_lane;
            uint s_idx = (k0 + col_lane * 8u) >> gshift;
            ulong ch_off = ulong(ch) * kChBytes;
            auto tA = tA0.slice(int(k0), 0);

            #pragma unroll
            for (uint r0 = 0u; r0 < 32u; r0 += 16u) {
                uint r = r0 + row_in_iter;
                uint gn = n0 + r;
                threadgroup half4* dw = (threadgroup half4*)(&s_w_all[r * 64u + col_lane * 8u]);
                if (gn < p.inter_dim) {
                    ulong erow = erow_base + ulong(gn);
                    uint w0, w1;
                    half4 v0, v1;
                    extract_pair<K_TOTAL>((device const uint*)(w_gate_q + erow * rb + ch_off), t16_lane, w0, w1);
                    decode8_plut<K_TOTAL>(w0, w1, plut, pmask, is_i8, v0, v1);
                    half sgv = t16_load_scale_half(w_gate_s_b, erow * rs + ulong(s_idx), is_ue4m4);
                    dw[0] = v0 * sgv;
                    dw[1] = v1 * sgv;
                } else {
                    dw[0] = half4(0.0h); dw[1] = half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op.run(tA, tW0, cg);

            #pragma unroll
            for (uint r0 = 0u; r0 < 32u; r0 += 16u) {
                uint r = r0 + row_in_iter;
                uint gn = n0 + r;
                threadgroup half4* dw = (threadgroup half4*)(&s_w_all[32u * 64u + r * 64u + col_lane * 8u]);
                if (gn < p.inter_dim) {
                    ulong erow = erow_base + ulong(gn);
                    uint w0, w1;
                    half4 v0, v1;
                    extract_pair<K_TOTAL>((device const uint*)(w_up_q + erow * rb + ch_off), t16_lane, w0, w1);
                    decode8_plut<K_TOTAL>(w0, w1, plut, pmask, is_i8, v0, v1);
                    half suv = t16_load_scale_half(w_up_s_b, erow * rs + ulong(s_idx), is_ue4m4);
                    dw[0] = v0 * suv;
                    dw[1] = v1 * suv;
                } else {
                    dw[0] = half4(0.0h); dw[1] = half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op.run(tA, tW1, cu);
        }

        #pragma clang loop unroll(full)
        for (int i = 0; i < cg.get_capacity(); ++i) {
            if (cg.is_valid_element(i)) {
                auto idx = cg.get_multidimensional_index(i);
                uint lm = uint(idx[1]);
                uint gn = n0 + uint(idx[0]);
                if (lm < bc && gn < p.inter_dim) {
                    float inv_rms = is_i8 ? kT16PrefillGaussInvRms : kT16PrefillInvRms;
                    float gv = cg[i] * inv_rms;
                    float uv = cu[i] * inv_rms;
                    eh_sorted[ulong(pos + lm) * ulong(p.inter_dim) + ulong(gn)] =
                        swiglu_bf16(gv, uv, p.swiglu_limit);
                }
            }
        }
    }
}

template <uint K_TOTAL, uint BM>
static inline void w2_prefill_m4_run(
    device const bfloat* eh_sorted,
    device const float* tw_buf,
    device const uint* unique_expert_ids,
    device const uint* csr_offsets,
    device const uint* sorted_tok_slot,
    device const uint* num_unique_out,
    device const uchar* w2_q,
    device const half* w2_s,
    device const uchar* cb_u8,
    device bfloat* slot_out,
    constant LaminarT16PrefillW2Params& p,
    threadgroup half* s_w_all,
    uint3 tgid,
    uint tid
) {
    uint u = tgid.y;
    if (u >= num_unique_out[0] || p.num_tokens == 0u || p.topk == 0u) return;
    uint start = csr_offsets[u];
    uint end = csr_offsets[u + 1u];
    uint total_bc = end - start;
    if (total_bc < p.min_bc || total_bc >= p.max_bc_excl) return;
    uint pos0 = start + tgid.z * BM;
    if (pos0 >= end) return;
    uint d0 = tgid.x * 32u;
    if (d0 >= p.latent_dim) return;

    constexpr ulong kChBytes = 16ul * ulong(K_TOTAL);
    const bool is_ue4m4 = (p.group_shift & 0x80000000u) != 0u;
    const uint gshift = p.group_shift & 0x1fffffffu;
    uint expert_id = unique_expert_ids[u];
    uint n_chunks = p.hidden_dim >> 8u;
    ulong rb = ulong(n_chunks) * kChBytes;
    ulong rs = ulong(p.hidden_dim >> gshift);
    ulong base_row = ulong(expert_id) * ulong(p.latent_dim);
    device const uchar* w2_s_b = (device const uchar*)w2_s;
    uint pmask;
    bool is_i8;
    device const uchar* plut = resolve_plut(cb_u8, p.group_shift, pmask, is_i8);

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, 32, 64, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
    );
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
    auto tW0 = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(
        s_w_all, dextents<int, 2>(64, 32)
    );
    auto tW1 = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(
        s_w_all + 32 * 64, dextents<int, 2>(64, 32)
    );

    uint row_in_iter = tid >> 3u;
    uint col_lane = tid & 7u;
    uint pos_stride = BM * max(1u, p.grid_z);
    uint buf = 0u;

    for (uint pos = pos0; pos < end; pos += pos_stride) {
        uint bc = min(BM, end - pos);
        auto tA0 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
            const_cast<device bfloat*>(eh_sorted) + ulong(pos) * ulong(p.hidden_dim),
            dextents<int, 2>(int(p.hidden_dim), int(bc))
        );
        auto cc = op.template get_destination_cooperative_tensor<decltype(tA0.slice(0, 0)), decltype(tW0), float>();
        #pragma clang loop unroll(full)
        for (int i = 0; i < cc.get_capacity(); ++i) if (cc.is_valid_element(i)) cc[i] = 0.0f;

        for (uint k0 = 0u; k0 < p.hidden_dim; k0 += 64u) {
            threadgroup half* sw = s_w_all + buf * (32u * 64u);
            uint ch = k0 >> 8u;
            uint t16_lane = ((k0 & 255u) >> 3u) + col_lane;
            uint s_idx = (k0 + col_lane * 8u) >> gshift;
            ulong ch_off = ulong(ch) * kChBytes;

            #pragma unroll
            for (uint r0 = 0u; r0 < 32u; r0 += 16u) {
                uint r = r0 + row_in_iter;
                uint gd = d0 + r;
                threadgroup half4* dw = (threadgroup half4*)(&sw[r * 64u + col_lane * 8u]);
                if (gd < p.latent_dim) {
                    ulong row = base_row + ulong(gd);
                    uint w0, w1;
                    half4 v0, v1;
                    extract_pair<K_TOTAL>((device const uint*)(w2_q + row * rb + ch_off), t16_lane, w0, w1);
                    decode8_plut<K_TOTAL>(w0, w1, plut, pmask, is_i8, v0, v1);
                    half sc = t16_load_scale_half(w2_s_b, row * rs + ulong(s_idx), is_ue4m4);
                    dw[0] = v0 * sc;
                    dw[1] = v1 * sc;
                } else {
                    dw[0] = half4(0.0h); dw[1] = half4(0.0h);
                }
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
                uint lm = uint(idx[1]);
                uint gd = d0 + uint(idx[0]);
                if (lm < bc && gd < p.latent_dim) {
                    uint ts = sorted_tok_slot[pos + lm];
                    float tw = tw_buf[ts] * (is_i8 ? kT16PrefillGaussInvRms : kT16PrefillInvRms);
                    slot_out[ulong(ts) * ulong(p.latent_dim) + ulong(gd)] = bfloat(cc[i] * tw);
                }
            }
        }
    }
}

#endif

} // namespace laminar_m4_t16

kernel void laminar_t16_gather_x_sorted_bf16(
    device const bfloat* x [[buffer(0)]],
    device const uint* sorted_tok_slot [[buffer(1)]],
    device bfloat* x_sorted [[buffer(2)]],
    constant LaminarT16GatherSortedParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d4 = gid.x * 4u;
    uint s = gid.y;
    if (d4 >= p.hidden_dim || s >= p.total_slots) return;
    uint tok = sorted_tok_slot[s] / p.topk;
    *(device bfloat4*)(x_sorted + ulong(s) * ulong(p.hidden_dim) + ulong(d4)) =
        *(device const bfloat4*)(x + ulong(tok) * ulong(p.hidden_dim) + ulong(d4));
}

kernel void laminar_t16_k2_gu_prefill_sc_r2(
    device const bfloat* x_sorted [[buffer(0)]],
    device const uint* unique_expert_ids [[buffer(1)]],
    device const uint* csr_offsets [[buffer(2)]],
    device const uint* sorted_tok_slot [[buffer(3)]],
    device const uint* num_unique_out [[buffer(4)]],
    device const uchar* w_gate_q [[buffer(5)]],
    device const half* w_gate_s [[buffer(6)]],
    device const uchar* w_up_q [[buffer(7)]],
    device const half* w_up_s [[buffer(8)]],
    device const uchar* cb_u8 [[buffer(9)]],
    device bfloat* eh_sorted [[buffer(10)]],
    constant LaminarT16PrefillGuParams& p [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    laminar_m4_t16::gu_prefill_sc_r2_run<2u>(
        x_sorted, unique_expert_ids, csr_offsets, sorted_tok_slot, num_unique_out,
        w_gate_q, w_gate_s, w_up_q, w_up_s, cb_u8, eh_sorted, p, tgid, sg, lane
    );
}

kernel void laminar_t16_k3_gu_prefill_sc_r2(
    device const bfloat* x_sorted [[buffer(0)]],
    device const uint* unique_expert_ids [[buffer(1)]],
    device const uint* csr_offsets [[buffer(2)]],
    device const uint* sorted_tok_slot [[buffer(3)]],
    device const uint* num_unique_out [[buffer(4)]],
    device const uchar* w_gate_q [[buffer(5)]],
    device const half* w_gate_s [[buffer(6)]],
    device const uchar* w_up_q [[buffer(7)]],
    device const half* w_up_s [[buffer(8)]],
    device const uchar* cb_u8 [[buffer(9)]],
    device bfloat* eh_sorted [[buffer(10)]],
    constant LaminarT16PrefillGuParams& p [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    laminar_m4_t16::gu_prefill_sc_r2_run<3u>(
        x_sorted, unique_expert_ids, csr_offsets, sorted_tok_slot, num_unique_out,
        w_gate_q, w_gate_s, w_up_q, w_up_s, cb_u8, eh_sorted, p, tgid, sg, lane
    );
}

kernel void laminar_t16_k2_w2_prefill_ep_r4(
    device const bfloat* eh [[buffer(0)]],
    device const float* tw_buf [[buffer(1)]],
    device const uint* unique_expert_ids [[buffer(2)]],
    device const uint* csr_offsets [[buffer(3)]],
    device const uint* sorted_tok_slot [[buffer(4)]],
    device const uint* num_unique_out [[buffer(5)]],
    device const uchar* w2_q [[buffer(6)]],
    device const half* w2_s [[buffer(7)]],
    device const uchar* cb_u8 [[buffer(8)]],
    device bfloat* slot_out [[buffer(9)]],
    constant LaminarT16PrefillW2Params& p [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    laminar_m4_t16::w2_prefill_ep_r4_run<2u>(
        eh, tw_buf, unique_expert_ids, csr_offsets, sorted_tok_slot, num_unique_out,
        w2_q, w2_s, cb_u8, slot_out, p, tgid, sg, lane
    );
}

kernel void laminar_t16_k3_w2_prefill_ep_r4(
    device const bfloat* eh [[buffer(0)]],
    device const float* tw_buf [[buffer(1)]],
    device const uint* unique_expert_ids [[buffer(2)]],
    device const uint* csr_offsets [[buffer(3)]],
    device const uint* sorted_tok_slot [[buffer(4)]],
    device const uint* num_unique_out [[buffer(5)]],
    device const uchar* w2_q [[buffer(6)]],
    device const half* w2_s [[buffer(7)]],
    device const uchar* cb_u8 [[buffer(8)]],
    device bfloat* slot_out [[buffer(9)]],
    constant LaminarT16PrefillW2Params& p [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    laminar_m4_t16::w2_prefill_ep_r4_run<3u>(
        eh, tw_buf, unique_expert_ids, csr_offsets, sorted_tok_slot, num_unique_out,
        w2_q, w2_s, cb_u8, slot_out, p, tgid, sg, lane
    );
}

kernel void laminar_t16_slot_combine_bf16(
    device const bfloat* slot_out [[buffer(0)]],
    device bfloat* out [[buffer(1)]],
    constant LaminarT16SlotCombineParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d4 = gid.x * 4u;
    uint t = gid.y;
    if (d4 >= p.latent_dim || t >= p.num_tokens) return;
    ulong d_u64 = ulong(p.latent_dim);
    ulong base = ulong(t * p.topk) * d_u64 + ulong(d4);
    if (d4 + 4u <= p.latent_dim) {
        float4 sum = float4(0.0f);
        for (uint k = 0u; k < p.topk; ++k) {
            sum += float4(*(device const bfloat4*)(slot_out + base + ulong(k) * d_u64));
        }
        *(device bfloat4*)(out + ulong(t) * d_u64 + ulong(d4)) = bfloat4(sum);
    } else {
        for (uint i = 0u; d4 + i < p.latent_dim; ++i) {
            float sum = 0.0f;
            for (uint k = 0u; k < p.topk; ++k) {
                sum += float(slot_out[base + ulong(k) * d_u64 + ulong(i)]);
            }
            out[ulong(t) * d_u64 + ulong(d4 + i)] = bfloat(sum);
        }
    }
}

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400 && defined(__HAVE_TENSOR__)
";

/// Emits the canonical `T16` (`K=2, 3`) multi-bucket prefill kernels (MSL 3.1+ scalar/gather/combine
/// + guarded Apple10 Metal 4 `BM=16/32/64`) into `out`.
pub(super) fn emit_metal4_t16_prefill_kernels(out: &mut String) {
    out.push_str(METAL4_T16_PREFILL_MSL);
    for bm in [16u32, 32u32, 64u32] {
        for k_bits in [2u32, 3u32] {
            let _ = write!(
                out,
                r"
kernel void laminar_t16_k{k_bits}_gu_prefill_m4_{bm}(
    device const bfloat* x_sorted [[buffer(0)]],
    device const uint* unique_expert_ids [[buffer(1)]],
    device const uint* csr_offsets [[buffer(2)]],
    device const uint* sorted_tok_slot [[buffer(3)]],
    device const uint* num_unique_out [[buffer(4)]],
    device const uchar* w_gate_q [[buffer(5)]],
    device const half* w_gate_s [[buffer(6)]],
    device const uchar* w_up_q [[buffer(7)]],
    device const half* w_up_s [[buffer(8)]],
    device const uchar* cb_u8 [[buffer(9)]],
    device bfloat* eh_sorted [[buffer(10)]],
    constant LaminarT16PrefillGuParams& p [[buffer(11)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {{
    threadgroup half s_w_all[2 * 32 * 64];
    laminar_m4_t16::gu_prefill_m4_run<{k_bits}u, {bm}u>(
        x_sorted, unique_expert_ids, csr_offsets, sorted_tok_slot, num_unique_out,
        w_gate_q, w_gate_s, w_up_q, w_up_s, cb_u8, eh_sorted, p, s_w_all, tgid, tid
    );
}}
"
            );
        }
    }
    for bm in [16u32, 32u32, 64u32] {
        for k_bits in [2u32, 3u32] {
            let _ = write!(
                out,
                r"
kernel void laminar_t16_k{k_bits}_w2_prefill_m4_{bm}(
    device const bfloat* eh_sorted [[buffer(0)]],
    device const float* tw_buf [[buffer(1)]],
    device const uint* unique_expert_ids [[buffer(2)]],
    device const uint* csr_offsets [[buffer(3)]],
    device const uint* sorted_tok_slot [[buffer(4)]],
    device const uint* num_unique_out [[buffer(5)]],
    device const uchar* w2_q [[buffer(6)]],
    device const half* w2_s [[buffer(7)]],
    device const uchar* cb_u8 [[buffer(8)]],
    device bfloat* slot_out [[buffer(9)]],
    constant LaminarT16PrefillW2Params& p [[buffer(10)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {{
    threadgroup half s_w_all[2 * 32 * 64];
    laminar_m4_t16::w2_prefill_m4_run<{k_bits}u, {bm}u>(
        eh_sorted, tw_buf, unique_expert_ids, csr_offsets, sorted_tok_slot, num_unique_out,
        w2_q, w2_s, cb_u8, slot_out, p, s_w_all, tgid, tid
    );
}}
"
            );
        }
    }
    out.push_str("\n#endif\n");
}
