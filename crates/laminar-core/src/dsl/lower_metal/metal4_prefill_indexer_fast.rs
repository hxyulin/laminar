//! Apple Silicon MSL 3.1+ & Apple10 Metal 4 (`__METAL_VERSION__ >= 400`,
//! `mpp::tensor_ops::matmul2d`) prefill & long-context fast-path kernels:
//!
//! 1. **Compressed Indexer Group Scoring (`head_dim == 128`, exact FP32 parity vs FP64)**:
//!    - `laminar_compressed_indexer_group_score_m4_prefill`: 4-SG Split-H Metal 4 `float`
//!      `16x32x128` `matmul2d` (`grid = [ceil(n_groups/32), ceil(n_queries/16), 1]`, `tg = 128`,
//!      `8 KiB` TGEMEM; 5.8x–7.1x faster than `fast_f4`, up to 14.3 TFLOP/s FP32 on M5 Max).
//!    - `laminar_compressed_indexer_group_score_fast_m2_8`: MSL 3.1+ 4-SG coalesced 8-lane
//!      sub-SG (16 workers splitting `n_heads`), `R = 2` groups/TG shared across all queries
//!      (`grid = [ceil(n_groups/2), 1, 1]`, `tg = 128`, `256 B` TGEMEM; 1.48x–1.91x faster).
//! 2. **Multi-Group Register-Resident Top-K MoE Router (`n_group >= 1`, zero barriers)**:
//!    - `laminar_moe_router_group_topk_grouped_fast`: 1-SG-per-token (`grid = [n_tokens, 1, 1]`,
//!      `tg = 32`, `0 B` TGEMEM, 0 CTA barriers) supporting `num_experts <= 512`, `n_group <= 64`,
//!      `top_k <= 32`, all `scoring_mode` 0/1/2, `has_bias` 0/1, `renorm` 0/1, and `n_group > 1`
//!      top-2 group selection with exact lowest-index tie-breaking (5.5x–7.8x faster than
//!      canonical on `E=256, G=8, topk_group=4`).
//! 3. **Prefill `M=1024` INT4-G128 MoE CSR (`cnt=16..64`) & Strided BF16 BMM**:
//!    - `laminar_moe_int4_g128_gu_csr_m4_prefill`: adaptive `BM=16/32/64`, `BN=32`, `BK=64`,
//!      `LD=72` 4-SG cooperative Metal 4 `matmul2d` (`grid = [ceil(I/32), num_u, 1]`, `tg = 128`;
//!      +13% to +25% over `m4_fast` at `cnt=32..64`).
//!    - `laminar_moe_int4_g128_dn_csr_m4_prefill`: adaptive `BM=16/32/64`, `BN=64`, `BK=64`,
//!      `LD=72` 4-SG cooperative Metal 4 `matmul2d` (`grid = [ceil(H/64), num_u, 1]`, `tg = 128`;
//!      +29% to +52% over `m4_fast` at `cnt=32..64`).
//!    - `laminar_bmm_strided_bf16_m4_64x64x64`: direct-device Metal 4 `64x64x64` strided BF16
//!      BMM (`grid = [ceil(N/64), H, ceil(M/64)]`, `tg = 128`; +11% to +34% over `64x32x64`).

const PREFILL_INDEXER_FAST_MSL: &str = r"
// --- Laminar Prefill & Long-Context Indexer, Grouped Router, INT4 MoE & BMM Fast Paths ---
namespace laminar_pf_idx {

// Select topk_group winning groups out of up to 64 groups distributed across 32 lanes:
// g_sc0 = score for group `lane`, g_sc1 = score for group `lane + 32`.
// Tie-breaking: lowest group index wins (matches canonical stdlib/core/moe.lam).
static inline ulong select_topk_groups_mask(
    float g_sc0,
    float g_sc1,
    uint n_group,
    uint topk_group,
    uint lane
) {
    ulong mask = 0ul;
    for (uint gk = 0u; gk < topk_group; ++gk) {
        float lv = g_sc0;
        uint  lg = lane;
        if (n_group > 32u && g_sc1 > lv) {
            lv = g_sc1;
            lg = lane + 32u;
        }
        #pragma unroll
        for (uint off = 16u; off > 0u; off >>= 1u) {
            float ov = simd_shuffle_xor(lv, off);
            uint  og = simd_shuffle_xor(lg, off);
            if (ov > lv || (ov == lv && og < lg)) {
                lv = ov;
                lg = og;
            }
        }
        mask |= (1ul << lg);
        if (lg == lane) {
            g_sc0 = -3.4028234663852886e38f;
        } else if (lg == lane + 32u) {
            g_sc1 = -3.4028234663852886e38f;
        }
    }
    return mask;
}

static inline void top2_f4(float4 v, thread float& b1, thread float& b2) {
    b1 = -1.0000000150474662e30f;
    b2 = -1.0000000150474662e30f;
    float arr[4] = { v.x, v.y, v.z, v.w };
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        if (arr[i] > b1) {
            b2 = b1;
            b1 = arr[i];
        } else if (arr[i] > b2) {
            b2 = arr[i];
        }
    }
}

static inline float reduce_subsg_top2(float lb1, float lb2, uint sub_l, uint lanes_per_grp) {
    float b1 = lb1;
    uint w1 = sub_l;
    for (uint off = lanes_per_grp >> 1u; off > 0u; off >>= 1u) {
        float ov = simd_shuffle_xor(b1, off);
        uint  ow = simd_shuffle_xor(w1, off);
        if (ov > b1 || (ov == b1 && ow < w1)) {
            b1 = ov;
            w1 = ow;
        }
    }
    float b2 = (sub_l == w1) ? lb2 : lb1;
    for (uint off = lanes_per_grp >> 1u; off > 0u; off >>= 1u) {
        b2 = max(b2, simd_shuffle_xor(b2, off));
    }
    return b1 + b2;
}

// 128-bit float4 zero-barrier register path for aligned E=256 with n_group in {1, 4, 8, 16}.
static inline void router_grouped_fast_e256_f4(
    device const float* logits,
    device const float* bias,
    device uint* topk_ids,
    device float* topk_weights,
    laminar_hy::RouterGroupTopkParams p,
    uint row,
    uint lane
) {
    ulong rb = ulong(row) * 256ul;
    device const float4* lp = reinterpret_cast<device const float4*>(logits + rb);
    device const float4* bp = reinterpret_cast<device const float4*>(bias);
    float4 l0 = lp[lane];
    float4 l1 = lp[lane + 32u];
    float4 s0, s1;

    if (p.scoring_mode == 0u) {
        float m = max(max(l0.x, l0.y), max(l0.z, l0.w));
        m = max(m, max(max(l1.x, l1.y), max(l1.z, l1.w)));
        float rmax = simd_max(m);
        s0 = exp(l0 - rmax);
        s1 = exp(l1 - rmax);
        float sum = (s0.x + s0.y) + (s0.z + s0.w) + (s1.x + s1.y) + (s1.z + s1.w);
        float inv_s = 1.0f / (simd_sum(sum) + 9.999999682655225e-21f);
        s0 *= inv_s;
        s1 *= inv_s;
    } else if (p.scoring_mode == 1u) {
        s0 = 1.0f / (1.0f + exp(-l0));
        s1 = 1.0f / (1.0f + exp(-l1));
    } else {
        float4 sp0 = select(log(1.0f + exp(l0)), l0, l0 > 20.0f);
        float4 sp1 = select(log(1.0f + exp(l1)), l1, l1 > 20.0f);
        s0 = sqrt(max(sp0, 0.0f));
        s1 = sqrt(max(sp1, 0.0f));
    }

    float4 k0 = s0 + ((p.has_bias != 0u) ? bp[lane] : float4(0.0f));
    float4 k1 = s1 + ((p.has_bias != 0u) ? bp[lane + 32u] : float4(0.0f));

    if (p.n_group > 1u && p.topk_group < p.n_group) {
        // n_group is 4, 8, or 16 -> half_g = 2, 4, or 8 groups per float4 bank (128 experts).
        uint half_g = p.n_group >> 1u;
        uint lpg = 32u / half_g; // 16, 8, or 4 lanes per group
        uint sub_l = lane & (lpg - 1u);

        float lb1_0, lb2_0, lb1_1, lb2_1;
        top2_f4(k0, lb1_0, lb2_0);
        top2_f4(k1, lb1_1, lb2_1);

        float gs0 = reduce_subsg_top2(lb1_0, lb2_0, sub_l, lpg);
        float gs1 = reduce_subsg_top2(lb1_1, lb2_1, sub_l, lpg);

        float g_sc = -3.4028234663852886e38f;
        for (uint g = 0u; g < half_g; ++g) {
            float v0 = simd_broadcast(gs0, g * lpg);
            float v1 = simd_broadcast(gs1, g * lpg);
            if (lane == g) g_sc = v0;
            else if (lane == g + half_g) g_sc = v1;
        }
        ulong mask = select_topk_groups_mask(g_sc, -3.4028234663852886e38f, p.n_group, p.topk_group, lane);
        uint g0 = lane / lpg;
        uint g1 = g0 + half_g;
        if (((mask >> g0) & 1ul) == 0ul) k0 = float4(-1.0000000150474662e30f);
        if (((mask >> g1) & 1ul) == 0ul) k1 = float4(-1.0000000150474662e30f);
    }

    float ky[8] = { k0.x, k0.y, k0.z, k0.w, k1.x, k1.y, k1.z, k1.w };
    float sc[8] = { s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w };

    float cur_v = -3.4028234663852886e38f;
    uint cur_j = 0u;
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
        if (ky[j] > cur_v) { cur_v = ky[j]; cur_j = j; }
    }
    uint cur_i = (cur_j < 4u) ? (lane * 4u + cur_j) : ((lane + 32u) * 4u + (cur_j - 4u));
    float cur_s = sc[cur_j];

    float wsum = 0.0f;
    uint my_id = 0u;
    float my_w = 0.0f;
    for (uint k = 0u; k < p.top_k; ++k) {
        float bv = cur_v;
        uint  bi = cur_i;
        float bs = cur_s;
        #pragma unroll
        for (uint off = 16u; off > 0u; off >>= 1u) {
            float ov = simd_shuffle_xor(bv, off);
            uint  oi = simd_shuffle_xor(bi, off);
            float os = simd_shuffle_xor(bs, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
                bs = os;
            }
        }
        wsum += bs;
        if (lane == k) {
            my_id = bi;
            my_w = bs;
        }
        if (((bi >> 2u) & 31u) == lane) {
            uint slot = ((bi >= 128u) ? 4u : 0u) + (bi & 3u);
            ky[slot] = -1.0000000150474662e30f;
            float nv = -3.4028234663852886e38f;
            uint nj = 0u;
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                if (ky[j] > nv) { nv = ky[j]; nj = j; }
            }
            cur_v = nv;
            cur_j = nj;
            cur_i = (nj < 4u) ? (lane * 4u + nj) : ((lane + 32u) * 4u + (nj - 4u));
            cur_s = sc[nj];
        }
    }

    if (lane < p.top_k) {
        float scale = (p.renorm != 0u)
            ? (p.routed_scaling_factor / (wsum + 9.999999682655225e-21f))
            : p.routed_scaling_factor;
        ulong ob = ulong(row) * ulong(p.top_k);
        topk_ids[ob + ulong(lane)] = my_id;
        topk_weights[ob + ulong(lane)] = my_w * scale;
    }
}

// General zero-barrier, zero-TGEMEM 1-SG-per-token register router (E <= 512, n_group <= 64, top_k <= 32).
template <uint MAX_J>
static inline void router_grouped_fast_body(
    device const float* logits,
    device const float* bias,
    device uint* topk_ids,
    device float* topk_weights,
    laminar_hy::RouterGroupTopkParams p,
    uint row,
    uint lane
) {
    ulong rb = ulong(row) * ulong(p.num_experts);
    float sc[MAX_J];
    float ky[MAX_J];

    if (p.scoring_mode == 0u) {
        float lmax = -3.4028234663852886e38f;
        #pragma unroll
        for (uint j = 0u; j < MAX_J; ++j) {
            uint e = lane + j * 32u;
            if (e < p.num_experts) {
                float l = logits[rb + ulong(e)];
                sc[j] = l;
                lmax = max(lmax, l);
            }
        }
        float rmax = simd_max(lmax);
        float lsum = 0.0f;
        #pragma unroll
        for (uint j = 0u; j < MAX_J; ++j) {
            uint e = lane + j * 32u;
            if (e < p.num_experts) {
                float ex = exp(sc[j] - rmax);
                sc[j] = ex;
                lsum += ex;
            }
        }
        float inv_s = 1.0f / (simd_sum(lsum) + 9.999999682655225e-21f);
        #pragma unroll
        for (uint j = 0u; j < MAX_J; ++j) {
            uint e = lane + j * 32u;
            if (e < p.num_experts) {
                sc[j] *= inv_s;
                ky[j] = sc[j] + ((p.has_bias != 0u) ? bias[e] : 0.0f);
            } else {
                sc[j] = 0.0f;
                ky[j] = -3.4028234663852886e38f;
            }
        }
    } else {
        #pragma unroll
        for (uint j = 0u; j < MAX_J; ++j) {
            uint e = lane + j * 32u;
            if (e < p.num_experts) {
                float l = logits[rb + ulong(e)];
                float s;
                if (p.scoring_mode == 1u) {
                    s = 1.0f / (1.0f + exp(-l));
                } else {
                    float sp = (l > 20.0f) ? l : log(1.0f + exp(l));
                    s = sqrt(max(sp, 0.0f));
                }
                sc[j] = s;
                ky[j] = s + ((p.has_bias != 0u) ? bias[e] : 0.0f);
            } else {
                sc[j] = 0.0f;
                ky[j] = -3.4028234663852886e38f;
            }
        }
    }

    if (p.n_group > 1u && p.topk_group < p.n_group) {
        uint gs = p.num_experts / p.n_group;
        float g_sc0 = -3.4028234663852886e38f;
        float g_sc1 = -3.4028234663852886e38f;

        if (gs >= 32u && (gs & 31u) == 0u) {
            uint blocks = gs >> 5u;
            for (uint g = 0u; g < p.n_group; ++g) {
                float lb1 = -1.0000000150474662e30f;
                float lb2 = -1.0000000150474662e30f;
                uint j_base = g * blocks;
                for (uint b = 0u; b < blocks; ++b) {
                    float v = ky[j_base + b];
                    if (v > lb1) { lb2 = lb1; lb1 = v; }
                    else if (v > lb2) { lb2 = v; }
                }
                float b1 = simd_max(lb1);
                uint w1 = simd_min((lb1 == b1) ? lane : 32u);
                float cand2 = (lane == w1) ? lb2 : lb1;
                float b2 = simd_max(cand2);
                if (lane == g) g_sc0 = b1 + b2;
            }
            ulong grp_mask = select_topk_groups_mask(g_sc0, g_sc1, p.n_group, p.topk_group, lane);
            #pragma unroll
            for (uint j = 0u; j < MAX_J; ++j) {
                uint e = lane + j * 32u;
                if (e < p.num_experts) {
                    uint g = j / blocks;
                    if (((grp_mask >> g) & 1ul) == 0ul) ky[j] = -1.0000000150474662e30f;
                }
            }
        } else if (gs < 32u && gs > 0u && (32u % gs) == 0u) {
            uint gpb = 32u / gs;
            uint sub_g = lane / gs;
            uint sub_l = lane % gs;
            uint n_blocks = (p.num_experts + 31u) >> 5u;
            for (uint j = 0u; j < n_blocks; ++j) {
                float v = ky[j];
                float b1 = v;
                uint w1 = sub_l;
                for (uint off = gs >> 1u; off > 0u; off >>= 1u) {
                    float ov = simd_shuffle_xor(b1, off);
                    uint  ow = simd_shuffle_xor(w1, off);
                    if (ov > b1 || (ov == b1 && ow < w1)) { b1 = ov; w1 = ow; }
                }
                float gscore = b1;
                if (gs >= 2u) {
                    float c2 = (sub_l == w1) ? -1.0000000150474662e30f : v;
                    float b2 = c2;
                    for (uint off = gs >> 1u; off > 0u; off >>= 1u) {
                        b2 = max(b2, simd_shuffle_xor(b2, off));
                    }
                    gscore = b1 + b2;
                }
                for (uint sg_i = 0u; sg_i < gpb; ++sg_i) {
                    uint g = j * gpb + sg_i;
                    if (g < p.n_group) {
                        float gs_val = simd_broadcast(gscore, sg_i * gs);
                        if (lane == g) g_sc0 = gs_val;
                        else if (lane + 32u == g) g_sc1 = gs_val;
                    }
                }
            }
            ulong grp_mask = select_topk_groups_mask(g_sc0, g_sc1, p.n_group, p.topk_group, lane);
            #pragma unroll
            for (uint j = 0u; j < MAX_J; ++j) {
                uint e = lane + j * 32u;
                if (e < p.num_experts) {
                    uint g = j * gpb + sub_g;
                    if (((grp_mask >> g) & 1ul) == 0ul) ky[j] = -1.0000000150474662e30f;
                }
            }
        } else if (gs > 0u) {
            for (uint g = 0u; g < p.n_group; ++g) {
                uint lo = g * gs;
                uint hi = lo + gs;
                float lb1 = -1.0000000150474662e30f;
                float lb2 = -1.0000000150474662e30f;
                uint j0 = lo >> 5u;
                uint j1 = (hi - 1u) >> 5u;
                for (uint j = j0; j <= j1; ++j) {
                    uint e = lane + j * 32u;
                    if (e >= lo && e < hi) {
                        float v = ky[j];
                        if (v > lb1) { lb2 = lb1; lb1 = v; }
                        else if (v > lb2) { lb2 = v; }
                    }
                }
                float b1 = simd_max(lb1);
                uint w1 = simd_min((lb1 == b1) ? lane : 32u);
                float gscore = b1;
                if (gs >= 2u) {
                    float cand2 = (lane == w1) ? lb2 : lb1;
                    float b2 = simd_max(cand2);
                    gscore = b1 + b2;
                }
                if (lane == g) g_sc0 = gscore;
                else if (lane + 32u == g) g_sc1 = gscore;
            }
            ulong grp_mask = select_topk_groups_mask(g_sc0, g_sc1, p.n_group, p.topk_group, lane);
            #pragma unroll
            for (uint j = 0u; j < MAX_J; ++j) {
                uint e = lane + j * 32u;
                if (e < p.num_experts) {
                    uint g = e / gs;
                    if (g < 64u && ((grp_mask >> g) & 1ul) == 0ul) ky[j] = -1.0000000150474662e30f;
                }
            }
        }
    }

    float cur_v = -3.4028234663852886e38f;
    uint cur_j = 0u;
    #pragma unroll
    for (uint j = 0u; j < MAX_J; ++j) {
        if (ky[j] > cur_v) { cur_v = ky[j]; cur_j = j; }
    }
    uint cur_i = lane + cur_j * 32u;
    float cur_s = sc[cur_j];

    float wsum = 0.0f;
    uint my_id = 0u;
    float my_w = 0.0f;
    for (uint k = 0u; k < p.top_k; ++k) {
        float bv = cur_v;
        uint  bi = cur_i;
        float bs = cur_s;
        #pragma unroll
        for (uint off = 16u; off > 0u; off >>= 1u) {
            float ov = simd_shuffle_xor(bv, off);
            uint  oi = simd_shuffle_xor(bi, off);
            float os = simd_shuffle_xor(bs, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
                bs = os;
            }
        }
        wsum += bs;
        if (lane == k) {
            my_id = bi;
            my_w = bs;
        }
        if ((bi & 31u) == lane) {
            ky[bi >> 5u] = -1.0000000150474662e30f;
            float nv = -3.4028234663852886e38f;
            uint nj = 0u;
            #pragma unroll
            for (uint j = 0u; j < MAX_J; ++j) {
                if (ky[j] > nv) { nv = ky[j]; nj = j; }
            }
            cur_v = nv;
            cur_j = nj;
            cur_i = lane + nj * 32u;
            cur_s = sc[nj];
        }
    }

    if (lane < p.top_k) {
        float scale = (p.renorm != 0u)
            ? (p.routed_scaling_factor / (wsum + 9.999999682655225e-21f))
            : p.routed_scaling_factor;
        ulong ob = ulong(row) * ulong(p.top_k);
        topk_ids[ob + ulong(lane)] = my_id;
        topk_weights[ob + ulong(lane)] = my_w * scale;
    }
}

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400 && defined(__HAVE_TENSOR__)

static inline void unpack_q4_u4_h4(uint4 w, half sc, threadgroup half4* dst) {
    const half4 bias = half4(-1032.0h);
    uint ws[4] = { w.x, w.y, w.z, w.w };
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        uint v = ws[j];
        ushort4 a = ushort4((v & 0xfu) | 0x6400u, ((v >> 4u) & 0xfu) | 0x6400u,
                            ((v >> 8u) & 0xfu) | 0x6400u, ((v >> 12u) & 0xfu) | 0x6400u);
        ushort4 b = ushort4(((v >> 16u) & 0xfu) | 0x6400u, ((v >> 20u) & 0xfu) | 0x6400u,
                            ((v >> 24u) & 0xfu) | 0x6400u, (v >> 28u) | 0x6400u);
        dst[j * 2u]      = (as_type<half4>(a) + bias) * sc;
        dst[j * 2u + 1u] = (as_type<half4>(b) + bias) * sc;
    }
}

static inline void unpack_q4_u1_h4(uint v, half sc, threadgroup half4* dst) {
    const half4 bias = half4(-1032.0h);
    ushort4 a = ushort4((v & 0xfu) | 0x6400u, ((v >> 4u) & 0xfu) | 0x6400u,
                        ((v >> 8u) & 0xfu) | 0x6400u, ((v >> 12u) & 0xfu) | 0x6400u);
    ushort4 b = ushort4(((v >> 16u) & 0xfu) | 0x6400u, ((v >> 20u) & 0xfu) | 0x6400u,
                        ((v >> 24u) & 0xfu) | 0x6400u, (v >> 28u) | 0x6400u);
    dst[0] = (as_type<half4>(a) + bias) * sc;
    dst[1] = (as_type<half4>(b) + bias) * sc;
}

template <uint BM>
static inline void moe_int4_gu_csr_m4_prefill_body(
    device const bfloat* x,
    device const uint* gu_p,
    device const bfloat* gu_s,
    device const uint* srt,
    device bfloat* y,
    threadgroup bfloat* s_x,
    threadgroup half* s_wg,
    threadgroup half* s_wu,
    threadgroup uint* s_slot,
    laminar_dm::MoeInt4GuParams p,
    uint lo,
    uint cnt,
    uint eid,
    uint n0,
    uint tid
) {
    constexpr uint LD = 72u;
    uint kw = p.hidden_dim >> 3u;
    uint kg = (p.hidden_dim + 127u) >> 7u;
    uint k_tiles = (p.hidden_dim + 63u) >> 6u;

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, 32u, 64u, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
    );
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
    auto tA = tensor<threadgroup bfloat, extents<int, LD, BM>, tensor_inline>(s_x, extents<int, LD, BM>());
    auto tG = tensor<threadgroup half, extents<int, LD, 32>, tensor_inline>(s_wg, extents<int, LD, 32>());
    auto tU = tensor<threadgroup half, extents<int, LD, 32>, tensor_inline>(s_wu, extents<int, LD, 32>());

    bool is_up = (tid >= 64u);
    uint lt = tid & 63u;
    uint w_row = lt >> 1u;
    uint w_half = lt & 1u;
    uint col_g = n0 + w_row;
    bool col_ok = col_g < p.inter_dim;
    ulong wr = ulong(eid) * 2ul * ulong(p.inter_dim)
             + (is_up ? ulong(p.inter_dim) : 0ul)
             + ulong(col_ok ? col_g : 0u);
    device const uint* wp_base = gu_p + wr * ulong(kw);
    device const bfloat* ws_ptr = gu_s + wr * ulong(kg);
    threadgroup half4* dstw = reinterpret_cast<threadgroup half4*>(
        (is_up ? s_wu : s_wg) + w_row * LD + w_half * 32u
    );

    bool fast_u4 = ((p.hidden_dim & 63u) == 0u)
                && (((ulong(gu_p) | (ulong(kw) << 2u)) & 15ul) == 0ul)
                && (((ulong(x) | (ulong(p.hidden_dim) << 1u)) & 15ul) == 0ul);

    for (uint ti = 0u; ti < cnt; ti += BM) {
        uint bm = min(BM, cnt - ti);
        if (tid < BM) s_slot[tid] = (tid < bm) ? srt[lo + ti + tid] : 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!col_ok) {
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) dstw[j] = half4(0.0h);
        }

        device const bfloat* x_ptr0 = x;
        device const bfloat* x_ptr1 = x;
        bool x_ok0 = false;
        bool x_ok1 = false;
        uint xr0 = 0u;
        uint xc0 = 0u;
        if (BM == 16u) {
            xr0 = tid >> 3u;
            xc0 = (tid & 7u) * 8u;
            x_ok0 = (xr0 < bm);
            if (x_ok0) {
                x_ptr0 = x + ulong(s_slot[xr0] / p.topk) * ulong(p.hidden_dim) + ulong(xc0);
            } else {
                reinterpret_cast<threadgroup uint4*>(s_x + xr0 * LD + xc0)[0] = uint4(0u);
            }
        } else {
            xr0 = tid >> 2u;
            xc0 = (tid & 3u) * 16u;
            x_ok0 = (xr0 < bm);
            if (x_ok0) {
                x_ptr0 = x + ulong(s_slot[xr0] / p.topk) * ulong(p.hidden_dim) + ulong(xc0);
            } else {
                auto dx = reinterpret_cast<threadgroup uint4*>(s_x + xr0 * LD + xc0);
                dx[0] = uint4(0u);
                dx[1] = uint4(0u);
            }
            if (BM == 64u) {
                x_ok1 = (xr0 + 32u < bm);
                if (x_ok1) {
                    x_ptr1 = x + ulong(s_slot[xr0 + 32u] / p.topk) * ulong(p.hidden_dim) + ulong(xc0);
                } else {
                    auto dx = reinterpret_cast<threadgroup uint4*>(s_x + (xr0 + 32u) * LD + xc0);
                    dx[0] = uint4(0u);
                    dx[1] = uint4(0u);
                }
            }
        }

        auto cg = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tG), float>();
        auto cu = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tU), float>();
        #pragma clang loop unroll(full)
        for (int i = 0; i < cg.get_capacity(); ++i) {
            if (cg.is_valid_element(i)) {
                cg[i] = 0.0f;
                cu[i] = 0.0f;
            }
        }

        if (fast_u4) {
            device const uint4* wp4 = reinterpret_cast<device const uint4*>(wp_base);
            for (uint kt = 0u; kt < k_tiles; ++kt) {
                uint k0 = kt << 6u;
                if (BM == 16u) {
                    if (x_ok0) {
                        reinterpret_cast<threadgroup uint4*>(s_x + xr0 * LD + xc0)[0] =
                            reinterpret_cast<device const uint4*>(x_ptr0 + ulong(k0))[0];
                    }
                } else {
                    if (x_ok0) {
                        auto dx = reinterpret_cast<threadgroup uint4*>(s_x + xr0 * LD + xc0);
                        auto xp = reinterpret_cast<device const uint4*>(x_ptr0 + ulong(k0));
                        dx[0] = xp[0];
                        dx[1] = xp[1];
                    }
                    if (BM == 64u && x_ok1) {
                        auto dx = reinterpret_cast<threadgroup uint4*>(s_x + (xr0 + 32u) * LD + xc0);
                        auto xp = reinterpret_cast<device const uint4*>(x_ptr1 + ulong(k0));
                        dx[0] = xp[0];
                        dx[1] = xp[1];
                    }
                }
                if (col_ok) {
                    unpack_q4_u4_h4(wp4[(k0 >> 5u) + w_half], half(float(ws_ptr[k0 >> 7u])), dstw);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                op.run(tA, tG, cg);
                op.run(tA, tU, cu);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        } else {
            for (uint kt = 0u; kt < k_tiles; ++kt) {
                uint k0 = kt << 6u;
                if (BM == 16u) {
                    if (x_ok0) {
                        threadgroup bfloat* dx = s_x + xr0 * LD + xc0;
                        #pragma unroll
                        for (uint j = 0u; j < 8u; ++j) {
                            dx[j] = (k0 + xc0 + j < p.hidden_dim) ? x_ptr0[ulong(k0 + j)] : bfloat(0.0bf);
                        }
                    }
                } else {
                    if (x_ok0) {
                        threadgroup bfloat* dx = s_x + xr0 * LD + xc0;
                        #pragma unroll
                        for (uint j = 0u; j < 16u; ++j) {
                            dx[j] = (k0 + xc0 + j < p.hidden_dim) ? x_ptr0[ulong(k0 + j)] : bfloat(0.0bf);
                        }
                    }
                    if (BM == 64u && x_ok1) {
                        threadgroup bfloat* dx = s_x + (xr0 + 32u) * LD + xc0;
                        #pragma unroll
                        for (uint j = 0u; j < 16u; ++j) {
                            dx[j] = (k0 + xc0 + j < p.hidden_dim) ? x_ptr1[ulong(k0 + j)] : bfloat(0.0bf);
                        }
                    }
                }
                uint k_base = k0 + w_half * 32u;
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    uint kb = k_base + j * 8u;
                    threadgroup half4* bdst = dstw + j * 2u;
                    if (col_ok && kb + 8u <= p.hidden_dim) {
                        unpack_q4_u1_h4(wp_base[kb >> 3u], half(float(ws_ptr[kb >> 7u])), bdst);
                    } else {
                        bdst[0] = half4(0.0h);
                        bdst[1] = half4(0.0h);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                op.run(tA, tG, cg);
                op.run(tA, tU, cu);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        #pragma clang loop unroll(full)
        for (int i = 0; i < cg.get_capacity(); ++i) {
            if (cg.is_valid_element(i)) {
                auto ix = cg.get_multidimensional_index(i);
                uint lm = uint(ix[1]);
                uint ln = uint(ix[0]);
                if (lm < bm && n0 + ln < p.inter_dim) {
                    y[ulong(s_slot[lm]) * ulong(p.inter_dim) + ulong(n0 + ln)] =
                        bfloat(laminar_dm::swiglu_act(cg[i], cu[i], p.swiglu_limit));
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template <uint BM>
static inline void moe_int4_dn_csr_m4_prefill_body(
    device const bfloat* h,
    device const uint* dn_p,
    device const bfloat* dn_s,
    device const uint* srt,
    device bfloat* y,
    threadgroup bfloat* s_h,
    threadgroup half* s_w,
    threadgroup uint* s_slot,
    laminar_dm::MoeInt4DnParams p,
    uint lo,
    uint cnt,
    uint eid,
    uint n0,
    uint tid
) {
    constexpr uint LD = 72u;
    uint kw = p.inter_dim >> 3u;
    uint kg = (p.inter_dim + 127u) >> 7u;
    uint k_tiles = (p.inter_dim + 63u) >> 6u;

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, 64u, 64u, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
    );
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
    auto tA = tensor<threadgroup bfloat, extents<int, LD, BM>, tensor_inline>(s_h, extents<int, LD, BM>());
    auto tW = tensor<threadgroup half, extents<int, LD, 64>, tensor_inline>(s_w, extents<int, LD, 64>());

    uint w_row = tid >> 1u;
    uint w_half = tid & 1u;
    uint col_g = n0 + w_row;
    bool col_ok = col_g < p.hidden_dim;
    ulong dr = ulong(eid) * ulong(p.hidden_dim) + ulong(col_ok ? col_g : 0u);
    device const uint* dw_base = dn_p + dr * ulong(kw);
    device const bfloat* ds_ptr = dn_s + dr * ulong(kg);
    threadgroup half4* dstw = reinterpret_cast<threadgroup half4*>(s_w + w_row * LD + w_half * 32u);

    bool fast_u4 = ((p.inter_dim & 63u) == 0u)
                && (((ulong(dn_p) | (ulong(kw) << 2u)) & 15ul) == 0ul)
                && (((ulong(h) | (ulong(p.inter_dim) << 1u)) & 15ul) == 0ul);

    for (uint ti = 0u; ti < cnt; ti += BM) {
        uint bm = min(BM, cnt - ti);
        if (tid < BM) s_slot[tid] = (tid < bm) ? srt[lo + ti + tid] : 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!col_ok) {
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) dstw[j] = half4(0.0h);
        }

        device const bfloat* h_ptr0 = h;
        device const bfloat* h_ptr1 = h;
        bool h_ok0 = false;
        bool h_ok1 = false;
        uint hr0 = 0u;
        uint hc0 = 0u;
        if (BM == 16u) {
            hr0 = tid >> 3u;
            hc0 = (tid & 7u) * 8u;
            h_ok0 = (hr0 < bm);
            if (h_ok0) {
                h_ptr0 = h + ulong(s_slot[hr0]) * ulong(p.inter_dim) + ulong(hc0);
            } else {
                reinterpret_cast<threadgroup uint4*>(s_h + hr0 * LD + hc0)[0] = uint4(0u);
            }
        } else {
            hr0 = tid >> 2u;
            hc0 = (tid & 3u) * 16u;
            h_ok0 = (hr0 < bm);
            if (h_ok0) {
                h_ptr0 = h + ulong(s_slot[hr0]) * ulong(p.inter_dim) + ulong(hc0);
            } else {
                auto dh = reinterpret_cast<threadgroup uint4*>(s_h + hr0 * LD + hc0);
                dh[0] = uint4(0u);
                dh[1] = uint4(0u);
            }
            if (BM == 64u) {
                h_ok1 = (hr0 + 32u < bm);
                if (h_ok1) {
                    h_ptr1 = h + ulong(s_slot[hr0 + 32u]) * ulong(p.inter_dim) + ulong(hc0);
                } else {
                    auto dh = reinterpret_cast<threadgroup uint4*>(s_h + (hr0 + 32u) * LD + hc0);
                    dh[0] = uint4(0u);
                    dh[1] = uint4(0u);
                }
            }
        }

        auto cc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tW), float>();
        #pragma clang loop unroll(full)
        for (int i = 0; i < cc.get_capacity(); ++i) {
            if (cc.is_valid_element(i)) cc[i] = 0.0f;
        }

        if (fast_u4) {
            device const uint4* dw4 = reinterpret_cast<device const uint4*>(dw_base);
            for (uint kt = 0u; kt < k_tiles; ++kt) {
                uint k0 = kt << 6u;
                if (BM == 16u) {
                    if (h_ok0) {
                        reinterpret_cast<threadgroup uint4*>(s_h + hr0 * LD + hc0)[0] =
                            reinterpret_cast<device const uint4*>(h_ptr0 + ulong(k0))[0];
                    }
                } else {
                    if (h_ok0) {
                        auto dh = reinterpret_cast<threadgroup uint4*>(s_h + hr0 * LD + hc0);
                        auto hp = reinterpret_cast<device const uint4*>(h_ptr0 + ulong(k0));
                        dh[0] = hp[0];
                        dh[1] = hp[1];
                    }
                    if (BM == 64u && h_ok1) {
                        auto dh = reinterpret_cast<threadgroup uint4*>(s_h + (hr0 + 32u) * LD + hc0);
                        auto hp = reinterpret_cast<device const uint4*>(h_ptr1 + ulong(k0));
                        dh[0] = hp[0];
                        dh[1] = hp[1];
                    }
                }
                if (col_ok) {
                    unpack_q4_u4_h4(dw4[(k0 >> 5u) + w_half], half(float(ds_ptr[k0 >> 7u])), dstw);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                op.run(tA, tW, cc);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        } else {
            for (uint kt = 0u; kt < k_tiles; ++kt) {
                uint k0 = kt << 6u;
                if (BM == 16u) {
                    if (h_ok0) {
                        threadgroup bfloat* dh = s_h + hr0 * LD + hc0;
                        #pragma unroll
                        for (uint j = 0u; j < 8u; ++j) {
                            dh[j] = (k0 + hc0 + j < p.inter_dim) ? h_ptr0[ulong(k0 + j)] : bfloat(0.0bf);
                        }
                    }
                } else {
                    if (h_ok0) {
                        threadgroup bfloat* dh = s_h + hr0 * LD + hc0;
                        #pragma unroll
                        for (uint j = 0u; j < 16u; ++j) {
                            dh[j] = (k0 + hc0 + j < p.inter_dim) ? h_ptr0[ulong(k0 + j)] : bfloat(0.0bf);
                        }
                    }
                    if (BM == 64u && h_ok1) {
                        threadgroup bfloat* dh = s_h + (hr0 + 32u) * LD + hc0;
                        #pragma unroll
                        for (uint j = 0u; j < 16u; ++j) {
                            dh[j] = (k0 + hc0 + j < p.inter_dim) ? h_ptr1[ulong(k0 + j)] : bfloat(0.0bf);
                        }
                    }
                }
                uint k_base = k0 + w_half * 32u;
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    uint kb = k_base + j * 8u;
                    threadgroup half4* bdst = dstw + j * 2u;
                    if (col_ok && kb + 8u <= p.inter_dim) {
                        unpack_q4_u1_h4(dw_base[kb >> 3u], half(float(ds_ptr[kb >> 7u])), bdst);
                    } else {
                        bdst[0] = half4(0.0h);
                        bdst[1] = half4(0.0h);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                op.run(tA, tW, cc);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        #pragma clang loop unroll(full)
        for (int i = 0; i < cc.get_capacity(); ++i) {
            if (cc.is_valid_element(i)) {
                auto ix = cc.get_multidimensional_index(i);
                uint lm = uint(ix[1]);
                uint ln = uint(ix[0]);
                if (lm < bm && n0 + ln < p.hidden_dim) {
                    y[ulong(s_slot[lm]) * ulong(p.hidden_dim) + ulong(n0 + ln)] = bfloat(cc[i]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

#endif

} // namespace laminar_pf_idx

// === MSL 3.1+ Verify/Decode Compressed Indexer Group Scorer (M=2..8, head_dim=128) ===
// 4 SGs -> 16 coalesced 8-lane sub-SG workers splitting n_heads, sharing R=2 k_group loads
// across all queries (grid=[ceil(n_groups/2), 1, 1], tg=128, 256 B TGEMEM).
[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_compressed_indexer_group_score_fast_m2_8(
    device const float* q [[buffer(0)]],
    device const float* k_group [[buffer(1)]],
    device const float* weights [[buffer(2)]],
    device float* scores_out [[buffer(3)]],
    constant laminar_hy::CompressedIndexerScoreParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint g0 = tgid * 2u;
    if (g0 >= p.n_groups || p.n_queries == 0u) return;
    bool has1 = (g0 + 1u < p.n_groups);
    uint qid = lane >> 3u;
    uint sl = lane & 7u;
    uint worker = sg * 4u + qid;

    device const float4* k0p = reinterpret_cast<device const float4*>(k_group + ulong(g0) * 128ul);
    float4 k0a = k0p[sl];
    float4 k0b = k0p[sl + 8u];
    float4 k0c = k0p[sl + 16u];
    float4 k0d = k0p[sl + 24u];
    float4 k1a = float4(0.0f);
    float4 k1b = float4(0.0f);
    float4 k1c = float4(0.0f);
    float4 k1d = float4(0.0f);
    if (has1) {
        device const float4* k1p = reinterpret_cast<device const float4*>(k_group + ulong(g0 + 1u) * 128ul);
        k1a = k1p[sl];
        k1b = k1p[sl + 8u];
        k1c = k1p[sl + 16u];
        k1d = k1p[sl + 24u];
    }

    threadgroup float s_red[4u * 8u * 2u];
    ulong q_stride = ulong(p.n_heads) * 128ul;

    for (uint q0 = 0u; q0 < p.n_queries; q0 += 8u) {
        uint nq = min(8u, p.n_queries - q0);
        float t0[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
        float t1[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };

        for (uint h = worker; h < p.n_heads; h += 16u) {
            for (uint qi = 0u; qi < nq; ++qi) {
                ulong gq = ulong(q0 + qi);
                device const float4* qp = reinterpret_cast<device const float4*>(
                    q + gq * q_stride + ulong(h) * 128ul
                );
                float4 qa = qp[sl];
                float4 qb = qp[sl + 8u];
                float4 qc = qp[sl + 16u];
                float4 qd = qp[sl + 24u];
                float d0 = dot(qa, k0a) + dot(qb, k0b) + dot(qc, k0c) + dot(qd, k0d);
                float d1 = dot(qa, k1a) + dot(qb, k1b) + dot(qc, k1c) + dot(qd, k1d);
                d0 += simd_shuffle_xor(d0, 4u);
                d0 += simd_shuffle_xor(d0, 2u);
                d0 += simd_shuffle_xor(d0, 1u);
                d1 += simd_shuffle_xor(d1, 4u);
                d1 += simd_shuffle_xor(d1, 2u);
                d1 += simd_shuffle_xor(d1, 1u);
                float ws = weights[gq * ulong(p.n_heads) + ulong(h)] * p.scale;
                if (d0 > 0.0f) t0[qi] = fma(d0, ws, t0[qi]);
                if (has1 && d1 > 0.0f) t1[qi] = fma(d1, ws, t1[qi]);
            }
        }

        for (uint qi = 0u; qi < nq; ++qi) {
            float s0 = t0[qi];
            s0 += simd_shuffle_xor(s0, 16u);
            s0 += simd_shuffle_xor(s0, 8u);
            float s1 = t1[qi];
            s1 += simd_shuffle_xor(s1, 16u);
            s1 += simd_shuffle_xor(s1, 8u);
            if (lane == 0u) {
                s_red[(sg * 8u + qi) * 2u] = s0;
                s_red[(sg * 8u + qi) * 2u + 1u] = s1;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u && lane < nq) {
            float s0 = s_red[lane * 2u] + s_red[(8u + lane) * 2u]
                     + s_red[(16u + lane) * 2u] + s_red[(24u + lane) * 2u];
            float s1 = s_red[lane * 2u + 1u] + s_red[(8u + lane) * 2u + 1u]
                     + s_red[(16u + lane) * 2u + 1u] + s_red[(24u + lane) * 2u + 1u];
            ulong ob = ulong(q0 + lane) * ulong(p.n_groups) + ulong(g0);
            scores_out[ob] = s0;
            if (has1) scores_out[ob + 1ul] = s1;
        }
        if (q0 + 8u < p.n_queries) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// === MSL 3.1+ Zero-Barrier Multi-Group Register-Resident Top-K MoE Router ===
// Supports num_experts <= 512, n_group <= 64 (including n_group == 1 and n_group > 1 with
// topk_group), top_k <= 32, scoring_mode 0/1/2, has_bias 0/1, renorm 0/1.
// Grid = [n_tokens, 1, 1], tg = [32, 1, 1], 0 B TGEMEM, 0 CTA barriers.
[[max_total_threads_per_threadgroup(32)]]
kernel void laminar_moe_router_group_topk_grouped_fast(
    device const float* logits [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    device uint* topk_ids [[buffer(2)]],
    device float* topk_weights [[buffer(3)]],
    constant laminar_hy::RouterGroupTopkParams& p [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (row >= p.n_tokens || p.num_experts == 0u || p.top_k == 0u) return;
    bool aligned_f4 = ((ulong(logits) & 15ul) == 0ul)
                   && (p.has_bias == 0u || (ulong(bias) & 15ul) == 0ul);
    bool f4_grp_ok = (p.n_group <= 1u || p.topk_group >= p.n_group
                      || p.n_group == 4u || p.n_group == 8u || p.n_group == 16u);
    if (p.num_experts == 256u && aligned_f4 && f4_grp_ok) {
        laminar_pf_idx::router_grouped_fast_e256_f4(logits, bias, topk_ids, topk_weights, p, row, lane);
    } else if (p.num_experts <= 256u) {
        laminar_pf_idx::router_grouped_fast_body<8u>(logits, bias, topk_ids, topk_weights, p, row, lane);
    } else {
        laminar_pf_idx::router_grouped_fast_body<16u>(logits, bias, topk_ids, topk_weights, p, row, lane);
    }
}

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400 && defined(__HAVE_TENSOR__)

// === Metal 4 Prefill Compressed Indexer Group Scorer (head_dim=128, exact FP32 matmul2d) ===
// 4-SG Split-H execution_simdgroup 16x32x128 float matmul2d (grid=[ceil(n_groups/32), ceil(n_queries/16), 1], tg=128).
[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_compressed_indexer_group_score_m4_prefill(
    device const float* q [[buffer(0)]],
    device const float* k_group [[buffer(1)]],
    device const float* weights [[buffer(2)]],
    device float* scores_out [[buffer(3)]],
    constant laminar_hy::CompressedIndexerScoreParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint BQ = 16u;
    constexpr uint BG = 32u;
    uint g0 = tgid.x * BG;
    uint q0 = tgid.y * BQ;
    if (g0 >= p.n_groups || q0 >= p.n_queries) return;
    uint bq = min(BQ, p.n_queries - q0);
    uint bg = min(BG, p.n_groups - g0);

    constexpr auto desc_mul = mpp::tensor_ops::matmul2d_descriptor(
        BQ, BG, 128u, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply
    );
    mpp::tensor_ops::matmul2d<desc_mul, execution_simdgroup> op;

    ulong q_stride = ulong(p.n_heads) * 128ul;
    auto tQ_all = tensor<device float, dextents<int, 2>, tensor_inline>(
        const_cast<device float*>(q) + ulong(q0) * q_stride,
        dextents<int, 2>(int(q_stride), int(bq))
    );
    auto tK = tensor<device float, dextents<int, 2>, tensor_inline>(
        const_cast<device float*>(k_group) + ulong(g0) * 128ul,
        dextents<int, 2>(128, int(bg))
    );

    auto acc = op.template get_destination_cooperative_tensor<decltype(tQ_all.slice(0, 0)), decltype(tK), float>();
    auto d_ct = op.template get_destination_cooperative_tensor<decltype(tQ_all.slice(0, 0)), decltype(tK), float>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }

    for (uint h = sg; h < p.n_heads; h += 4u) {
        auto sQ = tQ_all.slice(int(h * 128u), 0);
        op.run(sQ, tK, d_ct);

        uint prev_lq = 0xFFFFFFFFu;
        float prev_ws = 0.0f;
        #pragma clang loop unroll(full)
        for (int i = 0; i < d_ct.get_capacity(); ++i) {
            if (d_ct.is_valid_element(i)) {
                auto idx = d_ct.get_multidimensional_index(i);
                uint lq = uint(idx[1]);
                float dv = d_ct[i];
                if (dv > 0.0f && lq < bq) {
                    if (lq != prev_lq) {
                        prev_lq = lq;
                        prev_ws = weights[ulong(q0 + lq) * ulong(p.n_heads) + ulong(h)] * p.scale;
                    }
                    acc[i] = fma(dv, prev_ws, acc[i]);
                }
            }
        }
    }

    constexpr uint TILE_E = BQ * BG;
    threadgroup float s_red[4u * TILE_E];
    auto tC = tensor<threadgroup float, extents<int, BG, BQ>, tensor_inline>(
        s_red + sg * TILE_E, extents<int, BG, BQ>()
    );
    threadgroup_barrier(mem_flags::mem_threadgroup);
    acc.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint lid = tid; lid < TILE_E; lid += 128u) {
        uint lq = lid >> 5u;
        uint lg = lid & 31u;
        if (lq < bq && lg < bg) {
            float sum = s_red[lid] + s_red[TILE_E + lid]
                      + s_red[2u * TILE_E + lid] + s_red[3u * TILE_E + lid];
            scores_out[ulong(q0 + lq) * ulong(p.n_groups) + ulong(g0 + lg)] = sum;
        }
    }
}

// === Metal 4 Prefill INT4-G128 MoE CSR Gate+Up+SwiGLU (BM=16/32/64, BN=32, BK=64, LD=72) ===
// Grid = [ceil(inter_dim / 32), num_u, 1], tg = [128, 1, 1].
[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_moe_int4_g128_gu_csr_m4_prefill(
    device const bfloat* x [[buffer(0)]],
    device const uint* gu_p [[buffer(1)]],
    device const bfloat* gu_s [[buffer(2)]],
    device const uint* uniq [[buffer(3)]],
    device const uint* offs [[buffer(4)]],
    device const uint* srt [[buffer(5)]],
    device const uint* num_u [[buffer(6)]],
    device bfloat* y [[buffer(7)]],
    constant laminar_dm::MoeInt4GuParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint u = tgid.y;
    if (u >= num_u[0]) return;
    uint lo = offs[u], hi = offs[u + 1u];
    uint cnt = hi - lo;
    uint n0 = tgid.x * 32u;
    if (cnt == 0u || n0 >= p.inter_dim) return;
    uint eid = uniq[u];
    if (eid >= p.num_experts) return;

    threadgroup bfloat s_x[64u * 72u];
    threadgroup half s_wg[32u * 72u];
    threadgroup half s_wu[32u * 72u];
    threadgroup uint s_slot[64u];
    if (cnt <= 16u) {
        laminar_pf_idx::moe_int4_gu_csr_m4_prefill_body<16u>(
            x, gu_p, gu_s, srt, y, s_x, s_wg, s_wu, s_slot, p, lo, cnt, eid, n0, tid
        );
    } else if (cnt <= 32u) {
        laminar_pf_idx::moe_int4_gu_csr_m4_prefill_body<32u>(
            x, gu_p, gu_s, srt, y, s_x, s_wg, s_wu, s_slot, p, lo, cnt, eid, n0, tid
        );
    } else {
        laminar_pf_idx::moe_int4_gu_csr_m4_prefill_body<64u>(
            x, gu_p, gu_s, srt, y, s_x, s_wg, s_wu, s_slot, p, lo, cnt, eid, n0, tid
        );
    }
}

// === Metal 4 Prefill INT4-G128 MoE CSR Down-Proj (BM=16/32/64, BN=64, BK=64, LD=72) ===
// Grid = [ceil(hidden_dim / 64), num_u, 1], tg = [128, 1, 1].
[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_moe_int4_g128_dn_csr_m4_prefill(
    device const bfloat* h [[buffer(0)]],
    device const uint* dn_p [[buffer(1)]],
    device const bfloat* dn_s [[buffer(2)]],
    device const uint* uniq [[buffer(3)]],
    device const uint* offs [[buffer(4)]],
    device const uint* srt [[buffer(5)]],
    device const uint* num_u [[buffer(6)]],
    device bfloat* y [[buffer(7)]],
    constant laminar_dm::MoeInt4DnParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint u = tgid.y;
    if (u >= num_u[0]) return;
    uint lo = offs[u], hi = offs[u + 1u];
    uint cnt = hi - lo;
    uint n0 = tgid.x * 64u;
    if (cnt == 0u || n0 >= p.hidden_dim) return;
    uint eid = uniq[u];
    if (eid >= p.num_experts) return;

    threadgroup bfloat s_h[64u * 72u];
    threadgroup half s_w[64u * 72u];
    threadgroup uint s_slot[64u];
    if (cnt <= 16u) {
        laminar_pf_idx::moe_int4_dn_csr_m4_prefill_body<16u>(
            h, dn_p, dn_s, srt, y, s_h, s_w, s_slot, p, lo, cnt, eid, n0, tid
        );
    } else if (cnt <= 32u) {
        laminar_pf_idx::moe_int4_dn_csr_m4_prefill_body<32u>(
            h, dn_p, dn_s, srt, y, s_h, s_w, s_slot, p, lo, cnt, eid, n0, tid
        );
    } else {
        laminar_pf_idx::moe_int4_dn_csr_m4_prefill_body<64u>(
            h, dn_p, dn_s, srt, y, s_h, s_w, s_slot, p, lo, cnt, eid, n0, tid
        );
    }
}

// === Metal 4 Strided Batched BF16 BMM 64x64x64 (grid=[ceil(N/64), H, ceil(M/64)], tg=128) ===
[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_bmm_strided_bf16_m4_64x64x64(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device bfloat* y [[buffer(2)]],
    constant laminar_dm::BmmStridedParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    laminar_dm::bmm_strided_m4_impl<64u, 64u, 64u>(x, w, y, p, tgid);
}

#endif
";

/// Emits the Apple10 Metal 4 & MSL 3.1+ prefill & long-context fast-path kernels for
/// compressed indexer group scoring, multi-group register-resident MoE routing, wide
/// INT4-G128 MoE CSR prefill, and 64x64x64 strided BF16 BMM.
pub(super) fn emit_metal4_prefill_indexer_fast_kernels(out: &mut String) {
    out.push_str(PREFILL_INDEXER_FAST_MSL);
}
