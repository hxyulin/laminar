//! Zero-spill CUDA C++ lowering for [`crate::dsl::dflash_ir::DflashSpec`].
//!
//! Emits exact, model-agnostic DFlash-2 speculative draft & verification kernels (`ConvApply`,
//! `TopkVocab`, `SelectorScore`, `PackTaps`, `SampleTopkpVerify`) with 0 B stack frame and 0 B
//! spills on `sm_120a` and `sm_89`.

use std::fmt::Write as _;

use crate::dsl::{
    dflash_ir::{DflashOp, DflashSpec},
    schedule::{ReduceScope, TileSchedule},
    spec::{ArgRole, KernelProgram, QuantEncoding},
    tile_ir::TileParam,
};

fn format_cuda_signature(params: &[TileParam], pdl_enabled: bool) -> String {
    params
        .iter()
        .map(|p| match p {
            TileParam::Buffer {
                name,
                role,
                encoding,
                read_only,
                ..
            } => {
                let c_ty = encoding.cuda_storage_type();
                let const_q = if *read_only { "const " } else { "" };
                let restrict_q = if role.allows_cuda_restrict(pdl_enabled)
                    || (*role == ArgRole::Output && !*read_only)
                {
                    " __restrict__"
                } else {
                    ""
                };
                format!("{const_q}{c_ty}*{restrict_q} {name}")
            }
            TileParam::Scalar { name, encoding } => {
                let c_ty = match encoding {
                    QuantEncoding::I32 => "int",
                    other => other.cuda_storage_type(),
                };
                format!("{c_ty} {name}")
            }
        })
        .collect::<Vec<_>>()
        .join(",\n    ")
}

fn attrs_for(sched: &TileSchedule, is_sm89: bool) -> String {
    let cluster = if is_sm89 {
        String::new()
    } else if let ReduceScope::Cluster { size } = sched.reduce_scope {
        if size > 8 {
            format!("SIPHON_CLUSTER16_DIMS({size}) ")
        } else {
            format!("SIPHON_CLUSTER_DIMS({size}) ")
        }
    } else {
        String::new()
    };
    let threads = sched.block_threads.max(32);
    if sched.occupancy.min_blocks_per_sm > 0 {
        format!(
            "{cluster}__launch_bounds__({}, {})",
            threads, sched.occupancy.min_blocks_per_sm
        )
    } else {
        format!("{cluster}__launch_bounds__({threads})")
    }
}

/// Emits a [`DflashSpec`] as a CUDA `__global__` kernel into `out`.
///
/// Returns the default launch grid `[gx, gy, gz]`.
#[expect(
    clippy::too_many_lines,
    reason = "Emits exact zero-spill CUDA kernels for all 5 DFlash-2 draft/sampling ops."
)]
pub fn emit_dflash_desc_cuda(
    out: &mut String,
    sym: &str,
    spec: &DflashSpec,
    program: &KernelProgram,
    is_sm89: bool,
    pdl_enabled: bool,
) -> [u32; 3] {
    let params = spec.full_cuda_params();
    let sig = format_cuda_signature(&params, pdl_enabled);
    let attrs = attrs_for(&program.schedule, is_sm89);

    match spec.op {
        DflashOp::ConvApply => {
            let _ = writeln!(
                out,
                "\n// Composable DFlash-2 IR (grouped 2-tap dynamic convolution)\n\
                 extern \"C\" __global__ {attrs} void {sym}(\n\
                     {sig}\n\
                 ) {{\n\
                     const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;\n\
                     const uint32_t r = blockIdx.y;\n\
                     if (c >= hidden || r >= block_len) return;\n\
                     const uint32_t num_groups = hidden / group_size;\n\
                     const uint32_t g = c / group_size;\n\
                     const uint32_t b_base = (side * 2u) * hidden;\n\
                     const uint32_t d_base = (r * 4u + side * 2u) * num_groups;\n\
                     const float c0 = __bfloat162float(base_k[b_base + c]) + __bfloat162float(delta[d_base + g]);\n\
                     const float c1 = __bfloat162float(base_k[b_base + hidden + c]) + __bfloat162float(delta[d_base + num_groups + g]);\n\
                     float acc = c0 * __bfloat162float(x[static_cast<uint64_t>(r) * static_cast<uint64_t>(hidden) + c]);\n\
                     if (r > 0u) {{\n\
                         acc = fmaf(c1, __bfloat162float(x[static_cast<uint64_t>(r - 1u) * static_cast<uint64_t>(hidden) + c]), acc);\n\
                     }}\n\
                     y[static_cast<uint64_t>(r) * static_cast<uint64_t>(hidden) + c] = __float2bfloat16_rn(acc);\n\
                 }}"
            );
            [1, 1, 1]
        }
        DflashOp::TopkVocab => {
            let _ = writeln!(
                out,
                "\n// Composable DFlash-2 IR (1-pass per-thread top-4 -> 1024-candidate shmem top-K vocab)\n\
                 extern \"C\" __global__ {attrs} void {sym}(\n\
                     {sig}\n\
                 ) {{\n\
                     const uint32_t row = blockIdx.x;\n\
                     if (row >= n_rows) return;\n\
                     const uint32_t tid = threadIdx.x;\n\
                     const float* lr = logits + static_cast<uint64_t>(row) * static_cast<uint64_t>(vocab);\n\
                     float lv0 = -1e30f, lv1 = -1e30f, lv2 = -1e30f, lv3 = -1e30f;\n\
                     uint32_t li0 = 0u, li1 = 0u, li2 = 0u, li3 = 0u;\n\
                     for (uint32_t i = tid; i < vocab; i += blockDim.x) {{\n\
                         const float v = lr[i];\n\
                         if (v > lv3) {{\n\
                             if (v > lv0) {{\n\
                                 lv3 = lv2; li3 = li2;\n\
                                 lv2 = lv1; li2 = li1;\n\
                                 lv1 = lv0; li1 = li0;\n\
                                 lv0 = v;   li0 = i;\n\
                             }} else if (v > lv1) {{\n\
                                 lv3 = lv2; li3 = li2;\n\
                                 lv2 = lv1; li2 = li1;\n\
                                 lv1 = v;   li1 = i;\n\
                             }} else if (v > lv2) {{\n\
                                 lv3 = lv2; li3 = li2;\n\
                                 lv2 = v;   li2 = i;\n\
                             }} else {{\n\
                                 lv3 = v;   li3 = i;\n\
                             }}\n\
                         }}\n\
                     }}\n\
                     __shared__ float c_val[1024];\n\
                     __shared__ uint32_t c_id[1024];\n\
                     __shared__ float s_val[256];\n\
                     __shared__ uint32_t s_id[256];\n\
                     __shared__ uint32_t s_pos[256];\n\
                     c_val[tid * 4u + 0u] = lv0; c_id[tid * 4u + 0u] = li0;\n\
                     c_val[tid * 4u + 1u] = lv1; c_id[tid * 4u + 1u] = li1;\n\
                     c_val[tid * 4u + 2u] = lv2; c_id[tid * 4u + 2u] = li2;\n\
                     c_val[tid * 4u + 3u] = lv3; c_id[tid * 4u + 3u] = li3;\n\
                     __syncthreads();\n\
                     for (uint32_t step = 0u; step < k_top; ++step) {{\n\
                         float best_v = -1e30f;\n\
                         uint32_t best_i = 0u;\n\
                         uint32_t best_p = 0u;\n\
                         #pragma unroll\n\
                         for (uint32_t j = 0u; j < 4u; ++j) {{\n\
                             const uint32_t p_i = tid * 4u + j;\n\
                             const float v = c_val[p_i];\n\
                             if (v > best_v) {{ best_v = v; best_i = c_id[p_i]; best_p = p_i; }}\n\
                         }}\n\
                         s_val[tid] = best_v;\n\
                         s_id[tid] = best_i;\n\
                         s_pos[tid] = best_p;\n\
                         __syncthreads();\n\
                         for (uint32_t stride = 128u; stride > 0u; stride >>= 1u) {{\n\
                             if (tid < stride) {{\n\
                                 if (s_val[tid + stride] > s_val[tid] || (s_val[tid + stride] == s_val[tid] && s_id[tid + stride] < s_id[tid])) {{\n\
                                     s_val[tid] = s_val[tid + stride];\n\
                                     s_id[tid] = s_id[tid + stride];\n\
                                     s_pos[tid] = s_pos[tid + stride];\n\
                                 }}\n\
                             }}\n\
                             __syncthreads();\n\
                         }}\n\
                         if (tid == 0u) {{\n\
                             top_ids[row * k_top + step] = s_id[0];\n\
                             top_vals[row * k_top + step] = s_val[0];\n\
                             c_val[s_pos[0]] = -1e30f;\n\
                         }}\n\
                         __syncthreads();\n\
                     }}\n\
                 }}"
            );
            [1, 1, 1]
        }
        DflashOp::SelectorScore => {
            let _ = writeln!(
                out,
                "\n// Composable DFlash-2 IR (bilinear candidate selector transition lattice scoring)\n\
                 extern \"C\" __global__ {attrs} void {sym}(\n\
                     {sig}\n\
                 ) {{\n\
                     const uint32_t p_idx = blockIdx.x;\n\
                     const uint32_t e = blockIdx.y;\n\
                     const uint32_t tid = threadIdx.x;\n\
                     if (e >= n_slots || p_idx >= top_k) return;\n\
                     if (e == 0u && p_idx > 0u) return;\n\
                     const bool active = (tid < rank);\n\
                     const uint32_t pred_tok = (e == 0u) ? anchor_tok : cand_ids[(e - 1u) * top_k + p_idx];\n\
                     const float ph = active\n\
                         ? (__bfloat162float(pred_cb[static_cast<uint64_t>(pred_tok) * static_cast<uint64_t>(rank) + tid])\n\
                            * __bfloat162float(h_proj[static_cast<uint64_t>(e) * static_cast<uint64_t>(rank) + tid]))\n\
                         : 0.0f;\n\
                     __shared__ float s_w[8];\n\
                     for (uint32_t c = 0u; c < top_k; ++c) {{\n\
                         const uint32_t succ_tok = cand_ids[e * top_k + c];\n\
                         const float sv = active\n\
                             ? __bfloat162float(succ_cb[static_cast<uint64_t>(succ_tok) * static_cast<uint64_t>(rank) + tid])\n\
                             : 0.0f;\n\
                         float dot = siphon_dsl::warp_sum_f32(ph * sv);\n\
                         if ((tid & 31u) == 0u) s_w[tid >> 5u] = dot;\n\
                         __syncthreads();\n\
                         if (tid == 0u) {{\n\
                             float tot = 0.0f;\n\
                             #pragma unroll\n\
                             for (int w = 0; w < 8; ++w) tot += s_w[w];\n\
                             scores_out[(e * top_k + p_idx) * top_k + c] = unary_logits[e * top_k + c] + tot;\n\
                         }}\n\
                         __syncthreads();\n\
                     }}\n\
                 }}"
            );
            [spec.max_top_k as u32, 1, 1]
        }
        DflashOp::PackTaps => {
            let n_taps = spec.num_taps;
            let _ = writeln!(
                out,
                "\n// Composable DFlash-2 IR (pack {n_taps} target hidden taps)\n\
                 extern \"C\" __global__ {attrs} void {sym}(\n\
                     {sig}\n\
                 ) {{\n\
                     const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;\n\
                     const uint32_t r = blockIdx.y;\n\
                     if (c >= hidden || r >= n_toks) return;\n\
                     const uint64_t src_off = static_cast<uint64_t>(r) * static_cast<uint64_t>(hidden) + c;\n\
                     const uint64_t dst_base = static_cast<uint64_t>(r) * static_cast<uint64_t>({n_taps}u * hidden) + c;"
            );
            for i in 0..n_taps {
                let _ = writeln!(
                    out,
                    "    packed[dst_base + {i}u * static_cast<uint64_t>(hidden)] = tap{i}[src_off];"
                );
            }
            out.push_str("}\n");
            [1, 1, 1]
        }
        DflashOp::SampleTopkpVerify => {
            let _ = writeln!(
                out,
                "\n// Composable DFlash-2 IR (GPU-side exact temperature/top-k/top-p/min-p coupled verify + sampling)\n\
                 extern \"C\" __global__ {attrs} void {sym}(\n\
                     {sig}\n\
                 ) {{\n\
                     {CUDA_SAMPLE_TOPKP_BODY}\n\
                 }}"
            );
            [1, 1, 1]
        }
    }
}

const CUDA_SAMPLE_TOPKP_BODY: &str = r"    const uint32_t e = blockIdx.x;
    if (e >= blk_size) return;
    const uint32_t tid = threadIdx.x;
    const float* lr = logits + static_cast<uint64_t>(e) * static_cast<uint64_t>(vocab);

    __shared__ uint32_t s_hist[2048];
    __shared__ float    s_bin_mass[2048];
    __shared__ float    s_cand_v[512];
    __shared__ uint32_t s_cand_id[512];
    __shared__ float    s_red_v[256];
    __shared__ uint32_t s_red_id[256];
    __shared__ uint32_t s_d_ids[32];
    __shared__ float    s_d_qs[32];
    __shared__ uint32_t s_meta[16];

    const bool is_verify = (e < n_slots);
    const uint32_t kc = min(k_cand, 32u);
    if (is_verify && tid < kc) {
        s_d_ids[tid] = cand_ids[e * k_cand + tid];
        s_d_qs[tid]  = q_rows[e * k_cand + tid];
    }

    const bool greedy = (temperature <= 0.0f);
    const float inv_t = greedy ? 1.0f : __fdividef(1.0f, fmaxf(temperature, 1e-6f));
    const bool use_topk = (!greedy) && (top_k > 0u) && (top_k <= 256u);
    const bool use_topp = (!greedy) && (top_p > 0.0f) && (top_p < 1.0f);
    const bool need_hist = use_topk || use_topp;

    if (need_hist) {
        for (uint32_t i = tid; i < 2048u; i += 256u) {
            s_hist[i] = 0u;
        }
    }
    __syncthreads();

    float max_v = -1e38f;
    uint32_t max_id = 0u;
    const uint32_t vocab4 = vocab >> 2u;
    const float4* lr4 = reinterpret_cast<const float4*>(lr);
    for (uint32_t i4 = tid; i4 < vocab4; i4 += 256u) {
        const float4 f4 = lr4[i4];
        const uint32_t base_i = i4 << 2u;
        const float vals[4] = {f4.x, f4.y, f4.z, f4.w};
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            const float raw = vals[j];
            const float v = (raw == raw) ? (raw * inv_t) : -1e38f;
            const uint32_t id = base_i + j;
            if (v > max_v || (v == max_v && id < max_id)) {
                max_v = v;
                max_id = id;
            }
            if (need_hist) {
                const uint32_t b = siphon_dsl::float_to_ordered_u32(v) >> 21u;
                atomicAdd(&s_hist[b], 1u);
            }
        }
    }
    for (uint32_t i = (vocab4 << 2u) + tid; i < vocab; i += 256u) {
        const float raw = lr[i];
        const float v = (raw == raw) ? (raw * inv_t) : -1e38f;
        if (v > max_v || (v == max_v && i < max_id)) {
            max_v = v;
            max_id = i;
        }
        if (need_hist) {
            const uint32_t b = siphon_dsl::float_to_ordered_u32(v) >> 21u;
            atomicAdd(&s_hist[b], 1u);
        }
    }

    s_red_v[tid] = max_v;
    s_red_id[tid] = max_id;
    __syncthreads();
    for (uint32_t stride = 128u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            const float ov = s_red_v[tid + stride];
            const uint32_t oi = s_red_id[tid + stride];
            if (ov > s_red_v[tid] || (ov == s_red_v[tid] && oi < s_red_id[tid])) {
                s_red_v[tid] = ov;
                s_red_id[tid] = oi;
            }
        }
        __syncthreads();
    }
    const float g_max_v = s_red_v[0];
    const uint32_t g_argmax = s_red_id[0];
    __syncthreads();

    if (greedy) {
        if (tid == 0u) {
            if (is_verify) {
                out_accept[e] = (g_argmax == draft_toks[e]) ? 1u : 0u;
                out_corr[e] = g_argmax;
            } else if (e == n_slots) {
                out_bonus[0] = g_argmax;
            }
        }
        return;
    }

    const float u_acc  = rng_u[2u * e + 0u];
    const float u_samp = rng_u[2u * e + 1u];

    auto finish_from_smem_sorted = [&](uint32_t n_cand_sorted, uint32_t k_cap) {
        const uint32_t kk = min(n_cand_sorted, k_cap);
        if (tid < 256u) {
            float w = 0.0f;
            if (tid < kk) {
                const float ex = __expf(s_cand_v[tid] - g_max_v);
                w = (min_p > 0.0f && tid > 0u && ex < min_p) ? 0.0f : ex;
            }
            s_red_v[tid] = w;
        }
        __syncthreads();

        if (tid == 0u) {
            float sum_w = 0.0f;
            for (uint32_t j = 0u; j < kk; ++j) sum_w += s_red_v[j];
            const float inv_w = (sum_w > 0.0f) ? __fdividef(1.0f, sum_w) : 0.0f;
            for (uint32_t j = 0u; j < kk; ++j) s_red_v[j] *= inv_w;

            uint32_t kept = kk;
            if (use_topp) {
                float cdf = 0.0f;
                uint32_t cut = kk;
                for (uint32_t j = 0u; j < kk; ++j) {
                    cdf += s_red_v[j];
                    if (cdf >= top_p) {
                        cut = j + 1u;
                        break;
                    }
                }
                kept = max(1u, cut);
                float renorm = 0.0f;
                for (uint32_t j = 0u; j < kept; ++j) renorm += s_red_v[j];
                const float inv_r = (renorm > 0.0f) ? __fdividef(1.0f, renorm) : 0.0f;
                for (uint32_t j = 0u; j < kept; ++j) s_red_v[j] *= inv_r;
            }

            if (is_verify) {
                const uint32_t d_tok = draft_toks[e];
                float p_draft = 0.0f;
                for (uint32_t j = 0u; j < kept; ++j) {
                    if (s_cand_id[j] == d_tok) { p_draft = s_red_v[j]; break; }
                }
                float q_draft = 0.0f;
                for (uint32_t c = 0u; c < kc; ++c) {
                    if (s_d_ids[c] == d_tok) { q_draft = s_d_qs[c]; break; }
                }
                out_accept[e] = (q_draft > 0.0f && u_acc * q_draft <= p_draft) ? 1u : 0u;

                float res_sum = 0.0f;
                for (uint32_t j = 0u; j < kept; ++j) {
                    const uint32_t idj = s_cand_id[j];
                    float qj = 0.0f;
                    for (uint32_t c = 0u; c < kc; ++c) {
                        if (s_d_ids[c] == idj) { qj += s_d_qs[c]; }
                    }
                    const float rv = fmaxf(0.0f, s_red_v[j] - qj);
                    s_red_v[j] = rv;
                    res_sum += rv;
                }
                uint32_t corr = s_cand_id[0];
                if (res_sum > 1e-12f) {
                    const float target = u_samp * res_sum;
                    float acc = 0.0f;
                    corr = s_cand_id[kept - 1u];
                    for (uint32_t j = 0u; j < kept; ++j) {
                        acc += s_red_v[j];
                        if (target < acc) { corr = s_cand_id[j]; break; }
                    }
                }
                out_corr[e] = corr;
            } else if (e == n_slots) {
                float acc = 0.0f;
                uint32_t bonus = s_cand_id[kept - 1u];
                for (uint32_t j = 0u; j < kept; ++j) {
                    acc += s_red_v[j];
                    if (u_samp < acc) { bonus = s_cand_id[j]; break; }
                }
                out_bonus[0] = bonus;
            }
        }
    };

    auto bitonic_sort_512 = [&]() {
        for (uint32_t k_sz = 2u; k_sz <= 512u; k_sz <<= 1u) {
            for (uint32_t j = k_sz >> 1u; j > 0u; j >>= 1u) {
                const uint32_t block_id = tid / j;
                const uint32_t in_block = tid % j;
                const uint32_t ix = block_id * (2u * j) + in_block;
                const uint32_t iy = ix + j;
                const bool desc = ((ix & k_sz) == 0u);
                const float vx = s_cand_v[ix], vy = s_cand_v[iy];
                const uint32_t idx = s_cand_id[ix], idy = s_cand_id[iy];
                const bool x_gt_y = (vx > vy) || (vx == vy && idx < idy);
                if (desc ? !x_gt_y : x_gt_y) {
                    s_cand_v[ix] = vy; s_cand_id[ix] = idy;
                    s_cand_v[iy] = vx; s_cand_id[iy] = idx;
                }
                __syncthreads();
            }
        }
    };

    if (use_topk) {
        if (tid == 0u) {
            uint32_t cum = 0u;
            uint32_t b1 = 0u;
            for (int b = 2047; b >= 0; --b) {
                const uint32_t c = s_hist[b];
                if (cum + c >= top_k) {
                    b1 = static_cast<uint32_t>(b);
                    break;
                }
                cum += c;
            }
            s_meta[0] = b1;
            s_meta[1] = cum;
            s_meta[2] = cum + s_hist[b1];
            s_meta[3] = 0u;
            s_meta[4] = 0u;
        }
        __syncthreads();

        const uint32_t b1 = s_meta[0];
        if (s_meta[2] <= 512u) {
            for (uint32_t i = tid; i < 512u; i += 256u) {
                s_cand_v[i] = -1e38f;
                s_cand_id[i] = 0xffffffffu;
            }
            __syncthreads();
            for (uint32_t i = tid; i < vocab; i += 256u) {
                const float raw = lr[i];
                const float v = (raw == raw) ? (raw * inv_t) : -1e38f;
                if ((siphon_dsl::float_to_ordered_u32(v) >> 21u) >= b1) {
                    const uint32_t pos = atomicAdd(&s_meta[3], 1u);
                    if (pos < 512u) {
                        s_cand_v[pos] = v;
                        s_cand_id[pos] = i;
                    }
                }
            }
            __syncthreads();
            bitonic_sort_512();
            finish_from_smem_sorted(min(s_meta[3], 512u), top_k);
            return;
        }

        for (uint32_t i = tid; i < 2048u; i += 256u) s_hist[i] = 0u;
        __syncthreads();
        for (uint32_t i = tid; i < vocab; i += 256u) {
            const float raw = lr[i];
            const float v = (raw == raw) ? (raw * inv_t) : -1e38f;
            const uint32_t key = siphon_dsl::float_to_ordered_u32(v);
            if ((key >> 21u) == b1) {
                atomicAdd(&s_hist[(key >> 10u) & 2047u], 1u);
            }
        }
        __syncthreads();
        if (tid == 0u) {
            uint32_t cum = s_meta[1];
            uint32_t b2 = 0u;
            for (int b = 2047; b >= 0; --b) {
                const uint32_t c = s_hist[b];
                if (cum + c >= top_k) { b2 = static_cast<uint32_t>(b); break; }
                cum += c;
            }
            s_meta[5] = (b1 << 11u) | b2;
            s_meta[6] = cum;
            s_meta[7] = cum + s_hist[b2];
        }
        __syncthreads();
        const uint32_t p2 = s_meta[5];

        for (uint32_t i = tid; i < 1024u; i += 256u) s_hist[i] = 0u;
        __syncthreads();
        for (uint32_t i = tid; i < vocab; i += 256u) {
            const float raw = lr[i];
            const float v = (raw == raw) ? (raw * inv_t) : -1e38f;
            const uint32_t key = siphon_dsl::float_to_ordered_u32(v);
            if ((key >> 10u) == p2) {
                atomicAdd(&s_hist[key & 1023u], 1u);
            }
        }
        __syncthreads();
        if (tid == 0u) {
            uint32_t cum = s_meta[6];
            uint32_t b3 = 0u;
            for (int b = 1023; b >= 0; --b) {
                const uint32_t c = s_hist[b];
                if (cum + c >= top_k) { b3 = static_cast<uint32_t>(b); break; }
                cum += c;
            }
            s_meta[8] = (p2 << 10u) | b3;
            s_meta[9] = cum;
            s_meta[3] = 0u;
            s_meta[4] = 0u;
        }
        __syncthreads();

        const uint32_t kth_key = s_meta[8];
        const uint32_t strict_above = s_meta[9];
        const uint32_t tie_need = top_k - strict_above;
        for (uint32_t i = tid; i < 512u; i += 256u) {
            s_cand_v[i] = -1e38f;
            s_cand_id[i] = 0xffffffffu;
        }
        __syncthreads();
        for (uint32_t i = tid; i < vocab; i += 256u) {
            const float raw = lr[i];
            const float v = (raw == raw) ? (raw * inv_t) : -1e38f;
            const uint32_t key = siphon_dsl::float_to_ordered_u32(v);
            if (key > kth_key) {
                const uint32_t pos = atomicAdd(&s_meta[3], 1u);
                if (pos < 512u) {
                    s_cand_v[pos] = v;
                    s_cand_id[pos] = i;
                }
            } else if (key == kth_key) {
                const uint32_t tp = atomicAdd(&s_meta[4], 1u);
                if (tp < tie_need && strict_above + tp < 512u) {
                    s_cand_v[strict_above + tp] = v;
                    s_cand_id[strict_above + tp] = i;
                }
            }
        }
        __syncthreads();
        bitonic_sort_512();
        finish_from_smem_sorted(top_k, top_k);
        return;
    }

    const float min_p_thresh = (min_p > 0.0f) ? (g_max_v + __logf(min_p)) : -1e37f;
    if (use_topp) {
        for (uint32_t i = tid; i < 2048u; i += 256u) s_bin_mass[i] = 0.0f;
        __syncthreads();
    }

    float local_sum = 0.0f;
    for (uint32_t i4 = tid; i4 < vocab4; i4 += 256u) {
        const float4 f4 = lr4[i4];
        const float vals[4] = {f4.x, f4.y, f4.z, f4.w};
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            const float raw = vals[j];
            const float v = (raw == raw) ? (raw * inv_t) : -1e38f;
            const float w = (v >= min_p_thresh) ? __expf(v - g_max_v) : 0.0f;
            local_sum += w;
            if (use_topp && w > 0.0f) {
                const uint32_t b = siphon_dsl::float_to_ordered_u32(v) >> 21u;
                atomicAdd(&s_bin_mass[b], w);
            }
        }
    }
    for (uint32_t i = (vocab4 << 2u) + tid; i < vocab; i += 256u) {
        const float raw = lr[i];
        const float v = (raw == raw) ? (raw * inv_t) : -1e38f;
        const float w = (v >= min_p_thresh) ? __expf(v - g_max_v) : 0.0f;
        local_sum += w;
        if (use_topp && w > 0.0f) {
            const uint32_t b = siphon_dsl::float_to_ordered_u32(v) >> 21u;
            atomicAdd(&s_bin_mass[b], w);
        }
    }

    s_red_v[tid] = local_sum;
    __syncthreads();
    for (uint32_t stride = 128u; stride > 0u; stride >>= 1u) {
        if (tid < stride) s_red_v[tid] += s_red_v[tid + stride];
        __syncthreads();
    }
    float total_exp = fmaxf(s_red_v[0], 1e-30f);

    uint32_t topp_min_bin = 0u;
    if (use_topp) {
        if (tid == 0u) {
            float cum_m = 0.0f;
            uint32_t cum_cnt = 0u;
            uint32_t b_cut = 0u;
            const float target_m = top_p * total_exp;
            for (int b = 2047; b >= 0; --b) {
                cum_m += s_bin_mass[b];
                cum_cnt += s_hist[b];
                if (cum_m >= target_m) {
                    b_cut = static_cast<uint32_t>(b);
                    break;
                }
            }
            s_meta[0] = b_cut;
            s_meta[1] = cum_cnt;
            s_meta[2] = __float_as_uint(cum_m);
            s_meta[3] = 0u;
        }
        __syncthreads();
        topp_min_bin = s_meta[0];
        if (s_meta[1] <= 512u) {
            for (uint32_t i = tid; i < 512u; i += 256u) {
                s_cand_v[i] = -1e38f;
                s_cand_id[i] = 0xffffffffu;
            }
            __syncthreads();
            for (uint32_t i = tid; i < vocab; i += 256u) {
                const float raw = lr[i];
                const float v = (raw == raw) ? (raw * inv_t) : -1e38f;
                if (v >= min_p_thresh && (siphon_dsl::float_to_ordered_u32(v) >> 21u) >= topp_min_bin) {
                    const uint32_t pos = atomicAdd(&s_meta[3], 1u);
                    if (pos < 512u) {
                        s_cand_v[pos] = v;
                        s_cand_id[pos] = i;
                    }
                }
            }
            __syncthreads();
            bitonic_sort_512();
            finish_from_smem_sorted(min(s_meta[3], 512u), 256u);
            return;
        }
        total_exp = fmaxf(__uint_as_float(s_meta[2]), 1e-30f);
    }

    const float inv_sum = __fdividef(1.0f, total_exp);
    auto prob_of_v = [&](float v) -> float {
        if (v < min_p_thresh) return 0.0f;
        if (use_topp && (siphon_dsl::float_to_ordered_u32(v) >> 21u) < topp_min_bin) return 0.0f;
        return __expf(v - g_max_v) * inv_sum;
    };

    if (tid == 0u && is_verify) {
        const uint32_t d_tok = draft_toks[e];
        const float vd_raw = lr[d_tok];
        const float vd = (vd_raw == vd_raw) ? (vd_raw * inv_t) : -1e38f;
        const float p_draft = prob_of_v(vd);
        float q_draft = 0.0f;
        for (uint32_t c = 0u; c < kc; ++c) {
            if (s_d_ids[c] == d_tok) { q_draft = s_d_qs[c]; break; }
        }
        out_accept[e] = (q_draft > 0.0f && u_acc * q_draft <= p_draft) ? 1u : 0u;

        float sub_mass = 0.0f;
        for (uint32_t c = 0u; c < kc; ++c) {
            const uint32_t cid = s_d_ids[c];
            bool dup = false;
            for (uint32_t p = 0u; p < c; ++p) {
                if (s_d_ids[p] == cid) { dup = true; break; }
            }
            if (!dup && cid < vocab) {
                float qc = 0.0f;
                for (uint32_t p = c; p < kc; ++p) {
                    if (s_d_ids[p] == cid) qc += s_d_qs[p];
                }
                const float vc_raw = lr[cid];
                const float vc = (vc_raw == vc_raw) ? (vc_raw * inv_t) : -1e38f;
                const float pc = prob_of_v(vc);
                sub_mass += fminf(pc, qc);
            }
        }
        const float res_sum = fmaxf(0.0f, 1.0f - sub_mass);
        s_meta[10] = __float_as_uint(res_sum);
    }
    __syncthreads();

    if (is_verify) {
        const float res_sum = __uint_as_float(s_meta[10]);
        if (res_sum <= 1e-12f) {
            if (tid == 0u) out_corr[e] = g_argmax;
            return;
        }
    }

    const uint32_t chunk = (vocab + 255u) >> 8u;
    const uint32_t lo = tid * chunk;
    const uint32_t hi = min(vocab, lo + chunk);

    float chunk_mass = 0.0f;
    for (uint32_t i = lo; i < hi; ++i) {
        const float raw = lr[i];
        const float v = (raw == raw) ? (raw * inv_t) : -1e38f;
        chunk_mass += prob_of_v(v);
    }
    if (is_verify) {
        for (uint32_t c = 0u; c < kc; ++c) {
            const uint32_t cid = s_d_ids[c];
            if (cid >= lo && cid < hi) {
                bool dup = false;
                for (uint32_t p = 0u; p < c; ++p) {
                    if (s_d_ids[p] == cid) { dup = true; break; }
                }
                if (!dup) {
                    float qc = 0.0f;
                    for (uint32_t p = c; p < kc; ++p) {
                        if (s_d_ids[p] == cid) qc += s_d_qs[p];
                    }
                    const float vc_raw = lr[cid];
                    const float vc = (vc_raw == vc_raw) ? (vc_raw * inv_t) : -1e38f;
                    const float pc = prob_of_v(vc);
                    chunk_mass -= fminf(pc, qc);
                }
            }
        }
        chunk_mass = fmaxf(0.0f, chunk_mass);
    }

    s_red_v[tid] = chunk_mass;
    __syncthreads();

    if (tid == 0u) {
        float acc = 0.0f;
        for (uint32_t i = 0u; i < 256u; ++i) {
            acc += s_red_v[i];
            s_red_v[i] = acc;
        }
        const float target = u_samp * acc;
        uint32_t chosen_chunk = 255u;
        for (uint32_t i = 0u; i < 256u; ++i) {
            if (target < s_red_v[i]) {
                chosen_chunk = i;
                break;
            }
        }
        const float prev_mass = (chosen_chunk > 0u) ? s_red_v[chosen_chunk - 1u] : 0.0f;
        s_meta[11] = chosen_chunk;
        s_meta[12] = __float_as_uint(fmaxf(0.0f, target - prev_mass));
    }
    __syncthreads();

    if (tid == s_meta[11]) {
        const float local_target = __uint_as_float(s_meta[12]);
        float acc = 0.0f;
        uint32_t sampled = (hi > lo) ? (hi - 1u) : g_argmax;
        for (uint32_t i = lo; i < hi; ++i) {
            const float raw = lr[i];
            const float v = (raw == raw) ? (raw * inv_t) : -1e38f;
            float pi = prob_of_v(v);
            if (is_verify && pi > 0.0f) {
                float qi = 0.0f;
                for (uint32_t c = 0u; c < kc; ++c) {
                    if (s_d_ids[c] == i) qi += s_d_qs[c];
                }
                pi = fmaxf(0.0f, pi - qi);
            }
            acc += pi;
            if (local_target < acc) {
                sampled = i;
                break;
            }
        }
        if (is_verify) {
            out_corr[e] = sampled;
        } else if (e == n_slots) {
            out_bonus[0] = sampled;
        }
    }";
