//! Apple Silicon Metal (MSL 3.1/4.0) lowering for [`crate::dsl::dflash_ir::DflashSpec`].

use std::fmt::Write as _;

use crate::dsl::{
    dflash_ir::{DflashOp, DflashSpec},
    spec::QuantEncoding,
    tile_ir::TileParam,
};

/// Emits shared self-contained Metal helper functions for `DflashDesc` kernels.
#[expect(
    clippy::too_many_lines,
    reason = "Emits self-contained MSL helper functions (atomic float add, bitonic sort, top-k/top-p finish)."
)]
pub fn emit_dflash_metal_prelude(out: &mut String) {
    out.push_str(
        r"
// --- Laminar Declarative DFlash-2 Metal Helpers ---
namespace laminar_dflash_metal {

inline void tg_atomic_add_f32(threadgroup atomic_uint* addr, float val) {
    uint expected = atomic_load_explicit(addr, memory_order_relaxed);
    while (true) {
        uint desired = as_type<uint>(as_type<float>(expected) + val);
        if (atomic_compare_exchange_weak_explicit(
                addr, &expected, desired, memory_order_relaxed, memory_order_relaxed)) {
            break;
        }
    }
}

inline void bitonic_sort_512(
    threadgroup float* s_cand_v,
    threadgroup uint* s_cand_id,
    uint tid
) {
    for (uint k_sz = 2u; k_sz <= 512u; k_sz <<= 1u) {
        for (uint j = k_sz >> 1u; j > 0u; j >>= 1u) {
            uint block_id = tid / j;
            uint in_block = tid % j;
            uint ix = block_id * (2u * j) + in_block;
            uint iy = ix + j;
            bool desc = ((ix & k_sz) == 0u);
            float vx = s_cand_v[ix], vy = s_cand_v[iy];
            uint idx = s_cand_id[ix], idy = s_cand_id[iy];
            bool x_gt_y = (vx > vy) || (vx == vy && idx < idy);
            if (desc ? !x_gt_y : x_gt_y) {
                s_cand_v[ix] = vy; s_cand_id[ix] = idy;
                s_cand_v[iy] = vx; s_cand_id[iy] = idx;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

inline void finish_from_smem_sorted(
    threadgroup const float* s_cand_v,
    threadgroup const uint* s_cand_id,
    threadgroup float* s_red_v,
    threadgroup const uint* s_d_ids,
    threadgroup const float* s_d_qs,
    device const uint* draft_toks,
    device uint* out_accept,
    device uint* out_corr,
    device uint* out_bonus,
    uint tid,
    uint e,
    uint n_slots,
    bool is_verify,
    uint kc,
    uint n_cand_sorted,
    uint k_cap,
    float g_max_v,
    float min_p,
    bool use_topp,
    float top_p,
    float u_acc,
    float u_samp
) {
    uint kk = min(n_cand_sorted, k_cap);
    if (tid < 256u) {
        float w = 0.0f;
        if (tid < kk) {
            float ex = exp(s_cand_v[tid] - g_max_v);
            w = (min_p > 0.0f && tid > 0u && ex < min_p) ? 0.0f : ex;
        }
        s_red_v[tid] = w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float sum_w = 0.0f;
        for (uint j = 0u; j < kk; ++j) sum_w += s_red_v[j];
        float inv_w = (sum_w > 0.0f) ? (1.0f / sum_w) : 0.0f;
        for (uint j = 0u; j < kk; ++j) s_red_v[j] *= inv_w;

        uint kept = kk;
        if (use_topp) {
            float cdf = 0.0f;
            uint cut = kk;
            for (uint j = 0u; j < kk; ++j) {
                cdf += s_red_v[j];
                if (cdf >= top_p) {
                    cut = j + 1u;
                    break;
                }
            }
            kept = max(1u, cut);
            float renorm = 0.0f;
            for (uint j = 0u; j < kept; ++j) renorm += s_red_v[j];
            float inv_r = (renorm > 0.0f) ? (1.0f / renorm) : 0.0f;
            for (uint j = 0u; j < kept; ++j) s_red_v[j] *= inv_r;
        }

        if (is_verify) {
            uint d_tok = draft_toks[e];
            float p_draft = 0.0f;
            for (uint j = 0u; j < kept; ++j) {
                if (s_cand_id[j] == d_tok) { p_draft = s_red_v[j]; break; }
            }
            float q_draft = 0.0f;
            for (uint c = 0u; c < kc; ++c) {
                if (s_d_ids[c] == d_tok) { q_draft = s_d_qs[c]; break; }
            }
            out_accept[e] = (q_draft > 0.0f && u_acc * q_draft <= p_draft) ? 1u : 0u;

            float res_sum = 0.0f;
            for (uint j = 0u; j < kept; ++j) {
                uint idj = s_cand_id[j];
                float qj = 0.0f;
                for (uint c = 0u; c < kc; ++c) {
                    if (s_d_ids[c] == idj) qj += s_d_qs[c];
                }
                float rv = max(0.0f, s_red_v[j] - qj);
                s_red_v[j] = rv;
                res_sum += rv;
            }
            uint corr = s_cand_id[0];
            if (res_sum > 1e-12f) {
                float target = u_samp * res_sum;
                float acc = 0.0f;
                corr = s_cand_id[kept - 1u];
                for (uint j = 0u; j < kept; ++j) {
                    acc += s_red_v[j];
                    if (target < acc) { corr = s_cand_id[j]; break; }
                }
            }
            out_corr[e] = corr;
        } else if (e == n_slots) {
            float acc = 0.0f;
            uint bonus = s_cand_id[kept - 1u];
            for (uint j = 0u; j < kept; ++j) {
                acc += s_red_v[j];
                if (u_samp < acc) { bonus = s_cand_id[j]; break; }
            }
            out_bonus[0] = bonus;
        }
    }
}

inline float sample_prob_of_v(
    float v,
    float min_p_thresh,
    bool use_topp,
    uint topp_min_bin,
    float g_max_v,
    float inv_sum
) {
    if (v < min_p_thresh) return 0.0f;
    if (use_topp && (laminar_metal::float_to_ordered_u32(v) >> 21u) < topp_min_bin) return 0.0f;
    return exp(v - g_max_v) * inv_sum;
}

} // namespace laminar_dflash_metal
",
    );
}

/// Emits a [`DflashSpec`] as a Metal compute kernel into `out`.
///
/// Returns the default threadgroup dispatch grid `[gx, gy, gz]`.
#[expect(
    clippy::too_many_lines,
    reason = "Emits exact Metal kernels for all 5 DFlash-2 draft/sampling ops."
)]
pub fn emit_dflash_desc_metal(out: &mut String, sym: &str, spec: &DflashSpec) -> [u32; 3] {
    let full_params = spec.full_cuda_params();
    let mut buffers: Vec<(&str, QuantEncoding, bool)> = Vec::new();
    let mut scalars: Vec<(&str, QuantEncoding)> = Vec::new();
    for p in &full_params {
        match p {
            TileParam::Buffer {
                name,
                encoding,
                read_only,
                ..
            } => buffers.push((name.as_str(), *encoding, *read_only)),
            TileParam::Scalar { name, encoding } => scalars.push((name.as_str(), *encoding)),
        }
    }

    let _ = writeln!(out, "\nstruct {sym}_params {{");
    for &(sname, enc) in &scalars {
        let mty = match enc {
            QuantEncoding::I32 => "int",
            QuantEncoding::U32 => "uint",
            QuantEncoding::F32 => "float",
            other => other.metal_storage_type(),
        };
        let _ = writeln!(out, "    {mty} {sname};");
    }
    let _ = writeln!(out, "}};\n");

    let mut sig_parts = Vec::with_capacity(buffers.len() + 5);
    for (idx, &(bname, enc, ro)) in buffers.iter().enumerate() {
        let const_q = if ro { "const " } else { "" };
        let mty = enc.metal_storage_type();
        sig_parts.push(format!("device {const_q}{mty}* {bname} [[buffer({idx})]]"));
    }
    let param_buf_idx = buffers.len();
    sig_parts.push(format!(
        "constant {sym}_params& p [[buffer({param_buf_idx})]]"
    ));
    sig_parts.push("uint3 tgid [[threadgroup_position_in_grid]]".to_owned());
    sig_parts.push("uint tid [[thread_index_in_threadgroup]]".to_owned());
    sig_parts.push("uint sg [[simdgroup_index_in_threadgroup]]".to_owned());
    sig_parts.push("uint lane [[thread_index_in_simdgroup]]".to_owned());
    let sig = sig_parts.join(",\n    ");

    match spec.op {
        DflashOp::ConvApply => {
            let _ = writeln!(
                out,
                "// Composable DFlash-2 IR (grouped 2-tap dynamic convolution)\n\
                 kernel void {sym}(\n\
                     {sig}\n\
                 ) {{\n\
                     uint c = tgid.x * 256u + tid;\n\
                     uint r = tgid.y;\n\
                     if (c >= p.hidden || r >= p.block_len) return;\n\
                     uint num_groups = p.hidden / p.group_size;\n\
                     uint g = c / p.group_size;\n\
                     uint b_base = (p.side * 2u) * p.hidden;\n\
                     uint d_base = (r * 4u + p.side * 2u) * num_groups;\n\
                     float c0 = float(base_k[b_base + c]) + float(delta[d_base + g]);\n\
                     float c1 = float(base_k[b_base + p.hidden + c]) + float(delta[d_base + num_groups + g]);\n\
                     float acc = c0 * float(x[ulong(r) * ulong(p.hidden) + ulong(c)]);\n\
                     if (r > 0u) {{\n\
                         acc = fma(c1, float(x[ulong(r - 1u) * ulong(p.hidden) + ulong(c)]), acc);\n\
                     }}\n\
                     y[ulong(r) * ulong(p.hidden) + ulong(c)] = bfloat(acc);\n\
                 }}"
            );
            [1, 1, 1]
        }
        DflashOp::TopkVocab => {
            let _ = writeln!(
                out,
                "// Composable DFlash-2 IR (1-pass per-thread top-4 -> 1024-candidate TG top-K vocab)\n\
                 kernel void {sym}(\n\
                     {sig}\n\
                 ) {{\n\
                     uint row = tgid.x;\n\
                     if (row >= p.n_rows) return;\n\
                     device const float* lr = logits + ulong(row) * ulong(p.vocab);\n\
                     float lv0 = -1e30f, lv1 = -1e30f, lv2 = -1e30f, lv3 = -1e30f;\n\
                     uint li0 = 0u, li1 = 0u, li2 = 0u, li3 = 0u;\n\
                     for (uint i = tid; i < p.vocab; i += 256u) {{\n\
                         float v = lr[i];\n\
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
                     threadgroup float c_val[1024];\n\
                     threadgroup uint c_id[1024];\n\
                     threadgroup float s_val[256];\n\
                     threadgroup uint s_id[256];\n\
                     threadgroup uint s_pos[256];\n\
                     c_val[tid * 4u + 0u] = lv0; c_id[tid * 4u + 0u] = li0;\n\
                     c_val[tid * 4u + 1u] = lv1; c_id[tid * 4u + 1u] = li1;\n\
                     c_val[tid * 4u + 2u] = lv2; c_id[tid * 4u + 2u] = li2;\n\
                     c_val[tid * 4u + 3u] = lv3; c_id[tid * 4u + 3u] = li3;\n\
                     threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                     for (uint step = 0u; step < p.k_top; ++step) {{\n\
                         float best_v = -1e30f;\n\
                         uint best_i = 0u;\n\
                         uint best_p = 0u;\n\
                         for (uint j = 0u; j < 4u; ++j) {{\n\
                             uint p_i = tid * 4u + j;\n\
                             float v = c_val[p_i];\n\
                             if (v > best_v) {{ best_v = v; best_i = c_id[p_i]; best_p = p_i; }}\n\
                         }}\n\
                         s_val[tid] = best_v;\n\
                         s_id[tid] = best_i;\n\
                         s_pos[tid] = best_p;\n\
                         threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                         for (uint stride = 128u; stride > 0u; stride >>= 1u) {{\n\
                             if (tid < stride) {{\n\
                                 if (s_val[tid + stride] > s_val[tid] || (s_val[tid + stride] == s_val[tid] && s_id[tid + stride] < s_id[tid])) {{\n\
                                     s_val[tid] = s_val[tid + stride];\n\
                                     s_id[tid] = s_id[tid + stride];\n\
                                     s_pos[tid] = s_pos[tid + stride];\n\
                                 }}\n\
                             }}\n\
                             threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                         }}\n\
                         if (tid == 0u) {{\n\
                             top_ids[row * p.k_top + step] = s_id[0];\n\
                             top_vals[row * p.k_top + step] = s_val[0];\n\
                             c_val[s_pos[0]] = -1e30f;\n\
                         }}\n\
                         threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                     }}\n\
                 }}"
            );
            [1, 1, 1]
        }
        DflashOp::SelectorScore => {
            let _ = writeln!(
                out,
                "// Composable DFlash-2 IR (bilinear candidate selector transition lattice scoring)\n\
                 kernel void {sym}(\n\
                     {sig}\n\
                 ) {{\n\
                     uint p_idx = tgid.x;\n\
                     uint e = tgid.y;\n\
                     if (e >= p.n_slots || p_idx >= p.top_k) return;\n\
                     if (e == 0u && p_idx > 0u) return;\n\
                     bool active = (tid < p.rank);\n\
                     uint pred_tok = (e == 0u) ? p.anchor_tok : cand_ids[(e - 1u) * p.top_k + p_idx];\n\
                     float ph = active\n\
                         ? (float(pred_cb[ulong(pred_tok) * ulong(p.rank) + tid])\n\
                            * float(h_proj[ulong(e) * ulong(p.rank) + tid]))\n\
                         : 0.0f;\n\
                     threadgroup float s_sg[8];\n\
                     for (uint c = 0u; c < p.top_k; ++c) {{\n\
                         uint succ_tok = cand_ids[e * p.top_k + c];\n\
                         float sv = active\n\
                             ? float(succ_cb[ulong(succ_tok) * ulong(p.rank) + tid])\n\
                             : 0.0f;\n\
                         float dot = simd_sum(ph * sv);\n\
                         if ((tid & 31u) == 0u) s_sg[tid >> 5u] = dot;\n\
                         threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                         if (tid == 0u) {{\n\
                             float tot = 0.0f;\n\
                             for (uint w = 0u; w < 8u; ++w) tot += s_sg[w];\n\
                             scores_out[(e * p.top_k + p_idx) * p.top_k + c] = unary_logits[e * p.top_k + c] + tot;\n\
                         }}\n\
                         threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                     }}\n\
                 }}"
            );
            [spec.max_top_k as u32, 1, 1]
        }
        DflashOp::PackTaps => {
            let n_taps = spec.num_taps;
            let _ = writeln!(
                out,
                "// Composable DFlash-2 IR (pack {n_taps} target hidden taps)\n\
                 kernel void {sym}(\n\
                     {sig}\n\
                 ) {{\n\
                     uint c = tgid.x * 256u + tid;\n\
                     uint r = tgid.y;\n\
                     if (c >= p.hidden || r >= p.n_toks) return;\n\
                     ulong src_off = ulong(r) * ulong(p.hidden) + ulong(c);\n\
                     ulong dst_base = ulong(r) * ulong({n_taps}u * p.hidden) + ulong(c);"
            );
            for i in 0..n_taps {
                let _ = writeln!(
                    out,
                    "    packed[dst_base + {i}ul * ulong(p.hidden)] = tap{i}[src_off];"
                );
            }
            out.push_str("}\n");
            [1, 1, 1]
        }
        DflashOp::SampleTopkpVerify => {
            let _ = writeln!(
                out,
                "// Composable DFlash-2 IR (GPU-side exact temperature/top-k/top-p/min-p coupled verify + sampling)\n\
                 kernel void {sym}(\n\
                     {sig}\n\
                 ) {{\n\
                     (void)sg; (void)lane;\n\
                     {METAL_SAMPLE_TOPKP_BODY}\n\
                 }}"
            );
            [1, 1, 1]
        }
    }
}

const METAL_SAMPLE_TOPKP_BODY: &str = r"    uint e = tgid.x;
    if (e >= p.blk_size) return;
    device const float* lr = logits + ulong(e) * ulong(p.vocab);

    threadgroup atomic_uint s_hist[2048];
    threadgroup atomic_uint s_bin_mass[2048];
    threadgroup float s_cand_v[512];
    threadgroup uint  s_cand_id[512];
    threadgroup float s_red_v[256];
    threadgroup uint  s_red_id[256];
    threadgroup uint  s_d_ids[32];
    threadgroup float s_d_qs[32];
    threadgroup atomic_uint s_meta[16];

    bool is_verify = (e < p.n_slots);
    uint kc = min(p.k_cand, 32u);
    if (is_verify && tid < kc) {
        s_d_ids[tid] = cand_ids[e * p.k_cand + tid];
        s_d_qs[tid]  = q_rows[e * p.k_cand + tid];
    }

    bool greedy = (p.temperature <= 0.0f);
    float inv_t = greedy ? 1.0f : (1.0f / max(p.temperature, 1e-6f));
    bool use_topk = (!greedy) && (p.top_k > 0u) && (p.top_k <= 256u);
    bool use_topp = (!greedy) && (p.top_p > 0.0f) && (p.top_p < 1.0f);
    bool need_hist = use_topk || use_topp;

    if (need_hist) {
        for (uint i = tid; i < 2048u; i += 256u) {
            atomic_store_explicit(&s_hist[i], 0u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float max_v = -1e38f;
    uint max_id = 0u;
    for (uint i = tid; i < p.vocab; i += 256u) {
        float raw = lr[i];
        float v = (!isnan(raw)) ? (raw * inv_t) : -1e38f;
        if (v > max_v || (v == max_v && i < max_id)) {
            max_v = v;
            max_id = i;
        }
        if (need_hist) {
            uint b = laminar_metal::float_to_ordered_u32(v) >> 21u;
            atomic_fetch_add_explicit(&s_hist[b], 1u, memory_order_relaxed);
        }
    }

    s_red_v[tid] = max_v;
    s_red_id[tid] = max_id;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            float ov = s_red_v[tid + stride];
            uint oi = s_red_id[tid + stride];
            if (ov > s_red_v[tid] || (ov == s_red_v[tid] && oi < s_red_id[tid])) {
                s_red_v[tid] = ov;
                s_red_id[tid] = oi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float g_max_v = s_red_v[0];
    uint g_argmax = s_red_id[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (greedy) {
        if (tid == 0u) {
            if (is_verify) {
                out_accept[e] = (g_argmax == draft_toks[e]) ? 1u : 0u;
                out_corr[e] = g_argmax;
            } else if (e == p.n_slots) {
                out_bonus[0] = g_argmax;
            }
        }
        return;
    }

    float u_acc  = rng_u[2u * e + 0u];
    float u_samp = rng_u[2u * e + 1u];

    if (use_topk) {
        if (tid == 0u) {
            uint cum = 0u;
            uint b1 = 0u;
            for (int b = 2047; b >= 0; --b) {
                uint c = atomic_load_explicit(&s_hist[b], memory_order_relaxed);
                if (cum + c >= p.top_k) {
                    b1 = uint(b);
                    break;
                }
                cum += c;
            }
            atomic_store_explicit(&s_meta[0], b1, memory_order_relaxed);
            atomic_store_explicit(&s_meta[1], cum, memory_order_relaxed);
            atomic_store_explicit(&s_meta[2], cum + atomic_load_explicit(&s_hist[b1], memory_order_relaxed), memory_order_relaxed);
            atomic_store_explicit(&s_meta[3], 0u, memory_order_relaxed);
            atomic_store_explicit(&s_meta[4], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint b1 = atomic_load_explicit(&s_meta[0], memory_order_relaxed);
        if (atomic_load_explicit(&s_meta[2], memory_order_relaxed) <= 512u) {
            for (uint i = tid; i < 512u; i += 256u) {
                s_cand_v[i] = -1e38f;
                s_cand_id[i] = 0xffffffffu;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = tid; i < p.vocab; i += 256u) {
                float raw = lr[i];
                float v = (!isnan(raw)) ? (raw * inv_t) : -1e38f;
                if ((laminar_metal::float_to_ordered_u32(v) >> 21u) >= b1) {
                    uint pos = atomic_fetch_add_explicit(&s_meta[3], 1u, memory_order_relaxed);
                    if (pos < 512u) {
                        s_cand_v[pos] = v;
                        s_cand_id[pos] = i;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            laminar_dflash_metal::bitonic_sort_512(s_cand_v, s_cand_id, tid);
            laminar_dflash_metal::finish_from_smem_sorted(
                s_cand_v, s_cand_id, s_red_v, s_d_ids, s_d_qs,
                draft_toks, out_accept, out_corr, out_bonus,
                tid, e, p.n_slots, is_verify, kc,
                min(atomic_load_explicit(&s_meta[3], memory_order_relaxed), 512u), p.top_k,
                g_max_v, p.min_p, use_topp, p.top_p, u_acc, u_samp
            );
            return;
        }

        for (uint i = tid; i < 2048u; i += 256u) {
            atomic_store_explicit(&s_hist[i], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < p.vocab; i += 256u) {
            float raw = lr[i];
            float v = (!isnan(raw)) ? (raw * inv_t) : -1e38f;
            uint key = laminar_metal::float_to_ordered_u32(v);
            if ((key >> 21u) == b1) {
                atomic_fetch_add_explicit(&s_hist[(key >> 10u) & 2047u], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint cum = atomic_load_explicit(&s_meta[1], memory_order_relaxed);
            uint b2 = 0u;
            for (int b = 2047; b >= 0; --b) {
                uint c = atomic_load_explicit(&s_hist[b], memory_order_relaxed);
                if (cum + c >= p.top_k) { b2 = uint(b); break; }
                cum += c;
            }
            atomic_store_explicit(&s_meta[5], (b1 << 11u) | b2, memory_order_relaxed);
            atomic_store_explicit(&s_meta[6], cum, memory_order_relaxed);
            atomic_store_explicit(&s_meta[7], cum + atomic_load_explicit(&s_hist[b2], memory_order_relaxed), memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint p2 = atomic_load_explicit(&s_meta[5], memory_order_relaxed);

        for (uint i = tid; i < 1024u; i += 256u) {
            atomic_store_explicit(&s_hist[i], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < p.vocab; i += 256u) {
            float raw = lr[i];
            float v = (!isnan(raw)) ? (raw * inv_t) : -1e38f;
            uint key = laminar_metal::float_to_ordered_u32(v);
            if ((key >> 10u) == p2) {
                atomic_fetch_add_explicit(&s_hist[key & 1023u], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint cum = atomic_load_explicit(&s_meta[6], memory_order_relaxed);
            uint b3 = 0u;
            for (int b = 1023; b >= 0; --b) {
                uint c = atomic_load_explicit(&s_hist[b], memory_order_relaxed);
                if (cum + c >= p.top_k) { b3 = uint(b); break; }
                cum += c;
            }
            atomic_store_explicit(&s_meta[8], (p2 << 10u) | b3, memory_order_relaxed);
            atomic_store_explicit(&s_meta[9], cum, memory_order_relaxed);
            atomic_store_explicit(&s_meta[3], 0u, memory_order_relaxed);
            atomic_store_explicit(&s_meta[4], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint kth_key = atomic_load_explicit(&s_meta[8], memory_order_relaxed);
        uint strict_above = atomic_load_explicit(&s_meta[9], memory_order_relaxed);
        uint tie_need = p.top_k - strict_above;
        for (uint i = tid; i < 512u; i += 256u) {
            s_cand_v[i] = -1e38f;
            s_cand_id[i] = 0xffffffffu;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < p.vocab; i += 256u) {
            float raw = lr[i];
            float v = (!isnan(raw)) ? (raw * inv_t) : -1e38f;
            uint key = laminar_metal::float_to_ordered_u32(v);
            if (key > kth_key) {
                uint pos = atomic_fetch_add_explicit(&s_meta[3], 1u, memory_order_relaxed);
                if (pos < 512u) {
                    s_cand_v[pos] = v;
                    s_cand_id[pos] = i;
                }
            } else if (key == kth_key) {
                uint tp = atomic_fetch_add_explicit(&s_meta[4], 1u, memory_order_relaxed);
                if (tp < tie_need && strict_above + tp < 512u) {
                    s_cand_v[strict_above + tp] = v;
                    s_cand_id[strict_above + tp] = i;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        laminar_dflash_metal::bitonic_sort_512(s_cand_v, s_cand_id, tid);
        laminar_dflash_metal::finish_from_smem_sorted(
            s_cand_v, s_cand_id, s_red_v, s_d_ids, s_d_qs,
            draft_toks, out_accept, out_corr, out_bonus,
            tid, e, p.n_slots, is_verify, kc,
            p.top_k, p.top_k,
            g_max_v, p.min_p, use_topp, p.top_p, u_acc, u_samp
        );
        return;
    }

    float min_p_thresh = (p.min_p > 0.0f) ? (g_max_v + log(p.min_p)) : -1e37f;
    if (use_topp) {
        for (uint i = tid; i < 2048u; i += 256u) {
            atomic_store_explicit(&s_bin_mass[i], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float local_sum = 0.0f;
    for (uint i = tid; i < p.vocab; i += 256u) {
        float raw = lr[i];
        float v = (!isnan(raw)) ? (raw * inv_t) : -1e38f;
        float w = (v >= min_p_thresh) ? exp(v - g_max_v) : 0.0f;
        local_sum += w;
        if (use_topp && w > 0.0f) {
            uint b = laminar_metal::float_to_ordered_u32(v) >> 21u;
            laminar_dflash_metal::tg_atomic_add_f32(&s_bin_mass[b], w);
        }
    }

    s_red_v[tid] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (tid < stride) s_red_v[tid] += s_red_v[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float total_exp = max(s_red_v[0], 1e-30f);

    uint topp_min_bin = 0u;
    if (use_topp) {
        if (tid == 0u) {
            float cum_m = 0.0f;
            uint cum_cnt = 0u;
            uint b_cut = 0u;
            float target_m = p.top_p * total_exp;
            for (int b = 2047; b >= 0; --b) {
                cum_m += as_type<float>(atomic_load_explicit(&s_bin_mass[b], memory_order_relaxed));
                cum_cnt += atomic_load_explicit(&s_hist[b], memory_order_relaxed);
                if (cum_m >= target_m) {
                    b_cut = uint(b);
                    break;
                }
            }
            atomic_store_explicit(&s_meta[0], b_cut, memory_order_relaxed);
            atomic_store_explicit(&s_meta[1], cum_cnt, memory_order_relaxed);
            atomic_store_explicit(&s_meta[2], as_type<uint>(cum_m), memory_order_relaxed);
            atomic_store_explicit(&s_meta[3], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        topp_min_bin = atomic_load_explicit(&s_meta[0], memory_order_relaxed);
        if (atomic_load_explicit(&s_meta[1], memory_order_relaxed) <= 512u) {
            for (uint i = tid; i < 512u; i += 256u) {
                s_cand_v[i] = -1e38f;
                s_cand_id[i] = 0xffffffffu;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = tid; i < p.vocab; i += 256u) {
                float raw = lr[i];
                float v = (!isnan(raw)) ? (raw * inv_t) : -1e38f;
                if (v >= min_p_thresh && (laminar_metal::float_to_ordered_u32(v) >> 21u) >= topp_min_bin) {
                    uint pos = atomic_fetch_add_explicit(&s_meta[3], 1u, memory_order_relaxed);
                    if (pos < 512u) {
                        s_cand_v[pos] = v;
                        s_cand_id[pos] = i;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            laminar_dflash_metal::bitonic_sort_512(s_cand_v, s_cand_id, tid);
            laminar_dflash_metal::finish_from_smem_sorted(
                s_cand_v, s_cand_id, s_red_v, s_d_ids, s_d_qs,
                draft_toks, out_accept, out_corr, out_bonus,
                tid, e, p.n_slots, is_verify, kc,
                min(atomic_load_explicit(&s_meta[3], memory_order_relaxed), 512u), 256u,
                g_max_v, p.min_p, use_topp, p.top_p, u_acc, u_samp
            );
            return;
        }
        total_exp = max(as_type<float>(atomic_load_explicit(&s_meta[2], memory_order_relaxed)), 1e-30f);
    }

    float inv_sum = 1.0f / total_exp;

    if (tid == 0u && is_verify) {
        uint d_tok = draft_toks[e];
        float vd_raw = lr[d_tok];
        float vd = (!isnan(vd_raw)) ? (vd_raw * inv_t) : -1e38f;
        float p_draft = laminar_dflash_metal::sample_prob_of_v(vd, min_p_thresh, use_topp, topp_min_bin, g_max_v, inv_sum);
        float q_draft = 0.0f;
        for (uint c = 0u; c < kc; ++c) {
            if (s_d_ids[c] == d_tok) { q_draft = s_d_qs[c]; break; }
        }
        out_accept[e] = (q_draft > 0.0f && u_acc * q_draft <= p_draft) ? 1u : 0u;

        float sub_mass = 0.0f;
        for (uint c = 0u; c < kc; ++c) {
            uint cid = s_d_ids[c];
            bool dup = false;
            for (uint q_i = 0u; q_i < c; ++q_i) {
                if (s_d_ids[q_i] == cid) { dup = true; break; }
            }
            if (!dup && cid < p.vocab) {
                float qc = 0.0f;
                for (uint q_i = c; q_i < kc; ++q_i) {
                    if (s_d_ids[q_i] == cid) qc += s_d_qs[q_i];
                }
                float vc_raw = lr[cid];
                float vc = (!isnan(vc_raw)) ? (vc_raw * inv_t) : -1e38f;
                float pc = laminar_dflash_metal::sample_prob_of_v(vc, min_p_thresh, use_topp, topp_min_bin, g_max_v, inv_sum);
                sub_mass += min(pc, qc);
            }
        }
        float res_sum = max(0.0f, 1.0f - sub_mass);
        atomic_store_explicit(&s_meta[10], as_type<uint>(res_sum), memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (is_verify) {
        float res_sum = as_type<float>(atomic_load_explicit(&s_meta[10], memory_order_relaxed));
        if (res_sum <= 1e-12f) {
            if (tid == 0u) out_corr[e] = g_argmax;
            return;
        }
    }

    uint chunk = (p.vocab + 255u) >> 8u;
    uint lo = tid * chunk;
    uint hi = min(p.vocab, lo + chunk);

    float chunk_mass = 0.0f;
    for (uint i = lo; i < hi; ++i) {
        float raw = lr[i];
        float v = (!isnan(raw)) ? (raw * inv_t) : -1e38f;
        chunk_mass += laminar_dflash_metal::sample_prob_of_v(v, min_p_thresh, use_topp, topp_min_bin, g_max_v, inv_sum);
    }
    if (is_verify) {
        for (uint c = 0u; c < kc; ++c) {
            uint cid = s_d_ids[c];
            if (cid >= lo && cid < hi) {
                bool dup = false;
                for (uint q_i = 0u; q_i < c; ++q_i) {
                    if (s_d_ids[q_i] == cid) { dup = true; break; }
                }
                if (!dup) {
                    float qc = 0.0f;
                    for (uint q_i = c; q_i < kc; ++q_i) {
                        if (s_d_ids[q_i] == cid) qc += s_d_qs[q_i];
                    }
                    float vc_raw = lr[cid];
                    float vc = (!isnan(vc_raw)) ? (vc_raw * inv_t) : -1e38f;
                    float pc = laminar_dflash_metal::sample_prob_of_v(vc, min_p_thresh, use_topp, topp_min_bin, g_max_v, inv_sum);
                    chunk_mass -= min(pc, qc);
                }
            }
        }
        chunk_mass = max(0.0f, chunk_mass);
    }

    s_red_v[tid] = chunk_mass;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float acc = 0.0f;
        for (uint i = 0u; i < 256u; ++i) {
            acc += s_red_v[i];
            s_red_v[i] = acc;
        }
        float target = u_samp * acc;
        uint chosen_chunk = 255u;
        for (uint i = 0u; i < 256u; ++i) {
            if (target < s_red_v[i]) {
                chosen_chunk = i;
                break;
            }
        }
        float prev_mass = (chosen_chunk > 0u) ? s_red_v[chosen_chunk - 1u] : 0.0f;
        atomic_store_explicit(&s_meta[11], chosen_chunk, memory_order_relaxed);
        atomic_store_explicit(&s_meta[12], as_type<uint>(max(0.0f, target - prev_mass)), memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == atomic_load_explicit(&s_meta[11], memory_order_relaxed)) {
        float local_target = as_type<float>(atomic_load_explicit(&s_meta[12], memory_order_relaxed));
        float acc = 0.0f;
        uint sampled = (hi > lo) ? (hi - 1u) : g_argmax;
        for (uint i = lo; i < hi; ++i) {
            float raw = lr[i];
            float v = (!isnan(raw)) ? (raw * inv_t) : -1e38f;
            float pi = laminar_dflash_metal::sample_prob_of_v(v, min_p_thresh, use_topp, topp_min_bin, g_max_v, inv_sum);
            if (is_verify && pi > 0.0f) {
                float qi = 0.0f;
                for (uint c = 0u; c < kc; ++c) {
                    if (s_d_ids[c] == i) qi += s_d_qs[c];
                }
                pi = max(0.0f, pi - qi);
            }
            acc += pi;
            if (local_target < acc) {
                sampled = i;
                break;
            }
        }
        if (is_verify) {
            out_corr[e] = sampled;
        } else if (e == p.n_slots) {
            out_bonus[0] = sampled;
        }
    }
";
