//! Decode/prefill GQA and MLA attention Vulkan GLSL codegen.

use std::fmt::Write as _;

use crate::dsl::{
    epilogue::EpilogueContext, epilogue::EpilogueRequirements, epilogue::emit_vulkan_epilogue,
    spec::KernelProgram, spec::QuantEncoding,
};

use super::{emit_common_preamble, emit_quant_helpers, glsl_out_elem};

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Passes unpacked KernelBody::AttentionDecode fields directly for GLSL codegen."
)]
pub(super) fn emit_attention_decode(
    out: &mut String,
    head_dim: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    kv_enc: QuantEncoding,
    split_kv: usize,
    sliding_window: Option<usize>,
    sink_tokens: usize,
    logit_softcap: Option<f32>,
    gqa_group_shared: bool,
    output_gate: bool,
    paged_block_size: Option<usize>,
    program: &KernelProgram,
    req: EpilogueRequirements,
) -> [u32; 3] {
    emit_common_preamble(out, program, &[]);
    let is_fp8 = matches!(kv_enc, QuantEncoding::Fp8E4m3 | QuantEncoding::Mxfp8);
    let is_int8 = kv_enc == QuantEncoding::Int8;
    let is_byte_kv = is_fp8 || is_int8;
    let kv_decode_fn = if is_int8 {
        "decode_i8x4"
    } else {
        "decode_e4m3x4"
    };
    let kv_ty = if is_byte_kv { "uint" } else { "float" };
    let threads = program.schedule.block_threads;
    let threads_usize = threads as usize;
    let max_warps = (threads_usize / 32).max(1);
    let gqa_ratio = (num_q_heads / num_kv_heads.max(1)).max(1);
    let elems_per_lane = head_dim / 32;
    let vec4_per_lane = elems_per_lane / 4;
    let fast_vec = head_dim.is_multiple_of(128)
        && matches!(elems_per_lane, 4 | 8 | 16)
        && threads_usize >= 32
        && threads_usize.is_multiple_of(32)
        && (!gqa_group_shared || gqa_ratio * elems_per_lane <= 64);

    let _ = writeln!(
        out,
        "layout(std430, binding = 0) readonly buffer InQ {{ float q[]; }};\n\
         layout(std430, binding = 1) readonly buffer KCache {{ {kv_ty} k_cache[]; }};\n\
         layout(std430, binding = 2) readonly buffer VCache {{ {kv_ty} v_cache[]; }};\n\
         layout(std430, binding = 3) readonly buffer KvScales {{ float kv_scales[]; }};\n\
         layout(std430, binding = 4) writeonly buffer OutPartial {{ float out_partial[]; }};\n\
         layout(std430, binding = 5) writeonly buffer LsePartial {{ float lse_partial[]; }};"
    );
    let mut next_binding = 6usize;
    if output_gate {
        let _ = writeln!(
            out,
            "layout(std430, binding = {next_binding}) readonly buffer InGate {{ float gate_in[]; }};"
        );
        next_binding += 1;
    }
    if paged_block_size.is_some() {
        let _ = writeln!(
            out,
            "layout(std430, binding = {next_binding}) readonly buffer BlockTable {{ int block_table[]; }};"
        );
    }
    let _ = writeln!(
        out,
        "layout(push_constant) uniform Params {{ uint seq_len; float inv_sqrt_d; }} pc;"
    );
    if fast_vec {
        let o_smem_len = max_warps * head_dim;
        if gqa_group_shared {
            let q_smem_len = gqa_ratio * head_dim;
            let _ = writeln!(out, "shared float q_smem[{q_smem_len}];");
        }
        let _ = writeln!(
            out,
            "shared float o_smem[{o_smem_len}];\n\
             shared float m_smem[{max_warps}];\n\
             shared float l_smem[{max_warps}];\n"
        );
    } else if gqa_group_shared {
        let q_smem_len = gqa_ratio * head_dim;
        let _ = writeln!(
            out,
            "shared float q_smem[{q_smem_len}];\n\
             shared float o_smem[{q_smem_len}];\n\
             shared float k_smem[{head_dim}];\n\
             shared float v_smem[{head_dim}];\n\
             shared float m_smem[{gqa_ratio}];\n\
             shared float l_smem[{gqa_ratio}];\n"
        );
    } else {
        let _ = writeln!(
            out,
            "shared float q_smem[{head_dim}];\n\
             shared float o_smem[{head_dim}];\n"
        );
    }
    emit_quant_helpers(out);

    let k_read = if is_fp8 {
        "e4m3_to_f32((k_cache[(kv_base + d) >> 2u] >> (((kv_base + d) & 3u) * 8u)) & 255u)"
    } else if is_int8 {
        "float(bitfieldExtract(int(k_cache[(kv_base + d) >> 2u]), int(((kv_base + d) & 3u) * 8u), 8))"
    } else {
        "k_cache[kv_base + d]"
    };
    let v_read = if is_fp8 {
        "e4m3_to_f32((v_cache[(kv_base + d) >> 2u] >> (((kv_base + d) & 3u) * 8u)) & 255u)"
    } else if is_int8 {
        "float(bitfieldExtract(int(v_cache[(kv_base + d) >> 2u]), int(((kv_base + d) & 3u) * 8u), 8))"
    } else {
        "v_cache[kv_base + d]"
    };

    let _ = writeln!(
        out,
        "void main() {{\n\
             const uint kHeadDim = {head_dim}u;\n\
             const uint kNumQHeads = {num_q_heads}u;\n\
             const uint kNumKvHeads = {num_kv_heads}u;\n\
             const uint kGqaRatio = {gqa_ratio}u;\n\
             const uint kSplitKv = {split_kv}u;\n\
             uint num_splits = (gl_NumWorkGroups.z > 0u) ? gl_NumWorkGroups.z : kSplitKv;\n\
             uint split_id = gl_WorkGroupID.z;\n\
             uint tid = gl_LocalInvocationID.x;\n\
             uint lane = gl_SubgroupInvocationID;\n\
             uint sg_size = gl_WorkGroupSize.x / gl_NumSubgroups;\n\
             uint sg_id = gl_SubgroupID;\n\
             uint num_sg = gl_NumSubgroups;"
    );

    if let Some(win) = sliding_window {
        let _ = writeln!(
            out,
            "    uint win_start = (pc.seq_len > {win}u) ? (pc.seq_len - {win}u) : 0u;\n\
             uint sinks = ({sink_tokens}u < win_start) ? {sink_tokens}u : win_start;\n\
             uint active_len = sinks + (pc.seq_len - win_start);\n\
             uint i_begin = (active_len * split_id) / num_splits;\n\
             uint i_end = (active_len * (split_id + 1u)) / num_splits;"
        );
    } else {
        let _ = writeln!(
            out,
            "    uint active_len = pc.seq_len;\n\
             uint i_begin = (active_len * split_id) / num_splits;\n\
             uint i_end = (active_len * (split_id + 1u)) / num_splits;"
        );
    }

    let logical_t_expr = if sliding_window.is_some() {
        "((i < sinks) ? i : (win_start + (i - sinks)))"
    } else {
        "i"
    };
    let phys_t_stmt = if let Some(bs) = paged_block_size {
        format!(
            "uint logical_t = {logical_t_expr};\n\
             uint phys_t = uint(block_table[logical_t / {bs}u]) * {bs}u + (logical_t % {bs}u);"
        )
    } else {
        format!("uint phys_t = {logical_t_expr};")
    };
    let softcap_stmt = if let Some(cap) = logit_softcap {
        format!("qk = {cap:?} * tanh(qk / {cap:?});")
    } else {
        String::new()
    };

    if fast_vec && gqa_group_shared {
        let kv_load_k = if is_byte_kv {
            let mut s = String::new();
            let _ = writeln!(
                s,
                "uint k_word_base = (kv_base >> 2u) + lane * {vec4_per_lane}u;"
            );
            for v in 0..vec4_per_lane {
                let _ = writeln!(
                    s,
                    "vec4 kv_v{v} = (lane < 32u) ? {kv_decode_fn}(k_cache[k_word_base + {v}u]) : vec4(0.0);"
                );
            }
            s
        } else {
            let mut s = String::new();
            let _ = writeln!(s, "uint k_elem_base = kv_base + lane * {elems_per_lane}u;");
            for v in 0..vec4_per_lane {
                let o = v * 4;
                let _ = writeln!(
                    s,
                    "vec4 kv_v{v} = (lane < 32u) ? vec4(k_cache[k_elem_base + {o}u], k_cache[k_elem_base + {}u], k_cache[k_elem_base + {}u], k_cache[k_elem_base + {}u]) : vec4(0.0);",
                    o + 1,
                    o + 2,
                    o + 3
                );
            }
            s
        };
        let kv_load_v = if is_byte_kv {
            let mut s = String::new();
            let _ = writeln!(
                s,
                "uint v_word_base = (kv_base >> 2u) + lane * {vec4_per_lane}u;"
            );
            for v in 0..vec4_per_lane {
                let _ = writeln!(
                    s,
                    "kv_v{v} = (lane < 32u) ? {kv_decode_fn}(v_cache[v_word_base + {v}u]) : vec4(0.0);"
                );
            }
            s
        } else {
            let mut s = String::new();
            let _ = writeln!(s, "uint v_elem_base = kv_base + lane * {elems_per_lane}u;");
            for v in 0..vec4_per_lane {
                let o = v * 4;
                let _ = writeln!(
                    s,
                    "kv_v{v} = (lane < 32u) ? vec4(v_cache[v_elem_base + {o}u], v_cache[v_elem_base + {}u], v_cache[v_elem_base + {}u], v_cache[v_elem_base + {}u]) : vec4(0.0);",
                    o + 1,
                    o + 2,
                    o + 3
                );
            }
            s
        };
        let mut dot_terms = String::new();
        for v in 0..vec4_per_lane {
            let o = v * 4;
            let _ = writeln!(
                dot_terms,
                "if (lane < 32u) {{ uint qb = g * kHeadDim + lane * {elems_per_lane}u + {o}u; qk += dot(vec4(q_smem[qb], q_smem[qb + 1u], q_smem[qb + 2u], q_smem[qb + 3u]), kv_v{v}); }}"
            );
        }
        let mut acc_updates = String::new();
        for v in 0..vec4_per_lane {
            let _ = writeln!(
                acc_updates,
                "o_acc[g * {vec4_per_lane}u + {v}u] = fma(vec4(pv_sc), kv_v{v}, o_acc[g * {vec4_per_lane}u + {v}u] * alpha);"
            );
        }
        let mut store_smem = String::new();
        for v in 0..vec4_per_lane {
            let o = v * 4;
            let _ = writeln!(
                store_smem,
                "if (lane < 32u) {{ vec4 _ov = o_acc[g * {vec4_per_lane}u + {v}u]; uint ob = sg_id * kHeadDim + lane * {elems_per_lane}u + {o}u; o_smem[ob] = _ov.x; o_smem[ob + 1u] = _ov.y; o_smem[ob + 2u] = _ov.z; o_smem[ob + 3u] = _ov.w; }}"
            );
        }
        let o_acc_len = gqa_ratio * vec4_per_lane;

        let _ = writeln!(
            out,
            "    uint kv_head = gl_WorkGroupID.x;\n\
             if (kv_head >= kNumKvHeads) return;\n\
             uint q_head_base = kv_head * kGqaRatio;\n\
             for (uint idx = tid; idx < kGqaRatio * kHeadDim; idx += {threads}u) {{\n\
                 uint g = idx / kHeadDim;\n\
                 uint d = idx - g * kHeadDim;\n\
                 q_smem[idx] = q[(q_head_base + g) * kHeadDim + d];\n\
             }}\n\
             barrier();\n\
             if (sg_size >= 32u) {{\n\
                 vec4 o_acc[{o_acc_len}];\n\
                 float m_w[kGqaRatio];\n\
                 float l_w[kGqaRatio];\n\
                 for (uint idx = 0u; idx < {o_acc_len}u; ++idx) o_acc[idx] = vec4(0.0);\n\
                 for (uint g = 0u; g < kGqaRatio; ++g) {{ m_w[g] = -1.0e30; l_w[g] = 0.0; }}\n\
                 for (uint i = i_begin + sg_id; i < i_end; i += num_sg) {{\n\
                     {phys_t_stmt}\n\
                     uint kv_slot = phys_t * kNumKvHeads + kv_head;\n\
                     uint kv_base = kv_slot * kHeadDim;\n\
                     float k_sc = kv_scales[kv_slot];\n\
                     float qk_scale = k_sc * pc.inv_sqrt_d;\n\
                     {kv_load_k}\n\
                     float qk_arr[kGqaRatio];\n\
                     for (uint g = 0u; g < kGqaRatio; ++g) {{\n\
                         float qk = 0.0;\n\
                         {dot_terms}\n\
                         qk = subgroupAdd(qk) * qk_scale;\n\
                         {softcap_stmt}\n\
                         qk_arr[g] = qk;\n\
                     }}\n\
                     {kv_load_v}\n\
                     for (uint g = 0u; g < kGqaRatio; ++g) {{\n\
                         float qk = qk_arr[g];\n\
                         float m_old = m_w[g];\n\
                         float m_new = max(m_old, qk);\n\
                         float alpha = exp(m_old - m_new);\n\
                         float pv = exp(qk - m_new);\n\
                         m_w[g] = m_new;\n\
                         l_w[g] = l_w[g] * alpha + pv;\n\
                         float pv_sc = pv * k_sc;\n\
                         {acc_updates}\n\
                     }}\n\
                 }}\n\
                 for (uint g = 0u; g < kGqaRatio; ++g) {{\n\
                     if (lane == 0u && sg_id < {max_warps}u) {{\n\
                         m_smem[sg_id] = m_w[g];\n\
                         l_smem[sg_id] = l_w[g];\n\
                     }}\n\
                     if (sg_id < {max_warps}u) {{\n\
                         {store_smem}\n\
                     }}\n\
                     barrier();\n\
                     uint eff_sg = min(num_sg, {max_warps}u);\n\
                     float m_global = -1.0e30;\n\
                     for (uint w = 0u; w < eff_sg; ++w) {{\n\
                         if (l_smem[w] > 0.0) m_global = max(m_global, m_smem[w]);\n\
                     }}\n\
                     float l_global = 0.0;\n\
                     float sc_w[{max_warps}];\n\
                     for (uint w = 0u; w < eff_sg; ++w) {{\n\
                         sc_w[w] = (l_smem[w] > 0.0) ? exp(m_smem[w] - m_global) : 0.0;\n\
                         l_global += l_smem[w] * sc_w[w];\n\
                     }}\n\
                     float inv_l = (l_global > 0.0) ? (1.0 / l_global) : 0.0;\n\
                     uint q_head = q_head_base + g;\n\
                     for (uint d = tid; d < kHeadDim; d += {threads}u) {{\n\
                         float acc = 0.0;\n\
                         for (uint w = 0u; w < eff_sg; ++w) {{\n\
                             acc = fma(o_smem[w * kHeadDim + d], sc_w[w], acc);\n\
                         }}\n\
                         float val = acc * inv_l;"
        );
        if output_gate {
            let _ = writeln!(
                out,
                "        val *= sigmoid_f32(gate_in[q_head * kHeadDim + d]);"
            );
        }
        let _ = writeln!(
            out,
            "        uint out_idx = (split_id * kNumQHeads + q_head) * kHeadDim + d;"
        );
        let epilogue_ctx = EpilogueContext {
            acc: "val",
            gate: "val",
            outer_scale: "1.0",
            residual_expr: "0.0",
            bias_expr: "0.0",
            scatter_weight: "1.0",
            out_buf: "out_partial",
            out_scale_buf: "out_partial",
            out_idx: "out_idx",
            default_out_enc: req.quantize_out.unwrap_or(QuantEncoding::F32),
            indent: "        ",
        };
        out.push_str(&emit_vulkan_epilogue(&program.epilogue, &epilogue_ctx));
        let _ = writeln!(
            out,
            "    }}\n\
             if (tid == 0u) {{\n\
                 lse_partial[split_id * kNumQHeads + q_head] = m_global + log(max(l_global, 1.0e-30));\n\
             }}\n\
             barrier();\n\
             }}\n\
             }} else {{\n\
                 // Subgroup-width-agnostic path (e.g. Intel Xe SIMD16 / llvmpipe SIMD8).\n\
                 uint eff_sg = min(num_sg, {max_warps}u);\n\
                 for (uint g = 0u; g < kGqaRatio; ++g) {{\n\
                     float m_r = -1.0e30;\n\
                     float l_r = 0.0;\n\
                     if (sg_id < eff_sg) {{\n\
                         for (uint d = lane; d < kHeadDim; d += sg_size) o_smem[sg_id * kHeadDim + d] = 0.0;\n\
                         for (uint i = i_begin + sg_id; i < i_end; i += eff_sg) {{\n\
                             {phys_t_stmt}\n\
                             uint kv_slot = phys_t * kNumKvHeads + kv_head;\n\
                             uint kv_base = kv_slot * kHeadDim;\n\
                             float k_sc = kv_scales[kv_slot];\n\
                             float qk = 0.0;\n\
                             for (uint d = lane; d < kHeadDim; d += sg_size) {{\n\
                                 qk = fma(q_smem[g * kHeadDim + d], ({k_read}) * k_sc, qk);\n\
                             }}\n\
                             qk = subgroupAdd(qk) * pc.inv_sqrt_d;\n\
                             {softcap_stmt}\n\
                             float m_new = max(m_r, qk);\n\
                             float alpha = (l_r > 0.0) ? exp(m_r - m_new) : 0.0;\n\
                             float pv = exp(qk - m_new);\n\
                             l_r = l_r * alpha + pv;\n\
                             float pv_sc = pv * k_sc;\n\
                             for (uint d = lane; d < kHeadDim; d += sg_size) {{\n\
                                 o_smem[sg_id * kHeadDim + d] = fma(pv_sc, ({v_read}), o_smem[sg_id * kHeadDim + d] * alpha);\n\
                             }}\n\
                             m_r = m_new;\n\
                         }}\n\
                         if (lane == 0u) {{ m_smem[sg_id] = m_r; l_smem[sg_id] = l_r; }}\n\
                     }}\n\
                     barrier();\n\
                     float m_global = -1.0e30;\n\
                     for (uint w = 0u; w < eff_sg; ++w) {{\n\
                         if (l_smem[w] > 0.0) m_global = max(m_global, m_smem[w]);\n\
                     }}\n\
                     float l_global = 0.0;\n\
                     float sc_w[{max_warps}];\n\
                     for (uint w = 0u; w < eff_sg; ++w) {{\n\
                         sc_w[w] = (l_smem[w] > 0.0) ? exp(m_smem[w] - m_global) : 0.0;\n\
                         l_global += l_smem[w] * sc_w[w];\n\
                     }}\n\
                     float inv_l = (l_global > 0.0) ? (1.0 / l_global) : 0.0;\n\
                     uint q_head = q_head_base + g;\n\
                     for (uint d = tid; d < kHeadDim; d += {threads}u) {{\n\
                         float acc = 0.0;\n\
                         for (uint w = 0u; w < eff_sg; ++w) {{\n\
                             acc = fma(o_smem[w * kHeadDim + d], sc_w[w], acc);\n\
                         }}\n\
                         float val = acc * inv_l;\n\
                         uint out_idx = (split_id * kNumQHeads + q_head) * kHeadDim + d;\n\
                         out_partial[out_idx] = val;\n\
                     }}\n\
                     if (tid == 0u) {{\n\
                         lse_partial[split_id * kNumQHeads + q_head] = m_global + log(max(l_global, 1.0e-30));\n\
                     }}\n\
                     barrier();\n\
                 }}\n\
             }}\n\
             }}"
        );
        [num_kv_heads as u32, 1, split_kv as u32]
    } else if fast_vec {
        let mut q_load = String::new();
        for v in 0..vec4_per_lane {
            let o = v * 4;
            let _ = writeln!(
                q_load,
                "vec4 q_v{v} = (lane < 32u) ? vec4(q[q_base + {o}u], q[q_base + {}u], q[q_base + {}u], q[q_base + {}u]) : vec4(0.0);",
                o + 1,
                o + 2,
                o + 3
            );
        }
        let kv_load_k = if is_byte_kv {
            let mut s = String::new();
            let _ = writeln!(
                s,
                "uint k_word_base = (kv_base >> 2u) + lane * {vec4_per_lane}u;"
            );
            for v in 0..vec4_per_lane {
                let _ = writeln!(
                    s,
                    "vec4 kv_v{v} = (lane < 32u) ? {kv_decode_fn}(k_cache[k_word_base + {v}u]) : vec4(0.0);"
                );
            }
            s
        } else {
            let mut s = String::new();
            let _ = writeln!(s, "uint k_elem_base = kv_base + lane * {elems_per_lane}u;");
            for v in 0..vec4_per_lane {
                let o = v * 4;
                let _ = writeln!(
                    s,
                    "vec4 kv_v{v} = (lane < 32u) ? vec4(k_cache[k_elem_base + {o}u], k_cache[k_elem_base + {}u], k_cache[k_elem_base + {}u], k_cache[k_elem_base + {}u]) : vec4(0.0);",
                    o + 1,
                    o + 2,
                    o + 3
                );
            }
            s
        };
        let kv_load_v = if is_byte_kv {
            let mut s = String::new();
            let _ = writeln!(
                s,
                "uint v_word_base = (kv_base >> 2u) + lane * {vec4_per_lane}u;"
            );
            for v in 0..vec4_per_lane {
                let _ = writeln!(
                    s,
                    "kv_v{v} = (lane < 32u) ? {kv_decode_fn}(v_cache[v_word_base + {v}u]) : vec4(0.0);"
                );
            }
            s
        } else {
            let mut s = String::new();
            let _ = writeln!(s, "uint v_elem_base = kv_base + lane * {elems_per_lane}u;");
            for v in 0..vec4_per_lane {
                let o = v * 4;
                let _ = writeln!(
                    s,
                    "kv_v{v} = (lane < 32u) ? vec4(v_cache[v_elem_base + {o}u], v_cache[v_elem_base + {}u], v_cache[v_elem_base + {}u], v_cache[v_elem_base + {}u]) : vec4(0.0);",
                    o + 1,
                    o + 2,
                    o + 3
                );
            }
            s
        };
        let mut dot_terms = String::new();
        for v in 0..vec4_per_lane {
            let _ = writeln!(dot_terms, "qk += dot(q_v{v}, kv_v{v});");
        }
        let mut o_decls = String::new();
        let mut o_updates = String::new();
        let mut o_stores = String::new();
        for v in 0..vec4_per_lane {
            let o = v * 4;
            let _ = writeln!(o_decls, "vec4 o_v{v} = vec4(0.0);");
            let _ = writeln!(
                o_updates,
                "o_v{v} = fma(vec4(pv_sc), kv_v{v}, o_v{v} * alpha);"
            );
            let _ = writeln!(
                o_stores,
                "if (lane < 32u) {{ uint ob = sg_id * kHeadDim + lane * {elems_per_lane}u + {o}u; o_smem[ob] = o_v{v}.x; o_smem[ob + 1u] = o_v{v}.y; o_smem[ob + 2u] = o_v{v}.z; o_smem[ob + 3u] = o_v{v}.w; }}"
            );
        }

        let _ = writeln!(
            out,
            "    uint q_head = gl_WorkGroupID.x;\n\
             if (q_head >= kNumQHeads) return;\n\
             uint kv_head = q_head / kGqaRatio;\n\
             uint q_base = q_head * kHeadDim + lane * {elems_per_lane}u;\n\
             {q_load}\n\
             {o_decls}\n\
             float m_w = -1.0e30;\n\
             float l_w = 0.0;\n\
             for (uint i = i_begin + sg_id; i < i_end; i += num_sg) {{\n\
                 {phys_t_stmt}\n\
                 uint kv_slot = phys_t * kNumKvHeads + kv_head;\n\
                 uint kv_base = kv_slot * kHeadDim;\n\
                 float k_sc = kv_scales[kv_slot];\n\
                 {kv_load_k}\n\
                 float qk = 0.0;\n\
                 {dot_terms}\n\
                 qk = subgroupAdd(qk) * (k_sc * pc.inv_sqrt_d);\n\
                 {softcap_stmt}\n\
                 float m_new = max(m_w, qk);\n\
                 float alpha = exp(m_w - m_new);\n\
                 float pv = exp(qk - m_new);\n\
                 m_w = m_new;\n\
                 l_w = l_w * alpha + pv;\n\
                 {kv_load_v}\n\
                 float pv_sc = pv * k_sc;\n\
                 {o_updates}\n\
             }}\n\
             if (lane == 0u && sg_id < {max_warps}u) {{\n\
                 m_smem[sg_id] = m_w;\n\
                 l_smem[sg_id] = l_w;\n\
             }}\n\
             if (sg_id < {max_warps}u) {{\n\
                 {o_stores}\n\
             }}\n\
             barrier();\n\
             uint eff_sg = min(num_sg, {max_warps}u);\n\
             float m_global = -1.0e30;\n\
             for (uint w = 0u; w < eff_sg; ++w) {{\n\
                 if (l_smem[w] > 0.0) m_global = max(m_global, m_smem[w]);\n\
             }}\n\
             float l_global = 0.0;\n\
             float sc_w[{max_warps}];\n\
             for (uint w = 0u; w < eff_sg; ++w) {{\n\
                 sc_w[w] = (l_smem[w] > 0.0) ? exp(m_smem[w] - m_global) : 0.0;\n\
                 l_global += l_smem[w] * sc_w[w];\n\
             }}\n\
             float inv_l = (l_global > 0.0) ? (1.0 / l_global) : 0.0;\n\
             for (uint d = tid; d < kHeadDim; d += {threads}u) {{\n\
                 float acc = 0.0;\n\
                 for (uint w = 0u; w < eff_sg; ++w) {{\n\
                     acc = fma(o_smem[w * kHeadDim + d], sc_w[w], acc);\n\
                 }}\n\
                 float val = acc * inv_l;"
        );
        if output_gate {
            let _ = writeln!(
                out,
                "        val *= sigmoid_f32(gate_in[q_head * kHeadDim + d]);"
            );
        }
        let _ = writeln!(
            out,
            "        uint out_idx = (split_id * kNumQHeads + q_head) * kHeadDim + d;"
        );
        let epilogue_ctx = EpilogueContext {
            acc: "val",
            gate: "val",
            outer_scale: "1.0",
            residual_expr: "0.0",
            bias_expr: "0.0",
            scatter_weight: "1.0",
            out_buf: "out_partial",
            out_scale_buf: "out_partial",
            out_idx: "out_idx",
            default_out_enc: req.quantize_out.unwrap_or(QuantEncoding::F32),
            indent: "        ",
        };
        out.push_str(&emit_vulkan_epilogue(&program.epilogue, &epilogue_ctx));
        let _ = writeln!(
            out,
            "    }}\n\
             if (tid == 0u) {{\n\
                 lse_partial[split_id * kNumQHeads + q_head] = m_global + log(max(l_global, 1.0e-30));\n\
             }}\n\
             }}"
        );
        [num_q_heads as u32, 1, split_kv as u32]
    } else if gqa_group_shared {
        let _ = writeln!(
            out,
            "    uint kv_head = gl_WorkGroupID.x;\n\
             if (kv_head >= kNumKvHeads) return;\n\
             uint q_head_base = kv_head * kGqaRatio;\n\
             for (uint idx = tid; idx < kGqaRatio * kHeadDim; idx += {threads}u) {{\n\
                 uint g = idx / kHeadDim;\n\
                 uint d = idx - g * kHeadDim;\n\
                 q_smem[idx] = q[(q_head_base + g) * kHeadDim + d];\n\
                 o_smem[idx] = 0.0;\n\
             }}\n\
             if (tid < kGqaRatio) {{\n\
                 m_smem[tid] = -1.0e30;\n\
                 l_smem[tid] = 0.0;\n\
             }}\n\
             barrier();\n\
             for (uint i = i_begin; i < i_end; ++i) {{\n\
                 {phys_t_stmt}\n\
                 uint kv_base = (phys_t * kNumKvHeads + kv_head) * kHeadDim;\n\
                 float k_sc = kv_scales[phys_t * kNumKvHeads + kv_head];\n\
                 for (uint d = tid; d < kHeadDim; d += {threads}u) {{\n\
                     k_smem[d] = ({k_read}) * k_sc;\n\
                     v_smem[d] = ({v_read}) * k_sc;\n\
                 }}\n\
                 barrier();\n\
                 for (uint g = sg_id; g < kGqaRatio; g += num_sg) {{\n\
                     float qk = 0.0;\n\
                     for (uint d = lane; d < kHeadDim; d += sg_size) {{\n\
                         qk = fma(q_smem[g * kHeadDim + d], k_smem[d], qk);\n\
                     }}\n\
                     qk = subgroupAdd(qk) * pc.inv_sqrt_d;\n\
                     {softcap_stmt}\n\
                     float m_old = m_smem[g];\n\
                     float l_old = l_smem[g];\n\
                     float m_new = max(m_old, qk);\n\
                     float alpha = exp(m_old - m_new);\n\
                     float pv = exp(qk - m_new);\n\
                     for (uint d = lane; d < kHeadDim; d += sg_size) {{\n\
                         o_smem[g * kHeadDim + d] = fma(pv, v_smem[d], o_smem[g * kHeadDim + d] * alpha);\n\
                     }}\n\
                     if (lane == 0u) {{\n\
                         m_smem[g] = m_new;\n\
                         l_smem[g] = l_old * alpha + pv;\n\
                     }}\n\
                 }}\n\
                 barrier();\n\
             }}\n\
             for (uint idx = tid; idx < kGqaRatio * kHeadDim; idx += {threads}u) {{\n\
                 uint g = idx / kHeadDim;\n\
                 uint d = idx - g * kHeadDim;\n\
                 uint q_head = q_head_base + g;\n\
                 float l_g = l_smem[g];\n\
                 float val = (l_g > 0.0) ? (o_smem[idx] / l_g) : 0.0;"
        );
        if output_gate {
            let _ = writeln!(
                out,
                "        val *= sigmoid_f32(gate_in[q_head * kHeadDim + d]);"
            );
        }
        let _ = writeln!(
            out,
            "        uint out_idx = (split_id * kNumQHeads + q_head) * kHeadDim + d;"
        );
        let epilogue_ctx = EpilogueContext {
            acc: "val",
            gate: "val",
            outer_scale: "1.0",
            residual_expr: "0.0",
            bias_expr: "0.0",
            scatter_weight: "1.0",
            out_buf: "out_partial",
            out_scale_buf: "out_partial",
            out_idx: "out_idx",
            default_out_enc: req.quantize_out.unwrap_or(QuantEncoding::F32),
            indent: "        ",
        };
        out.push_str(&emit_vulkan_epilogue(&program.epilogue, &epilogue_ctx));
        let _ = writeln!(
            out,
            "    }}\n\
             if (tid < kGqaRatio) {{\n\
                 uint q_head = q_head_base + tid;\n\
                 lse_partial[split_id * kNumQHeads + q_head] = m_smem[tid] + log(max(l_smem[tid], 1.0e-30));\n\
             }}\n\
             }}"
        );
        [num_kv_heads as u32, 1, split_kv as u32]
    } else {
        let _ = writeln!(
            out,
            "    uint q_head = gl_WorkGroupID.x;\n\
             if (q_head >= kNumQHeads) return;\n\
             uint kv_head = q_head / kGqaRatio;\n\
             for (uint d = tid; d < kHeadDim; d += {threads}u) {{\n\
                 q_smem[d] = q[q_head * kHeadDim + d];\n\
                 o_smem[d] = 0.0;\n\
             }}\n\
             barrier();\n\
             float m_i = -1.0e30;\n\
             float l_i = 0.0;\n\
             for (uint i = i_begin; i < i_end; ++i) {{\n\
                 {phys_t_stmt}\n\
                 uint kv_base = (phys_t * kNumKvHeads + kv_head) * kHeadDim;\n\
                 float k_sc = kv_scales[phys_t * kNumKvHeads + kv_head];\n\
                 float qk = 0.0;\n\
                 for (uint d = lane; d < kHeadDim; d += sg_size) {{\n\
                     qk = fma(q_smem[d], ({k_read}) * k_sc, qk);\n\
                 }}\n\
                 qk = subgroupAdd(qk) * pc.inv_sqrt_d;\n\
                 {softcap_stmt}\n\
                 float m_new = max(m_i, qk);\n\
                 float alpha = exp(m_i - m_new);\n\
                 float pv = exp(qk - m_new);\n\
                 l_i = l_i * alpha + pv;\n\
                 for (uint d = tid; d < kHeadDim; d += {threads}u) {{\n\
                     o_smem[d] = fma(pv, ({v_read}) * k_sc, o_smem[d] * alpha);\n\
                 }}\n\
                 m_i = m_new;\n\
             }}\n\
             barrier();\n\
             for (uint d = tid; d < kHeadDim; d += {threads}u) {{\n\
                 uint out_idx = (split_id * kNumQHeads + q_head) * kHeadDim + d;\n\
                 float val = (l_i > 0.0) ? (o_smem[d] / l_i) : 0.0;"
        );
        if output_gate {
            let _ = writeln!(
                out,
                "        val *= sigmoid_f32(gate_in[q_head * kHeadDim + d]);"
            );
        }
        let epilogue_ctx = EpilogueContext {
            acc: "val",
            gate: "val",
            outer_scale: "1.0",
            residual_expr: "0.0",
            bias_expr: "0.0",
            scatter_weight: "1.0",
            out_buf: "out_partial",
            out_scale_buf: "out_partial",
            out_idx: "out_idx",
            default_out_enc: req.quantize_out.unwrap_or(QuantEncoding::F32),
            indent: "        ",
        };
        out.push_str(&emit_vulkan_epilogue(&program.epilogue, &epilogue_ctx));
        let _ = writeln!(
            out,
            "    }}\n\
             if (tid == 0u) {{\n\
                 lse_partial[split_id * kNumQHeads + q_head] = m_i + log(max(l_i, 1.0e-30));\n\
             }}\n\
             }}"
        );
        [num_q_heads as u32, 1, split_kv as u32]
    }
}

pub(super) fn emit_attention_split_reduce(
    out: &mut String,
    head_dim: usize,
    num_q_heads: usize,
    split_kv: usize,
    out_enc: QuantEncoding,
    program: &KernelProgram,
    req: EpilogueRequirements,
) -> [u32; 3] {
    emit_common_preamble(out, program, &[]);
    let effective_out = req.quantize_out.unwrap_or(out_enc);
    let out_elem = glsl_out_elem(effective_out);
    let threads = program.schedule.block_threads;
    let _ = writeln!(
        out,
        "layout(std430, binding = 0) readonly buffer OutPartial {{ float out_partial[]; }};\n\
         layout(std430, binding = 1) readonly buffer LsePartial {{ float lse_partial[]; }};\n\
         layout(std430, binding = 2) writeonly buffer OutY {{ {out_elem} out_y[]; }};\n\
         layout(push_constant) uniform Params {{ uint num_splits; }} pc;\n\
         shared float w_smem[64];\n\
         shared float s_inv_sum;\n\
         shared float s_m_max;\n"
    );
    emit_quant_helpers(out);
    let _ = writeln!(
        out,
        "void main() {{\n\
             const uint kHeadDim = {head_dim}u;\n\
             const uint kNumQHeads = {num_q_heads}u;\n\
             const uint kMaxSplits = {split_kv}u;\n\
             uint q_head = gl_WorkGroupID.x;\n\
             if (q_head >= kNumQHeads) return;\n\
             uint tid = gl_LocalInvocationID.x;\n\
             uint splits = (pc.num_splits > 0u) ? pc.num_splits : kMaxSplits;\n\
             if (tid == 0u) {{\n\
                 float m_max = -1.0e30;\n\
                 for (uint s = 0u; s < splits; ++s) {{\n\
                     m_max = max(m_max, lse_partial[s * kNumQHeads + q_head]);\n\
                 }}\n\
                 float sum_exp = 0.0;\n\
                 for (uint s = 0u; s < splits; ++s) {{\n\
                     float w = exp(lse_partial[s * kNumQHeads + q_head] - m_max);\n\
                     if (s < 64u) w_smem[s] = w;\n\
                     sum_exp += w;\n\
                 }}\n\
                 float inv_sum = (sum_exp > 0.0) ? (1.0 / sum_exp) : 0.0;\n\
                 if (splits <= 64u) {{\n\
                     for (uint s = 0u; s < splits; ++s) w_smem[s] *= inv_sum;\n\
                 }}\n\
                 s_inv_sum = inv_sum;\n\
                 s_m_max = m_max;\n\
             }}\n\
             barrier();\n\
             float inv_sum = s_inv_sum;\n\
             float m_max = s_m_max;\n\
             for (uint d = tid; d < kHeadDim; d += {threads}u) {{\n\
                 float val = 0.0;\n\
                 if (splits <= 64u) {{\n\
                     for (uint s = 0u; s < splits; ++s) {{\n\
                         val = fma(w_smem[s], out_partial[(s * kNumQHeads + q_head) * kHeadDim + d], val);\n\
                     }}\n\
                 }} else {{\n\
                     for (uint s = 0u; s < splits; ++s) {{\n\
                         float w = exp(lse_partial[s * kNumQHeads + q_head] - m_max) * inv_sum;\n\
                         val = fma(w, out_partial[(s * kNumQHeads + q_head) * kHeadDim + d], val);\n\
                     }}\n\
                 }}\n\
                 uint out_idx = q_head * kHeadDim + d;"
    );
    let epilogue_ctx = EpilogueContext {
        acc: "val",
        gate: "val",
        outer_scale: "1.0",
        residual_expr: "0.0",
        bias_expr: "0.0",
        scatter_weight: "1.0",
        out_buf: "out_y",
        out_scale_buf: "out_y",
        out_idx: "out_idx",
        default_out_enc: effective_out,
        indent: "        ",
    };
    out.push_str(&emit_vulkan_epilogue(&program.epilogue, &epilogue_ctx));
    let _ = writeln!(out, "    }}\n}}");
    [num_q_heads as u32, 1, 1]
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Emits tiled shared-memory FlashAttention prefill GLSL compute shader."
)]
pub(super) fn emit_attention_prefill(
    out: &mut String,
    head_dim: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    sliding_window: Option<usize>,
    logit_softcap: Option<f32>,
    causal: bool,
    program: &KernelProgram,
    req: EpilogueRequirements,
) -> [u32; 3] {
    emit_common_preamble(out, program, &[]);
    let threads = program.schedule.block_threads;
    let gqa_ratio = (num_q_heads / num_kv_heads.max(1)).max(1);
    let br: usize = if head_dim <= 64 { 16 } else { 8 };
    let bc: usize = 16;
    let _ = writeln!(
        out,
        "layout(std430, binding = 0) readonly buffer InQ {{ float q[]; }};\n\
         layout(std430, binding = 1) readonly buffer InK {{ float k[]; }};\n\
         layout(std430, binding = 2) readonly buffer InV {{ float v[]; }};\n\
         layout(std430, binding = 3) writeonly buffer OutY {{ float out_y[]; }};\n\
         layout(push_constant) uniform Params {{ uint seq_q; uint seq_kv; uint q_offset; float inv_sqrt_d; }} pc;\n\
         shared float q_smem[{br} * {head_dim}];\n\
         shared float k_smem[{bc} * {head_dim}];\n\
         shared float v_smem[{bc} * {head_dim}];\n\
         shared float o_smem[{br} * {head_dim}];\n\
         shared float m_smem[{br}];\n\
         shared float l_smem[{br}];\n"
    );
    emit_quant_helpers(out);

    let kv_block_end_expr = if causal {
        "min(pc.seq_kv, pc.q_offset + min(q0 + kBr, pc.seq_q))"
    } else {
        "pc.seq_kv"
    };
    let kv_block_start_expr = if let Some(win) = sliding_window {
        format!("(((pc.q_offset + q0 + 1u) > {win}u) ? (pc.q_offset + q0 + 1u - {win}u) : 0u)")
    } else {
        "0u".to_owned()
    };
    let valid_cond = match (causal, sliding_window) {
        (true, Some(win)) => {
            format!("(kv_pos <= pc.q_offset + q_pos) && (kv_pos + {win}u > pc.q_offset + q_pos)")
        }
        (true, None) => "(kv_pos <= pc.q_offset + q_pos)".to_owned(),
        (false, Some(win)) => format!("(kv_pos + {win}u > pc.seq_kv)"),
        (false, None) => "true".to_owned(),
    };
    let softcap_stmt = if let Some(cap) = logit_softcap {
        format!("qk = {cap:?} * tanh(qk / {cap:?});")
    } else {
        String::new()
    };
    let _ = writeln!(
        out,
        "// Tiled shared-memory FlashAttention prefill (Br={br}, Bc={bc}, causal block skipping).\n\
         // Dispatch grid: [kNumQHeads, ceil(seq_q / {br}), 1].\n\
         void main() {{\n\
             const uint kHeadDim = {head_dim}u;\n\
             const uint kNumQHeads = {num_q_heads}u;\n\
             const uint kNumKvHeads = {num_kv_heads}u;\n\
             const uint kGqaRatio = {gqa_ratio}u;\n\
             const uint kBr = {br}u;\n\
             const uint kBc = {bc}u;\n\
             uint q_head = gl_WorkGroupID.x;\n\
             uint q0 = gl_WorkGroupID.y * kBr;\n\
             if (q_head >= kNumQHeads || q0 >= pc.seq_q) return;\n\
             uint kv_head = q_head / kGqaRatio;\n\
             uint tid = gl_LocalInvocationID.x;\n\
             uint sg = gl_SubgroupID;\n\
             uint num_sg = gl_NumSubgroups;\n\
             uint lane = gl_SubgroupInvocationID;\n\
             uint sg_size = gl_WorkGroupSize.x / gl_NumSubgroups;\n\
             for (uint idx = tid; idx < kBr * kHeadDim; idx += {threads}u) {{\n\
                 uint r = idx / kHeadDim;\n\
                 uint d = idx - r * kHeadDim;\n\
                 uint qp = q0 + r;\n\
                 q_smem[idx] = (qp < pc.seq_q) ? q[(qp * kNumQHeads + q_head) * kHeadDim + d] : 0.0;\n\
                 o_smem[idx] = 0.0;\n\
             }}\n\
             if (tid < kBr) {{ m_smem[tid] = -1.0e30; l_smem[tid] = 0.0; }}\n\
             barrier();\n\
             uint kv_block_start = {kv_block_start_expr};\n\
             uint kv_block_end = {kv_block_end_expr};\n\
             for (uint kv0 = kv_block_start; kv0 < kv_block_end; kv0 += kBc) {{\n\
                 for (uint idx = tid; idx < kBc * kHeadDim; idx += {threads}u) {{\n\
                     uint c = idx / kHeadDim;\n\
                     uint d = idx - c * kHeadDim;\n\
                     uint kp = kv0 + c;\n\
                     uint kv_off = (kp * kNumKvHeads + kv_head) * kHeadDim + d;\n\
                     k_smem[idx] = (kp < kv_block_end) ? k[kv_off] : 0.0;\n\
                     v_smem[idx] = (kp < kv_block_end) ? v[kv_off] : 0.0;\n\
                 }}\n\
                 barrier();\n\
                 for (uint r = sg; r < kBr; r += num_sg) {{\n\
                     uint q_pos = q0 + r;\n\
                     if (q_pos >= pc.seq_q) continue;\n\
                     float m_r = m_smem[r];\n\
                     float l_r = l_smem[r];\n\
                     for (uint c = 0u; c < kBc; ++c) {{\n\
                         uint kv_pos = kv0 + c;\n\
                         if (kv_pos >= kv_block_end) break;\n\
                         if (!({valid_cond})) continue;\n\
                         float qk = 0.0;\n\
                         for (uint d = lane; d < kHeadDim; d += sg_size) {{\n\
                             qk = fma(q_smem[r * kHeadDim + d], k_smem[c * kHeadDim + d], qk);\n\
                         }}\n\
                         qk = subgroupAdd(qk) * pc.inv_sqrt_d;\n\
                         {softcap_stmt}\n\
                         float m_new = max(m_r, qk);\n\
                         float alpha = (l_r > 0.0) ? exp(m_r - m_new) : 0.0;\n\
                         float pv = exp(qk - m_new);\n\
                         l_r = l_r * alpha + pv;\n\
                         for (uint d = lane; d < kHeadDim; d += sg_size) {{\n\
                             o_smem[r * kHeadDim + d] = fma(pv, v_smem[c * kHeadDim + d], o_smem[r * kHeadDim + d] * alpha);\n\
                         }}\n\
                         m_r = m_new;\n\
                     }}\n\
                     if (subgroupElect()) {{ m_smem[r] = m_r; l_smem[r] = l_r; }}\n\
                 }}\n\
                 barrier();\n\
             }}\n\
             for (uint idx = tid; idx < kBr * kHeadDim; idx += {threads}u) {{\n\
                 uint r = idx / kHeadDim;\n\
                 uint d = idx - r * kHeadDim;\n\
                 uint qp = q0 + r;\n\
                 if (qp >= pc.seq_q) continue;\n\
                 float l_r = l_smem[r];\n\
                 uint out_idx = (qp * kNumQHeads + q_head) * kHeadDim + d;\n\
                 float val = (l_r > 0.0) ? (o_smem[idx] / l_r) : 0.0;"
    );
    let epilogue_ctx = EpilogueContext {
        acc: "val",
        gate: "val",
        outer_scale: "1.0",
        residual_expr: "0.0",
        bias_expr: "0.0",
        scatter_weight: "1.0",
        out_buf: "out_y",
        out_scale_buf: "out_y",
        out_idx: "out_idx",
        default_out_enc: req.quantize_out.unwrap_or(QuantEncoding::F32),
        indent: "        ",
    };
    out.push_str(&emit_vulkan_epilogue(&program.epilogue, &epilogue_ctx));
    let _ = writeln!(out, "    }}\n}}");
    [
        num_q_heads as u32,
        program.schedule.tile_m.div_ceil(br as u32).max(1),
        1,
    ]
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Passes unpacked KernelBody::MlaDecode fields directly for GLSL codegen."
)]
pub(super) fn emit_mla_decode(
    out: &mut String,
    kv_lora_rank: usize,
    qk_rope_head_dim: usize,
    v_head_dim: usize,
    num_q_heads: usize,
    kv_enc: QuantEncoding,
    split_kv: usize,
    program: &KernelProgram,
    req: EpilogueRequirements,
) -> [u32; 3] {
    emit_common_preamble(out, program, &[]);
    let is_fp8 = matches!(kv_enc, QuantEncoding::Fp8E4m3 | QuantEncoding::Mxfp8);
    let kv_ty = if is_fp8 { "uint" } else { "float" };
    let threads = program.schedule.block_threads;
    let threads_usize = threads as usize;
    let num_warps = (threads_usize / 32).max(1);
    let elems_r = kv_lora_rank / 32;
    let elems_pe = qk_rope_head_dim / 32;
    let fast_shape = kv_lora_rank.is_multiple_of(128)
        && qk_rope_head_dim.is_multiple_of(32)
        && matches!(elems_r, 4 | 8 | 16)
        && matches!(elems_pe, 2 | 4)
        && threads_usize >= 128
        && threads_usize.is_multiple_of(32);
    let q_group = if fast_shape {
        [8usize, 4, 2]
            .into_iter()
            .find(|&g| num_q_heads.is_multiple_of(g) && (g == num_warps || g == 2 * num_warps))
            .unwrap_or(1)
    } else {
        1
    };
    let use_fast_grouped = fast_shape && q_group > 1;
    let tile_t = if is_fp8 { 8usize } else { 2usize };

    let _ = writeln!(
        out,
        "layout(std430, binding = 0) readonly buffer InQNope {{ float q_nope[]; }};\n\
         layout(std430, binding = 1) readonly buffer InQPe {{ float q_pe[]; }};\n\
         layout(std430, binding = 2) readonly buffer LatentCKv {{ {kv_ty} c_kv[]; }};\n\
         layout(std430, binding = 3) readonly buffer KeyPe {{ {kv_ty} k_pe[]; }};\n\
         layout(std430, binding = 4) readonly buffer KvScales {{ float kv_scales[]; }};\n\
         layout(std430, binding = 5) writeonly buffer OutPartial {{ float out_partial[]; }};\n\
         layout(std430, binding = 6) writeonly buffer LsePartial {{ float lse_partial[]; }};\n\
         layout(push_constant) uniform Params {{ uint seq_len; float inv_sqrt_d; }} pc;"
    );

    if use_fast_grouped {
        if is_fp8 {
            let c_words = tile_t * (kv_lora_rank / 4);
            let pe_words = tile_t * (qk_rope_head_dim / 4);
            let _ = writeln!(
                out,
                "shared uint c_smem[{c_words}];\n\
                 shared uint pe_smem[{pe_words}];\n\
                 shared float sc_smem[{tile_t}];\n"
            );
        } else {
            let c_floats = tile_t * kv_lora_rank;
            let pe_floats = tile_t * qk_rope_head_dim;
            let _ = writeln!(
                out,
                "shared float c_smem[{c_floats}];\n\
                 shared float pe_smem[{pe_floats}];\n\
                 shared float sc_smem[{tile_t}];\n"
            );
        }
    } else {
        let _ = writeln!(
            out,
            "shared float q_nope_smem[{kv_lora_rank}];\n\
             shared float q_pe_smem[{qk_rope_head_dim}];\n\
             shared float o_smem[{kv_lora_rank}];\n"
        );
    }
    emit_quant_helpers(out);

    let c_read = if is_fp8 {
        "e4m3_to_f32((c_kv[(c_base + r) >> 2u] >> (((c_base + r) & 3u) * 8u)) & 255u)"
    } else {
        "c_kv[c_base + r]"
    };
    let pe_read = if is_fp8 {
        "e4m3_to_f32((k_pe[(pe_base + d) >> 2u] >> (((pe_base + d) & 3u) * 8u)) & 255u)"
    } else {
        "k_pe[pe_base + d]"
    };

    if use_fast_grouped {
        let q_per_warp = q_group / num_warps;
        let vec4_r = elems_r / 4;
        let c_stride_smem = if is_fp8 {
            kv_lora_rank / 4
        } else {
            kv_lora_rank
        };
        let pe_stride_smem = if is_fp8 {
            qk_rope_head_dim / 4
        } else {
            qk_rope_head_dim
        };
        let mut q_latent_load = String::new();
        for v in 0..vec4_r {
            let o = v * 4;
            let _ = writeln!(
                q_latent_load,
                "q_nope_v[h * {vec4_r}u + {v}u] = (lane < 32u) ? vec4(q_nope[qn_b + {o}u], q_nope[qn_b + {}u], q_nope[qn_b + {}u], q_nope[qn_b + {}u]) : vec4(0.0);",
                o + 1,
                o + 2,
                o + 3
            );
        }
        let q_pos_load = if elems_pe == 2 {
            "q_pe_v[h] = (lane < 32u) ? vec4(q_pe[qp_b], q_pe[qp_b + 1u], 0.0, 0.0) : vec4(0.0);"
                .to_owned()
        } else {
            "q_pe_v[h] = (lane < 32u) ? vec4(q_pe[qp_b], q_pe[qp_b + 1u], q_pe[qp_b + 2u], q_pe[qp_b + 3u]) : vec4(0.0);"
                .to_owned()
        };
        let c_store = if is_fp8 {
            let mut s = String::new();
            let _ = writeln!(s, "uint cw_g = t * {c_stride_smem}u + lane * {vec4_r}u;");
            let _ = writeln!(s, "uint cw_s = k * {c_stride_smem}u + lane * {vec4_r}u;");
            for v in 0..vec4_r {
                let _ = writeln!(
                    s,
                    "if (lane < 32u) c_smem[cw_s + {v}u] = c_kv[cw_g + {v}u];"
                );
            }
            s
        } else {
            let mut s = String::new();
            let _ = writeln!(s, "uint cf_g = t * {c_stride_smem}u + lane * {elems_r}u;");
            let _ = writeln!(s, "uint cf_s = k * {c_stride_smem}u + lane * {elems_r}u;");
            for e in 0..elems_r {
                let _ = writeln!(
                    s,
                    "if (lane < 32u) c_smem[cf_s + {e}u] = c_kv[cf_g + {e}u];"
                );
            }
            s
        };
        let pe_store = if is_fp8 {
            format!(
                "for (uint w = lane; w < {pe_stride_smem}u; w += 32u) {{ pe_smem[k * {pe_stride_smem}u + w] = k_pe[t * {pe_stride_smem}u + w]; }}"
            )
        } else {
            format!(
                "for (uint d = lane; d < {pe_stride_smem}u; d += 32u) {{ pe_smem[k * {pe_stride_smem}u + d] = k_pe[t * {pe_stride_smem}u + d]; }}"
            )
        };
        let c_decode = if is_fp8 {
            let mut s = String::new();
            let _ = writeln!(s, "uint cw_s = k * {c_stride_smem}u + lane * {vec4_r}u;");
            for v in 0..vec4_r {
                let _ = writeln!(
                    s,
                    "vec4 cf_{v} = (lane < 32u) ? decode_e4m3x4(c_smem[cw_s + {v}u]) : vec4(0.0);"
                );
            }
            s
        } else {
            let mut s = String::new();
            let _ = writeln!(s, "uint cf_s = k * {c_stride_smem}u + lane * {elems_r}u;");
            for v in 0..vec4_r {
                let o = v * 4;
                let _ = writeln!(
                    s,
                    "vec4 cf_{v} = (lane < 32u) ? vec4(c_smem[cf_s + {o}u], c_smem[cf_s + {}u], c_smem[cf_s + {}u], c_smem[cf_s + {}u]) : vec4(0.0);",
                    o + 1,
                    o + 2,
                    o + 3
                );
            }
            s
        };
        let pe_decode = if is_fp8 {
            if elems_pe == 2 {
                format!(
                    "uint pe_w = (lane < 32u) ? pe_smem[k * {pe_stride_smem}u + (lane >> 1u)] : 0u;\n\
                     uint pe_sh = (lane & 1u) * 16u;\n\
                     vec4 pe_f = (lane < 32u) ? vec4(e4m3_to_f32((pe_w >> pe_sh) & 255u), e4m3_to_f32((pe_w >> (pe_sh + 8u)) & 255u), 0.0, 0.0) : vec4(0.0);"
                )
            } else {
                format!(
                    "vec4 pe_f = (lane < 32u) ? decode_e4m3x4(pe_smem[k * {pe_stride_smem}u + lane]) : vec4(0.0);"
                )
            }
        } else if elems_pe == 2 {
            format!(
                "uint pe_b = k * {pe_stride_smem}u + lane * 2u;\n\
                 vec4 pe_f = (lane < 32u) ? vec4(pe_smem[pe_b], pe_smem[pe_b + 1u], 0.0, 0.0) : vec4(0.0);"
            )
        } else {
            format!(
                "uint pe_b = k * {pe_stride_smem}u + lane * 4u;\n\
                 vec4 pe_f = (lane < 32u) ? vec4(pe_smem[pe_b], pe_smem[pe_b + 1u], pe_smem[pe_b + 2u], pe_smem[pe_b + 3u]) : vec4(0.0);"
            )
        };
        let mut dot_c = String::new();
        let mut acc_c = String::new();
        for v in 0..vec4_r {
            let _ = writeln!(dot_c, "qk += dot(q_nope_v[h * {vec4_r}u + {v}u], cf_{v});");
            let _ = writeln!(
                acc_c,
                "o_acc[h * {vec4_r}u + {v}u] = fma(vec4(pv_sc), cf_{v}, o_acc[h * {vec4_r}u + {v}u] * alpha);"
            );
        }
        let arr_len = q_per_warp * vec4_r;

        let _ = writeln!(
            out,
            "void main() {{\n\
                 const uint kKvLoraRank = {kv_lora_rank}u;\n\
                 const uint kQkRopeDim = {qk_rope_head_dim}u;\n\
                 const uint kVHeadDim = {v_head_dim}u;\n\
                 const uint kNumQHeads = {num_q_heads}u;\n\
                 const uint kSplitKv = {split_kv}u;\n\
                 const uint kQGroup = {q_group}u;\n\
                 const uint kNumWarps = {num_warps}u;\n\
                 const uint kQPerWarp = {q_per_warp}u;\n\
                 const uint kTileT = {tile_t}u;\n\
                 uint num_splits = (gl_NumWorkGroups.z > 0u) ? gl_NumWorkGroups.z : kSplitKv;\n\
                 uint q_head_base = gl_WorkGroupID.x * kQGroup;\n\
                 uint split_id = gl_WorkGroupID.z;\n\
                 if (q_head_base >= kNumQHeads || kVHeadDim == 0u) return;\n\
                 uint tid = gl_LocalInvocationID.x;\n\
                 uint lane = gl_SubgroupInvocationID;\n\
                 uint warp_id = gl_SubgroupID;\n\
                 vec4 q_nope_v[{arr_len}];\n\
                 vec4 q_pe_v[{q_per_warp}];\n\
                 vec4 o_acc[{arr_len}];\n\
                 float m_w[{q_per_warp}];\n\
                 float l_w[{q_per_warp}];\n\
                 for (uint idx = 0u; idx < {arr_len}u; ++idx) o_acc[idx] = vec4(0.0);\n\
                 for (uint h = 0u; h < kQPerWarp; ++h) {{\n\
                     uint q_head = q_head_base + warp_id * kQPerWarp + h;\n\
                     uint qn_b = q_head * kKvLoraRank + lane * {elems_r}u;\n\
                     uint qp_b = q_head * kQkRopeDim + lane * {elems_pe}u;\n\
                     {q_latent_load}\n\
                     {q_pos_load}\n\
                     m_w[h] = -1.0e30;\n\
                     l_w[h] = 0.0;\n\
                 }}\n\
                 uint tok_begin = (pc.seq_len * split_id) / num_splits;\n\
                 uint tok_end = (pc.seq_len * (split_id + 1u)) / num_splits;\n\
                 for (uint t_base = tok_begin; t_base < tok_end; t_base += kTileT) {{\n\
                     uint tile_len = min(kTileT, tok_end - t_base);\n\
                     for (uint k = warp_id; k < tile_len; k += kNumWarps) {{\n\
                         uint t = t_base + k;\n\
                         {c_store}\n\
                         {pe_store}\n\
                         if (lane == 0u) sc_smem[k] = kv_scales[t];\n\
                     }}\n\
                     barrier();\n\
                     for (uint k = 0u; k < tile_len; ++k) {{\n\
                         {c_decode}\n\
                         {pe_decode}\n\
                         float sc = sc_smem[k];\n\
                         float qk_scale = sc * pc.inv_sqrt_d;\n\
                         for (uint h = 0u; h < kQPerWarp; ++h) {{\n\
                             float qk = dot(q_pe_v[h], pe_f);\n\
                             {dot_c}\n\
                             qk = subgroupAdd(qk) * qk_scale;\n\
                             float m_old = m_w[h];\n\
                             float m_new = max(m_old, qk);\n\
                             float alpha = exp(m_old - m_new);\n\
                             float pv = exp(qk - m_new);\n\
                             m_w[h] = m_new;\n\
                             l_w[h] = l_w[h] * alpha + pv;\n\
                             float pv_sc = pv * sc;\n\
                             {acc_c}\n\
                         }}\n\
                     }}\n\
                     barrier();\n\
                 }}\n\
                 for (uint h = 0u; h < kQPerWarp; ++h) {{\n\
                     uint q_head = q_head_base + warp_id * kQPerWarp + h;\n\
                     float inv_l = (l_w[h] > 0.0) ? (1.0 / l_w[h]) : 0.0;\n\
                     if (lane < 32u) {{\n\
                         for (uint v = 0u; v < {vec4_r}u; ++v) {{\n\
                             vec4 ov = o_acc[h * {vec4_r}u + v] * inv_l;\n\
                             float elems[4] = float[4](ov.x, ov.y, ov.z, ov.w);\n\
                             for (uint j = 0u; j < 4u; ++j) {{\n\
                                 uint r = lane * {elems_r}u + v * 4u + j;\n\
                                 uint out_idx = (split_id * kNumQHeads + q_head) * kKvLoraRank + r;\n\
                                 float val = elems[j];"
        );
        let epilogue_ctx = EpilogueContext {
            acc: "val",
            gate: "val",
            outer_scale: "1.0",
            residual_expr: "0.0",
            bias_expr: "0.0",
            scatter_weight: "1.0",
            out_buf: "out_partial",
            out_scale_buf: "out_partial",
            out_idx: "out_idx",
            default_out_enc: req.quantize_out.unwrap_or(QuantEncoding::F32),
            indent: "                    ",
        };
        out.push_str(&emit_vulkan_epilogue(&program.epilogue, &epilogue_ctx));
        let _ = writeln!(
            out,
            "                }}\n\
                         }}\n\
                     }}\n\
                     if (lane == 0u) {{\n\
                         lse_partial[split_id * kNumQHeads + q_head] = m_w[h] + log(max(l_w[h], 1.0e-30));\n\
                     }}\n\
                 }}\n\
             }}"
        );
        [(num_q_heads / q_group) as u32, 1, split_kv as u32]
    } else {
        let _ = writeln!(
            out,
            "void main() {{\n\
                 const uint kKvLoraRank = {kv_lora_rank}u;\n\
                 const uint kQkRopeDim = {qk_rope_head_dim}u;\n\
                 const uint kVHeadDim = {v_head_dim}u;\n\
                 const uint kNumQHeads = {num_q_heads}u;\n\
                 const uint kSplitKv = {split_kv}u;\n\
                 uint num_splits = (gl_NumWorkGroups.z > 0u) ? gl_NumWorkGroups.z : kSplitKv;\n\
                 uint q_head = gl_WorkGroupID.x;\n\
                 uint split_id = gl_WorkGroupID.z;\n\
                 if (q_head >= kNumQHeads || kVHeadDim == 0u) return;\n\
                 uint tid = gl_LocalInvocationID.x;\n\
                 uint lane = gl_SubgroupInvocationID;\n\
                 uint sg_size = gl_SubgroupSize;\n\
                 for (uint r = tid; r < kKvLoraRank; r += {threads}u) {{\n\
                     q_nope_smem[r] = q_nope[q_head * kKvLoraRank + r];\n\
                     o_smem[r] = 0.0;\n\
                 }}\n\
                 for (uint d = tid; d < kQkRopeDim; d += {threads}u) {{\n\
                     q_pe_smem[d] = q_pe[q_head * kQkRopeDim + d];\n\
                 }}\n\
                 barrier();\n\
                 uint tok_begin = (pc.seq_len * split_id) / num_splits;\n\
                 uint tok_end = (pc.seq_len * (split_id + 1u)) / num_splits;\n\
                 float m_i = -1.0e30;\n\
                 float l_i = 0.0;\n\
                 for (uint t = tok_begin; t < tok_end; ++t) {{\n\
                     uint c_base = t * kKvLoraRank;\n\
                     uint pe_base = t * kQkRopeDim;\n\
                     float sc = kv_scales[t];\n\
                     float qk = 0.0;\n\
                     for (uint r = lane; r < kKvLoraRank; r += sg_size) {{\n\
                         qk = fma(q_nope_smem[r], ({c_read}) * sc, qk);\n\
                     }}\n\
                     for (uint d = lane; d < kQkRopeDim; d += sg_size) {{\n\
                         qk = fma(q_pe_smem[d], ({pe_read}) * sc, qk);\n\
                     }}\n\
                     qk = subgroupAdd(qk) * pc.inv_sqrt_d;\n\
                     float m_new = max(m_i, qk);\n\
                     float alpha = exp(m_i - m_new);\n\
                     float pv = exp(qk - m_new);\n\
                     l_i = l_i * alpha + pv;\n\
                     for (uint r = tid; r < kKvLoraRank; r += {threads}u) {{\n\
                         o_smem[r] = fma(pv, ({c_read}) * sc, o_smem[r] * alpha);\n\
                     }}\n\
                     m_i = m_new;\n\
                 }}\n\
                 barrier();\n\
                 for (uint r = tid; r < kKvLoraRank; r += {threads}u) {{\n\
                     uint out_idx = (split_id * kNumQHeads + q_head) * kKvLoraRank + r;\n\
                     float val = (l_i > 0.0) ? (o_smem[r] / l_i) : 0.0;"
        );
        let epilogue_ctx = EpilogueContext {
            acc: "val",
            gate: "val",
            outer_scale: "1.0",
            residual_expr: "0.0",
            bias_expr: "0.0",
            scatter_weight: "1.0",
            out_buf: "out_partial",
            out_scale_buf: "out_partial",
            out_idx: "out_idx",
            default_out_enc: req.quantize_out.unwrap_or(QuantEncoding::F32),
            indent: "        ",
        };
        out.push_str(&emit_vulkan_epilogue(&program.epilogue, &epilogue_ctx));
        let _ = writeln!(
            out,
            "    }}\n\
             if (tid == 0u) {{\n\
                 lse_partial[split_id * kNumQHeads + q_head] = m_i + log(max(l_i, 1.0e-30));\n\
             }}\n\
             }}"
        );
        [num_q_heads as u32, 1, split_kv as u32]
    }
}
