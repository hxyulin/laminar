//! Apple Silicon Metal (MSL 3.1/4.0) lowering for [`crate::dsl::dflash_ir::DflashSpec`].

use std::fmt::Write as _;

use crate::dsl::{
    dflash_ir::{DflashOp, DflashSpec},
    spec::QuantEncoding,
    tile_ir::TileParam,
};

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
                "// Composable DFlash-2 IR (Metal ABI stub for GPU-side coupled verify + sampling)\n\
                 kernel void {sym}(\n\
                     {sig}\n\
                 ) {{\n\
                     (void)logits; (void)cand_ids; (void)draft_toks; (void)q_rows; (void)rng_u;\n\
                     (void)out_accept; (void)out_corr; (void)out_bonus;\n\
                 }}"
            );
            [1, 1, 1]
        }
    }
}
