//! Apple Silicon Metal (MSL 3.1/4.0) lowering for [`crate::dsl::utility_ir::UtilitySpec`].

use std::fmt::Write as _;

use crate::dsl::{
    spec::QuantEncoding,
    tile_ir::TileParam,
    utility_ir::{UtilityOp, UtilitySpec},
};

/// Emits a [`UtilitySpec`] as a Metal compute kernel into `out`.
///
/// Returns the default threadgroup dispatch grid `[gx, gy, gz]`.
#[expect(
    clippy::too_many_lines,
    reason = "Emits Metal kernels for QuantActInt8, EmbedWideInit, and CUDA-specialized utility stubs."
)]
pub fn emit_utility_desc_metal(out: &mut String, sym: &str, spec: &UtilitySpec) -> [u32; 3] {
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
        UtilityOp::EmbedQuant
        | UtilityOp::Argmax
        | UtilityOp::QuantActNvfp4
        | UtilityOp::QuantActFp8E4m3
        | UtilityOp::AttnResMix
        | UtilityOp::MhcMix
        | UtilityOp::Conv1dShort
        | UtilityOp::DeltaRuleStep
        | UtilityOp::MhcSinkhorn
        | UtilityOp::MhcPre
        | UtilityOp::MhcPost
        | UtilityOp::GatedStreamInject
        | UtilityOp::GemmFp8B32Ue8m0 => unreachable!("lowered by BlockIr"),
        UtilityOp::QuantActInt8 => {
            let _ = writeln!(
                out,
                "// Composable Utility IR (per-row symmetric INT8 activation quantizer)\n\
                 kernel void {sym}(\n\
                     {sig}\n\
                 ) {{\n\
                     int row = int(tgid.x) * 8 + int(sg);\n\
                     if (row >= p.rows) return;\n\
                     device const bfloat* sr = src + ulong(row) * ulong(p.k);\n\
                     device char* dr = dst_q + ulong(row) * ulong(p.k);\n\
                     float amax = 0.0f;\n\
                     for (int c = int(lane); c < p.k; c += 32) {{\n\
                         amax = max(amax, fabs(float(sr[c])));\n\
                     }}\n\
                     amax = simd_max(amax);\n\
                     float scale = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;\n\
                     float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;\n\
                     if (lane == 0u) dst_scale[row] = scale;\n\
                     for (int c = int(lane); c < p.k; c += 32) {{\n\
                         int q = clamp(int(rint(float(sr[c]) * inv)), -127, 127);\n\
                         dr[c] = char(q);\n\
                     }}\n\
                 }}"
            );
            [1, 1, 1]
        }
        UtilityOp::EmbedWideInit => {
            let _ = writeln!(
                out,
                "// Composable Utility IR (wide residual stream embedding initialization)\n\
                 kernel void {sym}(\n\
                     {sig}\n\
                 ) {{\n\
                     uint col = tgid.x * 256u + tid;\n\
                     uint row = tgid.y;\n\
                     if (col >= p.dim || row >= p.num_tokens) return;\n\
                     uint tok = token_ids[row];\n\
                     float val = float(embed_table[ulong(tok) * ulong(p.dim) + ulong(col)]);\n\
                     ulong base = ulong(row) * ulong(p.num_streams) * ulong(p.dim) + ulong(col);\n\
                     for (uint s = 0u; s < p.num_streams; ++s) {{\n\
                         streams[base + ulong(s) * ulong(p.dim)] = val;\n\
                     }}\n\
                 }}"
            );
            [12, 1, 1]
        }
        UtilityOp::GemvFp8 | UtilityOp::LinearInt8Dp4a => {
            let _ = writeln!(
                out,
                "// Composable Utility IR (CUDA-specialized FP8/INT8 dp4a GEMV Metal ABI stub)\n\
                 kernel void {sym}(\n\
                     {sig}\n\
                 ) {{\n\
                     (void)tgid; (void)tid; (void)sg; (void)lane; (void)p;\n\
                 }}"
            );
            [1, 1, 1]
        }
        UtilityOp::Mamba2Conv1dSilu => {
            let _ = writeln!(
                out,
                "// Composable Utility IR (Mamba-2 multi-token strided causal depthwise Conv1D + SiLU)\n\
                 kernel void {sym}(\n\
                     {sig}\n\
                 ) {{\n\
                     (void)sg; (void)lane;\n\
                     uint c = tgid.x * 256u + tid;\n\
                     if (c >= p.channels || p.n_toks == 0u || p.kernel_size == 0u) return;\n\
                     float bias = (p.has_bias != 0u) ? conv_b[c] : 0.0f;\n\
                     if (p.kernel_size == 4u) {{\n\
                         ulong st_base = ulong(c) * 3ul;\n\
                         ulong w_base = ulong(c) * 4ul;\n\
                         float s0 = conv_state[st_base + 0ul];\n\
                         float s1 = conv_state[st_base + 1ul];\n\
                         float s2 = conv_state[st_base + 2ul];\n\
                         float w0 = conv_w[w_base + 0ul];\n\
                         float w1 = conv_w[w_base + 1ul];\n\
                         float w2 = conv_w[w_base + 2ul];\n\
                         float w3 = conv_w[w_base + 3ul];\n\
                         for (uint t = 0u; t < p.n_toks; ++t) {{\n\
                             float x_t = float(x_in[ulong(t) * ulong(p.in_stride) + ulong(p.in_offset) + ulong(c)]);\n\
                             float acc = fma(x_t, w3, bias);\n\
                             acc = fma(s2, w2, acc);\n\
                             acc = fma(s1, w1, acc);\n\
                             acc = fma(s0, w0, acc);\n\
                             s0 = s1; s1 = s2; s2 = x_t;\n\
                             out_y[ulong(t) * ulong(p.channels) + ulong(c)] = bfloat(::silu_f32(acc));\n\
                         }}\n\
                         conv_state[st_base + 0ul] = s0;\n\
                         conv_state[st_base + 1ul] = s1;\n\
                         conv_state[st_base + 2ul] = s2;\n\
                     }} else {{\n\
                         uint state_len = p.kernel_size - 1u;\n\
                         ulong st_base = ulong(c) * ulong(state_len);\n\
                         ulong w_base = ulong(c) * ulong(p.kernel_size);\n\
                         for (uint t = 0u; t < p.n_toks; ++t) {{\n\
                             float x_t = float(x_in[ulong(t) * ulong(p.in_stride) + ulong(p.in_offset) + ulong(c)]);\n\
                             float acc = bias;\n\
                             for (uint k = 0u; k < state_len; ++k) {{\n\
                                 acc = fma(conv_state[st_base + ulong(k)], conv_w[w_base + ulong(k)], acc);\n\
                             }}\n\
                             acc = fma(x_t, conv_w[w_base + ulong(state_len)], acc);\n\
                             if (state_len > 0u) {{\n\
                                 for (uint k = 0u; k + 1u < state_len; ++k) {{\n\
                                     conv_state[st_base + ulong(k)] = conv_state[st_base + ulong(k + 1u)];\n\
                                 }}\n\
                                 conv_state[st_base + ulong(state_len - 1u)] = x_t;\n\
                             }}\n\
                             out_y[ulong(t) * ulong(p.channels) + ulong(c)] = bfloat(::silu_f32(acc));\n\
                         }}\n\
                     }}\n\
                 }}"
            );
            [24, 1, 1]
        }
        UtilityOp::Mamba2SsdScan => {
            let _ = writeln!(
                out,
                "// Composable Utility IR (Mamba-2 multi-token grouped SSD state-space scan)\n\
                 kernel void {sym}(\n\
                     {sig}\n\
                 ) {{\n\
                     (void)tid;\n\
                     uint p_idx = tgid.x * 4u + sg;\n\
                     uint h = tgid.y;\n\
                     if (h >= p.n_heads || p_idx >= p.head_dim || p.n_toks == 0u || p.d_state == 0u || p.n_groups == 0u) return;\n\
                     uint heads_per_group = p.n_heads / p.n_groups;\n\
                     uint g = h / heads_per_group;\n\
                     uint d_inner = p.n_heads * p.head_dim;\n\
                     uint ng_ds = p.n_groups * p.d_state;\n\
                     uint x_bc_stride = d_inner + 2u * ng_ds;\n\
                     float bias_h = dt_bias[h];\n\
                     float aneg_h = a_neg[h];\n\
                     float dskip_h = d_skip[h];\n\
                     ulong st_base = (ulong(h) * ulong(p.head_dim) + ulong(p_idx)) * ulong(p.d_state);\n\
                     if (p.d_state == 128u) {{\n\
                         float st0 = ssm_state[st_base + ulong(lane)];\n\
                         float st1 = ssm_state[st_base + ulong(lane + 32u)];\n\
                         float st2 = ssm_state[st_base + ulong(lane + 64u)];\n\
                         float st3 = ssm_state[st_base + ulong(lane + 96u)];\n\
                         for (uint t = 0u; t < p.n_toks; ++t) {{\n\
                             float raw = float(dt_in[ulong(t) * ulong(p.dt_stride) + ulong(p.dt_offset) + ulong(h)]) + bias_h;\n\
                             float sp = (raw > 20.0f) ? raw : ((raw < -20.0f) ? exp(raw) : log(1.0f + exp(raw)));\n\
                             float dt = clamp(sp, p.dt_min, p.dt_max);\n\
                             float dA = exp(dt * aneg_h);\n\
                             ulong xbc_row = ulong(t) * ulong(x_bc_stride);\n\
                             float x_val = float(x_bc[xbc_row + ulong(h) * ulong(p.head_dim) + ulong(p_idx)]);\n\
                             float dtx = dt * x_val;\n\
                             ulong b_base = xbc_row + ulong(d_inner) + ulong(g) * 128ul;\n\
                             ulong c_base = b_base + ulong(ng_ds);\n\
                             st0 = fma(st0, dA, dtx * float(x_bc[b_base + ulong(lane)]));\n\
                             st1 = fma(st1, dA, dtx * float(x_bc[b_base + ulong(lane + 32u)]));\n\
                             st2 = fma(st2, dA, dtx * float(x_bc[b_base + ulong(lane + 64u)]));\n\
                             st3 = fma(st3, dA, dtx * float(x_bc[b_base + ulong(lane + 96u)]));\n\
                             float dot_p = st0 * float(x_bc[c_base + ulong(lane)]);\n\
                             dot_p = fma(st1, float(x_bc[c_base + ulong(lane + 32u)]), dot_p);\n\
                             dot_p = fma(st2, float(x_bc[c_base + ulong(lane + 64u)]), dot_p);\n\
                             dot_p = fma(st3, float(x_bc[c_base + ulong(lane + 96u)]), dot_p);\n\
                             float sum_y = simd_sum(dot_p);\n\
                             if (lane == 0u) {{\n\
                                 y_out[ulong(t) * ulong(d_inner) + ulong(h) * ulong(p.head_dim) + ulong(p_idx)] = bfloat(fma(dskip_h, x_val, sum_y));\n\
                             }}\n\
                         }}\n\
                         ssm_state[st_base + ulong(lane)] = st0;\n\
                         ssm_state[st_base + ulong(lane + 32u)] = st1;\n\
                         ssm_state[st_base + ulong(lane + 64u)] = st2;\n\
                         ssm_state[st_base + ulong(lane + 96u)] = st3;\n\
                     }} else {{\n\
                         for (uint t = 0u; t < p.n_toks; ++t) {{\n\
                             float raw = float(dt_in[ulong(t) * ulong(p.dt_stride) + ulong(p.dt_offset) + ulong(h)]) + bias_h;\n\
                             float sp = (raw > 20.0f) ? raw : ((raw < -20.0f) ? exp(raw) : log(1.0f + exp(raw)));\n\
                             float dt = clamp(sp, p.dt_min, p.dt_max);\n\
                             float dA = exp(dt * aneg_h);\n\
                             ulong xbc_row = ulong(t) * ulong(x_bc_stride);\n\
                             float x_val = float(x_bc[xbc_row + ulong(h) * ulong(p.head_dim) + ulong(p_idx)]);\n\
                             float dtx = dt * x_val;\n\
                             ulong b_base = xbc_row + ulong(d_inner) + ulong(g) * ulong(p.d_state);\n\
                             ulong c_base = b_base + ulong(ng_ds);\n\
                             float dot_p = 0.0f;\n\
                             for (uint s = lane; s < p.d_state; s += 32u) {{\n\
                                 float ns = fma(ssm_state[st_base + ulong(s)], dA, dtx * float(x_bc[b_base + ulong(s)]));\n\
                                 ssm_state[st_base + ulong(s)] = ns;\n\
                                 dot_p = fma(ns, float(x_bc[c_base + ulong(s)]), dot_p);\n\
                             }}\n\
                             float sum_y = simd_sum(dot_p);\n\
                             if (lane == 0u) {{\n\
                                 y_out[ulong(t) * ulong(d_inner) + ulong(h) * ulong(p.head_dim) + ulong(p_idx)] = bfloat(fma(dskip_h, x_val, sum_y));\n\
                             }}\n\
                         }}\n\
                     }}\n\
                 }}"
            );
            [16, 64, 1]
        }
        UtilityOp::MambaRmsnormGated => {
            let _ = writeln!(
                out,
                "// Composable Utility IR (Mamba-2 gated per-group RMSNorm, norm_before_gate = false)\n\
                 kernel void {sym}(\n\
                     {sig}\n\
                 ) {{\n\
                     uint g = tgid.x;\n\
                     uint t = tgid.y;\n\
                     if (g >= p.n_groups || t >= p.n_toks || p.group_size == 0u) return;\n\
                     threadgroup float tg_red[8];\n\
                     uint d_inner = p.n_groups * p.group_size;\n\
                     ulong y_base = ulong(t) * ulong(d_inner) + ulong(g) * ulong(p.group_size);\n\
                     ulong z_base = ulong(t) * ulong(p.gate_stride) + ulong(p.gate_offset) + ulong(g) * ulong(p.group_size);\n\
                     ulong w_base = ulong(g) * ulong(p.group_size);\n\
                     float ss = 0.0f;\n\
                     for (uint i = tid; i < p.group_size; i += 256u) {{\n\
                         float gv = float(y[y_base + ulong(i)]) * ::silu_f32(float(z_in[z_base + ulong(i)]));\n\
                         ss = fma(gv, gv, ss);\n\
                     }}\n\
                     ss = simd_sum(ss);\n\
                     if (lane == 0u) tg_red[sg] = ss;\n\
                     threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                     float total_ss = 0.0f;\n\
                     for (uint s = 0u; s < 8u; ++s) total_ss += tg_red[s];\n\
                     float inv_rms = rsqrt(total_ss / float(p.group_size) + p.eps);\n\
                     for (uint i = tid; i < p.group_size; i += 256u) {{\n\
                         float gv = float(y[y_base + ulong(i)]) * ::silu_f32(float(z_in[z_base + ulong(i)]));\n\
                         out_y[y_base + ulong(i)] = bfloat(gv * inv_rms * w[w_base + ulong(i)]);\n\
                     }}\n\
                 }}"
            );
            [8, 1, 1]
        }
    }
}
